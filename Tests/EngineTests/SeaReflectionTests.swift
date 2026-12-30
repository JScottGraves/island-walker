import Metal
import simd
import XCTest
import IslandCore
@testable import Engine

/// Sea reflections (research/ocean.md, step O5): the water mirrors what the last frame drew
/// (land, clouds, cirrus, a sunset sky) by marching its reflected ray through that frame, and
/// the sky environment it falls back on carries the cirrus sheet.
final class SeaReflectionTests: XCTestCase {
    static let probeSource = """
    struct ReflectionProbe {
        float4x4 viewProjection;
        float4 camera;      // xyz, exposure
        float4 point;       // the water point (xyz)
        float4 dir;         // the reflected ray (xyz), its blur (w, radians)
        float4 tone;        // x: a value for the tone mapper's round trip
    };

    // 0: pbrNeutralInverse(pbrNeutral(c)) for c = tone.x × (1, 0.5, 0.25).
    // 1: seaMarch over the scene texture. 2: seaScreenDirection along dir, from where seaMarch met something.
    kernel void seaReflectionProbe(device float4 *out [[buffer(0)]], constant ReflectionProbe &p [[buffer(1)]],
                                   constant uint &which [[buffer(2)]], texture2d<float> scene [[texture(0)]],
                                   uint i [[thread_position_in_grid]]) {
        if (which == 0u) {
            float3 c = p.tone.x * float3(1.0, 0.5, 0.25);
            out[i] = float4(pbrNeutralInverse(pbrNeutral(c)), 0.0);
        } else if (which == 2u) {
            float hit = seaMarch(p.viewProjection, p.camera.xyz, scene, p.point.xyz, normalize(p.dir.xyz), 20);
            out[i] = seaScreenDirection(p.viewProjection, p.camera.xyz, scene, p.point.xyz, normalize(p.dir.xyz),
                                        p.dir.w, p.camera.w, hit);
        } else {
            out[i] = float4(seaMarch(p.viewProjection, p.camera.xyz, scene, p.point.xyz, normalize(p.dir.xyz), 20));
        }
    }
    """

    struct Probe {
        var viewProjection = matrix_identity_float4x4
        var camera = SIMD4<Float>(0, 0, 10, 2)
        var point = SIMD4<Float>(0, 200, 0, 0)
        var dir = SIMD4<Float>(0, 1, 0.1, 0.01)
        var tone = SIMD4<Float>(0, 0, 0, 0)
    }

    static var shared: (MTLDevice, MTLCommandQueue, MTLLibrary, MTLComputePipelineState)?

    func setup() throws -> (MTLDevice, MTLCommandQueue, MTLLibrary, MTLComputePipelineState) {
        if let s = Self.shared { return s }
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let source = terrainShaderSource + floraShaderSource + groundCoverShaderSource + oceanShaderSource + Self.probeSource
        let library = try device.makeLibrary(source: source, options: MTLCompileOptions())
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let probe = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "seaReflectionProbe")))
        Self.shared = (device, queue, library, probe)
        return Self.shared!
    }

    // A camera 10 m above the sea looking north (+y), level; 1 km north a wall 300 m high
    // (red, 4 in the scene's post-exposure units), sky above it (blue), sea before it.
    static let size = (w: 160, h: 90)
    static let red = SIMD4<Float>(4, 0, 0, 0)
    static let blue = SIMD4<Float>(0, 0, 3, 0)

    static func viewProjection() -> simd_float4x4 {
        Matrix.perspective(fovY: 60 * .pi / 180, aspect: Float(size.w) / Float(size.h), near: 0.3, far: 150_000)
            * Matrix.lookDirection([0, 1, 0])
    }

    func scene(device: MTLDevice) throws -> MTLTexture {
        let (w, h) = Self.size
        let inverse = Self.viewProjection().inverse
        var texels = [SIMD4<Float>](repeating: .zero, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let ndc = SIMD2<Float>((Float(x) + 0.5) / Float(w) * 2 - 1, 1 - (Float(y) + 0.5) / Float(h) * 2)
                let far = inverse * SIMD4(ndc.x, ndc.y, 1, 1)
                let d = simd_normalize(SIMD3(far.x, far.y, far.z) / far.w)
                var texel = SIMD4<Float>(0, 0, 0.2, 0)
                let tWall = 1000 / d.y
                let zWall = 10 + d.z * tWall
                if zWall >= 0 && zWall <= 300 {
                    texel = Self.red
                    texel.w = 1000
                } else if d.z > 0 {
                    texel = Self.blue
                    texel.w = 65_000
                } else {
                    // The sea: view depth where the ray meets it.
                    texel.w = d.y * 10 / -d.z
                }
                texels[y * w + x] = texel
            }
        }
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: w, height: h, mipmapped: false)
        desc.usage = .shaderRead
        desc.storageMode = .shared
        let t = try XCTUnwrap(device.makeTexture(descriptor: desc))
        t.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: texels, bytesPerRow: w * 16)
        return t
    }

    func run(_ which: UInt32, _ probe: Probe) throws -> SIMD4<Float> {
        let (device, queue, _, pipeline) = try setup()
        let out = try XCTUnwrap(device.makeBuffer(length: 16, options: .storageModeShared))
        let texture = try scene(device: device)
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(out, offset: 0, index: 0)
        var p = probe, w = which
        enc.setBytes(&p, length: MemoryLayout<Probe>.stride, index: 1)
        enc.setBytes(&w, length: 4, index: 2)
        enc.setTexture(texture, index: 0)
        enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return out.contents().bindMemory(to: SIMD4<Float>.self, capacity: 1)[0]
    }

    func march(_ dir: SIMD3<Float>) throws -> Float {
        var p = Probe()
        p.viewProjection = Self.viewProjection()
        p.dir = SIMD4(dir, 0.01)
        return try run(1, p).x
    }

    func direction(_ dir: SIMD3<Float>, from point: SIMD3<Float>, blur: Float = 0.3) throws -> SIMD4<Float> {
        var p = Probe()
        p.viewProjection = Self.viewProjection()
        p.point = SIMD4(point, 0)
        p.dir = SIMD4(dir, blur)
        return try run(2, p)
    }

    func testRoughWaterMirrorsWithoutMarching() throws {
        // Water 20 m out: the wall 1 km away, and the sky over it.
        let wall = try direction([0, 1, 0.1], from: [0, 20, 0])
        XCTAssertGreaterThan(wall.w, 0.9)
        XCTAssertEqual(wall.x, 2, accuracy: 0.3)
        let sky = try direction([0, 1, 0.45], from: [0, 20, 0], blur: 0.05)
        XCTAssertGreaterThan(sky.w, 0.9)
        XCTAssertEqual(sky.z, 1.5, accuracy: 0.2)
        // Water 900 m out, near the wall: a ray rising 0.35 in 1 meets the wall 35 m up, while
        // from the eye that direction clears the wall (360 m at 1 km) and shows sky; the depth
        // steps bring it down onto the wall.
        let near = try direction([0, 1, 0.35], from: [0, 900, 0], blur: 0.05)
        XCTAssertGreaterThan(near.w, 0.5)
        XCTAssertGreaterThan(near.x, 1.5)
        // Off the frame: nothing.
        XCTAssertEqual(try direction([0, 0.2, 1], from: [0, 20, 0]).w, 0, accuracy: 1e-3)
    }

    func testToneMapperInvertsUpToBrightHighlights() throws {
        for value: Float in [0.05, 0.4, 0.75, 1.2, 2.0, 3.0] {
            var p = Probe()
            p.tone.x = value
            let back = try run(0, p)
            XCTAssertEqual(back.x, value, accuracy: value * 0.01, "value \(value)")
            XCTAssertEqual(back.y, value * 0.5, accuracy: value * 0.01, "value \(value)")
            XCTAssertEqual(back.z, value * 0.25, accuracy: value * 0.01, "value \(value)")
        }
    }

    func testMarchMeetsTheWall() throws {
        // From 200 m out, rising 1 in 10: meets the wall 80 m up, 804 m along.
        XCTAssertEqual(try march([0, 1, 0.1]), 804, accuracy: 40)
        // Rising 4 in 10 it clears the wall (320 m at 1 km) into the sky: nothing met.
        XCTAssertLessThan(try march([0, 1, 0.4]), 0)
        // Nearly straight up: off the frame.
        XCTAssertLessThan(try march([0, 0.2, 1]), 0)
    }

    // The environment the sea falls back on carries the cirrus sheet above the horizon.
    func testEnvironmentCarriesTheCirrus() throws {
        let (device, queue, library, _) = try setup()
        let env = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "oceanSkyEnvironment")))
        let field = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "cirrusFieldBake")))
        let atlas = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "cirrusAtlasBake")))
        let noise = try TerrainRenderer.bakeCirrusAtlas(device: device, queue: queue, field: field, atlas: atlas)
        let sun = try TerrainRenderer.cirrusSunTexture(device: device)
        func flat(_ w: Int, _ h: Int, _ value: SIMD4<Float>) throws -> MTLTexture {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: w, height: h, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .shared
            let t = try XCTUnwrap(device.makeTexture(descriptor: d))
            let texels = [SIMD4<Float>](repeating: value, count: w * h)
            t.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: texels, bytesPerRow: w * 16)
            return t
        }
        let skyView = try flat(16, 16, [0.2, 0.3, 0.6, 1])
        let cloudMap = try flat(4, 4, .zero)
        func environment(coverage: Float) throws -> [SIMD4<Float>] {
            let out = try flat(64, 64, .zero)
            let sh = SIMD4<Float>(0.3, 0.35, 0.45, 0)
            var u = TerrainRenderer.Uniforms(
                viewProjection: matrix_identity_float4x4, inverseViewProjection: matrix_identity_float4x4,
                cameraPosition: [0, 0, 2], seaLevel: 0, sunDirection: [0, 0.5, 0.866], maxHeight: 1000,
                sunRadiance: [3, 3, 3], exposure: 1, skySH: (sh, .zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero),
                cloudLayer: [1500, 2500, 0, 40000], cloudWind: .zero, previousViewProjection: matrix_identity_float4x4,
                previousCamera: .zero, frame: [64, 64, 0, 0], jitter: .zero)
            u.cirrus = [18, 7, coverage, 0]
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            enc.setComputePipelineState(env)
            enc.setBytes(&u, length: MemoryLayout<TerrainRenderer.Uniforms>.stride, index: 0)
            enc.setTextures([skyView, cloudMap, out, noise, sun], range: 0..<5)
            enc.dispatchThreads(MTLSize(width: 64, height: 64, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            var texels = [SIMD4<Float>](repeating: .zero, count: 64 * 64)
            out.getBytes(&texels, bytesPerRow: 64 * 16, from: MTLRegionMake2D(0, 0, 64, 64), mipmapLevel: 0)
            return texels
        }
        let clear = try environment(coverage: 0), veiled = try environment(coverage: 0.6)
        let changed = zip(clear, veiled).filter { simd_length($0 - $1) > 0.01 }.count
        // A good share of the upper hemisphere shows the sheet's strands.
        XCTAssertGreaterThan(Float(changed) / Float(clear.count), 0.05)
    }
}
