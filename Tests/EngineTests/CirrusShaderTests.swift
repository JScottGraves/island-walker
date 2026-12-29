import Metal
import simd
import XCTest
import IslandCore
@testable import Engine

/// The high cirrus sheet (CirrusShaders): where views meet it, how much of the sky it covers,
/// that it is streaked along the upper wind, how it is lit at sunset and how faint its shadow is.
final class CirrusShaderTests: XCTestCase {
    static let probeSource = """
    struct CirrusProbe {
        float4 cirrus;      // wind xy, coverage, clock
        float4 camera;      // xyz, pixel angle
        float4 dir;         // xyz
        float4 sun;         // xyz
        float4 grid;        // origin xy, spacing (m), points per row
        float4 along;       // a unit step in xy for the grid's rows
    };

    // 0: distance to the sheet along dir. 1: optical depth over the grid (along.z: how far
    // the strands are blurred, as for the far sheet). 2: the layer's
    // light and transmittance along dir. 3: the shadow over the grid (at sea level).
    kernel void cirrusProbe(device float4 *out [[buffer(0)]], constant CirrusProbe &p [[buffer(1)]],
                            constant uint &which [[buffer(2)]],
                            texture2d<float> noise [[texture(0)]], texture2d<float> sunTable [[texture(1)]],
                            uint i [[thread_position_in_grid]]) {
        uint n = uint(p.grid.w);
        float2 across = float2(-p.along.y, p.along.x);
        float2 xy = p.grid.xy + (float(i % n) * p.along.xy + float(i / n) * across) * p.grid.z;
        if (which == 0u) {
            out[i] = float4(cirrusDistance(p.camera.z, normalize(p.dir.xyz)));
        } else if (which == 1u) {
            out[i] = float4(cirrusDepth(p.cirrus, noise, xy, float2(1.0, 0.0), 1.0, 1.0, p.along.z), xy, 0.0);
        } else if (which == 2u) {
            CirrusSample c = cirrusLayer(p.cirrus, noise, sunTable, p.camera.xyz, normalize(p.dir.xyz), p.camera.w,
                                         p.sun.xyz, float3(0.1, 0.12, 0.16) * p.sun.w);
            out[i] = float4(c.light, c.transmittance);
        } else {
            out[i] = float4(cirrusShadow(p.cirrus, noise, float3(xy, 0.0), p.sun.xyz));
        }
    }
    """

    struct Probe {
        var cirrus = SIMD4<Float>(18, 7, 0.4, 0)
        var camera = SIMD4<Float>(0, 0, 2, 0.0005)
        var dir = SIMD4<Float>(0, 0, 1, 0)
        var sun = SIMD4<Float>(0, 0.5, 0.866, 1)
        var grid = SIMD4<Float>(0, 0, 500, 256)
        var along = SIMD4<Float>(1, 0, 0, 0)
    }

    static var shared: (MTLDevice, MTLCommandQueue, MTLComputePipelineState, MTLTexture, MTLTexture)?

    func setup() throws -> (MTLDevice, MTLCommandQueue, MTLComputePipelineState, MTLTexture, MTLTexture) {
        if let s = Self.shared { return s }
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let library = try device.makeLibrary(source: terrainShaderSource + Self.probeSource, options: MTLCompileOptions())
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let probe = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "cirrusProbe")))
        let field = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "cirrusFieldBake")))
        let atlas = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "cirrusAtlasBake")))
        let noise = try TerrainRenderer.bakeCirrusAtlas(device: device, queue: queue, field: field, atlas: atlas)
        let sun = try TerrainRenderer.cirrusSunTexture(device: device)
        Self.shared = (device, queue, probe, noise, sun)
        return Self.shared!
    }

    func run(_ which: UInt32, _ probe: Probe, count: Int = 1) throws -> [SIMD4<Float>] {
        let (device, queue, pipeline, noise, sun) = try setup()
        let out = try XCTUnwrap(device.makeBuffer(length: count * 16, options: .storageModeShared))
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(out, offset: 0, index: 0)
        var p = probe, w = which
        enc.setBytes(&p, length: MemoryLayout<Probe>.stride, index: 1)
        enc.setBytes(&w, length: 4, index: 2)
        enc.setTextures([noise, sun], range: 0..<2)
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let ptr = out.contents().bindMemory(to: SIMD4<Float>.self, capacity: count)
        return (0..<count).map { ptr[$0] }
    }

    func distance(_ dir: SIMD3<Float>, height: Float = 2) throws -> Float {
        var p = Probe()
        p.camera.z = height
        p.dir = SIMD4(dir, 0)
        return try run(0, p)[0].x
    }

    func testViewsMeetTheSheetAboveAndNotBelowTheHorizon() throws {
        XCTAssertEqual(try distance([0, 0, 1]), Float(Cirrus.altitude) - 2, accuracy: 1)
        // Level, the curved sheet is ~357 km out (√(2Rh)).
        XCTAssertEqual(try distance([1, 0, 0]), 357_000, accuracy: 5_000)
        XCTAssertLessThan(try distance([1, 0, -0.01]), 0)
        // From a 1 km peak, a look a little down still ends on the sea.
        XCTAssertLessThan(try distance([1, 0, -0.03], height: 1000), 0)
    }

    func depths(coverage: Float, along: SIMD2<Float> = [1, 0], spacing: Float = 500, soften: Float = 0) throws -> [Float] {
        var p = Probe()
        p.cirrus.z = coverage
        p.grid = SIMD4(-64_000, -64_000, spacing, 256)
        p.along = SIMD4(along.x, along.y, soften, 0)
        return try run(1, p, count: 256 * 256).map(\.x)
    }

    func testCoverageSetsHowMuchSkyItFills() throws {
        XCTAssertEqual(try depths(coverage: 0).max(), 0)
        func covered(_ c: Float) throws -> Float {
            let d = try depths(coverage: c)
            return Float(d.filter { $0 > 0.02 }.count) / Float(d.count)
        }
        let light = try covered(0.2), mid = try covered(0.4), heavy = try covered(0.8)
        XCTAssertLessThan(light, mid)
        XCTAssertLessThan(mid, heavy)
        // The patches hold tufts of strands with clear sky between: the default leaves most
        // of the sky clear, a heavy sheet a good share of it covered.
        XCTAssertGreaterThan(mid, 0.05)
        XCTAssertLessThan(mid, 0.4)
        XCTAssertGreaterThan(heavy, 0.2)
        // Even a heavy sheet is a veil: the sun shows through its thickest part.
        XCTAssertLessThan(try depths(coverage: 0.8).max()!, 0.75)
    }

    /// Correlation of the depth with itself `lag` grid steps along rows.
    func correlation(_ d: [Float], lag: Int, n: Int = 256) -> Float {
        let mean = d.reduce(0, +) / Float(d.count)
        var num: Float = 0, den: Float = 0
        for y in 0..<n {
            for x in 0..<(n - lag) {
                num += (d[y * n + x] - mean) * (d[y * n + x + lag] - mean)
            }
            for x in 0..<n { den += (d[y * n + x] - mean) * (d[y * n + x] - mean) }
        }
        return num / den * Float(n) / Float(n - lag)
    }

    func testStreaksRunAlongTheUpperWind() throws {
        let wind = simd_normalize(SIMD2<Float>(18, 7))
        let along = try depths(coverage: 0.6, along: wind, spacing: 100)
        let across = try depths(coverage: 0.6, along: SIMD2(-wind.y, wind.x), spacing: 100)
        // 1.6 km apart: still the same streak along the wind (its direction wanders a little),
        // a different one across it.
        let a = correlation(along, lag: 16), c = correlation(across, lag: 16)
        XCTAssertGreaterThan(a, 1.5 * c, "along \(a), across \(c)")
    }

    func testSheetDoesNotRepeatAtItsTileSize() throws {
        // The atlas tiles every 80 km; read twice at different angles and scales and
        // masked by larger fields, the sheet should not line up with itself a tile on
        // (the regular rows near the horizon came from such a repeat).
        let d = try depths(coverage: 0.6, spacing: 500)
        let r = correlation(d, lag: 160)
        XCTAssertLessThan(r, 0.5, "correlation a tile apart \(r)")
    }

    func testFarSheetBlursItsStrands() throws {
        // Far off, fibres foreshorten below a pixel: the sheet should turn to a soft band
        // (much less change from point to point) rather than rows of dashes.
        func roughness(_ d: [Float]) -> Float {
            var sum: Float = 0
            for i in 1..<d.count where i % 256 != 0 { sum += abs(d[i] - d[i - 1]) }
            return sum / Float(d.count)
        }
        let wind = simd_normalize(SIMD2<Float>(18, 7))
        let across = SIMD2(-wind.y, wind.x)
        let near = try depths(coverage: 0.6, along: across, spacing: 100)
        let far = try depths(coverage: 0.6, along: across, spacing: 100, soften: 1)
        XCTAssertLessThan(roughness(far), 0.5 * roughness(near), "near \(roughness(near)), far \(roughness(far))")
        // It keeps roughly the amount of cloud (a little more: the coverage curve lifts the
        // blurred mean), so the band near the horizon doesn't vanish.
        XCTAssertEqual(far.reduce(0, +) / near.reduce(0, +), 1.2, accuracy: 0.3)
    }

    func testSheetDriftsWithTheWind() throws {
        var p = Probe()
        p.cirrus.z = 0.6
        p.grid = SIMD4(0, 0, 400, 64)
        let before = try run(1, p, count: 64 * 64).map(\.x)
        p.cirrus.w = 100   // 100 s later the pattern sits 100 s of wind downwind
        p.grid = SIMD4(Float(100 * 18), Float(100 * 7), 400, 64)
        let after = try run(1, p, count: 64 * 64).map(\.x)
        for k in stride(from: 0, to: before.count, by: 97) {
            XCTAssertEqual(before[k], after[k], accuracy: 0.01)
        }
    }

    /// The layer along views round `view`, the most opaque of them; `sky` scales the
    /// probe's sky light (twilight skies are dim).
    func sample(sunElevation degrees: Float, view: SIMD3<Float>, sky: Float = 1) throws -> SIMD4<Float> {
        var p = Probe()
        p.cirrus.z = 1
        let e = degrees * .pi / 180
        p.sun = SIMD4(cos(e), 0, sin(e), sky)
        // Over a band of headings the noise varies; the brightest sample has sheet in it.
        let samples = try (0..<64).map { k -> SIMD4<Float> in
            var q = p
            let a = Float(k) * 0.01
            q.dir = SIMD4(simd_normalize(SIMD3(view.x * cos(a) - view.y * sin(a), view.x * sin(a) + view.y * cos(a), view.z)), 0)
            return try run(2, q)[0]
        }
        return samples.min { $0.w < $1.w }!
    }

    func testSheetIsLitRedAfterSunsetAndDarkInTheEarthsShadow() throws {
        // Two degrees below the ground's horizon, looking up towards the sun's side.
        let dusk = try sample(sunElevation: -2, view: simd_normalize([1, 0, 0.3]), sky: 0.02)
        XCTAssertLessThan(dusk.w, 0.95)
        XCTAssertGreaterThan(dusk.x, 0.002)
        XCTAssertGreaterThan(dusk.x, 1.5 * dusk.z)
        // At noon it is white-ish.
        let noon = try sample(sunElevation: 60, view: simd_normalize([1, 0, 0.3]))
        XCTAssertLessThan(noon.z, 1.3 * noon.x)
        XCTAssertGreaterThan(noon.z, 0.8 * noon.x)
        // Deep in twilight only the sky lights it.
        let night = try sample(sunElevation: -8, view: simd_normalize([1, 0, 0.3]), sky: 0.02)
        XCTAssertLessThan(night.x, dusk.x * 0.5)
    }

    func testForwardScatterBrightensTheSheetNearTheSun() throws {
        let toward = try sample(sunElevation: 20, view: simd_normalize([cos(0.35), 0, sin(0.35)]))
        let away = try sample(sunElevation: 20, view: simd_normalize([-cos(0.35), 0, sin(0.35)]))
        // Per unit opacity, so the sheet's own thickness there doesn't count.
        XCTAssertGreaterThan(toward.y / (1 - toward.w), 3 * away.y / (1 - away.w))
    }

    func testShadowIsFaint() throws {
        var p = Probe()
        p.cirrus.z = 0.8
        p.grid = SIMD4(-32_000, -32_000, 250, 256)
        let shadow = try run(3, p, count: 256 * 256).map(\.x)
        XCTAssertGreaterThan(shadow.min()!, 0.7)
        XCTAssertLessThan(shadow.min()!, 0.97)
        p.cirrus.z = 0
        XCTAssertEqual(try run(3, p, count: 256).map(\.x).min(), 1)
    }
}
