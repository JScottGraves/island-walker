import Metal
import XCTest
@testable import Engine

/// The lamps' light in the shading passes (TerrainShaders: lampsSeen, lampsOn): the prepass
/// leaves only the share of the light the shadows let through, and each surface lights itself
/// with every lamp of its tile and its own final normal, so parallax relief (cracks, rock, bark, block joints) shows under the lamps as
/// it does in the sun, and its self-shadow follows the strongest lamp.
final class LampShadingTests: XCTestCase {
    static let probeSource = """
    // A floodlight 10 m over the origin aimed straight down, and a dim lamp at (30, 0, 3) aimed
    // along −x; both with wide beams. The tile lists both.
    float3 tiltTowards(float3 n, float3 dir, float k) { return normalize(n + dir * k); }

    // Out (per probe): [0] at (8, 0, 0): lit with the normal up, tilted towards lamp 0, tilted
    // away, and tilted towards it on a surface facing away from it. [1] at (29, 0, 0): unshadowed,
    // with a shadow ratio of a half, with the ratio's red only, and with the strongest's relief
    // at 0. [2]: the strongest lamp at (8, 0, 0) and at (29, 0, 0), and its direction's x at each.
    kernel void lampShadingProbe(device float4 *out [[buffer(0)]], constant Uniforms &u [[buffer(1)]],
                                 const device LampData *lamps [[buffer(2)]], const device uint *tile [[buffer(3)]]) {
        float3 up = float3(0.0, 0.0, 1.0);
        float3 one = float3(1.0);
        float3 p = float3(8.0, 0.0, 0.0);
        LampsSeen a = lampsSeen(u, one, lamps, tile, p, up, false);
        float3 toward = tiltTowards(up, float3(-1.0, 0.0, 0.0), 0.5);
        float3 away = tiltTowards(up, float3(1.0, 0.0, 0.0), 0.5);
        float3 back = float3(1.0, 0.0, 0.0);
        out[0] = float4(lampsOn(u, a, p, up, up, false, 1.0).r, lampsOn(u, a, p, toward, up, false, 1.0).r,
                        lampsOn(u, a, p, away, up, false, 1.0).r,
                        lampsOn(u, lampsSeen(u, one, lamps, tile, p, back, false), p, tiltTowards(back, float3(-1.0, 0.0, 0.0), 3.0), back, false, 1.0).r);
        float3 q = float3(29.0, 0.0, 0.0);
        LampsSeen b = lampsSeen(u, one, lamps, tile, q, up, false);
        out[1] = float4(lampsOn(u, b, q, up, up, false, 1.0).r,
                        lampsOn(u, lampsSeen(u, float3(0.5), lamps, tile, q, up, false), q, up, up, false, 1.0).r,
                        lampsOn(u, lampsSeen(u, float3(1.0, 0.0, 0.0), lamps, tile, q, up, false), q, up, up, false, 1.0).g,
                        lampsOn(u, b, q, up, up, false, 0.0).r);
        out[2] = float4(float(a.strongest), float(b.strongest), a.toStrongest.x, b.toStrongest.x);
        // Lamp 1 alone (the tile without lamp 0) at (29, 0, 0).
        out[3] = float4(lampsOn(u, lampsSeen(u, one, lamps, tile + 16, q, up, false), q, up, up, false, 1.0).r, 0.0, 0.0, 0.0);
    }

    // Out: what lampsSeen and lampsOn give by day (no lamps lit).
    kernel void lampDayProbe(device float4 *out [[buffer(0)]], constant Uniforms &u [[buffer(1)]],
                             const device LampData *lamps [[buffer(2)]], const device uint *tile [[buffer(3)]]) {
        LampsSeen a = lampsSeen(u, float3(1.0), lamps, tile, float3(2.0, 0.0, 0.0), float3(0.0, 0.0, 1.0), false);
        out[0] = float4(float(a.strongest), lampsOn(u, a, float3(2.0, 0.0, 0.0), float3(0.0, 0.0, 1.0),
                                                     float3(0.0, 0.0, 1.0), false, 1.0));
    }
    """

    func uniforms(lit: Bool) -> TerrainRenderer.Uniforms {
        // Zeroed, then only the lamps set: nothing else is read.
        let zeroed = UnsafeMutableRawPointer.allocate(byteCount: MemoryLayout<TerrainRenderer.Uniforms>.stride, alignment: 16)
        defer { zeroed.deallocate() }
        zeroed.initializeMemory(as: UInt8.self, repeating: 0, count: MemoryLayout<TerrainRenderer.Uniforms>.stride)
        var u = zeroed.load(as: TerrainRenderer.Uniforms.self)
        u.lampGlass = SIMD4(1, 100, 0, 0)
        u.lampLight = SIMD4(0, 0, 0, lit ? 2 : 0)
        return u
    }

    /// The two lamps (reaching as a floodlight does, 220 m at intensity 100, less with the root
    /// of a dimmer one's), and two tiles: both lamps, and lamp 1 alone.
    func lampBuffers(_ device: MTLDevice) throws -> (MTLBuffer, MTLBuffer) {
        let lamps: [SIMD4<Float>] = [
            SIMD4(0, 0, 10, 0.2), SIMD4(0, 0, -1, 0), SIMD4(1, 1, 1, 100), SIMD4(0.8, 220, 0, 0),
            SIMD4(30, 0, 3, 0.2), SIMD4(-1, 0, 0, 0), SIMD4(1, 1, 1, 5), SIMD4(0.8, 220 * (5 / 100 as Float).squareRoot(), 0, 0),
        ]
        var tiles = [UInt32](repeating: 0, count: 32)
        tiles[0] = 2; tiles[1] = 0; tiles[2] = 1
        tiles[16] = 1; tiles[17] = 1
        return (try XCTUnwrap(device.makeBuffer(bytes: lamps, length: lamps.count * 16, options: .storageModeShared)),
                try XCTUnwrap(device.makeBuffer(bytes: tiles, length: tiles.count * 4, options: .storageModeShared)))
    }

    func run(_ name: String, lit: Bool, count: Int) throws -> [SIMD4<Float>] {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let library = try device.makeLibrary(source: terrainShaderSource + floraShaderSource + groundCoverShaderSource
                                                 + oceanShaderSource + surfLipShaderSource + buildingShaderSource
                                                 + floodlightShaderSource + LampShadingTests.probeSource,
                                             options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: name)))
        let out = try XCTUnwrap(device.makeBuffer(length: count * 16, options: .storageModeShared))
        let (lamps, tiles) = try lampBuffers(device)
        var u = uniforms(lit: lit)
        let cmd = try XCTUnwrap(device.makeCommandQueue()?.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(out, offset: 0, index: 0)
        enc.setBytes(&u, length: MemoryLayout<TerrainRenderer.Uniforms>.stride, index: 1)
        enc.setBuffer(lamps, offset: 0, index: 2)
        enc.setBuffer(tiles, offset: 0, index: 3)
        enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return Array(UnsafeBufferPointer(start: out.contents().bindMemory(to: SIMD4<Float>.self, capacity: count), count: count))
    }

    /// A relief facet turned towards a lamp catches more of it than the flat surface, one turned
    /// away less, as in the sun; a surface facing away from the lamp gets none whatever its relief.
    func testLampLightFollowsTheShadingNormal() throws {
        let s = try run("lampShadingProbe", lit: true, count: 4)[0]
        print("lamp shading: flat \(s.x), towards \(s.y), away \(s.z), behind \(s.w)")
        XCTAssertGreaterThan(s.x, 0)
        XCTAssertGreaterThan(s.y, 1.02 * s.x)
        XCTAssertLessThan(s.z, 0.95 * s.x)
        XCTAssertEqual(s.w, 0, accuracy: 1e-6)
    }

    /// The prepass's shadow ratio scales the light (per channel), and the relief's self-shadow
    /// dims only the strongest lamp, the one it marches towards.
    func testShadowRatioAndReliefPerLamp() throws {
        let s = try run("lampShadingProbe", lit: true, count: 4)
        let both = s[1].x, half = s[1].y, redOnly = s[1].z, noRelief = s[1].w, lampOne = s[3].x
        print("lamp shading at (29, 0, 0): both \(both), half \(half), green of red-only \(redOnly), relief 0 \(noRelief), lamp 1 alone \(lampOne)")
        XCTAssertGreaterThan(both, 0)
        XCTAssertEqual(half, 0.5 * both, accuracy: 1e-4 * both)
        XCTAssertEqual(redOnly, 0, accuracy: 1e-6)
        XCTAssertGreaterThan(lampOne, 0.5 * both, "lamp 1 is the strongest there")
        XCTAssertEqual(noRelief, both - lampOne, accuracy: 1e-4 * both, "relief 0 removes only the strongest lamp")
        XCTAssertEqual(s[2].x, 0, "lamp 0 is the strongest under it")
        XCTAssertEqual(s[2].y, 1, "lamp 1 is the strongest beside it")
        XCTAssertLessThan(s[2].z, 0, "towards lamp 0")
        XCTAssertGreaterThan(s[2].w, 0, "towards lamp 1")
    }

    /// By day nothing is lit and there is no lamp for the relief to march towards.
    func testNothingByDay() throws {
        let s = try run("lampDayProbe", lit: false, count: 1)[0]
        XCTAssertEqual(s.x, -1)
        XCTAssertEqual(s.y + s.z + s.w, 0)
    }
}
