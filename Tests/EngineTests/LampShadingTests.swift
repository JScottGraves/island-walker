import Metal
import XCTest
@testable import Engine

/// The lamps' light in the shading passes (TerrainShaders: lampsSeen, lampsOn): the prepass
/// leaves only which lamps the buildings hide, and each surface lights itself with its own
/// final normal, so parallax relief (cracks, rock, bark, block joints) shows under the lamps as
/// it does in the sun, and its self-shadow follows the strongest lamp.
final class LampShadingTests: XCTestCase {
    static let probeSource = """
    // A floodlight 10 m over the origin aimed straight down, and a dim lamp at (30, 0, 3) aimed
    // along −x; both with wide beams.
    float3 tiltTowards(float3 n, float3 dir, float k) { return normalize(n + dir * k); }

    // Out (per probe): [0] at (8, 0, 0): lit with the normal up, tilted towards lamp 0, tilted
    // away, and tilted towards it on a surface facing away from it. [1] at (29, 0, 0): both lamps
    // seen, lamp 1 hidden, lamp 0 hidden, and both seen with the strongest's relief at 0.
    // [2]: the strongest lamp at (8, 0, 0) and at (29, 0, 0), and its direction's x at each.
    kernel void lampShadingProbe(device float4 *out [[buffer(0)]], constant Uniforms &u [[buffer(1)]]) {
        float3 up = float3(0.0, 0.0, 1.0);
        float3 p = float3(8.0, 0.0, 0.0);
        LampsSeen a = lampsSeen(u, float4(1.0), p, up, false);
        float3 toward = tiltTowards(up, float3(-1.0, 0.0, 0.0), 0.5);
        float3 away = tiltTowards(up, float3(1.0, 0.0, 0.0), 0.5);
        float3 back = float3(1.0, 0.0, 0.0);
        out[0] = float4(lampsOn(u, a, p, up, up, false, 1.0).r, lampsOn(u, a, p, toward, up, false, 1.0).r,
                        lampsOn(u, a, p, away, up, false, 1.0).r,
                        lampsOn(u, lampsSeen(u, float4(1.0), p, back, false), p, tiltTowards(back, float3(-1.0, 0.0, 0.0), 3.0), back, false, 1.0).r);
        float3 q = float3(29.0, 0.0, 0.0);
        LampsSeen b = lampsSeen(u, float4(1.0), q, up, false);
        out[1] = float4(lampsOn(u, b, q, up, up, false, 1.0).r,
                        lampsOn(u, lampsSeen(u, float4(1.0, 0.0, 1.0, 1.0), q, up, false), q, up, up, false, 1.0).r,
                        lampsOn(u, lampsSeen(u, float4(0.0, 1.0, 1.0, 1.0), q, up, false), q, up, up, false, 1.0).r,
                        lampsOn(u, b, q, up, up, false, 0.0).r);
        out[2] = float4(float(a.strongest), float(b.strongest), a.toStrongest.x, b.toStrongest.x);
        out[3] = float4(b.toStrongest, 0.0);
    }

    // Out: what lampsSeen and lampsOn give by day (no lamps lit).
    kernel void lampDayProbe(device float4 *out [[buffer(0)]], constant Uniforms &u [[buffer(1)]]) {
        LampsSeen a = lampsSeen(u, float4(1.0), float3(2.0, 0.0, 0.0), float3(0.0, 0.0, 1.0), false);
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
        let none = SIMD4<Float>.zero
        u.lampPosition = (SIMD4(0, 0, 10, 0.2), SIMD4(30, 0, 3, 0.2), none, none)
        u.lampDirection = (SIMD4(0, 0, -1, 0), SIMD4(-1, 0, 0, 0), none, none)
        u.lampColour = (SIMD4(1, 1, 1, 100), SIMD4(1, 1, 1, 5), none, none)
        u.lampGlass = SIMD4(1, 100, 0, 0)
        // Reaches as a floodlight's (220 m at the intensity in lampGlass.y), less with the root of a dimmer one's.
        u.lampReach = SIMD4(220, 220 * (5 / 100 as Float).squareRoot(), 1, 1)
        u.lampLight = SIMD4(0, 0, 0, lit ? 2 : 0)
        return u
    }

    func run(_ name: String, lit: Bool, count: Int) throws -> [SIMD4<Float>] {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let library = try device.makeLibrary(source: terrainShaderSource + floraShaderSource + groundCoverShaderSource
                                                 + oceanShaderSource + surfLipShaderSource + buildingShaderSource
                                                 + floodlightShaderSource + LampShadingTests.probeSource,
                                             options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: name)))
        let out = try XCTUnwrap(device.makeBuffer(length: count * 16, options: .storageModeShared))
        var u = uniforms(lit: lit)
        let cmd = try XCTUnwrap(device.makeCommandQueue()?.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(out, offset: 0, index: 0)
        enc.setBytes(&u, length: MemoryLayout<TerrainRenderer.Uniforms>.stride, index: 1)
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

    /// The prepass's shadows hide each lamp on its own, and the relief's self-shadow dims only
    /// the strongest lamp, the one it marches towards.
    func testShadowsAndReliefPerLamp() throws {
        let s = try run("lampShadingProbe", lit: true, count: 4)
        let both = s[1].x, noDoor = s[1].y, noFlood = s[1].z, noRelief = s[1].w
        print("lamp shading at (29, 0, 0): both \(both), lamp 1 hidden \(noDoor), lamp 0 hidden \(noFlood), relief 0 \(noRelief)")
        XCTAssertGreaterThan(noDoor, 0)
        XCTAssertGreaterThan(noFlood, noDoor, "lamp 1 is the strongest there")
        XCTAssertEqual(noDoor + noFlood, both, accuracy: 1e-4 * both)
        XCTAssertEqual(noRelief, noDoor, accuracy: 1e-4 * both, "relief 0 removes only the strongest lamp")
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
