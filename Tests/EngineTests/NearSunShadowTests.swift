import Metal
import XCTest
@testable import Engine

/// Near-field terrain sun shadows (research/pali-rock.md, option D): a short march towards
/// the sun through the detail clipmap, so ledges, joints, dikes, flutes and boulders smaller
/// than the 78 m shadow mesh cast shadows. The march reads heights through a source type, so
/// these probes run it over analytic ground.
final class NearSunShadowTests: XCTestCase {
    static let probeSource = """
    // Flat ground at 0 with a wall `wall` metres high for x ≥ 10 (a ledge's riser), or a
    // plane of slope `slope` along x, or a fin 1 m wide and 2 m high at x 10…11. Each level
    // smooths its edges over its spacing, as the clipmap's bilinear samples do.
    struct ProbeGround {
        int shape;
        float wall, slope;
        float height(float2 xy, int level) const {
            float s = spacing(level);
            float up = saturate((xy.x - 10.0) / s + 0.5);
            if (shape == 0) return wall * up;
            if (shape == 1) return slope * xy.x;
            float down = saturate((xy.x - 11.0) / s + 0.5);
            return 2.0 * (up - down) * min(1.0, 1.0 / s);
        }
        float spacing(int level) const { return 0.3125 * float(1 << level); }
        int levels() const { return 5; }
    };

    // Visibility at points along x (0.05 m apart from −40 m), for one case per kernel.
    // case 0: 3 m wall, sun 15° from +x; 1: flat, sun 8°; 2: a plane rising along +x (its
    // normal leaning to −x) under a 40° sun from −x; 3: 0.5 m step, sun 20°; 4: 2 m wall, sun 3°;
    // 5: the 3 m wall seen from 400 m (faded out); 6: fin, sun 25° from +x.
    kernel void nearSunProbe(device float4 *out [[buffer(0)]], constant uint &which [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
        float x = -40.0 + float(i) * 0.05;
        ProbeGround g;
        g.shape = 0; g.wall = 3.0; g.slope = 0.0;
        float elev = 15.0, distance = 20.0;
        float3 towards = float3(1.0, 0.0, 0.0);
        if (which == 1u) { g.wall = 0.0; elev = 8.0; }
        if (which == 2u) { g.shape = 1; g.slope = 0.6; elev = 40.0; towards = float3(-1.0, 0.0, 0.0); }
        if (which == 3u) { g.wall = 0.5; elev = 20.0; }
        if (which == 4u) { g.wall = 2.0; elev = 3.0; }
        if (which == 5u) { distance = 400.0; }
        if (which == 6u) { g.shape = 2; elev = 25.0; }
        float e = elev * M_PI_F / 180.0;
        float3 l = normalize(towards * cos(e) + float3(0.0, 0.0, sin(e)));
        float3 p = float3(x, 0.0, g.height(float2(x, 0.0), 0));
        float3 n = g.shape == 1 ? normalize(float3(-g.slope, 0.0, 1.0)) : float3(0.0, 0.0, 1.0);
        // Average over the march's jitter, as TAA would.
        float v = 0.0;
        for (int k = 0; k < 8; k++) v += nearSunVisibility(g, p, n, l, distance, (float(k) + 0.5) / 8.0);
        out[i] = float4(v / 8.0, x, 0.0, 0.0);
    }
    """

    func run(_ which: UInt32, count: Int = 1200) throws -> [SIMD4<Float>] {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let library = try device.makeLibrary(source: terrainShaderSource + Self.probeSource, options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "nearSunProbe")))
        let out = try XCTUnwrap(device.makeBuffer(length: count * 16, options: .storageModeShared))
        let cmd = try XCTUnwrap(device.makeCommandQueue()?.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(out, offset: 0, index: 0)
        var w = which
        enc.setBytes(&w, length: 4, index: 1)
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let p = out.contents().bindMemory(to: SIMD4<Float>.self, capacity: count)
        return (0..<count).map { p[$0] }
    }

    func visibility(_ r: [SIMD4<Float>], at x: Float) -> Float {
        r.min { abs($0.y - x) < abs($1.y - x) }!.x
    }

    func testWallCastsItsShadow() throws {
        let r = try run(0)
        // A 3 m riser under a 15° sun throws 11.2 m of shadow (back to x = −1.2), soft at its
        // far end.
        for x: Float in [3, 6, 9.5] { XCTAssertLessThan(visibility(r, at: x), 0.15, "shadowed at \(x)") }
        for x: Float in [-4, -10, -30] { XCTAssertGreaterThan(visibility(r, at: x), 0.9, "lit at \(x)") }
        // The top of the ledge is lit.
        XCTAssertGreaterThan(visibility(r, at: 15), 0.9)
    }

    func testFlatAndSunFacingGroundStayLit() throws {
        for which: UInt32 in [1, 2] {
            let r = try run(which)
            XCTAssertGreaterThan(r.map(\.x).min()!, 0.97, "case \(which) shadows itself")
        }
    }

    func testSmallStepCastsAShortShadow() throws {
        let r = try run(3)
        // 0.5 m at 20°: 1.37 m of shadow.
        XCTAssertLessThan(visibility(r, at: 9.6), 0.2)
        XCTAssertGreaterThan(visibility(r, at: 7.5), 0.9)
    }

    func testLowSunReachesFar() throws {
        let r = try run(4)
        // 2 m at 3°: 38 m of shadow; the march must reach at least 30 m of it.
        for x: Float in [5, -5] { XCTAssertLessThan(visibility(r, at: x), 0.2, "shadowed at \(x)") }
        // 22 m out the march's steps are ~8 m apart: mostly dark, averaged over frames.
        XCTAssertLessThan(visibility(r, at: -12), 0.35)
    }

    func testFadesOutWithDistance() throws {
        let r = try run(5)
        XCTAssertGreaterThan(r.map(\.x).min()!, 0.99)
    }

    func testFinShadowHasLitGroundBehindIt() throws {
        let r = try run(6)
        // A fin 2 m high at 25°: shadow from x = 10 back to ~5.7; lit again beyond it, and
        // lit on the far side of the fin.
        XCTAssertLessThan(visibility(r, at: 8), 0.2)
        XCTAssertGreaterThan(visibility(r, at: 3), 0.9)
        XCTAssertGreaterThan(visibility(r, at: 14), 0.9)
    }
}
