import Metal
import XCTest
@testable import Engine

/// Bare rock faces (research/pali-rock.md, options C and E): the rock texture laid without a
/// visible repeat (hex tiling), wall planes that never shear it into streaks, and relief
/// shaped as basalt is (flow benches, joint blocks, dike fins) instead of isotropic noise.
final class RockFaceTests: XCTestCase {
    static let probeSource = """
    // Wall planes for a steep face whose horizontal normal points at angle a: the stretch of
    // the texture along the face's horizontal (1 / |u · tangent|) of each plane, by weight.
    kernel void wallPlaneProbe(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        float a = float(i) / 720.0 * 6.2831853;
        float3 n = normalize(float3(cos(a), sin(a), 0.2));
        GroundPlane p[3];
        groundPlanes(n, p);
        float2 tangent = float2(-sin(a), cos(a));
        float worst = 0.0, total = 0.0, side = 0.0;
        for (int k = 0; k < 3; k++) {
            total += p[k].weight;
            if (k > 0) side += p[k].weight;
            if (p[k].weight < 0.01 || k == 0) continue;
            float along = abs(dot(p[k].u.xy, tangent));
            worst = max(worst, 1.0 / max(along, 1e-3));
            // v must run straight down a wall.
            if (abs(p[k].v.z + 1.0) > 1e-4) worst = 99.0;
        }
        out[i] = float4(worst, total, side, 0.0);
    }

    // Hex tiling at points along a line: the weights' sum, and a test pattern laid through it
    // (a sine across the tile) at p and one tile further on.
    kernel void hexProbe(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        float2 p = float2(float(i) * 0.137 + 13.0, float(i) * 0.071 - 7.0);
        HexTiles h = hexTiles(p);
        float s = 0.0, s2 = 0.0, sum = 0.0;
        HexTiles h2 = hexTiles(p + float2(1.0, 0.0));
        for (int k = 0; k < 3; k++) {
            sum += h.w[k];
            s += h.w[k] * sin(6.2831853 * h.uv[k].x);
            s2 += h2.w[k] * sin(6.2831853 * h2.uv[k].x);
        }
        // The pattern a hair further on, for continuity (corners swap slots across a
        // triangle's edge, so compare what they lay, not slot by slot).
        HexTiles h3 = hexTiles(p + float2(1e-3, 0.0));
        float s3 = 0.0;
        for (int k = 0; k < 3; k++) s3 += h3.w[k] * sin(6.2831853 * h3.uv[k].x);
        float jump = abs(s3 - s);
        out[i] = float4(sum, s, s2, jump);
    }

    // A rock face of slope 2 rising along x: its height with the benches, and the bench
    // offset alone, finely (lambdaMin 0.6 m) and at a coarse level's (10 m).
    kernel void benchProbe(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        float x = float(i) * 0.02;
        float h = 2.0 * x + 300.0;
        float2 xy = float2(x + 5000.0, 2000.0);
        float fine = rockBenches(h, xy, 2.0, 1.0, 0.6, 7u);
        float coarse = rockBenches(h, xy, 2.0, 1.0, 10.0, 7u);
        out[i] = float4(h + fine, fine, coarse, 0.0);
    }

    // Joint blocks and dike fins at points over a 60 m square.
    kernel void jointProbe(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        float2 xy = float2(float(i % 600u), float(i / 600u)) * 0.1 + float2(3000.0, -1200.0);
        out[i] = float4(jointBlocks(xy, 0.6, 7u), jointBlocks(xy, 10.0, 7u), dikeFins(xy, 0.6, 7u), dikeFins(xy, 10.0, 7u));
    }
    """

    func run(_ name: String, count: Int) throws -> [SIMD4<Float>] {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let library = try device.makeLibrary(source: terrainShaderSource + Self.probeSource, options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: name)))
        let out = try XCTUnwrap(device.makeBuffer(length: count * 16, options: .storageModeShared))
        let cmd = try XCTUnwrap(device.makeCommandQueue()?.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(out, offset: 0, index: 0)
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return Array(UnsafeBufferPointer(start: out.contents().bindMemory(to: SIMD4<Float>.self, capacity: count), count: count))
    }

    /// Whichever way a wall faces, the texture on it is never stretched more than ~10% along
    /// it: four fixed wall orientations (never turned continuously), not two, so a face
    /// at 45° no longer smears into diagonal streaks.
    func testWallPlanesNeverShearTheTexture() throws {
        let r = try run("wallPlaneProbe", count: 720)
        for (i, v) in r.enumerated() {
            XCTAssertEqual(v.y, 1, accuracy: 1e-4, "weights add up at \(i)")
            XCTAssertGreaterThan(v.z, 0.99, "a steep face is all wall at \(i)")
            XCTAssertLessThan(v.x, 1.12, "stretch at \(Double(i) / 2)°")
        }
    }

    /// Hex tiling: weights add up and change smoothly, and the pattern one tile further on
    /// isn't the same (plain tiling repeats it exactly).
    func testHexTilingHidesTheRepeat() throws {
        let r = try run("hexProbe", count: 4000)
        var differ = 0.0
        for v in r {
            XCTAssertEqual(v.x, 1, accuracy: 1e-4)
            XCTAssertLessThan(v.w, 0.05, "the pattern jumps")
            differ += Double(abs(v.y - v.z))
        }
        XCTAssertGreaterThan(differ / Double(r.count), 0.25, "the pattern repeats one tile on")
    }

    /// Flow benches on a face: ledges much flatter than the face and risers steeper, never a
    /// step back down (the surface keeps rising up the face), a few metres at most, and next
    /// to nothing at a coarse level that can't hold them (no ledges swimming as levels morph).
    func testBenchesMakeLedgesAndRisers() throws {
        let r = try run("benchProbe", count: 6000)
        var ledges = 0, risers = 0, maxOffset: Float = 0, maxCoarse: Float = 0
        for i in 1..<r.count {
            let slope = (r[i].x - r[i - 1].x) / 0.02
            XCTAssertGreaterThan(slope, 0, "the face steps back at \(i)")
            if slope < 1.0 { ledges += 1 }
            if slope > 3.0 { risers += 1 }
            maxOffset = max(maxOffset, abs(r[i].y))
            maxCoarse = max(maxCoarse, abs(r[i].z))
        }
        print("benches: \(ledges) ledge, \(risers) riser samples of \(r.count); max \(maxOffset) m, coarse \(maxCoarse) m")
        XCTAssertGreaterThan(Double(ledges) / Double(r.count), 0.3)
        XCTAssertGreaterThan(Double(risers) / Double(r.count), 0.1)
        XCTAssertLessThan(maxOffset, 3.5)
        XCTAssertGreaterThan(maxOffset, 1.0)
        XCTAssertLessThan(maxCoarse, 0.3)
    }

    /// Joint blocks: blocks at different heights with cracks between them, a metre at most;
    /// dike fins: narrow raised lines over a small share of the ground. Both fade out at a
    /// coarse level.
    func testJointBlocksAndDikeFins() throws {
        let r = try run("jointProbe", count: 360_000)
        var cracks = 0, fins = 0
        var maxJ: Float = 0, maxJC: Float = 0, maxD: Float = 0, maxDC: Float = 0
        for v in r {
            if v.x < -0.25 { cracks += 1 }
            if v.z > 0.5 { fins += 1 }
            maxJ = max(maxJ, abs(v.x)); maxJC = max(maxJC, abs(v.y))
            maxD = max(maxD, abs(v.z)); maxDC = max(maxDC, abs(v.w))
        }
        let n = Double(r.count)
        print("joints: cracks \(Double(cracks) / n), fins \(Double(fins) / n), max \(maxJ) / \(maxD), coarse \(maxJC) / \(maxDC)")
        XCTAssertGreaterThan(Double(cracks) / n, 0.03)
        XCTAssertLessThan(Double(cracks) / n, 0.35)
        XCTAssertGreaterThan(Double(fins) / n, 0.01)
        XCTAssertLessThan(Double(fins) / n, 0.2)
        XCTAssertLessThan(maxJ, 1.0)
        XCTAssertLessThan(maxD, 2.5)
        XCTAssertLessThan(maxJC, 0.2)
        XCTAssertLessThan(maxDC, 0.5)
    }
}
