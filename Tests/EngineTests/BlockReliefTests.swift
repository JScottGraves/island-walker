import Metal
import XCTest
@testable import Engine

/// The concrete-block walls' relief (BuildingShaders: blockDepth, blockParallax, blockSun,
/// blockReliefFade): recessed mortar joints and chipped arrises under a flat block face,
/// followed by a short march that must land where a fine one does.
final class BlockReliefTests: XCTestCase {
    static let probeSource = """
    float blockProbeUnit(uint i, int k, uint salt) { return hashUnit(detailHash(int2(int(i), k), salt)); }
    // Somewhere on a wall 40 m long and 6 m high.
    float2 blockProbePoint(uint i, uint salt) {
        return float2(blockProbeUnit(i, 3, salt) * 40.0 - 20.0, blockProbeUnit(i, 5, salt) * 6.0);
    }
    // A view ray's run along the wall per metre into it, up to `reach`.
    float2 blockProbeDir(uint i, float reach) {
        float a = blockProbeUnit(i, 7, 9u) * 6.2831853;
        return float2(cos(a), sin(a)) * reach * blockProbeUnit(i, 11, 9u);
    }

    // Out: the depth at a block's centre, on a bed joint's centre line, 7 mm into a block from
    // a bed joint (on its arris, where chips are), and at a point anywhere.
    kernel void blockDepthProbe(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        float2 p = blockProbePoint(i, 1u);
        float row = floor(p.y / 0.2);
        float shift = fmod(abs(row), 2.0) * 0.2;
        float col = floor((p.x + shift) / 0.4);
        float2 centre = float2(col * 0.4 + 0.2 - shift, row * 0.2 + 0.1);
        float2 joint = float2(p.x, row * 0.2);
        float2 arris = float2(col * 0.4 + 0.08 + 0.24 * blockProbeUnit(i, 13, 2u) - shift, row * 0.2 + 0.007);
        out[i] = float4(blockDepth(centre), blockDepth(joint), blockDepth(arris), blockDepth(p));
    }

    // A march with `count` even steps through the whole relief, refined between the last two.
    float blockFineMarch(float2 q, float2 dir, int count) {
        float d0 = blockDepth(q);
        if (d0 <= 0.0) return 0.0;
        float dt = kBlockDepth / float(count);
        float t = 0.0, prevT = 0.0, prevGap = d0, gap = d0;
        for (int s = 0; s < count && gap > 0.0; s++) {
            prevT = t; prevGap = gap;
            t += dt;
            gap = blockDepth(q + dir * t) - t;
        }
        return gap > 0.0 ? t : mix(prevT, t, prevGap / max(prevGap - gap, 1e-6));
    }

    // Out: the fine march's depth, the fast one's, whether the point is over an opening, and
    // how far the fast march moved a point on the face (must be 0).
    kernel void blockMarchProbe(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        float2 q = blockProbePoint(i, 4u);
        float2 dir = blockProbeDir(i, 4.0);
        float truth = blockFineMarch(q, dir, 400);
        float depth;
        float2 shift = blockParallax(q, dir, 0.5, depth);
        float opening = blockDepth(q) > 0.0 ? 1.0 : 0.0;
        out[i] = float4(truth, depth, opening, opening > 0.0 ? 0.0 : length(shift));
    }

    // A bed joint's centre line seen looking up the wall at a glance (the run `reach` along the
    // wall per metre in): out, the joint's depth and the depth the march finds.
    kernel void blockGlanceProbe(device float2 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        float2 q = float2(blockProbeUnit(i, 3, 6u) * 40.0, floor(blockProbeUnit(i, 5, 6u) * 30.0) * 0.2);
        float depth;
        blockParallax(q, float2(0.0, 4.0), 0.5, depth);
        out[i] = float2(blockDepth(q), depth);
    }

    // The sun on a bed joint's floor: low over the wall (sunDir up it, 4 m per metre out),
    // and nearly square on (0.1).
    kernel void blockSunProbe(device float2 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        float2 q = float2(blockProbeUnit(i, 3, 8u) * 40.0, floor(blockProbeUnit(i, 5, 8u) * 30.0) * 0.2);
        float d = blockDepth(q);
        out[i] = float2(blockSun(q, d, float2(0.0, 4.0)), blockSun(q, d, float2(0.0, 0.1)));
    }

    kernel void blockFadeProbe(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        out[i] = blockReliefFade(float(i) * 0.00002);
    }
    """

    func run<T>(_ name: String, count: Int, as type: T.Type) throws -> [T] {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let library = try device.makeLibrary(source: terrainShaderSource + floraShaderSource + groundCoverShaderSource
                                                 + oceanShaderSource + surfLipShaderSource + buildingShaderSource
                                                 + floodlightShaderSource + BlockReliefTests.probeSource,
                                             options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: name)))
        let out = try XCTUnwrap(device.makeBuffer(length: count * MemoryLayout<T>.stride, options: .storageModeShared))
        let cmd = try XCTUnwrap(device.makeCommandQueue()?.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(out, offset: 0, index: 0)
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return Array(UnsafeBufferPointer(start: out.contents().bindMemory(to: T.self, capacity: count), count: count))
    }

    /// Block faces flat, every joint recessed by a few millimetres to a centimetre and a half,
    /// nothing deeper than the march goes, and the arrises broken in places but not everywhere.
    func testJointsAreRecessedAndArrisesChipped() throws {
        let s = try run("blockDepthProbe", count: 20_000, as: SIMD4<Float>.self)
        for v in s {
            XCTAssertEqual(v.x, 0, "a block's centre")
            XCTAssertGreaterThanOrEqual(v.y, 0.00399, "a joint")
            XCTAssertLessThanOrEqual(v.y, 0.0181)
            XCTAssertGreaterThanOrEqual(v.w, 0)
            XCTAssertLessThanOrEqual(v.w, 0.0181)
        }
        let chipped = Double(s.filter { $0.z > 0.001 }.count) / Double(s.count)
        XCTAssertGreaterThan(chipped, 0.08, "chipped arrises")
        XCTAssertLessThan(chipped, 0.5)
        let open = Double(s.filter { $0.w > 0 }.count) / Double(s.count)
        print("block relief: chipped arrises \(chipped), open wall \(open)")
        XCTAssertLessThan(open, 0.3, "only joints and chips pay for the march")
    }

    /// The fast march lands within a millimetre of a fine one almost everywhere, and points on
    /// the face stay put.
    func testMarchAgreesWithAFineOne() throws {
        let s = try run("blockMarchProbe", count: 40_000, as: SIMD4<Float>.self)
        let openings = s.filter { $0.z > 0.5 }
        XCTAssertGreaterThan(openings.count, 2000)
        let close = openings.filter { abs($0.x - $0.y) < 0.001 }.count
        XCTAssertGreaterThan(Double(close) / Double(openings.count), 0.97, "\(close) of \(openings.count)")
        XCTAssertEqual(s.map(\.w).max() ?? 1, 0, "a point on the face moved")
    }

    /// Looking up the wall at a glance, the upper block's underside hides the bed joint's floor
    /// (but where a chip broke that arris away).
    func testBlockHidesTheJointFloorAtAGlance() throws {
        let s = try run("blockGlanceProbe", count: 2000, as: SIMD2<Float>.self)
        let hidden = s.filter { $0.y < 0.5 * $0.x }.count
        XCTAssertGreaterThan(Double(hidden) / Double(s.count), 0.85, "\(hidden) of \(s.count)")
    }

    /// A low sun over the wall leaves the bed joints' floors in the shade of the block above
    /// (but where a chip broke that arris away); a sun nearly square on lights them.
    func testLowSunShadesTheJoints() throws {
        let s = try run("blockSunProbe", count: 2000, as: SIMD2<Float>.self)
        let shaded = s.filter { $0.x < 0.2 }.count
        XCTAssertGreaterThan(Double(shaded) / Double(s.count), 0.8, "\(shaded) of \(s.count)")
        for v in s { XCTAssertGreaterThan(v.y, 0.9) }
    }

    /// Full relief close up, none once a pixel spans a joint, and no step in between.
    func testFadeIsContinuousAndEnds() throws {
        let f = try run("blockFadeProbe", count: 1000, as: Float.self)
        XCTAssertEqual(f[50], 1, "1 mm pixels")
        XCTAssertEqual(f[750], 0, "15 mm pixels")
        for i in 1..<f.count {
            XCTAssertLessThanOrEqual(f[i], f[i - 1])
            XCTAssertLessThan(f[i - 1] - f[i], 0.01)
        }
    }
}
