import Metal
import XCTest
@testable import Engine

/// The paving's crack relief (StructureMap's pavementCracks with slopes, TerrainShaders'
/// pavementParallax and pavementSun): the depth march and the sun in the cracks follow each
/// crack's local slope instead of looking the crack pattern up again at every step, and must
/// land where the full look-ups would.
final class PavementReliefTests: XCTestCase {
    static let probeSource = """
    // Abandoned paving (upkeep 0.15) seen from a pixel 2 mm across, at scattered points.
    float2 reliefProbePoint(uint i, uint salt) {
        return float2(hashUnit(detailHash(int2(int(i), 3), salt)) * 400.0 - 200.0,
                      hashUnit(detailHash(int2(int(i), 5), salt)) * 30.0 - 15.0);
    }
    float2 reliefProbeDir(uint i, float reach) {
        float a = hashUnit(detailHash(int2(int(i), 7), 9u)) * 6.2831853;
        return float2(cos(a), sin(a)) * reach * hashUnit(detailHash(int2(int(i), 11), 9u));
    }
    constant float kProbeUpkeep = 0.15, kProbeFootprint = 0.002;

    // The crack's distance 1.5 cm off each point, from its slope there and looked up afresh.
    kernel void crackSlopeProbe(device float2 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        float2 q = reliefProbePoint(i, 1u);
        float2 step = 0.015 * normalize(reliefProbeDir(i, 1.0) + 1e-4);
        PavementCracks k = pavementCracks(q, kProbeUpkeep, kProbeFootprint, true, true);
        PavementCracks there = pavementCracks(q + step, kProbeUpkeep, kProbeFootprint, true, false);
        out[i] = float2(abs(k.side + dot(k.slope, step)), there.distance);
    }

    // A march through an opening with a full look-up of the cracks per step (`count` steps),
    // and the sun at the depth it finds (`samples` along the way up).
    float fullMarch(float2 q, float2 dir, int count) {
        float d0 = pavementDepth(q, kProbeUpkeep, kProbeFootprint);
        if (d0 <= 0.0) return 0.0;
        float dt = kPavementDepth / float(count);
        float t = 0.5 * dt, prevT = 0.0, prevGap = d0, gap = d0 - t;
        for (int s = 0; s < count && gap > 0.0; s++) {
            prevT = t; prevGap = gap;
            t += dt;
            gap = pavementDepth(q + dir * t, kProbeUpkeep, kProbeFootprint) - t;
        }
        return gap > 0.0 ? t : mix(prevT, t, prevGap / max(prevGap - gap, 1e-5));
    }
    float fullSun(float2 q, float depth, float2 sunDir, int samples) {
        if (depth <= 0.002) return 1.0;
        float block = 0.0;
        for (int s = 1; s <= samples; s++) {
            float rise = depth * (float(s) - 0.5) / float(samples);
            float ground = pavementDepth(q + sunDir * rise, kProbeUpkeep, kProbeFootprint);
            block = max(block, saturate((depth - rise - ground - 0.003) / 0.006));
        }
        return 1.0 - block;
    }
    constant float2 kProbeSun = float2(0.48, 0.36);

    // Against a fine full march (32 steps, 16 sun samples): the depth and the sun the fast
    // march finds (method 1) and the full march it replaced (8 steps, 2 sun samples; method 0).
    // Only points over an opening count (z = 1).
    kernel void crackMarchProbe(device float4 *out [[buffer(0)]], constant uint &method [[buffer(1)]],
                                uint i [[thread_position_in_grid]]) {
        float2 q = reliefProbePoint(i, 2u);
        float2 dir = reliefProbeDir(i, 3.0);
        float t = fullMarch(q, dir, 32);
        float sunTruth = fullSun(q + dir * t, t, kProbeSun, 16);
        float depth, sun;
        if (method == 1u) {
            PavementCracks start;
            float2 shift = pavementParallax(q, dir, kProbeUpkeep, kProbeFootprint, 0.5, depth, start);
            sun = pavementSun(start, shift, depth, kProbeSun);
        } else {
            depth = fullMarch(q, dir, 8);
            sun = fullSun(q + dir * depth, depth, kProbeSun, 2);
        }
        out[i] = float4(t, depth, pavementDepth(q, kProbeUpkeep, kProbeFootprint) > 0.0 ? 1.0 : 0.0, sunTruth - sun);
    }
    """

    func run<T>(_ name: String, count: Int, as type: T.Type, argument: UInt32 = 0) throws -> [T] {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let library = try device.makeLibrary(source: terrainShaderSource + PavementReliefTests.probeSource,
                                             options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: name)))
        let out = try XCTUnwrap(device.makeBuffer(length: count * MemoryLayout<T>.stride, options: .storageModeShared))
        let cmd = try XCTUnwrap(device.makeCommandQueue()?.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(out, offset: 0, index: 0)
        var argument = argument
        enc.setBytes(&argument, length: 4, index: 1)
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return Array(UnsafeBufferPointer(start: out.contents().bindMemory(to: T.self, capacity: count), count: count))
    }

    /// The slope carries a crack's distance 1.5 cm on to within a millimetre, but where
    /// another crack takes over (a junction): at all but a few percent of points.
    func testSlopeCarriesTheDistance() throws {
        let samples = try run("crackSlopeProbe", count: 20_000, as: SIMD2<Float>.self)
        // Only near a crack, where the relief is (within 6 cm of its centre line).
        let near = samples.filter { $0.y < 0.06 }
        XCTAssertGreaterThan(near.count, 500)
        let close = near.filter { abs($0.x - $0.y) < 0.001 }.count
        XCTAssertGreaterThan(Double(close) / Double(near.count), 0.95, "\(close) of \(near.count)")
    }

    /// How often a march lands within 3 mm of the fine march's depth, and its sun within a
    /// quarter of the fine one's, over the openings among 40 000 points.
    func agreement(method: UInt32) throws -> (depth: Double, sun: Double, meanError: Float) {
        let samples = try run("crackMarchProbe", count: 40_000, as: SIMD4<Float>.self, argument: method)
        let openings = samples.filter { $0.z > 0.5 }
        XCTAssertGreaterThan(openings.count, 300)
        let n = Double(openings.count)
        return (Double(openings.filter { abs($0.x - $0.y) < 0.003 }.count) / n,
                Double(openings.filter { abs($0.w) < 0.25 }.count) / n,
                openings.map { abs($0.x - $0.y) }.reduce(0, +) / Float(openings.count))
    }

    /// The fast march follows the cracks along their slopes instead of looking them up at
    /// every step: it must come out no worse than the full march it replaced.
    func testFastMarchIsNoWorseThanTheFullOne() throws {
        let fast = try agreement(method: 1), full = try agreement(method: 0)
        print("relief agreement: fast \(fast), full \(full)")
        XCTAssertGreaterThan(fast.depth, full.depth - 0.02)
        XCTAssertGreaterThan(fast.sun, full.sun - 0.02)
        XCTAssertLessThan(fast.meanError, full.meanError * 1.2 + 0.0005)
    }
}
