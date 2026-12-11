import Metal
import XCTest
import Flora
@testable import Engine

/// The ground cover's far layer (GroundCoverShaders' coverFarLayer) probed on the GPU: it
/// hides what GroundCover.Far says the blades hide, and it grows what coverGenerate grows on
/// a structure: lawn or rank grass on the strip, grasses on its slopes, nothing on paving.
final class CoverFarLayerTests: XCTestCase {
    typealias Far = GroundCover.Far

    static let probeSource = """
    struct FarProbe {
        float4 w0, w1, w2;
        float4 a;       // lawn share, upkeep, grass-only share, slope tan
        float4 b;       // shade, height above the sea, cos zenith, footprint
    };
    kernel void farProbe(const device FarProbe *probes [[buffer(0)]], device float4 *out [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
        FarProbe q = probes[i];
        CoverLayer c = coverFarLayer(float2(1234.5, 5678.9) + float(i) * 13.0, q.w0, q.w1, q.w2, q.a.x, q.a.y, q.a.z,
                                     q.a.w, q.b.x, q.b.y, q.b.z, q.b.w);
        out[i] = float4(c.cover, c.albedo.g, c.height, float(c.species));
    }
    """

    struct Probe {
        var w0 = SIMD4<Float>.zero, w1 = SIMD4<Float>.zero, w2 = SIMD4<Float>.zero
        var a = SIMD4<Float>(0, 1, 0, 0)
        var b = SIMD4<Float>(0, 10, 1, 100)

        /// One community's weight 1 (Look.communities order), seen at cosZenith with a big
        /// footprint (patches at their mean).
        init(community: Int? = nil, cosZenith: Float, lawn: Float = 0, upkeep: Float = 1, grass: Float = 0) {
            if let c = community {
                if c < 4 { w0[c] = 1 } else if c < 8 { w1[c - 4] = 1 } else { w2[c - 8] = 1 }
            }
            a = SIMD4(lawn, upkeep, grass, 0)
            b = SIMD4(0, 10, cosZenith, 100)
        }
    }

    func run(_ probes: [Probe]) throws -> [SIMD4<Float>] {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let source = terrainShaderSource + floraShaderSource + groundCoverShaderSource + CoverFarLayerTests.probeSource
        let library = try device.makeLibrary(source: source, options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "farProbe")!)
        var input = probes
        let inBuffer = device.makeBuffer(bytes: &input, length: MemoryLayout<Probe>.stride * probes.count, options: .storageModeShared)!
        let out = device.makeBuffer(length: 16 * probes.count, options: .storageModeShared)!
        let queue = device.makeCommandQueue()!
        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(inBuffer, offset: 0, index: 0)
        enc.setBuffer(out, offset: 0, index: 1)
        enc.dispatchThreads(MTLSize(width: probes.count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let p = out.contents().bindMemory(to: SIMD4<Float>.self, capacity: probes.count)
        return Array(UnsafeBufferPointer(start: p, count: probes.count))
    }

    let slants: [Float] = [1, 0.5, 0.1, 0.03, 0.01]

    /// Each community alone hides what GroundCover.Far works out for its blades.
    func testCommunitiesMatchTheBladeModel() throws {
        var probes: [Probe] = []
        var expected: [Double] = []
        for (i, c) in GroundCover.communities.enumerated() {
            for cz in slants {
                probes.append(Probe(community: i, cosZenith: cz))
                expected.append(c.density > 0 ? Far.coverage(c, cosZenith: Double(cz)) : 0)
            }
        }
        let got = try run(probes)
        for k in probes.indices {
            XCTAssertEqual(Double(got[k].x), expected[k], accuracy: 0.01, "community \(k / slants.count) at cos \(probes[k].b.z)")
        }
    }

    /// The strip: a mown lawn where kept, rank grass left alone (whatever community the
    /// weights name around it). (Paving: its callers draw no layer there.)
    func testStructuresGrowWhatCoverGenerateGrows() throws {
        let dry = 3
        var probes: [Probe] = []
        for cz in slants {
            probes.append(Probe(community: dry, cosZenith: cz, lawn: 1, upkeep: 1, grass: 1))
            probes.append(Probe(community: dry, cosZenith: cz, lawn: 1, upkeep: 0, grass: 1))
        }
        let got = try run(probes)
        for (k, cz) in slants.enumerated() {
            let lawn = got[2 * k], rank = got[2 * k + 1]
            XCTAssertEqual(Double(lawn.x), Far.coverage(Far.lawn, cosZenith: Double(cz)), accuracy: 0.01, "lawn at cos \(cz)")
            // Rank grass: the two species' τ and λ, by their shares.
            let b = Far.rankBunches, r = Far.rankRuns, s = Far.rankBunchShare
            func tl(_ c: GroundCover.Community) -> (Double, Double) {
                let m = Far.patchMean(c.patchiness)
                return (-log(1 - c.cover) * m, c.density * Far.perBlade(c.species, heightFactor: c.height) * m)
            }
            let (tb, lb) = tl(b), (tr, lr) = tl(r)
            let c = max(Double(cz), 0.004), tangent = (1 - c * c).squareRoot() / c
            let rankCover = 1 - exp(-(s * tb + (1 - s) * tr + (s * lb + (1 - s) * lr) * tangent))
            XCTAssertEqual(Double(rank.x), rankCover, accuracy: 0.01, "rank at cos \(cz)")
            // Lawn green, not kawelu straw: the lawn's tips are greener than the dry forest's would be.
            XCTAssertGreaterThan(lawn.y, 0)
        }
    }

    /// Left alone, a grass-only cut slope in dry forest grows as thick as rank grass.
    func testNeglectedSlopesGrowThick() throws {
        let dry = 3
        let cz: Float = 0.05
        let got = try run([Probe(community: dry, cosZenith: cz, grass: 0),
                           Probe(community: dry, cosZenith: cz, upkeep: 0, grass: 1),
                           Probe(community: dry, cosZenith: cz, upkeep: 0, grass: 0.5)])
        XCTAssertGreaterThan(got[1].x, got[0].x + 0.1)
        // Across the slopes' feathered edge (structureGrassShare) it thins out in between.
        XCTAssertGreaterThan(got[2].x, got[0].x + 0.03)
        XCTAssertLessThan(got[2].x, got[1].x - 0.03)
    }
}
