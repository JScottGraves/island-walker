import Metal
import XCTest
@testable import Engine

/// The tree shadow casters' LOD by distance (FloraShaders: floraCasterLods): each LOD's share
/// of a tree's shadow changes gradually with distance, so no shadow changes shape in one frame.
final class FloraCasterFadeTests: XCTestCase {
    static let probeSource = """
    kernel void casterProbe(device float4 *out [[buffer(0)]], constant float2 &probe [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
        int fine, coarse;
        float p = floraCasterLods(float(i) * probe.x, int(probe.y), fine, coarse);
        out[i] = float4(float(fine), float(coarse), p, 0.0);
    }
    """
    static let step: Float = 0.01
    static let count = 12_000

    /// Each LOD's share of the shadow every centimetre out to 120 m.
    func shares(cascade: Int) throws -> [[Float]] {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let library = try device.makeLibrary(source: terrainShaderSource + floraShaderSource + FloraCasterFadeTests.probeSource,
                                             options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "casterProbe")))
        let n = FloraCasterFadeTests.count
        let out = try XCTUnwrap(device.makeBuffer(length: n * 16, options: .storageModeShared))
        var probe = SIMD2<Float>(FloraCasterFadeTests.step, Float(cascade))
        let cmd = try XCTUnwrap(device.makeCommandQueue()?.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(out, offset: 0, index: 0)
        enc.setBytes(&probe, length: 8, index: 1)
        enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let p = out.contents().bindMemory(to: SIMD4<Float>.self, capacity: n)
        return (0..<n).map { i in
            var share: [Float] = [0, 0, 0]
            share[Int(p[i].x)] += 1 - p[i].z
            share[Int(p[i].y)] += p[i].z
            return share
        }
    }

    func testSharesChangeGradually() throws {
        for cascade in 0..<3 {
            let s = try shares(cascade: cascade)
            for i in 1..<s.count {
                for lod in 0..<3 {
                    XCTAssertLessThan(abs(s[i][lod] - s[i - 1][lod]), 0.01, "cascade \(cascade), LOD \(lod) at \(Float(i) * 0.01) m")
                }
            }
        }
    }

    func testEndsAndCascadeLimits() throws {
        let near = try shares(cascade: 0), middle = try shares(cascade: 1), far = try shares(cascade: 2)
        XCTAssertEqual(near[500], [1, 0, 0])
        XCTAssertEqual(near[3500], [0, 1, 0])
        XCTAssertEqual(near[11_000], [0, 0, 1])
        XCTAssertEqual(near[2000][0], 0.5, accuracy: 0.01)
        XCTAssertEqual(near[6000][1], 0.5, accuracy: 0.01)
        // Never finer than the cascade's own LOD; the far cascade is all impostors.
        XCTAssertTrue(middle.allSatisfy { $0[0] == 0 })
        XCTAssertTrue(far.allSatisfy { $0 == [0, 0, 1] })
    }
}
