import Metal
import XCTest
import Flora
@testable import Engine

/// The wet crest band is green underfoot as it is from afar. Far off, terrainFragment covers
/// it with the uluhe mat, which gives way to the ground textures within ~120 m of the eye;
/// the ground textures used to show the forest's brown litter there, so the band's green
/// vanished round the walker. They (and the blades and the far grass) now take the cloud
/// shrubland's mossy ground in place of the band's share of the communities.
final class CrestGroundTests: XCTestCase {
    static let probeSource = """
    kernel void crestWeightsProbe(device const float4 *in [[buffer(0)]], device float4 *out [[buffer(1)]],
                                  uint i [[thread_position_in_grid]]) {
        float4 a = in[4 * i], b = in[4 * i + 1], c = in[4 * i + 2];
        coverCrestWeights(a, b, c, in[4 * i + 3].x);
        out[3 * i] = a; out[3 * i + 1] = b; out[3 * i + 2] = c;
    }
    """

    func testTheBandMovesTheCommunitiesWeightToTheCrestCommunity() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let library = try device.makeLibrary(source: terrainShaderSource + Self.probeSource, options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "crestWeightsProbe")))
        // Wet forest (index 5) only, at band 0, 0.5 and 1.
        let wet = GroundCover.communities.firstIndex { $0.channel == "biome-wet-forest" }!
        var input: [SIMD4<Float>] = []
        for band: Float in [0, 0.5, 1] {
            var w = [Float](repeating: 0, count: 12)
            w[wet] = 1
            input += [SIMD4(w[0], w[1], w[2], w[3]), SIMD4(w[4], w[5], w[6], w[7]), SIMD4(w[8], w[9], w[10], w[11]),
                      SIMD4(band, 0, 0, 0)]
        }
        let inBuffer = try XCTUnwrap(device.makeBuffer(bytes: input, length: input.count * 16, options: .storageModeShared))
        let outBuffer = try XCTUnwrap(device.makeBuffer(length: 9 * 16, options: .storageModeShared))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(inBuffer, offset: 0, index: 0)
        enc.setBuffer(outBuffer, offset: 0, index: 1)
        enc.dispatchThreads(MTLSize(width: 3, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 3, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let out = outBuffer.contents().bindMemory(to: SIMD4<Float>.self, capacity: 9)
        func weights(_ k: Int) -> [Float] { (0..<3).flatMap { j in [out[3 * k + j].x, out[3 * k + j].y, out[3 * k + j].z, out[3 * k + j].w] } }
        let crest = GroundCover.crestCommunity
        for (k, band) in [Float(0), 0.5, 1].enumerated() {
            let w = weights(k)
            XCTAssertEqual(w.prefix(11).reduce(0, +), 1, accuracy: 1e-5, "the weights still add up at band \(band)")
            XCTAssertEqual(w[crest], band, accuracy: 1e-5)
            XCTAssertEqual(w[wet], 1 - band, accuracy: 1e-5)
        }
    }
}
