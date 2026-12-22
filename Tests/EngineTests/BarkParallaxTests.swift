import Metal
import XCTest
@testable import Engine

/// Bark parallax (FloraShaders: barkFade, barkFrame): the relief fades continuously to
/// nothing, and the texture axes derived per pixel match a cylinder's, on both sides of
/// its UV wrap.
final class BarkParallaxTests: XCTestCase {
    static let probeSource = """
    kernel void barkFadeProbe(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        out[i] = barkFade(float(i) * 0.01, 15.0);
    }
    // A cylinder of radius 0.3 m, its texture repeating every 1.5 m along z and turned round
    // once, seen by a pixel grid skewed against it. Out: the axes' error against the truth.
    kernel void barkFrameProbe(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        float a = (float(i) + 0.5) / 64.0 * 2.0 * M_PI_F;
        float3 n = float3(cos(a), sin(a), 0.0), around = float3(-sin(a), cos(a), 0.0), up = float3(0.0, 0.0, 1.0);
        float3 dx = 0.001 * around + 0.0004 * up, dy = -0.0003 * around + 0.0012 * up;
        float2 scale = float2(1.0 / (2.0 * M_PI_F * 0.3), -1.0 / 1.5);
        float2 ux = float2(dot(dx, around), dot(dx, up)) * scale, uy = float2(dot(dy, around), dot(dy, up)) * scale;
        BarkFrame f = barkFrame(n, dx, dy, ux, uy);
        out[i] = float4(length(f.u - around * scale.x), length(f.v - up * scale.y), f.radius, 0.0);
    }
    """

    func run<T>(_ name: String, count: Int, as type: T.Type) throws -> [T] {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let library = try device.makeLibrary(source: terrainShaderSource + floraShaderSource + BarkParallaxTests.probeSource,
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

    func testFadeIsContinuousAndEnds() throws {
        let f = try run("barkFadeProbe", count: 2000, as: Float.self)
        XCTAssertEqual(f[100], 1)
        XCTAssertEqual(f[1500], 0)
        XCTAssertEqual(f[1999], 0)
        for i in 1..<f.count {
            XCTAssertLessThanOrEqual(f[i], f[i - 1])
            XCTAssertLessThan(f[i - 1] - f[i], 0.005, "at \(Float(i) * 0.01) m")
        }
    }

    func testFrameMatchesACylinder() throws {
        for (i, e) in try run("barkFrameProbe", count: 64, as: SIMD4<Float>.self).enumerated() {
            XCTAssertLessThan(e.x, 1e-3, "u axis at \(i)")
            XCTAssertLessThan(e.y, 1e-3, "v axis at \(i)")
            XCTAssertEqual(e.z, 0.3, accuracy: 1e-3, "radius at \(i)")
        }
    }
}
