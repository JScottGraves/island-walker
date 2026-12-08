import Metal
import XCTest
import simd
@testable import Engine

/// The walker's sun shadow is the drawn body's: the ground points the shader
/// (walkerVisibility) finds in shadow are those whose ray to the sun passes through the
/// drawn mesh, at any heading and sun.
final class WalkerShadowTests: XCTestCase {
    static let probeSource = """
    kernel void walkerShadowProbe(constant WalkerShadow &w [[buffer(0)]],
                                  constant float4 &sun [[buffer(1)]],
                                  constant float4 &grid [[buffer(2)]],
                                  device float *out [[buffer(3)]],
                                  uint2 gid [[thread_position_in_grid]]) {
        uint n = uint(grid.w);
        if (gid.x >= n || gid.y >= n) return;
        float3 p = float3(grid.xy + (float2(gid) + 0.5) * grid.z, 0.0);
        out[gid.y * n + gid.x] = walkerVisibility(w, p + float3(0.0, 0.0, 0.02), float3(0.0, 0.0, 1.0), sun.xyz, 300.0);
    }
    """

    /// Whether the ray from p towards d passes through the drawn mesh's triangles.
    static func hitsMesh(_ triangles: [SIMD3<Double>], _ p: SIMD3<Double>, _ d: SIMD3<Double>) -> Bool {
        var k = 0
        while k + 2 < triangles.count {
            let a = triangles[k], b = triangles[k + 1], c = triangles[k + 2]
            k += 3
            let e1 = b - a, e2 = c - a
            let h = simd_cross(d, e2)
            let det = simd_dot(e1, h)
            if abs(det) < 1e-12 { continue }
            let s = p - a
            let u = simd_dot(s, h) / det
            if u < 0 || u > 1 { continue }
            let q = simd_cross(s, e1)
            let v = simd_dot(d, q) / det
            if v < 0 || u + v > 1 { continue }
            if simd_dot(e2, q) / det > 0 { return true }
        }
        return false
    }

    func testShadowIsTheDrawnBodys() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let library = try device.makeLibrary(source: terrainShaderSource + Self.probeSource, options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "walkerShadowProbe")))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let mesh = WalkerBodyRenderer.mesh().map { SIMD3(Double($0.position.x), Double($0.position.y), Double($0.position.z)) }
        let side = 96, cell = 0.05
        let out = try XCTUnwrap(device.makeBuffer(length: side * side * 4, options: .storageModeShared))
        var worst = 0.0
        for heading in [0.0, 45, 90, 200] {
            for (azimuth, elevation) in [(100.0, 20.0), (250.0, 25.0), (180.0, 60.0)] {
                let pose = WalkerBodyPose(position: SIMD3(0, 0, 0), heading: heading * .pi / 180)
                var shadow = WalkerBodyRenderer.shadow(pose)
                let az = azimuth * .pi / 180, el = elevation * .pi / 180
                let d = SIMD3(sin(az) * cos(el), cos(az) * cos(el), sin(el))
                var sun = SIMD4<Float>(Float(d.x), Float(d.y), Float(d.z), 0)
                var grid = SIMD4<Float>(Float(-Double(side) * cell / 2), Float(-Double(side) * cell / 2), Float(cell), Float(side))
                let cmd = try XCTUnwrap(queue.makeCommandBuffer())
                let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
                enc.setComputePipelineState(pipeline)
                enc.setBytes(&shadow, length: MemoryLayout<WalkerBodyRenderer.Shadow>.stride, index: 0)
                enc.setBytes(&sun, length: 16, index: 1)
                enc.setBytes(&grid, length: 16, index: 2)
                enc.setBuffer(out, offset: 0, index: 3)
                enc.dispatchThreads(MTLSize(width: side, height: side, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                let gpu = out.contents().bindMemory(to: Float.self, capacity: side * side)
                let world = mesh.map { pose.rotation * $0 + pose.position }
                var differ = 0, shaded = 0
                for j in 0..<side {
                    for i in 0..<side {
                        let p = SIMD3(Double(grid.x) + (Double(i) + 0.5) * cell, Double(grid.y) + (Double(j) + 0.5) * cell, 0.02)
                        // Right under the body the ground is hidden by it.
                        let local = pose.rotation.transpose * (p - pose.position)
                        if abs(local.x) < 0.25, abs(local.y) < 0.55 { continue }
                        let expected = Self.hitsMesh(world, p, d)
                        let got = gpu[j * side + i] < 0.5
                        if expected { shaded += 1 }
                        if expected != got { differ += 1 }
                    }
                }
                let share = Double(differ) / Double(max(shaded, 1))
                worst = max(worst, share)
                XCTAssertGreaterThan(shaded, 50, "heading \(heading) sun \(azimuth)/\(elevation): no shadow")
                // Only the mesh's facets against the true rounding, a cell or so round the edge.
                XCTAssertLessThan(share, 0.08, "heading \(heading) sun \(azimuth)/\(elevation): \(differ) of \(shaded) differ")
            }
        }
        print("walker shadow vs mesh: worst \(worst)")
    }

    /// With the sun high the ground right under the body, where it shows below its rounded
    /// edges, is in its shadow (it was lit: taken for a point on the body).
    func testGroundUnderTheBodyIsShaded() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let library = try device.makeLibrary(source: terrainShaderSource + Self.probeSource, options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "walkerShadowProbe")))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let side = 64, cell = 0.025
        let out = try XCTUnwrap(device.makeBuffer(length: side * side * 4, options: .storageModeShared))
        var shadow = WalkerBodyRenderer.shadow(WalkerBodyPose(position: .zero, heading: 0))
        var sun = SIMD4<Float>(0, 0.02, 1, 0)
        sun = SIMD4(simd_normalize(SIMD3(sun.x, sun.y, sun.z)), 0)
        var grid = SIMD4<Float>(Float(-Double(side) * cell / 2), Float(-Double(side) * cell / 2), Float(cell), Float(side))
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(pipeline)
        enc.setBytes(&shadow, length: MemoryLayout<WalkerBodyRenderer.Shadow>.stride, index: 0)
        enc.setBytes(&sun, length: 16, index: 1)
        enc.setBytes(&grid, length: 16, index: 2)
        enc.setBuffer(out, offset: 0, index: 3)
        enc.dispatchThreads(MTLSize(width: side, height: side, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let gpu = out.contents().bindMemory(to: Float.self, capacity: side * side)
        var under = 0, lit = 0
        for j in 0..<side {
            for i in 0..<side {
                let x = Double(grid.x) + (Double(i) + 0.5) * cell, y = Double(grid.y) + (Double(j) + 0.5) * cell
                guard abs(x) < 0.27, abs(y) < 0.57 else { continue }
                under += 1
                if gpu[j * side + i] > 0.5 { lit += 1 }
            }
        }
        XCTAssertGreaterThan(under, 100)
        XCTAssertEqual(lit, 0, "\(lit) of \(under) points under the body are lit")
    }
}
