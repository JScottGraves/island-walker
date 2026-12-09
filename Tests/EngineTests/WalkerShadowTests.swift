import Metal
import XCTest
import simd
import IslandCore
import Walker
@testable import Engine

/// The walker's sun shadow is the drawn body's: the ground points the shader
/// (walkerVisibility) finds in shadow are mostly those whose ray to the sun passes through
/// the drawn robot macaque (its parts' boxes stand in for it), at any heading, sun and pose.
final class WalkerShadowTests: XCTestCase {
    /// The drawn mesh's triangle corners for a pose (world).
    static func posedMesh(_ pose: WalkerBodyPose) -> [SIMD3<Double>] {
        WalkerBodyRenderer.mesh().map { v in
            let rest = SIMD4(Double(v.position.x), Double(v.position.y), Double(v.position.z), 1)
            let k = Int(v.pattern.w)
            let posed = pose.parts.isEmpty ? rest : pose.parts[k] * rest
            return pose.rotation * SIMD3(posed.x, posed.y, posed.z) + pose.position
        }
    }

    /// Poses to test: standing as modelled, and mid-stride walking and galloping on flat ground.
    static func poses(heading: Double) throws -> [(String, WalkerBodyPose)] {
        var out = [("rest", WalkerBodyPose(position: .zero, heading: heading))]
        for (name, speed, time) in [("walk", 1.6, 2.3), ("gallop", 4.5, 2.1)] {
            var gait = Gait(skeleton: try Skeleton.robotMacaque(), position: .zero, heading: heading, ground: { _, _ in 0 })
            var position = SIMD3<Double>(0, 0, 0)
            let velocity = SIMD2(sin(heading), cos(heading)) * speed
            var pose: Gait.Pose?
            var t = 0.0
            while t < time {
                position += SIMD3(velocity.x, velocity.y, 0) / 60
                pose = gait.update(dt: 1.0 / 60, position: position, heading: heading, velocity: velocity, ground: { _, _ in 0 })
                t += 1.0 / 60
            }
            var p = WalkerBodyPose(position: position, heading: heading)
            p.parts = pose?.parts ?? []
            p.position = .zero   // the probe's grid stays round the origin
            out.append((name, p))
        }
        return out
    }

    /// The model's parts are drawn: every vertex names its part, every engine material the
    /// model uses is there, and a pose with every part where it was modelled draws the rest
    /// pose.
    func testMeshIsTheRobotMacaque() throws {
        let mesh = WalkerBodyRenderer.mesh()
        let parts = WalkerBodyRenderer.partCount
        XCTAssertEqual(parts, 22)
        XCTAssertGreaterThan(mesh.count, 18_000 * 3)
        XCTAssertTrue(mesh.allSatisfy { Int($0.pattern.w) >= 0 && Int($0.pattern.w) < parts })
        let materials = Set(mesh.map { Int($0.position.w) })
        // Painted (yellow, gunmetal, black stencils, red labels), stainless, rusted steel frame,
        // rubber, the eyes' indicator LEDs and their lenses.
        XCTAssertEqual(materials, [10, 11, 4, 7, 12, 13])
        // Standing on its feet, facing +y: toes at the ground, the head forward and highest.
        let z = mesh.map { $0.position.z }
        XCTAssertEqual(Double(z.min() ?? 1), 0, accuracy: 0.01)
        XCTAssertEqual(Double(z.max() ?? 0), 1.27, accuracy: 0.03)
        // The LEDs: a few tiny red and blue dots round the eyes, on the face.
        let leds = mesh.filter { $0.position.w == 12 }
        XCTAssertGreaterThan(Double(leds.map { $0.position.y }.min() ?? 0), 0.6, "the LEDs are on the face")
        XCTAssertGreaterThan(Double(leds.map { $0.position.z }.min() ?? 0), 1.1, "the LEDs are round the eyes")
        let colours = leds.map { BuildingRenderer.unpackColour($0.normal.w) }
        XCTAssertTrue(colours.contains { $0.x > 0.5 && $0.z < 0.2 }, "red LEDs")
        XCTAssertTrue(colours.contains { $0.z > 0.5 && $0.x < 0.2 }, "blue LEDs")
        XCTAssertLessThan(leds.count, 1_000, "six tiny dots")
        // Lens glass only in the eyes: black stencils elsewhere are paint.
        let lens = mesh.filter { $0.position.w == 13 }
        XCTAssertGreaterThan(Double(lens.map { $0.position.y }.min() ?? 0), 0.6, "the lenses are in the eyes")
        // The body is construction yellow: over 40% of the painted area is yellow (yellow armour
        // plates over a gunmetal frame of many small pieces).
        var painted = 0.0, yellow = 0.0
        for t in stride(from: 0, to: mesh.count - 2, by: 3) where mesh[t].position.w == 10 {
            let a = SIMD3<Float>(mesh[t].position.x, mesh[t].position.y, mesh[t].position.z)
            let b = SIMD3<Float>(mesh[t + 1].position.x, mesh[t + 1].position.y, mesh[t + 1].position.z)
            let c = SIMD3<Float>(mesh[t + 2].position.x, mesh[t + 2].position.y, mesh[t + 2].position.z)
            let area = Double(simd_length(simd_cross(b - a, c - a))) / 2
            let colour = BuildingRenderer.unpackColour(mesh[t].normal.w)
            painted += area
            if colour.x > 0.7 && colour.y > 0.4 && colour.y < 0.8 && colour.z < 0.1 { yellow += area }
        }
        XCTAssertGreaterThan(yellow / painted, 0.4)
        let rest = WalkerBodyPose(position: SIMD3(3, 4, 5), heading: 0.3)
        var same = rest
        same.parts = Array(repeating: matrix_identity_double4x4, count: parts)
        XCTAssertEqual(Self.posedMesh(rest).count, Self.posedMesh(same).count)
        for (a, b) in zip(Self.posedMesh(rest), Self.posedMesh(same)) { XCTAssertLessThan(simd_distance(a, b), 1e-9) }
    }

    /// The matrices drawn are the pose's: each part's model matrix moves its rest vertices to
    /// where the pose puts them, relative to the eye; last frame's are the last pose's.
    func testDrawMatricesArePerPart() throws {
        var poses = try Self.poses(heading: 0.7)
        poses[1].1.position = SIMD3(10, 20, 3)
        poses[2].1.position = SIMD3(10.1, 20.2, 3)
        var m = WalkerBodyRenderer.Matrices()
        let eye = SIMD3<Double>(8, 18, 4)
        _ = m.draw(pose: poses[1].1, eye: eye, historyValid: false)
        let d = m.draw(pose: poses[2].1, eye: eye + SIMD3(0.1, 0, 0), historyValid: true)
        XCTAssertEqual(d.info.y, 1)
        XCTAssertEqual(Double(d.info.z), WalkerBodyRenderer.ledRadiance, accuracy: 1e-6, "the LEDs are always lit")
        XCTAssertGreaterThan(WalkerBodyRenderer.ledRadiance, 0)
        let mesh = WalkerBodyRenderer.mesh()
        let now = Self.posedMesh(poses[2].1), before = Self.posedMesh(poses[1].1)
        for i in stride(from: 0, to: mesh.count, by: 997) {
            let v = mesh[i], k = Int(v.pattern.w)
            let rest = SIMD4<Float>(v.position.x, v.position.y, v.position.z, 1)
            let a = d.now[k] * rest, b = d.before[k] * rest
            XCTAssertLessThan(simd_distance(SIMD3(Double(a.x), Double(a.y), Double(a.z)), now[i] - eye - SIMD3(0.1, 0, 0)), 1e-4)
            XCTAssertLessThan(simd_distance(SIMD3(Double(b.x), Double(b.y), Double(b.z)), before[i] - eye), 1e-4)
        }
    }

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
        let side = 96, cell = 0.05
        let out = try XCTUnwrap(device.makeBuffer(length: side * side * 4, options: .storageModeShared))
        var worst = 0.0
        for heading in [0.0, 45, 90, 200] {
          for (name, pose) in try Self.poses(heading: heading * .pi / 180) {
            let world = Self.posedMesh(pose)
            for (azimuth, elevation) in [(100.0, 20.0), (250.0, 25.0), (180.0, 60.0)] {
                let shadow = WalkerBodyRenderer.shadow(pose)
                let az = azimuth * .pi / 180, el = elevation * .pi / 180
                let d = SIMD3(sin(az) * cos(el), cos(az) * cos(el), sin(el))
                var sun = SIMD4<Float>(Float(d.x), Float(d.y), Float(d.z), 0)
                var grid = SIMD4<Float>(Float(-Double(side) * cell / 2), Float(-Double(side) * cell / 2), Float(cell), Float(side))
                let cmd = try XCTUnwrap(queue.makeCommandBuffer())
                let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
                enc.setComputePipelineState(pipeline)
                enc.setWalkerShadow(shadow, index: 0)
                enc.setBytes(&sun, length: 16, index: 1)
                enc.setBytes(&grid, length: 16, index: 2)
                enc.setBuffer(out, offset: 0, index: 3)
                enc.dispatchThreads(MTLSize(width: side, height: side, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                let gpu = out.contents().bindMemory(to: Float.self, capacity: side * side)
                var differ = 0, shaded = 0
                for j in 0..<side {
                    for i in 0..<side {
                        let p = SIMD3(Double(grid.x) + (Double(i) + 0.5) * cell, Double(grid.y) + (Double(j) + 0.5) * cell, 0.02)
                        let expected = Self.hitsMesh(world, p, d)
                        let got = gpu[j * side + i] < 0.5
                        if expected || got { shaded += 1 }
                        if expected != got { differ += 1 }
                    }
                }
                let share = Double(differ) / Double(max(shaded, 1))
                worst = max(worst, share)
                XCTAssertGreaterThan(shaded, 50, "\(name) heading \(heading) sun \(azimuth)/\(elevation): no shadow")
                // Boxes round limbs and plates: a band round the outline differs, and the
                // gaps between legs the boxes fill.
                XCTAssertLessThan(share, 0.28, "\(name) heading \(heading) sun \(azimuth)/\(elevation): \(differ) of \(shaded) differ")
            }
          }
        }
        print("walker shadow vs mesh: worst \(worst)")
    }

    /// With the sun high the ground right under the trunk is in its shadow.
    func testGroundUnderTheBodyIsShaded() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let library = try device.makeLibrary(source: terrainShaderSource + Self.probeSource, options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "walkerShadowProbe")))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let side = 64, cell = 0.025
        let out = try XCTUnwrap(device.makeBuffer(length: side * side * 4, options: .storageModeShared))
        let shadow = WalkerBodyRenderer.shadow(WalkerBodyPose(position: .zero, heading: 0))
        var sun = SIMD4<Float>(0, 0.02, 1, 0)
        sun = SIMD4(simd_normalize(SIMD3(sun.x, sun.y, sun.z)), 0)
        var grid = SIMD4<Float>(Float(-Double(side) * cell / 2), Float(-Double(side) * cell / 2), Float(cell), Float(side))
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(pipeline)
        enc.setWalkerShadow(shadow, index: 0)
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
                guard abs(x) < 0.12, y > -0.3, y < 0.35 else { continue }
                under += 1
                if gpu[j * side + i] > 0.5 { lit += 1 }
            }
        }
        XCTAssertGreaterThan(under, 50)
        XCTAssertEqual(lit, 0, "\(lit) of \(under) points under the body are lit")
    }
}
