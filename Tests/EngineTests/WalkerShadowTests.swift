import Metal
import XCTest
import simd
import IslandCore
import Walker
@testable import Engine

/// The walker's sun shadow is the drawn body's: the ground points the shader
/// (walkerVisibility) finds in shadow are those whose ray to the sun passes through the drawn
/// robot macaque's own triangles (WalkerShadowCaster: one acceleration structure per part,
/// posed each frame), at any heading, sun and pose: the gaps between its legs lit, its
/// fingers casting their own shadows.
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
        XCTAssertEqual(parts, 59)
        XCTAssertLessThanOrEqual(parts, WalkerBodyRenderer.maxParts)
        XCTAssertGreaterThan(mesh.count, 18_000 * 3)
        XCTAssertTrue(mesh.allSatisfy { Int($0.pattern.w) >= 0 && Int($0.pattern.w) < parts })
        let materials = Set(mesh.map { Int($0.position.w) })
        // Meshy's textures (14) on the Meshy parts; painted (gunmetal round the eyes, the neck
        // cap), stainless, rusted steel frame, rubber, the eyes' indicator LEDs and their lenses.
        XCTAssertEqual(materials, [14, 10, 11, 4, 7, 12, 13])
        // Standing on its feet, facing +y: toes at the ground, the head forward and highest
        // (the Meshy head's round crown).
        let z = mesh.map { $0.position.z }
        XCTAssertEqual(Double(z.min() ?? 1), 0, accuracy: 0.01)
        XCTAssertEqual(Double(z.max() ?? 0), 1.37, accuracy: 0.03)
        // The lights: the eyes' orange lens rings, on the face.
        let leds = mesh.filter { $0.position.w == 12 }
        XCTAssertGreaterThan(Double(leds.map { $0.position.y }.min() ?? 0), 0.6, "the LEDs are on the face")
        XCTAssertGreaterThan(Double(leds.map { $0.position.z }.min() ?? 0), 1.1, "the LEDs are round the eyes")
        let colours = leds.map { BuildingRenderer.unpackColour($0.normal.w) }
        XCTAssertTrue(colours.allSatisfy { $0.x > 0.9 && $0.y > 0.2 && $0.y < 0.5 && $0.z < 0.1 }, "orange rings")
        XCTAssertTrue(leds.contains { $0.position.x > 0.03 } && leds.contains { $0.position.x < -0.03 }, "both eyes")
        XCTAssertLessThan(leds.count, 1_000, "two small rings")
        // Lens glass only in the eyes: black stencils elsewhere are paint.
        let lens = mesh.filter { $0.position.w == 13 }
        XCTAssertGreaterThan(Double(lens.map { $0.position.y }.min() ?? 0), 0.6, "the lenses are in the eyes")
        // Nearly all of it drawn from Meshy's textures: head, torso, arm and leg, the mirrored
        // limbs sharing theirs; every textured vertex names a set.
        let textured = mesh.filter { $0.position.w == 14 }
        // (The finger and toe bones have a plain metal barrel in each joint.)
        let names = WalkerBodyRenderer.model.names
        let digits = Set(names.indices.filter { k in
            ["thumb", "index", "middle", "ring", "little", "toe"].contains { names[k].contains($0) }
        })
        XCTAssertEqual(digits.count, 42)
        for (what, own, share) in [("body", false, 0.9), ("fingers and toes", true, 0.7)] {
            let drawn = mesh.filter { digits.contains(Int($0.pattern.w)) == own }
            let maps = drawn.filter { $0.position.w == 14 }
            XCTAssertGreaterThan(Double(maps.count) / Double(drawn.count), share, what)
        }
        XCTAssertTrue(textured.allSatisfy { $0.surface.z >= 0 && Int($0.surface.z) < WalkerBodyRenderer.model.textures.sets.count })
        XCTAssertEqual(Set(WalkerBodyRenderer.model.textures.sets.map(\.name)), ["meshy_head", "meshy_torso", "meshy_arm", "meshy_leg"])
        XCTAssertTrue(mesh.filter { $0.position.w != 14 }.allSatisfy { $0.surface.z == -1 })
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
    kernel void walkerShadowProbe(constant WalkerRays &w [[buffer(0)]],
                                  constant float4 &sun [[buffer(1)]],
                                  constant float4 &grid [[buffer(2)]],
                                  device float *out [[buffer(3)]],
                                  instance_acceleration_structure body [[buffer(4)]],
                                  uint2 gid [[thread_position_in_grid]]) {
        uint n = uint(grid.w);
        if (gid.x >= n || gid.y >= n) return;
        float3 p = float3(grid.xy + (float2(gid) + 0.5) * grid.z, 0.0);
        out[gid.y * n + gid.x] = walkerVisibility(body, w, p + float3(0.0, 0.0, 0.02), sun.xyz, 300.0);
    }
    """

    /// The probe's pipeline and the body's acceleration structures, made once.
    struct Probe {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let pipeline: MTLComputePipelineState
        let caster: WalkerShadowCaster

        init() throws {
            guard let device = MTLCreateSystemDefaultDevice(), device.supportsRaytracing else { throw XCTSkip("no ray tracing") }
            self.device = device
            let library = try device.makeLibrary(source: terrainShaderSource + WalkerShadowTests.probeSource, options: MTLCompileOptions())
            pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "walkerShadowProbe")))
            queue = try XCTUnwrap(device.makeCommandQueue())
            caster = try WalkerShadowCaster(device: device, queue: queue, library: library)
        }

        /// walkerVisibility at the centres of a side × side grid of cells on the ground (z 0)
        /// round the origin, towards `sun` (row j, column i at j * side + i).
        func run(_ pose: WalkerBodyPose?, sun d: SIMD3<Double>, side: Int, cell: Double) throws -> [Float] {
            let out = try XCTUnwrap(device.makeBuffer(length: side * side * 4, options: .storageModeShared))
            var sun = SIMD4<Float>(Float(d.x), Float(d.y), Float(d.z), 0)
            var grid = SIMD4<Float>(Float(-Double(side) * cell / 2), Float(-Double(side) * cell / 2), Float(cell), Float(side))
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            caster.update(cmd, pose: pose)
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            enc.setComputePipelineState(pipeline)
            caster.bind(enc, raysIndex: 0, accelIndex: 4)
            enc.setBytes(&sun, length: 16, index: 1)
            enc.setBytes(&grid, length: 16, index: 2)
            enc.setBuffer(out, offset: 0, index: 3)
            enc.dispatchThreads(MTLSize(width: side, height: side, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            let gpu = out.contents().bindMemory(to: Float.self, capacity: side * side)
            return (0..<(side * side)).map { gpu[$0] }
        }
    }

    /// The point at the centre of cell (i, j) of the probe's grid, as the probe traces from it.
    static func cellPoint(_ i: Int, _ j: Int, side: Int, cell: Double) -> SIMD3<Double> {
        SIMD3((Double(i) + 0.5 - Double(side) / 2) * cell, (Double(j) + 0.5 - Double(side) / 2) * cell, 0.02)
    }

    static func sun(azimuth: Double, elevation: Double) -> SIMD3<Double> {
        let az = azimuth * .pi / 180, el = elevation * .pi / 180
        return SIMD3(sin(az) * cos(el), cos(az) * cos(el), sin(el))
    }

    /// The posed mesh's triangles split by part (corners, three per triangle).
    static func partTriangles(_ pose: WalkerBodyPose) -> [[SIMD3<Double>]] {
        let mesh = WalkerBodyRenderer.mesh(), world = posedMesh(pose)
        var out = [[SIMD3<Double>]](repeating: [], count: WalkerBodyRenderer.partCount)
        for (v, p) in zip(mesh, world) { out[Int(v.pattern.w)].append(p) }
        return out
    }

    /// Whether the ray from p towards d passes through the drawn mesh's triangles: the plain
    /// reference SunRays is checked against (it is too slow to run cell by cell for the tests).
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

    /// SunRays (the fast reference the shadow tests use) finds in shadow exactly the cells the
    /// brute-force hitsMesh does, for every pose and several suns.
    func testSunRaysAgreeWithBruteForce() throws {
        let side = 32, cell = 0.09
        for (name, pose) in try Self.poses(heading: 0.4) {
            let world = Self.posedMesh(pose)
            for (azimuth, elevation) in [(100.0, 20.0), (250.0, 25.0), (180.0, 60.0), (30.0, 89.0)] {
                let d = Self.sun(azimuth: azimuth, elevation: elevation)
                let fast = SunRays(world, toward: d).grid(side: side, cell: cell)
                var shaded = 0
                for j in 0..<side {
                    for i in 0..<side {
                        let slow = Self.hitsMesh(world, Self.cellPoint(i, j, side: side, cell: cell), d)
                        if slow { shaded += 1 }
                        XCTAssertEqual(fast[j * side + i], slow, "\(name) sun \(azimuth)/\(elevation) cell \(i),\(j)")
                    }
                }
                XCTAssertGreaterThan(shaded, 10, "\(name) sun \(azimuth)/\(elevation): no shadow to compare")
            }
        }
    }

    /// The ground in shadow is the ground whose sun ray meets the drawn triangles, cell for
    /// cell: only cells whose ray grazes a triangle's edge may differ.
    func testShadowIsTheDrawnBodys() throws {
        let probe = try Probe()
        let side = 64, cell = 0.07
        var worst = 0.0
        for heading in [0.0, 135] {
          for (name, pose) in try Self.poses(heading: heading * .pi / 180) {
            let world = Self.posedMesh(pose)
            for (azimuth, elevation) in [(100.0, 20.0), (250.0, 25.0), (180.0, 60.0)] {
                let d = Self.sun(azimuth: azimuth, elevation: elevation)
                let gpu = try probe.run(pose, sun: d, side: side, cell: cell)
                let mesh = SunRays(world, toward: d).grid(side: side, cell: cell)
                var differ = 0, shaded = 0
                for j in 0..<side {
                    for i in 0..<side {
                        let expected = mesh[j * side + i]
                        let got = gpu[j * side + i] < 0.5
                        if expected || got { shaded += 1 }
                        if expected != got { differ += 1 }
                    }
                }
                let share = Double(differ) / Double(max(shaded, 1))
                worst = max(worst, share)
                XCTAssertGreaterThan(shaded, 50, "\(name) heading \(heading) sun \(azimuth)/\(elevation): no shadow")
                XCTAssertLessThan(share, 0.01, "\(name) heading \(heading) sun \(azimuth)/\(elevation): \(differ) of \(shaded) differ")
            }
          }
        }
        print("walker shadow vs mesh: worst \(worst)")
    }

    /// The sun low behind the body, walking: the gap between its legs' shadows is lit (the
    /// boxes that stood in for the parts filled it).
    func testGapBetweenLegsIsLit() throws {
        let probe = try Probe()
        let side = 128, cell = 0.025
        var gaps = 0, lit = 0
        for (_, pose) in try Self.poses(heading: 0) {
            let parts = Self.partTriangles(pose)
            let legs = ["thigh", "shank", "foot", "_toe"]
            let names = WalkerBodyRenderer.model.names
            let legTriangles = parts.indices.filter { k in legs.contains { names[k].contains($0) } }.flatMap { parts[$0] }
            let all = parts.flatMap { $0 }
            let d = Self.sun(azimuth: 180, elevation: 35)
            let gpu = try probe.run(pose, sun: d, side: side, cell: cell)
            let legShadow = SunRays(legTriangles, toward: d).grid(side: side, cell: cell)
            let bodyShadow = SunRays(all, toward: d).grid(side: side, cell: cell)
            for j in 0..<side {
                let row = Array(legShadow[(j * side)..<((j + 1) * side)])
                for i in 0..<side where !row[i] {
                    // Lit between two leg shadows within 30 cm either side, and nothing else
                    // of the body shading it.
                    let reach = Int(0.3 / cell)
                    let left = (max(0, i - reach)..<i).contains { row[$0] }
                    let right = ((i + 1)..<min(side, i + reach + 1)).contains { row[$0] }
                    guard left, right, !bodyShadow[j * side + i] else { continue }
                    gaps += 1
                    if gpu[j * side + i] > 0.5 { lit += 1 }
                }
            }
        }
        XCTAssertGreaterThan(gaps, 20, "the legs' shadows have a gap between them")
        XCTAssertEqual(lit, gaps, "\(gaps - lit) of \(gaps) points between the legs' shadows are dark")
    }

    /// Each hand's fingers cast their own shadow: ground only the fingers hide from the sun is
    /// dark.
    func testFingersCastShadows() throws {
        let probe = try Probe()
        let side = 128, cell = 0.025
        var fingerOnly = 0, dark = 0
        let names = WalkerBodyRenderer.model.names
        for (_, pose) in try Self.poses(heading: 30 * .pi / 180) {
            let parts = Self.partTriangles(pose)
            let digits = ["thumb", "index", "middle", "ring", "little"]
            let isFinger = { (k: Int) in digits.contains { names[k].contains($0) } }
            let fingers = parts.indices.filter(isFinger).flatMap { parts[$0] }
            let rest = parts.indices.filter { !isFinger($0) }.flatMap { parts[$0] }
            for (azimuth, elevation) in [(90.0, 45.0), (270.0, 45.0), (180.0, 70.0)] {
                let d = Self.sun(azimuth: azimuth, elevation: elevation)
                let gpu = try probe.run(pose, sun: d, side: side, cell: cell)
                let fingerShadow = SunRays(fingers, toward: d).grid(side: side, cell: cell)
                let restShadow = SunRays(rest, toward: d).grid(side: side, cell: cell)
                for j in 0..<side {
                    for i in 0..<side {
                        let k = j * side + i
                        guard fingerShadow[k], !restShadow[k] else { continue }
                        fingerOnly += 1
                        if gpu[k] < 0.5 { dark += 1 }
                    }
                }
            }
        }
        XCTAssertGreaterThan(fingerOnly, 10, "the fingers shade some ground of their own")
        XCTAssertEqual(dark, fingerOnly, "\(fingerOnly - dark) of \(fingerOnly) points only the fingers hide are lit")
    }

    /// With the sun high the ground right under the trunk is in its shadow.
    func testGroundUnderTheBodyIsShaded() throws {
        let probe = try Probe()
        let side = 64, cell = 0.025
        let gpu = try probe.run(WalkerBodyPose(position: .zero, heading: 0), sun: simd_normalize(SIMD3(0, 0.02, 1)), side: side, cell: cell)
        var under = 0, lit = 0
        for j in 0..<side {
            for i in 0..<side {
                let p = Self.cellPoint(i, j, side: side, cell: cell)
                guard abs(p.x) < 0.08, p.y > -0.3, p.y < 0.35 else { continue }   // the waist is 17 cm wide
                under += 1
                if gpu[j * side + i] > 0.5 { lit += 1 }
            }
        }
        XCTAssertGreaterThan(under, 50)
        XCTAssertEqual(lit, 0, "\(lit) of \(under) points under the body are lit")
    }

    /// Far from the body (the bounding sphere's early out) and without a body, all is lit.
    func testNoBodyNoShadow() throws {
        let probe = try Probe()
        let d = Self.sun(azimuth: 180, elevation: 30)
        var far = WalkerBodyPose(position: SIMD3(40, 0, 0), heading: 0)
        far.opacity = 1
        XCTAssertTrue(try probe.run(far, sun: d, side: 32, cell: 0.1).allSatisfy { $0 > 0.5 })
        XCTAssertTrue(try probe.run(nil, sun: d, side: 32, cell: 0.1).allSatisfy { $0 > 0.5 })
        // And it comes back when the body does.
        XCTAssertTrue(try probe.run(WalkerBodyPose(position: .zero, heading: 0), sun: d, side: 32, cell: 0.1).contains { $0 < 0.5 })
    }
}
