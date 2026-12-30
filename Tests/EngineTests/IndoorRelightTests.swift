import Metal
import XCTest
import simd
@testable import Engine
@testable import IslandCore

/// The indoor light worked out on the GPU (IndoorRelight): the same as the CPU's bake where
/// nothing has moved, and followed round again when a door swings or a lamp moves.
final class IndoorRelightTests: XCTestCase {
    /// A building's triangles for rays, its doors turned as asked (as BuildingRenderer.updateDoors
    /// turns them, but built anew).
    final class Scene {
        let device: MTLDevice, queue: MTLCommandQueue
        var mesh: BuildingRenderer.Mesh
        var vertices: [BuildingRenderer.Vertex]
        var angles: [Float]
        let origin: SIMD3<Float>
        private(set) var rays: IndoorRelight.Rays!

        init(_ structures: [Structure]) throws {
            guard let device = MTLCreateSystemDefaultDevice(), device.supportsRaytracing, let queue = device.makeCommandQueue()
            else { throw XCTSkip("no GPU that traces rays") }
            self.device = device
            self.queue = queue
            mesh = try XCTUnwrap(BuildingRenderer.mesh(structures, bakeIndoor: false))
            vertices = mesh.vertices
            angles = mesh.doors.map(\.open)
            origin = BuildingRenderer.accelOrigin(structures)
            try build()
        }

        func turn(_ door: Int, to angle: Float) throws {
            angles[door] = angle
            for (n, k) in mesh.doorTargets.enumerated() where Int(mesh.doorRest[2 * n].w) == door {
                let hinge = SIMD2<Float>(mesh.doors[door].hinge), p = mesh.doorRest[2 * n], m = mesh.doorRest[2 * n + 1]
                let c = cos(angle), s = sin(angle), q = SIMD2(p.x, p.y) - hinge
                vertices[Int(k)].position.x = hinge.x + c * q.x - s * q.y
                vertices[Int(k)].position.y = hinge.y + s * q.x + c * q.y
                vertices[Int(k)].normal.x = c * m.x - s * m.y
                vertices[Int(k)].normal.y = s * m.x + c * m.y
            }
            try build()
        }

        private func build() throws {
            let local = vertices.flatMap { v in [v.position.x - origin.x, v.position.y - origin.y, v.position.z - origin.z] }
            let positions = try XCTUnwrap(device.makeBuffer(bytes: local, length: local.count * 4))
            let indices = try XCTUnwrap(device.makeBuffer(bytes: mesh.tracedIndices, length: mesh.tracedIndices.count * 4))
            let all = try XCTUnwrap(device.makeBuffer(bytes: vertices, length: vertices.count * MemoryLayout<BuildingRenderer.Vertex>.stride))
            let accel = try TerrainRenderer.buildAccelerationStructure(device: device, queue: queue, vertices: positions, stride: 12,
                                                                       indices: indices, triangles: mesh.tracedIndices.count / 3)
            rays = IndoorRelight.Rays(accel: accel, origin: origin, positions: positions, vertices: all, indices: indices)
        }

        /// One frame of the relighting, waited for.
        func frame(_ r: IndoorRelight, dt: Double = 1.0 / 60, lamps: [Int: SIMD3<Float>] = [:], settle: Bool = false) throws {
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            r.update(cmd, rays: rays, doors: angles, lampOffsets: lamps, dt: dt, settle: settle)
            cmd.commit()
            cmd.waitUntilCompleted()
            XCTAssertNil(cmd.error)
        }
    }

    static func tower(x: Double = 21306, y: Double = 17759, heading: Double = 218) -> Structure {
        Structure(id: "control-tower-1", kind: "control-tower", x: x, y: y, heading: heading, elevation: 35, slope: 0, zones: [],
                  properties: ["model": "control-tower"])
    }

    /// The door between the tower's second-floor rooms: shut when the island loads.
    static func roomsDoor(_ scene: Scene) throws -> Int {
        let model = try StructureModel.named("control-tower")
        XCTAssertEqual(model.doors.count, scene.mesh.doors.count)
        return try XCTUnwrap(model.doors.firstIndex { $0.name.contains("rooms") })
    }

    /// The bounced lamp light on the dead west room's ceiling and walls.
    static func westRoom(_ l: IndoorLight) -> Float {
        let down = SIMD3<Float>(0, 0, -1)
        let points: [(SIMD3<Float>, SIMD3<Float>)] = [(SIMD3(-2.4, -2, 8.899), down), (SIMD3(-2.4, 0, 8.899), down), (SIMD3(-2.4, 2, 8.899), down),
                                                      (SIMD3(-3.735, 0, 7.5), SIMD3(1, 0, 0)), (SIMD3(-3.735, -2.7, 7.5), SIMD3(1, 0, 0))]
        return points.map { bounced(l, $0.0, $0.1) }.reduce(0, +) / Float(points.count)
    }

    static func bounced(_ l: IndoorLight, _ p: SIMD3<Float>, _ n: SIMD3<Float>) -> Float {
        l.read(l.lampBounceValues, at: p + n * IndoorLight.offset, of: p, normal: n, outside: 0)
    }

    /// With every door swung out of its doorway's way the light is close to the CPU's bake
    /// without doors: the same probes, the same rays (every one noted for the bounces). Probes in the
    /// walls or on their very faces are left out: which side of one they see is rounding's to say.
    func testMatchesTheBakeWithNoDoors() throws {
        let shack = Structure(id: "shack", kind: "pilot-shack", x: 0, y: 0, heading: 90, elevation: 0, slope: 0, zones: [],
                              properties: ["model": "control-tower"])
        let scene = try Scene([shack])
        // Doors out of the way altogether: lifted off the map.
        let model = try StructureModel.named("control-tower")
        for v in scene.mesh.doorTargets { scene.vertices[Int(v)].position.z += 500 }
        try scene.turn(0, to: scene.angles[0])
        scene.mesh.doors = []
        let relight = try IndoorRelight(device: scene.device, queue: scene.queue, mesh: scene.mesh, rays: scene.rays)
        let gpu = try XCTUnwrap(relight.lights.placed.first).light
        let cpu = try XCTUnwrap(IndoorLight(mesh: model.meshWithoutDoors, lamps: model.lamps.map(IndoorLight.Lamp.init), bounceStep: 1))
        XCTAssertEqual(gpu.size, cpu.size)
        XCTAssertEqual(gpu.origin, cpu.origin)
        let open = cpu.reach.indices.filter { (cpu.reach[$0] | gpu.reach[$0]) & IndoorLight.insideBit == 0 && !cpu.insideCells[$0] }
        XCTAssertGreaterThan(open.count, cpu.cellCount * 9 / 10)
        func compare(_ x: [Float], _ y: [Float], _ name: String, mean: Float, wide: Float) {
            XCTAssertEqual(x.count, y.count, name)
            guard x.count == y.count else { return }
            let a = open.flatMap { x[($0 * 6)..<($0 * 6 + 6)] }, b = open.flatMap { y[($0 * 6)..<($0 * 6 + 6)] }
            let d = zip(a, b).map { abs($0 - $1) }
            let average = d.reduce(0, +) / Float(d.count), level = b.reduce(0, +) / Float(b.count)
            let off = Float(d.filter { $0 > wide }.count) / Float(d.count)
            print("\(name): mean \(level), mean difference \(average), \(off * 100)% over \(wide)")
            XCTAssertLessThan(average, mean, name)
            XCTAssertLessThan(off, 0.005, name)
        }
        compare(gpu.values, cpu.values, "daylight", mean: 0.002, wide: 0.03)
        compare(gpu.lampBounceValues, cpu.lampBounceValues, "bounced lamp light", mean: 0.0002, wide: 0.01)
        let same = zip(gpu.reach, cpu.reach).filter { $0 == $1 }.count
        XCTAssertGreaterThan(Double(same) / Double(cpu.reach.count), 0.97, "how far the probes see")
    }

    /// The shut door keeps the next room's lamp light and daylight out; opened, they come in;
    /// shut again, it is as dark as at first.
    func testAShutDoorKeepsTheLightOut() throws {
        let scene = try Scene([Self.tower()])
        let door = try Self.roomsDoor(scene)
        XCTAssertEqual(scene.angles[door], 0, "shut when the island loads")
        let relight = try IndoorRelight(device: scene.device, queue: scene.queue, mesh: scene.mesh, rays: scene.rays)
        let first = relight.lights.placed[0].light, shut = Self.westRoom(first)
        try scene.turn(door, to: 1.4)
        try scene.frame(relight, settle: true)
        try scene.frame(relight)   // the CPU's copy is taken up the frame after
        let open = Self.westRoom(relight.lights.placed[0].light)
        print("west room's bounced lamp light: shut \(shut), open \(open)")
        XCTAssertGreaterThan(open, 0.002)
        XCTAssertLessThan(shut, open / 8)
        // Not even patches of it from the odd ray through the gap round the leaf.
        let ceiling = stride(from: Float(-3.6), through: -1.4, by: 0.1).flatMap { u in
            stride(from: Float(-3.4), through: 3.4, by: 0.1).map { Self.bounced(first, SIMD3(u, $0, 8.899), SIMD3(0, 0, -1)) }
        }
        print("west room's ceiling, shut: brightest \(ceiling.max() ?? 0)")
        XCTAssertLessThan(ceiling.max() ?? 1, open / 20)
        try scene.turn(door, to: 0)
        try scene.frame(relight, settle: true)
        try scene.frame(relight)
        XCTAssertEqual(Self.westRoom(relight.lights.placed[0].light), shut, accuracy: 0.02 * open)
    }

    /// Spread over frames (only the rays that pass the door traced again), it ends where doing
    /// all of it anew does; the light shown gets there without jumping.
    func testSpreadOverFramesEndsAtTheSameLight() throws {
        let scene = try Scene([Self.tower()])
        let door = try Self.roomsDoor(scene)
        let relight = try IndoorRelight(device: scene.device, queue: scene.queue, mesh: scene.mesh, rays: scene.rays)
        try scene.frame(relight)
        XCTAssertTrue(relight.idle, "nothing has moved: nothing to do")
        try scene.turn(door, to: 0.9)
        var shown = [relight.shown(0)], frames = 0
        repeat {
            try scene.frame(relight)
            shown.append(relight.shown(0))
            frames += 1
        } while !relight.idle && frames < 240
        XCTAssertTrue(relight.idle)
        print("settled in \(frames) frames")
        XCTAssertGreaterThan(frames, 10, "spread out")
        XCTAssertLessThan(frames, 120, "within two seconds")
        try scene.frame(relight)
        scene.mesh.doors[door].open = 0.9
        let anew = try IndoorRelight(device: scene.device, queue: scene.queue, mesh: scene.mesh, rays: scene.rays)
        let a = relight.lights.placed[0].light, b = anew.lights.placed[0].light
        XCTAssertEqual(zip(a.reach, b.reach).filter { $0 != $1 }.count, 0, "probes that see another way")
        for (x, y) in [(a.values, b.values), (a.lampBounceValues, b.lampBounceValues)] {
            XCTAssertLessThan(zip(x, y).map { abs($0 - $1) }.max() ?? 1, 1e-3)
        }
        XCTAssertLessThan(zip(shown.last!, anew.shown(0)).map { abs($0 - $1) }.max() ?? 1, 1e-3, "all of it shown")
        // No step of the way more than a fifth of the whole change.
        let whole = zip(shown.first!, shown.last!).map { abs($0 - $1) }.reduce(0, +)
        for (p, q) in zip(shown, shown.dropFirst()) {
            XCTAssertLessThan(zip(p, q).map { abs($0 - $1) }.reduce(0, +), 0.2 * whole)
        }
    }

    /// A lamp carried across its room takes its bounced light along: the same as the bake with
    /// the lamp there.
    func testAMovedLampTakesItsLightAlong() throws {
        let scene = try Scene([Self.tower()])
        let relight = try IndoorRelight(device: scene.device, queue: scene.queue, mesh: scene.mesh, rays: scene.rays)
        let before = relight.lights.placed[0].light
        let k = try XCTUnwrap(before.lamps.firstIndex { $0.position.z > 11 }, "the cab's bulb")
        // 2 m along the tower's −v: the world's offset for it.
        let axis = relight.lights.placed[0].axis
        let offset = SIMD3<Float>(Float(-2 * axis.y), Float(2 * axis.x), -0.3)
        try scene.frame(relight, lamps: [k: offset], settle: true)
        try scene.frame(relight, lamps: [k: offset])
        let after = relight.lights.placed[0].light
        XCTAssertEqual(simd_distance(after.lamps[k].position, before.lamps[k].position + SIMD3(0, -2, -0.3)), 0, accuracy: 2e-3)
        let floor = (from: before.lamps[k].position, to: after.lamps[k].position)
        func light(_ l: IndoorLight, _ p: SIMD3<Float>) -> Float { Self.bounced(l, SIMD3(p.x, p.y, 11.6), SIMD3(0, 0, -1)) }
        XCTAssertGreaterThan(light(after, floor.to), 1.1 * light(before, floor.to))
        XCTAssertLessThan(light(after, floor.from), light(before, floor.from))
        try scene.frame(relight, settle: true)
        try scene.frame(relight)
        XCTAssertLessThan(zip(relight.lights.placed[0].light.lampBounceValues, before.lampBounceValues).map { abs($0 - $1) }.max() ?? 1, 1e-4)
    }

    /// A door standing ajar hides no probe from a surface (IndoorLight.sees tells along the axes, for
    /// walls square to them: aslant, it would shade the leaf in blocks). Shut, it is a wall.
    func testAnAjarDoorHidesNoProbes() throws {
        let scene = try Scene([Self.tower()])
        let door = try Self.roomsDoor(scene)
        let model = try StructureModel.named("control-tower")
        let sweep = BuildingCulling.sweep(of: model.doors[door], model.mesh)
        func reaches(_ angle: Float) throws -> [UInt32] {
            try scene.turn(door, to: angle)
            scene.mesh.doors[door].open = angle
            let l = try IndoorRelight(device: scene.device, queue: scene.queue, mesh: scene.mesh, rays: scene.rays).lights.placed[0].light
            return l.reach.indices.filter {
                let p = SIMD3<Double>(l.centre($0 % Int(l.size.x), $0 / Int(l.size.x) % Int(l.size.y), $0 / Int(l.size.x * l.size.y)))
                return all(p .> sweep.lo - 0.4) && all(p .< sweep.hi + 0.4)
            }.map { l.reach[$0] }
        }
        // Square to the walls at a right angle too, but there it stands by the partition.
        let a = try reaches(0.5), b = try reaches(1.1), shut = try reaches(0)
        func differ(_ x: [UInt32], _ y: [UInt32]) -> Int { zip(x, y).filter { ($0 | $1) & IndoorLight.insideBit == 0 && $0 != $1 }.count }
        print("light: probes that see another way: ajar \(differ(a, b)), shut \(differ(a, shut)) of \(a.count)")
        XCTAssertLessThan(differ(a, b), 6)
        XCTAssertGreaterThan(differ(a, shut), 40)
    }
}
