import XCTest
import simd
import IslandCore
@testable import Walker

/// The beached shipwreck (models/shipwreck.py) as the game builds its colliders: up the plate
/// torn out of its side into the hold, up the hold's stair to the landing on the coaming,
/// across the beam up the long flight to the boat deck, aft along the walkway and in at the
/// wheelhouse door; never falling through a floor, never over a railing or a hull side.
final class ShipwreckTests: XCTestCase {
    /// Stood at the origin turned so the world's x and y are Blender's (heading 90°: +u east).
    static let structure = Structure(id: "shipwreck", kind: "shipwreck", x: 0, y: 0, heading: 90,
                                     elevation: 0, slope: 0, zones: [], properties: ["model": "shipwreck"])

    static func world() throws -> WalkerWorld {
        let model = try StructureModel.named("shipwreck")
        let found = WalkerWorld.colliders(of: model, at: structure)
        return WalkerWorld(terrain: { _, _ in 0 }, boxes: found.boxes, ramps: found.ramps)
    }

    /// The hull's four baked sheets and the props' own maps, all within the engine's largest;
    /// the plate and the two stairs walked as ramps; floors kept to slabs.
    func testItsMapsAndCollidersAreTheEnginesKind() throws {
        let model = try StructureModel.named("shipwreck")
        for sheet in ["hull_port", "hull_starboard", "decks", "superstructure"] {
            XCTAssertNotNil(model.textureSets.first { $0.name.hasSuffix("shipwreck_\(sheet)") }, "no \(sheet) sheet")
        }
        for prop in ["crate", "lifering", "toolbox", "winch", "lantern"] {
            XCTAssertNotNil(model.textureSets.first { $0.name.hasSuffix("wreck-\(prop)") }, "no \(prop)")
        }
        let ramps = model.boxes.filter { $0.kind == .ramp }
        XCTAssertEqual(ramps.count, 3)
        for r in ramps { XCTAssertLessThan(r.top - r.bottom, 2.6) }
        for f in model.boxes where f.kind == .floor { XCTAssertLessThan(f.top - f.bottom, 0.6) }
        XCTAssertGreaterThan(model.boxes.filter { $0.kind == .wall }.count, 40)
        // Meshy's 30k for the hull, the props and the steelwork on top: within a building's budget.
        XCTAssertLessThan(model.mesh.indices.count / 3, 70_000)
    }

    /// The boxy props (the crate, the toolbox) shaded by their own faces, the decimation's
    /// normals set before their maps were baked: no corner's normal far off its triangle's.
    func testItsBoxyPropsAreShadedByTheirOwnFaces() throws {
        let model = try StructureModel.named("shipwreck")
        let m = model.mesh
        for name in ["crate", "toolbox"] {
            guard let set = model.textureSets.firstIndex(where: { $0.name.hasSuffix("wreck-\(name)") }) else {
                XCTFail("no \(name)"); continue
            }
            var corners = 0, bent = 0
            for t in stride(from: 0, to: m.indices.count - 2, by: 3) where m.vertices[Int(m.indices[t])].textureSet == set {
                let v = (0..<3).map { m.vertices[Int(m.indices[t + $0])] }
                let p = v.map { SIMD3<Double>(Double($0.position.x), Double($0.position.y), Double($0.position.z)) }
                let c = simd_cross(p[1] - p[0], p[2] - p[0])
                guard simd_length(c) / 2 > 1e-4 else { continue }
                let n = -simd_normalize(c)
                for x in v {
                    corners += 1
                    if acos(min(1, max(-1, simd_dot(n, simd_normalize(SIMD3<Double>(x.normal)))))) > 40 * .pi / 180 { bent += 1 }
                }
            }
            XCTAssertGreaterThan(corners, 300, name)
            XCTAssertLessThan(Double(bent) / Double(corners), 0.02, "\(name): \(bent) of \(corners) corners bent over 40°")
        }
    }

    /// The wheelhouse's flat walls shade flat. Meshy's plating is lumpy (its triangles lean up
    /// to 50° off the wall), and smooth shading over the lumps lit the walls in triangular
    /// wedges: every corner on a wall's outside takes the wall's own normal.
    func testItsWheelhouseWallsShadeFlat() throws {
        let model = try StructureModel.named("shipwreck")
        let m = model.mesh
        let hull = Set(model.textureSets.indices.filter { model.textureSets[$0].name.contains("shipwreck") })
        let boat = 5.37
        // (The mesh's frame is Blender's with y turned over.)
        let walls: [(name: String, lo: SIMD3<Double>, hi: SIMD3<Double>, out: SIMD3<Double>)] = [
            ("starboard", SIMD3(-12.95, 1.95, boat + 0.05), SIMD3(-8.75, 2.45, boat + 1.2), SIMD3(0, 1, 0)),
            ("port", SIMD3(-12.95, -2.45, boat + 0.05), SIMD3(-8.75, -1.95, boat + 1.2), SIMD3(0, -1, 0)),
            ("front", SIMD3(-8.9, -2.0, boat + 0.05), SIMD3(-8.4, 2.0, boat + 1.2), SIMD3(1, 0, 0)),
        ]
        for wall in walls {
            var normals: [SIMD3<Double>] = []
            for t in stride(from: 0, to: m.indices.count - 2, by: 3) where hull.contains(Int(m.vertices[Int(m.indices[t])].textureSet)) {
                let v = (0..<3).map { m.vertices[Int(m.indices[t + $0])] }
                let p = v.map { SIMD3<Double>(Double($0.position.x), Double($0.position.y), Double($0.position.z)) }
                let c = (p[0] + p[1] + p[2]) / 3
                guard all(c .> wall.lo) && all(c .< wall.hi) else { continue }
                let n = v.map { simd_normalize(SIMD3<Double>($0.normal)) }
                guard simd_dot((n[0] + n[1] + n[2]) / 3, wall.out) > 0.6 else { continue }
                normals += n
            }
            XCTAssertGreaterThan(normals.count, 30, wall.name)
            let mean = simd_normalize(normals.reduce(.zero, +))
            let off = normals.map { acos(min(1, simd_dot($0, mean))) * 180 / .pi }.sorted()
            let p90 = off[off.count * 9 / 10]
            XCTAssertLessThan(p90, 4, "\(wall.name) wall: 1 corner in 10 shaded \(Int(p90))° or more off the wall")
        }
    }

    /// Steered from waypoint to waypoint (Blender's x, y; the floor it should be on there).
    func testWalksInAndUpToTheWheelhouse() throws {
        var w = try Self.world()
        let walls = w.boxes
        var doors = Doors(WalkerWorld.doors(of: try StructureModel.named("shipwreck"), at: Self.structure))
        let ajar = doors.doors.first?.angle
        let route: [(x: Double, y: Double, floor: Double?)] = [
            (0.0, -8.5, nil),       // on the sand at the plate's foot
            (0.0, -5.2, nil),       // up the plate
            (0.0, -3.0, 1.57),      // through the breach into the hold
            (-1.6, 3.1, 1.57),      // across the hold to the stair's foot
            (-6.8, 3.1, 4.08),      // up it onto the landing over the coaming
            (-7.2, 3.0, 4.08),
            (-7.2, 1.9, nil),       // round onto the flight across the beam
            (-7.2, -2.7, 5.37),     // up it to the top landing
            (-8.1, -2.7, 5.37),     // through the gap in the boat deck's front railing
            (-10.0, -2.7, 5.37),    // aft along the walkway
            (-12.3, -2.7, 5.37),
            (-12.3, -1.3, 5.37),    // in at the wheelhouse door, pushing it wide
            (-10.4, -0.7, 5.37),    // to the wheel
        ]
        var b = Body(x: 0, y: -11, world: w)
        b.heading = 0
        var lowestDrop = 0.0, last = b.position.z
        for (k, p) in route.enumerated() {
            var t = 0
            while hypot(p.x - b.position.x, p.y - b.position.y) > 0.25 && t < 60 * 20 {
                let d = SIMD2(p.x - b.position.x, p.y - b.position.y)
                doors.update(footprint: b.footprint(), feet: b.position.z, dt: 1 / 60)
                w.boxes = walls + doors.boxes
                b.update(move: d / (d * d).sum().squareRoot(), running: false, faceTravel: true, yaw: 0, dt: 1 / 60, world: w)
                lowestDrop = Swift.min(lowestDrop, b.position.z - last)
                last = b.position.z
                t += 1
            }
            XCTAssertLessThan(hypot(p.x - b.position.x, p.y - b.position.y), 0.3,
                              "waypoint \(k) (\(p.x), \(p.y)) not reached: at \(b.position)")
            if let f = p.floor { XCTAssertEqual(b.position.z, f, accuracy: 0.06, "waypoint \(k)") }
            if hypot(p.x - b.position.x, p.y - b.position.y) > 0.3 { return }
        }
        XCTAssertGreaterThan(lowestDrop, -0.35)
        XCTAssertNotEqual(doors.doors.first?.angle ?? 0, ajar ?? 0, accuracy: 0.1, "the wheelhouse door wasn't pushed")
    }

    /// The wheelhouse door: a steel leaf in the starboard doorway, hung on its aft jamb, ajar.
    func testItsWheelhouseDoorHangsInTheDoorway() throws {
        let model = try StructureModel.named("shipwreck")
        XCTAssertEqual(model.doors.map(\.name), ["DOOR_wheelhouse"])
        let doors = WalkerWorld.doors(of: model, at: Self.structure)
        let d = try XCTUnwrap(doors.first)
        XCTAssertEqual(d.hinge.x, -12.76, accuracy: 0.02)
        XCTAssertEqual(d.hinge.y, -2.075, accuracy: 0.02)
        XCTAssertEqual(d.along.upperBound - d.along.lowerBound, 0.89, accuracy: 0.05)
        XCTAssertEqual(d.bottom, 5.38, accuracy: 0.05)
        XCTAssertEqual(d.angle, 70 * Double.pi / 180, accuracy: 1e-6)
    }

    /// The door, anywhere in its swing, clear of the walls, railings and gear (but the jamb it
    /// hangs on, within 10 cm of its hinge).
    func testItsDoorSwingsClearOfEverything() throws {
        let model = try StructureModel.named("shipwreck")
        let boxes = WalkerWorld.colliders(of: model, at: Self.structure).boxes
        for door in WalkerWorld.doors(of: model, at: Self.structure) {
            for k in 0...36 {
                let a = door.swing.lowerBound + (door.swing.upperBound - door.swing.lowerBound) * Double(k) / 36
                let dir = door.direction(a), left = SIMD2(-dir.y, dir.x)
                for i in 0...20 {
                    let along = 0.1 + (door.along.upperBound - 0.11) * Double(i) / 20
                    for c in [door.across.lowerBound + 0.005, door.across.upperBound - 0.005] {
                        let p = door.hinge + dir * along + left * c
                        for b in boxes where b.top > door.bottom + 0.05 && b.bottom < door.top - 0.05 {
                            XCTAssertFalse(b.contains(p.x, p.y), "at \(Int((a * 180 / .pi).rounded()))° hits a box at \(p)")
                        }
                    }
                }
            }
        }
    }

    /// Pushed at the railings, the stairs' open sides, the wheelhouse's windows and the hull's
    /// sides from every level: it stays on the level it is on.
    func testRailingsAndSidesKeepItIn() throws {
        let w = try Self.world()
        let tries: [(from: (Double, Double), towards: (Double, Double), floor: Double)] = [
            ((-10.0, -2.8), (0, -1), 5.37),     // the walkway's railing, over the side
            ((-12.6, -2.8), (-1, 0), 5.37),     // the walkway's aft end, over the after deck
            ((-7.2, -2.9), (1, 0), 5.37),       // the top landing's railing, over the hold
            ((-7.2, -3.3), (0, -1), 5.37),
            ((-10.5, 0.0), (1, 0), 5.37),       // the wheelhouse's front windows
            ((-10.5, 1.2), (0, 1), 5.37),       // its port windows
            ((-7.0, 3.1), (0, -1), 4.08),       // the coaming's top, along it over the hold's drop
            ((3.0, 2.0), (0, 1), 1.57),         // the hold's port side
            ((5.0, 0.0), (1, 0), 1.57),         // its forward bulkhead
            ((-4.0, -2.0), (0, -1), 1.57),      // its starboard side aft of the breach
        ]
        for (k, c) in tries.enumerated() {
            var b = Body(x: c.from.0, y: c.from.1, world: w)
            b.position.z = c.floor
            b.heading = atan2(c.towards.0, c.towards.1)
            var lowest = b.position.z
            for _ in 0..<(60 * 5) {
                b.update(move: SIMD2(c.towards.0, c.towards.1), running: false, faceTravel: true, yaw: 0, dt: 1 / 60, world: w)
                lowest = Swift.min(lowest, b.position.z)
            }
            XCTAssertGreaterThan(lowest, c.floor - 0.35, "try \(k): fell from \(c.floor) to \(lowest) at \(b.position)")
        }
    }

    /// The walk's indoor stretches as the camera follows it: never inside a wall or a floor.
    func testTheCameraStaysOutOfTheSteel() throws {
        let w = try Self.world()
        let route: [(Double, Double)] = [(0, -5.2), (0, -3), (-1.6, 3.1), (-6.8, 3.1), (-7.2, 3.0), (-7.2, 1.9),
                                         (-7.2, -2.7), (-8.1, -2.7), (-12.3, -2.7), (-12.3, -1.3), (-10.4, -0.7)]
        var b = Body(x: 0, y: -8.5, world: w)
        b.heading = 0
        var camera = ChaseCamera(yaw: 0, pitch: -0.25)
        var inside = 0, frames = 0
        for p in route {
            var t = 0
            while hypot(p.0 - b.position.x, p.1 - b.position.y) > 0.25 && t < 60 * 20 {
                let d = SIMD2(p.0 - b.position.x, p.1 - b.position.y)
                b.update(move: d / (d * d).sum().squareRoot(), running: false, faceTravel: true, yaw: camera.yaw, dt: 1 / 60, world: w)
                let behind = ChaseCamera.wrapped(b.heading - camera.yaw)
                camera.look(yaw: Swift.max(-0.03, Swift.min(0.03, behind * 0.05)), pitch: 0)
                let view = camera.update(body: b, world: w, running: false, dt: 1 / 60)
                if !camera.cramped && !camera.clear(view.eye, world: w, clearance: 0.46) { inside += 1 }
                frames += 1
                t += 1
            }
        }
        print("camera through the wreck: \(frames) frames, \(inside) inside")
        XCTAssertEqual(inside, 0)
    }
}
