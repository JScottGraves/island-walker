import XCTest
import simd
import IslandCore
@testable import Walker

/// Hinged doors (Doors): the body pushes them open by walking into them, they stay where left,
/// and a door at its stop is a wall. The control tower's doors (models/control_tower.py).
final class DoorsTests: XCTestCase {
    /// A door in a wall along x at y = 0 (a 1.2 m gap from x = 0 to 1.2), hinged at x = 0.09,
    /// its leaf 1.04 m long, swinging `swing` (radians) from shut.
    static func doorway(swing: ClosedRange<Double> = -Double.pi / 2...Double.pi / 2, angle: Double = 0)
        -> (walls: [ColliderBox], doors: Doors) {
        let wall = { (x0: Double, x1: Double) in
            ColliderBox(centre: SIMD2((x0 + x1) / 2, 0), axis: SIMD2(1, 0), half: SIMD2((x1 - x0) / 2, 0.125),
                        bottom: 0, top: 3, wall: true)
        }
        let door = SwingingDoor(hinge: SIMD2(0.09, 0), shut: 0, along: 0...1.04, across: -0.0225...0.0225,
                                bottom: 0.01, top: 2.04, swing: swing, angle: angle)
        return ([wall(-5, 0), wall(1.2, 6)], Doors([door]))
    }

    /// Walks the body from (x, y) towards (x, ty), pushing the doors each frame first.
    static func walk(from x: Double, _ y: Double, to ty: Double, walls: [ColliderBox], doors: inout Doors,
                     seconds: Double = 8) -> Body {
        var w = WalkerWorld(terrain: { _, _ in 0 }, boxes: walls + doors.boxes)
        var b = Body(x: x, y: y, world: w)
        b.heading = ty > y ? 0 : .pi
        let dir = SIMD2(0.0, ty > y ? 1.0 : -1.0)
        for _ in 0..<Int(seconds * 60) where (ty - b.position.y) * dir.y > 0.05 {
            doors.update(footprint: b.footprint(), feet: b.position.z, dt: 1 / 60)
            w.boxes = walls + doors.boxes
            b.update(move: dir, running: false, faceTravel: true, yaw: 0, dt: 1 / 60, world: w)
        }
        return b
    }

    func testWalkingIntoAShutDoorPushesItOpen() {
        var (walls, doors) = Self.doorway()
        let b = Self.walk(from: 0.65, -3, to: 3, walls: walls, doors: &doors)
        XCTAssertGreaterThan(b.position.y, 2.9, "stopped at \(b.position)")
        // Walking north (+y), the leaf turned counter-clockwise, away from the body.
        XCTAssertGreaterThan(doors.doors[0].angle, 1.0)
        XCTAssertLessThanOrEqual(doors.doors[0].angle, Double.pi / 2 + 1e-9)
        // And back the other way: through the gap it left, the leaf flat by the jamb, untouched.
        let back = Self.walk(from: 0.65, 3, to: -3, walls: walls, doors: &doors)
        XCTAssertLessThan(back.position.y, -2.9, "stopped at \(back.position)")
        XCTAssertGreaterThan(doors.doors[0].angle, 1.0)
        // Shut again by hand, it swings the other way for a body coming from the north.
        doors.doors[0].angle = 0
        let south = Self.walk(from: 0.65, 3, to: -3, walls: walls, doors: &doors)
        XCTAssertLessThan(south.position.y, -2.9, "stopped at \(south.position)")
        XCTAssertLessThan(doors.doors[0].angle, -1.0)
    }

    func testADoorStaysWhereItIsLeft() {
        var (walls, doors) = Self.doorway()
        _ = Self.walk(from: 0.65, -3, to: 3, walls: walls, doors: &doors)
        let left = doors.doors[0].angle
        for _ in 0..<600 { doors.update(footprint: [SIMD2(10, 10)], feet: 0, dt: 1 / 60) }
        XCTAssertEqual(doors.doors[0].angle, left, accuracy: 0.05)
        XCTAssertEqual(doors.doors[0].rate, 0)
    }

    func testADoorAtItsStopIsAWall() {
        // It only swings away from the south side (counter-clockwise), and already stands shut
        // against its stop on the north: walking south into it, the body stops.
        var (walls, doors) = Self.doorway(swing: 0...Double.pi / 2)
        let b = Self.walk(from: 0.65, 3, to: -3, walls: walls, doors: &doors, seconds: 4)
        XCTAssertGreaterThan(b.position.y, 0.3, "went through to \(b.position)")
        XCTAssertEqual(doors.doors[0].angle, 0, accuracy: 1e-9)
    }

    func testBrushingPastTheHingeLeavesItAlone() {
        // Along the wall's face past the hinge end, a body's width off it: nothing moves.
        var doors = Self.doorway(angle: 0.3).doors
        for k in 0..<120 {
            let x = -1.5 + Double(k) * 0.01
            doors.update(footprint: [SIMD2(x, -0.55)], feet: 0, dt: 1 / 60)
        }
        XCTAssertEqual(doors.doors[0].angle, 0.3, accuracy: 1e-9)
    }

    // ---- The control tower ----

    func testTheTowerHasSevenDoors() throws {
        let model = try StructureModel.named("control-tower")
        XCTAssertEqual(model.doors.count, 7)
        let doors = WalkerWorld.doors(of: model, at: ControlTowerTests.structure)
        for d in doors {
            XCTAssertEqual(d.along.upperBound - d.along.lowerBound, 1.04, accuracy: 0.03)
            XCTAssertEqual(d.top - d.bottom, 2.02, accuracy: 0.02)
            XCTAssertEqual(d.swing.lowerBound, -Double.pi / 2, accuracy: 1e-6)
        }
        // The front door: hinged on the west jamb, left 70° open into the office.
        let front = try XCTUnwrap(zip(model.doors, doors).first { $0.0.name == "DOOR_front" }?.1)
        XCTAssertEqual(front.hinge.x, -2.11, accuracy: 0.005)
        XCTAssertEqual(front.hinge.y, -3.875, accuracy: 0.005)
        XCTAssertEqual(front.angle, 70 * Double.pi / 180, accuracy: 1e-6)
        // The bake sees the doorways open.
        XCTAssertLessThan(model.meshWithoutDoors.indices.count, model.mesh.indices.count)
    }

    /// Every door, anywhere in its swing, clear of the walls and the furniture (but the jambs
    /// it hangs on, within 10 cm of its hinge).
    func testTheTowersDoorsSwingClearOfEverything() throws {
        let model = try StructureModel.named("control-tower")
        let s = ControlTowerTests.structure
        let boxes = WalkerWorld.colliders(of: model, at: s).boxes
        for (d, door) in zip(model.doors, WalkerWorld.doors(of: model, at: s)) {
            for k in 0...36 {
                let a = door.swing.lowerBound + (door.swing.upperBound - door.swing.lowerBound) * Double(k) / 36
                let dir = door.direction(a), left = SIMD2(-dir.y, dir.x)
                for i in 0...20 {
                    let along = 0.1 + (door.along.upperBound - 0.11) * Double(i) / 20
                    for c in [door.across.lowerBound + 0.005, door.across.upperBound - 0.005] {
                        let p = door.hinge + dir * along + left * c
                        for b in boxes where b.top > door.bottom + 0.05 && b.bottom < door.top - 0.05 {
                            XCTAssertFalse(b.contains(p.x, p.y),
                                           "\(d.name) at \(Int((a * 180 / .pi).rounded()))° hits a box at \(p)")
                        }
                    }
                }
            }
        }
    }

    /// Each leaf's faces are flat: its broad faces (the steel sheet each side, not the handle
    /// or the hinge knuckles) lie in one plane each and are shaded flat, so the light doesn't
    /// ripple across them.
    func testTheTowersDoorLeavesAreFlat() throws {
        let model = try StructureModel.named("control-tower")
        let m = model.mesh
        for d in model.doors {
            // Roughly, the leaf's thin axis is across the line from the hinge to its middle
            // (the handle and knuckles pull that a little askew).
            var mean = SIMD2<Double>(0, 0)
            for i in d.vertices { mean += SIMD2(Double(m.vertices[i].position.x), Double(m.vertices[i].position.y)) }
            mean = mean / Double(d.vertices.count) - d.hinge
            let along = simd_normalize(mean)
            var across = SIMD2(-along.y, along.x)
            // Its broad faces: big triangles facing about that way.
            var broad: [(v: [BuildingMesh.Vertex], p: [SIMD3<Double>], n: SIMD3<Double>, area: Double)] = []
            for t in stride(from: 0, to: m.indices.count - 2, by: 3) where d.vertices.contains(Int(m.indices[t])) {
                let v = (0..<3).map { m.vertices[Int(m.indices[t + $0])] }
                let p = v.map { SIMD3<Double>(Double($0.position.x), Double($0.position.y), Double($0.position.z)) }
                let c = simd_cross(p[1] - p[0], p[2] - p[0])
                let area = simd_length(c) / 2
                guard area > 0.005 else { continue }
                let n = c / (2 * area)
                if abs(n.x * across.x + n.y * across.y) > 0.9 { broad.append((v, p, n, area)) }
            }
            // Exactly, the thin axis is the way those faces face.
            var sum = SIMD2<Double>(0, 0)
            for f in broad { sum += SIMD2(f.n.x, f.n.y) * f.area * (f.n.x * across.x + f.n.y * across.y > 0 ? 1 : -1) }
            across = simd_normalize(sum)
            var sides: [[Double]] = [[], []]
            var bent = 0
            let faces = broad.count
            for f in broad {
                let facing = f.n.x * across.x + f.n.y * across.y
                for q in f.p { sides[facing > 0 ? 0 : 1].append((q.x - d.hinge.x) * across.x + (q.y - d.hinge.y) * across.y) }
                for x in f.v where abs(Double(x.normal.x) * across.x + Double(x.normal.y) * across.y) < 0.995 { bent += 1 }
            }
            XCTAssertGreaterThan(faces, 4, "\(d.name): no broad faces")
            for s in sides where !s.isEmpty {
                XCTAssertLessThan(s.max()! - s.min()!, 0.0015, "\(d.name): a face \(Int(((s.max()! - s.min()!) * 1000).rounded())) mm out of flat")
            }
            XCTAssertEqual(bent, 0, "\(d.name): \(bent) corners of its broad faces shaded askew")
        }
    }

    /// In through the front door shut, up the tower to the cab with every door shut, pushing
    /// them open on the way.
    func testWalksUpTheTowerThroughItsDoorsShut() throws {
        let model = try StructureModel.named("control-tower")
        let s = ControlTowerTests.structure
        let found = WalkerWorld.colliders(of: model, at: s)
        var doors = Doors(WalkerWorld.doors(of: model, at: s))
        for i in doors.doors.indices { doors.doors[i].angle = 0 }
        var w = WalkerWorld(terrain: { _, _ in 0 }, boxes: found.boxes + doors.boxes, ramps: found.ramps)
        let route: [(x: Double, y: Double)] = [(-1.6, -3.0), (0.4, -3.05), (1.8, -3.05), (3.1, -3.05), (3.1, 3.05),
                                               (1.8, 3.05), (0.4, 3.05), (1.8, 3.05), (1.8, -3.05), (0.4, -3.05),
                                               (1.8, -3.05), (3.1, -3.05), (3.1, 3.05), (0.0, 2.0), (-3.0, 0.0), (-4.6, 0.0)]
        var b = Body(x: -1.6, y: -7, world: w)
        b.heading = 0
        for (k, p) in route.enumerated() {
            var t = 0
            while hypot(p.x - b.position.x, p.y - b.position.y) > 0.25 && t < 60 * 20 {
                doors.update(footprint: b.footprint(), feet: b.position.z, dt: 1 / 60)
                w.boxes = found.boxes + doors.boxes
                let d = SIMD2(p.x - b.position.x, p.y - b.position.y)
                b.update(move: d / (d * d).sum().squareRoot(), running: false, faceTravel: true, yaw: 0, dt: 1 / 60, world: w)
                t += 1
            }
            XCTAssertLessThan(hypot(p.x - b.position.x, p.y - b.position.y), 0.3,
                              "waypoint \(k) (\(p.x), \(p.y)) not reached: at \(b.position)")
            if hypot(p.x - b.position.x, p.y - b.position.y) > 0.3 { return }
        }
        // The front, landing and catwalk doors were pushed open.
        for (d, door) in zip(model.doors, doors.doors) where ["DOOR_front", "DOOR_landing0", "DOOR_landing1", "DOOR_landing2", "DOOR_catwalk"].contains(d.name) {
            XCTAssertGreaterThan(abs(door.angle), 0.6, d.name)
        }
    }
}
