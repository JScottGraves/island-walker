import XCTest
import simd
import IslandCore
@testable import Walker

/// The pilot shack (models/pilot_shack.py, from the building kit) as the game builds its
/// colliders: a hut 6 by 3 m the walker goes into up its step, pushing its steel door open, and
/// stands in on its floor.
final class PilotShackTests: XCTestCase {
    /// Stood at the origin turned so the world's x and y are Blender's (heading 90°: +u east),
    /// its front (Blender's -Y) to the south.
    static let structure = Structure(id: "pilot-shack", kind: "pilot-shack", x: 0, y: 0, heading: 90,
                                     elevation: 0, slope: 0, zones: [], properties: ["model": "pilot-shack"])

    static func parts() throws -> (walls: [ColliderBox], doors: Doors) {
        let model = try StructureModel.named("pilot-shack")
        return (WalkerWorld.colliders(of: model, at: structure).boxes, Doors(WalkerWorld.doors(of: model, at: structure)))
    }

    func testItsDoorHangsInTheDoorway() throws {
        let (_, doors) = try Self.parts()
        XCTAssertEqual(doors.doors.count, 1)
        let d = try XCTUnwrap(doors.doors.first)
        // In the front wall, hinged on the doorway's frame away from the window, its leaf
        // filling the frame.
        XCTAssertEqual(d.hinge.y, -1.5, accuracy: 0.05)
        XCTAssertEqual(d.hinge.x, 2.065, accuracy: 0.02)
        XCTAssertEqual(d.along.upperBound - d.along.lowerBound, 1.13, accuracy: 0.01)
        XCTAssertEqual(d.top, 0.3 + 2.095, accuracy: 0.01)
        XCTAssertEqual(d.bottom, 0.31, accuracy: 0.01)
    }

    /// From the step, north through the doorway: the door gives way and the body ends up
    /// standing on the floor inside, under the roof.
    func testWalksInPushingTheDoor() throws {
        var (walls, doors) = try Self.parts()
        let before = doors.doors[0].angle
        let b = DoorsTests.walk(from: 1.5, -3.5, to: 0.0, walls: walls, doors: &doors)
        XCTAssertGreaterThan(b.position.y, -0.1, "stopped at \(b.position)")
        XCTAssertEqual(b.position.z, 0.3, accuracy: 0.02, "not on the floor: \(b.position)")
        XCTAssertNotEqual(doors.doors[0].angle, before, accuracy: 0.1)
        // And out again.
        let out = DoorsTests.walk(from: 1.5, 0.0, to: -3.5, walls: walls, doors: &doors)
        XCTAssertLessThan(out.position.y, -3.4, "stopped at \(out.position)")
    }

    /// The walls keep the body in: walking at each of them from the middle of the floor, it
    /// stops inside, and never climbs them.
    func testTheWallsKeepItIn() throws {
        var (walls, doors) = try Self.parts()
        for (tx, ty) in [(-5.0, -0.4), (5.0, -0.4), (-0.8, 4.0)] {
            var w = WalkerWorld(terrain: { _, _ in 0 }, boxes: walls + doors.boxes)
            var b = Body(x: -0.8, y: -0.4, world: w)
            let dir = simd_normalize(SIMD2(tx + 0.8, ty + 0.4))
            b.heading = atan2(dir.x, dir.y)
            for _ in 0..<(4 * 60) {
                doors.update(footprint: b.footprint(), feet: b.position.z, dt: 1 / 60)
                w.boxes = walls + doors.boxes
                b.update(move: dir, running: false, faceTravel: true, yaw: 0, dt: 1 / 60, world: w)
            }
            XCTAssertLessThan(abs(b.position.x), 2.9, "out towards (\(tx), \(ty)): \(b.position)")
            XCTAssertLessThan(abs(b.position.y), 1.4, "out towards (\(tx), \(ty)): \(b.position)")
            XCTAssertEqual(b.position.z, 0.3, accuracy: 0.02, "climbed towards (\(tx), \(ty)): \(b.position)")
        }
    }

    /// Its door, anywhere in its swing, clear of the walls and the furniture (but the jamb it
    /// hangs on, within 10 cm of its hinge).
    func testItsDoorSwingsClearOfEverything() throws {
        let (boxes, doors) = try Self.parts()
        for door in doors.doors {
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
}
