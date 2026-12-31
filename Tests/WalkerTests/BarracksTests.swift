import XCTest
import simd
import IslandCore
@testable import Walker

/// The barracks (models/barracks.py, put together from the building kit's parts) as the game
/// builds its colliders: a long block hut on a raised slab, a dormitory and an NCO's room
/// through a partition, three hinged doors (the front, the west end, the partition's) the
/// walker pushes open.
final class BarracksTests: XCTestCase {
    /// Stood at the origin turned so the world's x and y are Blender's (heading 90°: +u east),
    /// its front (Blender's -Y) to the south.
    static let structure = Structure(id: "barracks", kind: "barracks", x: 0, y: 0, heading: 90,
                                     elevation: 0, slope: 0, zones: [], properties: ["model": "barracks"])
    /// The floor's top, and the walls' centre lines (x ±6, y ±3) and the partition's (x 3).
    static let floor = 0.3

    static func parts() throws -> (walls: [ColliderBox], doors: Doors) {
        let model = try StructureModel.named("barracks")
        return (WalkerWorld.colliders(of: model, at: structure).boxes, Doors(WalkerWorld.doors(of: model, at: structure)))
    }

    /// Walks the body from `from` towards `to` for up to `seconds`, pushing the doors each frame.
    static func walk(from: SIMD2<Double>, to: SIMD2<Double>, walls: [ColliderBox], doors: inout Doors,
                     seconds: Double = 10) -> Body {
        var w = WalkerWorld(terrain: { _, _ in 0 }, boxes: walls + doors.boxes)
        var b = Body(x: from.x, y: from.y, world: w)
        let dir = simd_normalize(to - from)
        b.heading = atan2(dir.x, dir.y)
        for _ in 0..<Int(seconds * 60) where simd_dot(to - SIMD2(b.position.x, b.position.y), dir) > 0.05 {
            doors.update(footprint: b.footprint(), feet: b.position.z, dt: 1 / 60)
            w.boxes = walls + doors.boxes
            b.update(move: dir, running: false, faceTravel: true, yaw: 0, dt: 1 / 60, world: w)
        }
        return b
    }

    func testItHasThreeDoorsInItsDoorways() throws {
        let (_, doors) = try Self.parts()
        XCTAssertEqual(doors.doors.count, 3)
        for d in doors.doors {
            // Each leaf fills its steel frame (1.14 by 2.10 m inside), half a centimetre clear
            // each side and at the head, standing on the floor.
            XCTAssertEqual(d.along.upperBound - d.along.lowerBound, 1.13, accuracy: 0.01)
            XCTAssertEqual(d.top, Self.floor + 2.095, accuracy: 0.01)
            XCTAssertEqual(d.bottom, Self.floor, accuracy: 0.03)
        }
        // The front door in the front wall, the west one in the west end, one in the partition.
        let hinges = doors.doors.map(\.hinge)
        XCTAssertTrue(hinges.contains { abs($0.y + 3) < 0.15 && abs($0.x + 1.5) < 0.7 }, "\(hinges)")
        XCTAssertTrue(hinges.contains { abs($0.x + 6) < 0.15 && abs($0.y + 1.5) < 0.7 }, "\(hinges)")
        XCTAssertTrue(hinges.contains { abs($0.x - 3) < 0.15 && abs($0.y + 1.5) < 0.7 }, "\(hinges)")
    }

    /// From the apron, up the front step and in through the front door: the door gives way and
    /// the body ends up on the dormitory's floor; and out again.
    func testWalksInThroughTheFrontDoor() throws {
        var (walls, doors) = try Self.parts()
        let b = Self.walk(from: SIMD2(-1.5, -5.5), to: SIMD2(-1.5, 0.5), walls: walls, doors: &doors)
        XCTAssertGreaterThan(b.position.y, 0.0, "stopped at \(b.position)")
        XCTAssertEqual(b.position.z, Self.floor, accuracy: 0.03, "not on the floor: \(b.position)")
        let out = Self.walk(from: SIMD2(-1.5, 0.5), to: SIMD2(-1.5, -5.5), walls: walls, doors: &doors)
        XCTAssertLessThan(out.position.y, -5.0, "stopped at \(out.position)")
    }

    /// In at the west end's door and on through the partition's into the NCO's room.
    func testWalksThroughTheWestDoorAndIntoTheNCOsRoom() throws {
        var (walls, doors) = try Self.parts()
        let b = Self.walk(from: SIMD2(-8.5, -1.5), to: SIMD2(-4.5, -1.5), walls: walls, doors: &doors)
        XCTAssertGreaterThan(b.position.x, -5.0, "stopped at \(b.position)")
        XCTAssertEqual(b.position.z, Self.floor, accuracy: 0.03, "not on the floor: \(b.position)")
        // Through the partition's door (its frame's inner face at x 3.13) and into the room, up
        // to the desk against the end wall.
        let across = Self.walk(from: SIMD2(1.6, -1.5), to: SIMD2(3.8, -1.5), walls: walls, doors: &doors)
        XCTAssertGreaterThan(across.position.x, 3.6, "stopped at \(across.position)")
        XCTAssertEqual(across.position.z, Self.floor, accuracy: 0.03, "not on the floor: \(across.position)")
    }

    /// The walls keep the body in: walking at each of them from the dormitory's middle aisle,
    /// it stops inside and never gets up onto the roof.
    func testTheWallsKeepItIn() throws {
        var (walls, doors) = try Self.parts()
        for target in [SIMD2(-9.0, 0.2), SIMD2(-3.0, 6.0), SIMD2(1.0, 6.0), SIMD2(-3.6, -6.0)] {
            let b = Self.walk(from: SIMD2(-1.0, 0.2), to: target, walls: walls, doors: &doors, seconds: 5)
            XCTAssertLessThan(abs(b.position.x), 6.0, "out towards \(target): \(b.position)")
            XCTAssertLessThan(abs(b.position.y), 3.0, "out towards \(target): \(b.position)")
            XCTAssertLessThan(b.position.z, 2.0, "climbed towards \(target): \(b.position)")
        }
    }

    /// Its doors, anywhere in their swing, clear of the walls and the furniture (but the jamb
    /// each hangs on, within 10 cm of its hinge).
    func testItsDoorsSwingClearOfEverything() throws {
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
