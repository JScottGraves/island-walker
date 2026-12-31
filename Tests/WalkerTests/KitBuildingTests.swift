import XCTest
import simd
import IslandCore
@testable import Walker

/// The checks every building put together from the building kit (models/kit_building.py) has
/// to pass, whatever its plan: a new kit building only needs its model's name in `buildings`.
/// Each is stood at the origin turned so the world's x and y are Blender's (heading 90°), and
/// walked through with the game's colliders and doors.
final class KitBuildingTests: XCTestCase {
    /// The kit buildings' models.
    static let buildings = ["barracks", "pilot-shack"]
    /// The kit's floor: the slab's top over the ground.
    static let floor = 0.3

    struct Building {
        var name: String
        var model: StructureModel
        var walls: [ColliderBox]
        var doors: Doors
        /// Its walls' outer faces (the WALL_ boxes' extent): in the world (x, y: Blender's) and
        /// in the model's frame (u, v: v is Blender's -Y).
        var lo: SIMD2<Double>, hi: SIMD2<Double>
        var modelLo: SIMD2<Double>, modelHi: SIMD2<Double>

        func outside(_ p: SIMD2<Double>) -> Bool {
            p.x < lo.x || p.x > hi.x || p.y < lo.y || p.y > hi.y
        }
    }

    static func building(_ name: String) throws -> Building {
        let model = try StructureModel.named(name)
        let at = Structure(id: name, kind: name, x: 0, y: 0, heading: 90, elevation: 0, slope: 0, zones: [],
                           properties: ["model": name])
        let walls = model.boxes.filter { $0.kind == .wall }
        XCTAssertFalse(walls.isEmpty, "\(name): no WALL_ boxes")
        let lo = walls.map { SIMD2($0.lo.x, $0.lo.y) }.reduce(SIMD2(repeating: Double.infinity)) { pointwiseMin($0, $1) }
        let hi = walls.map { SIMD2($0.hi.x, $0.hi.y) }.reduce(SIMD2(repeating: -Double.infinity)) { pointwiseMax($0, $1) }
        return Building(name: name, model: model, walls: WalkerWorld.colliders(of: model, at: at).boxes,
                        doors: Doors(WalkerWorld.doors(of: model, at: at)), lo: SIMD2(lo.x, -hi.y), hi: SIMD2(hi.x, -lo.y),
                        modelLo: lo, modelHi: hi)
    }

    /// A doorway's middle and the unit vector square to its wall.
    static func doorway(_ d: SwingingDoor) -> (centre: SIMD2<Double>, normal: SIMD2<Double>) {
        let along = d.direction(0)
        let centre = d.hinge + along * ((d.along.lowerBound + d.along.upperBound) / 2)
        return (centre, SIMD2(-along.y, along.x))
    }

    /// How far p is from the segment a–b.
    static func distance(_ p: SIMD2<Double>, _ a: SIMD2<Double>, _ b: SIMD2<Double>) -> Double {
        let ab = b - a, t = max(0, min(1, simd_dot(p - a, ab) / max(simd_length_squared(ab), 1e-9)))
        return simd_distance(p, a + ab * t)
    }

    func testEachHasDoorsWallsAndRooms() throws {
        for name in Self.buildings {
            let b = try Self.building(name)
            XCTAssertFalse(b.doors.doors.isEmpty, "\(name): no doors")
            let plan = try XCTUnwrap(b.model.plan, "\(name): no rooms")
            XCTAssertFalse(plan.rooms.isEmpty, name)
            XCTAssertEqual(plan.problems, [], name)
            let floors = b.model.boxes.filter { $0.kind == .floor }
            XCTAssertTrue(floors.contains { abs($0.top - Self.floor) < 0.01 }, "\(name): no slab at \(Self.floor)")
        }
    }

    /// Through every doorway and back: an outside door from 2.5 m out to 0.9 m in, a partition's
    /// from one room to the other. The body pushes the door, gets past the doorway and stands
    /// on the floor.
    func testWalksThroughEveryDoor() throws {
        for name in Self.buildings {
            var b = try Self.building(name)
            for (k, d) in b.doors.doors.enumerated() {
                let (c, n) = Self.doorway(d)
                // The way in: the side the building's middle is on.
                let mid = (b.lo + b.hi) / 2
                let inward = simd_dot(mid - c, n) > 0 ? n : -n
                let outer = b.outside(c - inward * 1.5)
                let from = c - inward * (outer ? 2.5 : 0.9), to = c + inward * 0.9
                for (start, end) in [(from, to), (to, from)] {
                    let body = BarracksTests.walk(from: start, to: end, walls: b.walls, doors: &b.doors)
                    let p = SIMD2(body.position.x, body.position.y)
                    XCTAssertGreaterThan(simd_dot(p - c, simd_normalize(end - start)), 0.6,
                                         "\(name) door \(k): stopped at \(body.position) going \(start) → \(end)")
                    if !b.outside(p) {
                        XCTAssertEqual(body.position.z, Self.floor, accuracy: 0.03, "\(name) door \(k): not on the floor at \(body.position)")
                    }
                }
            }
        }
    }

    /// The walls keep the body in: from just inside its first outside door, walking at each wall
    /// it stops inside and never climbs.
    func testTheWallsKeepItIn() throws {
        for name in Self.buildings {
            var b = try Self.building(name)
            let mid = (b.lo + b.hi) / 2
            let door = try XCTUnwrap(b.doors.doors.first { d in
                let (c, n) = Self.doorway(d)
                return b.outside(c + n * 1.5) || b.outside(c - n * 1.5)
            }, "\(name): no outside door")
            let (c, n) = Self.doorway(door)
            let start = c + (simd_dot(mid - c, n) > 0 ? n : -n) * 1.0
            for target in [SIMD2(b.lo.x - 5, start.y), SIMD2(b.hi.x + 5, start.y), SIMD2(start.x + 0.3, b.lo.y - 5),
                           SIMD2(start.x + 0.3, b.hi.y + 5)] {
                let body = BarracksTests.walk(from: start, to: target, walls: b.walls, doors: &b.doors, seconds: 5)
                // (Not out of a doorway it walked through: only the walls it met count.)
                let p = SIMD2(body.position.x, body.position.y)
                if b.outside(p) {
                    // (Its path must have gone through a doorway.)
                    let viaDoor = b.doors.doors.contains { d in Self.distance(Self.doorway(d).centre, start, p) < 0.7 }
                    XCTAssertTrue(viaDoor, "\(name): out towards \(target) at \(body.position)")
                }
                XCTAssertLessThan(body.position.z, 2.0, "\(name): climbed towards \(target): \(body.position)")
            }
        }
    }

    /// Its furniture stands inside the walls: no prop's box reaches into the outer walls.
    func testFurnitureStaysInsideTheWalls() throws {
        for name in Self.buildings {
            let b = try Self.building(name)
            let lo = b.modelLo + 0.2, hi = b.modelHi - 0.2       // (the walls' inner faces, near enough)
            for p in b.model.boxes where p.kind == .solid && p.top > Self.floor + 0.05 {
                // (Only what stands within the walls' extent: not a mast outside.)
                let c = SIMD2((p.lo.x + p.hi.x) / 2, (p.lo.y + p.hi.y) / 2)
                guard c.x > b.modelLo.x, c.x < b.modelHi.x, c.y > b.modelLo.y, c.y < b.modelHi.y else { continue }
                XCTAssertTrue(p.lo.x >= lo.x && p.hi.x <= hi.x && p.lo.y >= lo.y && p.hi.y <= hi.y, "\(name): \(p)")
            }
        }
    }

    /// Its doors, anywhere in their swing, clear of the walls and the furniture (but the jamb
    /// each hangs on, within 10 cm of its hinge).
    func testItsDoorsSwingClearOfEverything() throws {
        for name in Self.buildings {
            let b = try Self.building(name)
            for door in b.doors.doors {
                for k in 0...36 {
                    let a = door.swing.lowerBound + (door.swing.upperBound - door.swing.lowerBound) * Double(k) / 36
                    let dir = door.direction(a), left = SIMD2(-dir.y, dir.x)
                    for i in 0...20 {
                        let along = 0.1 + (door.along.upperBound - 0.11) * Double(i) / 20
                        for c in [door.across.lowerBound + 0.005, door.across.upperBound - 0.005] {
                            let p = door.hinge + dir * along + left * c
                            for w in b.walls where w.top > door.bottom + 0.05 && w.bottom < door.top - 0.05 {
                                XCTAssertFalse(w.contains(p.x, p.y), "\(name): at \(Int((a * 180 / .pi).rounded()))° hits a box at \(p)")
                            }
                        }
                    }
                }
            }
        }
    }
}
