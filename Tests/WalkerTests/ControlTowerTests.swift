import XCTest
import simd
import IslandCore
@testable import Walker

/// The airfield's control tower (models/control_tower.py) as the game builds its colliders:
/// in at the front door, up the stairwell's three flights floor by floor to the cab, and out
/// onto the catwalk; never falling through a floor, never out of a window.
final class ControlTowerTests: XCTestCase {
    /// Stood at the origin turned so the world's x and y are Blender's (heading 90°: +u east).
    static let structure = Structure(id: "control-tower", kind: "control-tower", x: 0, y: 0, heading: 90,
                                     elevation: 0, slope: 0, zones: [], properties: ["model": "control-tower"])

    static func world() throws -> WalkerWorld {
        let model = try StructureModel.named("control-tower")
        let found = WalkerWorld.colliders(of: model, at: structure)
        return WalkerWorld(terrain: { _, _ in 0 }, boxes: found.boxes, ramps: found.ramps)
    }

    func testItsCollidersAreFloorsWallsAndRamps() throws {
        let model = try StructureModel.named("control-tower")
        let ramps = model.boxes.filter { $0.kind == .ramp }
        XCTAssertEqual(ramps.count, 3)
        for r in ramps {
            // 3 m over 4.76 m: rise 0.63 a metre, along the tower's axis (Blender's y).
            XCTAssertEqual(abs(r.rise.y), 3 / 4.76, accuracy: 0.01)
            XCTAssertEqual(r.rise.x, 0)
            XCTAssertEqual(r.top - r.bottom, 3, accuracy: 0.01)
        }
        XCTAssertGreaterThan(model.boxes.filter { $0.kind == .floor }.count, 8)
        XCTAssertGreaterThan(model.boxes.filter { $0.kind == .wall }.count, 20)
        // Floors keep their boxes: none raised to the roof by what stands on them.
        for f in model.boxes where f.kind == .floor { XCTAssertLessThan(f.top - f.bottom, 0.6) }
    }

    /// Steered from waypoint to waypoint (Blender's x, y; the floor it should be on there).
    func testWalksInAndUpEveryFloorToTheCatwalk() throws {
        let w = try Self.world()
        let route: [(x: Double, y: Double, floor: Double?)] = [
            (-1.6, -3.0, 0.15),     // in at the front door, the front office
            (0.4, -3.05, 0.15),
            (1.8, -3.05, 0.15),     // through the stairwell's door onto the front landing
            (3.1, -3.05, 0.15),
            (3.1, 3.05, 3.15),      // up flight one to the first floor's back landing
            (1.8, 3.05, 3.15),
            (1.8, -3.05, 6.15),     // up flight two to the second floor's front landing
            (3.1, -3.05, 6.15),
            (3.1, 3.05, 9.15),      // up flight three into the cab
            (0.0, 2.0, 9.15),
            (-3.0, 0.0, 9.15),
            (-4.6, 0.0, 9.15),      // out of its west door onto the catwalk
            (-4.6, -4.6, 9.15),
            (4.6, -4.6, 9.15),
        ]
        var b = Body(x: -1.6, y: -7, world: w)
        b.heading = 0
        var lowestDrop = 0.0, last = b.position.z
        for (k, p) in route.enumerated() {
            var t = 0
            while hypot(p.x - b.position.x, p.y - b.position.y) > 0.25 && t < 60 * 20 {
                let d = SIMD2(p.x - b.position.x, p.y - b.position.y)
                b.update(move: d / (d * d).sum().squareRoot(), running: false, faceTravel: true, yaw: 0, dt: 1 / 60, world: w)
                lowestDrop = Swift.min(lowestDrop, b.position.z - last)
                last = b.position.z
                t += 1
            }
            XCTAssertLessThan(hypot(p.x - b.position.x, p.y - b.position.y), 0.3,
                              "waypoint \(k) (\(p.x), \(p.y)) not reached: at \(b.position)")
            if let f = p.floor { XCTAssertEqual(b.position.z, f, accuracy: 0.05, "waypoint \(k)") }
            if hypot(p.x - b.position.x, p.y - b.position.y) > 0.3 { return }
        }
        // Never dropped through anything on the way.
        XCTAssertGreaterThan(lowestDrop, -0.2)
    }

    /// Pushed at the railings, the cab's windows and the stairwell's holes from every floor:
    /// it stays on the floor it is on.
    func testRailingsAndWindowsKeepItIn() throws {
        let w = try Self.world()
        let tries: [(from: (Double, Double), towards: (Double, Double), floor: Double)] = [
            ((3.1, -3.0), (0, 1), 3.15),       // first floor, over flight one's foot: the railing
            ((1.8, 3.1), (0, -1), 6.15),       // second floor, behind flight two: the railing
            ((3.1, -3.1), (0, 1), 9.15),       // the cab, over flight three's foot
            ((0, -2.5), (0, -1), 9.15),        // the cab's front windows (over the console)
            ((-2, 2), (1, 0), 9.15),           // the cab, west of the stair opening: the spine's parapet
            ((-4.6, 2), (-1, 0), 9.15),        // the catwalk's railing
            ((0, 4.6), (0, 1), 9.15),
            ((-2.0, 2.0), (0, 1), 3.15),       // a first-floor window
        ]
        for (k, c) in tries.enumerated() {
            var b = Body(x: c.from.0, y: c.from.1, world: w)
            b.position.z = c.floor
            b.heading = atan2(c.towards.0, c.towards.1)
            var lowest = b.position.z
            for _ in 0..<(60 * 5) {
                b.update(move: SIMD2(c.towards.0, c.towards.1), running: true, faceTravel: true, yaw: 0, dt: 1 / 60, world: w)
                lowest = Swift.min(lowest, b.position.z)
            }
            XCTAssertGreaterThan(lowest, c.floor - 0.05, "try \(k): fell from \(c.from) at \(b.position)")
        }
    }
}
