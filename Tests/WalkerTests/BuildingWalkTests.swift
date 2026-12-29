import XCTest
import simd
@testable import Walker

/// Walking about inside a building (docs/models.md: FLOOR_, WALL_ and RAMP_ colliders): up and
/// down a flight of stairs to the floor above, under a floor without being lifted onto it,
/// and kept in by walls of any height that are never climbed.
final class BuildingWalkTests: XCTestCase {
    static let north = SIMD2<Double>(0, 1), east = SIMD2<Double>(1, 0)

    /// A flight of stairs 1.3 m wide rising 3 m over 4.76 m to the north (y 0 to 4.76), up to
    /// a landing (a floor slab 0.25 m thick, its top at 3 m) and the floor round the stairwell.
    static let flight = Ramp(box: ColliderBox(centre: SIMD2(0, 2.38), axis: north, half: SIMD2(2.38, 0.65),
                                              bottom: 0, top: 3), rise: SIMD2(3 / 4.76, 0))
    static let landing = ColliderBox(centre: SIMD2(0, 6.76), axis: north, half: SIMD2(2, 3), bottom: 2.75, top: 3)
    static let world = WalkerWorld(terrain: { _, _ in 0 }, boxes: [landing], ramps: [flight])

    func walk(_ b: inout Body, _ d: SIMD2<Double>, seconds: Double, world: WalkerWorld, each: (Body) -> Void = { _ in }) {
        for _ in 0..<Int(seconds * 60) {
            b.update(move: d, running: false, faceTravel: true, yaw: 0, dt: 1 / 60, world: world)
            each(b)
        }
    }

    func testTheRampRisesAlongItsAxis() {
        let r = Self.flight
        XCTAssertEqual(r.surface(0, 0), 0, accuracy: 1e-9)
        XCTAssertEqual(r.surface(0, 4.76), 3, accuracy: 1e-9)
        XCTAssertEqual(r.surface(0.3, 2.38), 1.5, accuracy: 1e-9)
        // Turned half round, it rises the other way.
        let back = Ramp(box: ColliderBox(centre: r.box.centre, axis: -Self.north, half: r.box.half, bottom: 0, top: 3),
                        rise: r.rise)
        XCTAssertEqual(back.surface(0, 0), 3, accuracy: 1e-9)
        XCTAssertEqual(back.surface(0, 4.76), 0, accuracy: 1e-9)
    }

    /// Up the stairs onto the landing, and back down to the ground floor: never in the air
    /// for long, never blocked on the way.
    func testWalksUpTheStairsToTheFloorAboveAndDownAgain() {
        let w = Self.world
        var b = Body(x: 0, y: -1.5, world: w)
        b.heading = 0
        var highest = 0.0
        walk(&b, Self.north, seconds: 5, world: w) { highest = Swift.max(highest, $0.position.z) }
        XCTAssertEqual(b.position.z, 3, accuracy: 0.01, "on the landing")
        XCTAssertGreaterThan(b.position.y, 5.5)
        XCTAssertLessThan(highest, 3.05)
        walk(&b, -Self.north, seconds: 6, world: w)
        XCTAssertEqual(b.position.z, 0, accuracy: 0.01, "back on the ground floor")
        XCTAssertLessThan(b.position.y, -1)
    }

    /// On the ground floor under the landing: the floor overhead never lifts the body.
    func testUnderTheFloorAboveItStaysOnTheGround() {
        let w = Self.world
        var b = Body(x: 4, y: 6.76, world: w)
        XCTAssertEqual(b.position.z, 0, accuracy: 1e-9)
        b.heading = -.pi / 2
        var highest = 0.0
        walk(&b, -Self.east, seconds: 5, world: w) { highest = Swift.max(highest, $0.position.z) }
        XCTAssertLessThan(b.position.x, -2.5, "walked right across under it")
        XCTAssertLessThan(highest, 0.01)
    }

    /// Beside the stairs' upper end on the ground floor: fended off the flight's side, not
    /// lifted onto it or into it.
    func testTheFlightsHighSideIsAWall() {
        let w = Self.world
        var b = Body(x: 3, y: 4, world: w)
        b.heading = -.pi / 2
        walk(&b, -Self.east, seconds: 3, world: w)
        XCTAssertEqual(b.position.z, 0, accuracy: 0.01)
        XCTAssertGreaterThan(b.position.x, 0.65 + Body.radius - 0.02, "kept off the flight's side")
    }

    /// A wall stops it at any height: a knee-high one too, which a box that low wouldn't.
    /// And one it could reach the top of is never climbed.
    func testWallsKeepItOutAndAreNeverClimbed() {
        for top in [0.5, 2.0] {
            let wall = ColliderBox(centre: SIMD2(0, 2), axis: Self.east, half: SIMD2(3, 0.1), bottom: -0.2, top: top, wall: true)
            let w = WalkerWorld(terrain: { _, _ in 0 }, boxes: [wall])
            var b = Body(x: 0, y: 0, world: w)
            b.heading = 0
            var climbed = false, hopped = false
            walk(&b, Self.north, seconds: 4, world: w) {
                climbed = climbed || $0.climb != nil
                hopped = hopped || $0.hop != nil
            }
            XCTAssertFalse(climbed, "\(top) m")
            XCTAssertFalse(hopped, "\(top) m")
            XCTAssertLessThan(b.position.y, 2 - 0.1, "\(top) m: kept on its near side")
            XCTAssertEqual(b.position.z, 0, accuracy: 0.01)
        }
        // As a plain collider, the 2 m box is climbed.
        let box = ColliderBox(centre: SIMD2(0, 3), axis: Self.east, half: SIMD2(3, 1), bottom: -0.2, top: 2)
        let w = WalkerWorld(terrain: { _, _ in 0 }, boxes: [box])
        var b = Body(x: 0, y: 0, world: w)
        b.heading = 0
        var climbed = false
        walk(&b, Self.north, seconds: 4, world: w) { climbed = climbed || $0.climb != nil }
        XCTAssertTrue(climbed)
    }
}
