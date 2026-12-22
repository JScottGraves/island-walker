import XCTest
@testable import Walker

/// The third-person body's controller on made-up ground: speeds, slopes, steps, hops, drops,
/// walls, trunks and the sea.
final class BodyTests: XCTestCase {
    static let flat = WalkerWorld(terrain: { _, _ in 0 })

    /// Holds `move` (world direction) for `seconds` at 120 Hz.
    func walk(_ body: inout Body, _ world: WalkerWorld, move: SIMD2<Double>, running: Bool = false,
              seconds: Double, faceTravel: Bool = true) {
        for _ in 0..<Int(seconds * 120) {
            body.update(move: move, running: running, faceTravel: faceTravel, yaw: 0, dt: 1.0 / 120, world: world)
        }
    }

    /// Ground rising east of x = 0 at `degrees`.
    func ramp(_ degrees: Double) -> WalkerWorld {
        let slope = tan(degrees * .pi / 180)
        return WalkerWorld(terrain: { x, _ in Swift.max(0, x) * slope })
    }

    func testWalksAndRunsAtTheirSpeeds() {
        var b = Body(x: 0, y: 0, world: Self.flat)
        walk(&b, Self.flat, move: SIMD2(0, 1), seconds: 2)
        XCTAssertEqual(b.speed, Body.walkSpeed, accuracy: 0.01)
        XCTAssertEqual(b.position.y, 2 * Body.walkSpeed, accuracy: 0.3)
        walk(&b, Self.flat, move: SIMD2(0, 1), running: true, seconds: 2)
        XCTAssertEqual(b.speed, Body.runSpeed, accuracy: 0.01)
        XCTAssertEqual(b.state, .walking)
        // It eases to a stop rather than halting dead.
        walk(&b, Self.flat, move: .zero, seconds: 0.1)
        XCTAssertGreaterThan(b.speed, 0.5)
        walk(&b, Self.flat, move: .zero, seconds: 1)
        XCTAssertEqual(b.speed, 0, accuracy: 1e-9)
    }

    func testTurnsTowardsItsTravelSmoothly() {
        var b = Body(x: 0, y: 0, world: Self.flat)
        b.heading = 0
        walk(&b, Self.flat, move: SIMD2(1, 0), seconds: 0.05)
        XCTAssertGreaterThan(b.heading, 0.05)
        XCTAssertLessThan(b.heading, .pi / 2 - 0.05)
        walk(&b, Self.flat, move: SIMD2(1, 0), seconds: 1)
        XCTAssertEqual(b.heading, .pi / 2, accuracy: 0.01)
    }

    func testFirstPersonFacesTheMouseAndStrafes() {
        var b = Body(x: 0, y: 0, world: Self.flat)
        for _ in 0..<120 {
            b.update(move: SIMD2(1, 0), running: false, faceTravel: false, yaw: 0.3, dt: 1.0 / 120, world: Self.flat)
        }
        XCTAssertEqual(b.heading, 0.3, accuracy: 1e-9)
        XCTAssertGreaterThan(b.position.x, 1)
    }

    func testClimbsA40DegreeSlopeAtFullSpeed() {
        let world = ramp(40)
        var b = Body(x: 1, y: 0, world: world)
        walk(&b, world, move: SIMD2(1, 0), seconds: 2)
        XCTAssertEqual(b.state, .walking)
        XCTAssertEqual(b.position.x, 1 + 2 * Body.walkSpeed, accuracy: 0.3)
        XCTAssertEqual(b.position.z, world.terrain(b.position.x, 0), accuracy: 0.05)
    }

    /// Scrambling slows with the slope: half the walk at 40°, under a third at 55°.
    func testScramblesUpA50DegreeSlopeSlowly() {
        let world = ramp(50)
        var b = Body(x: 1, y: 0, world: world)
        walk(&b, world, move: SIMD2(1, 0), seconds: 2)
        XCTAssertEqual(b.state, .scrambling)
        XCTAssertLessThan(b.speed, Body.walkSpeed * 0.45)
        XCTAssertGreaterThan(b.speed, Body.walkSpeed * 0.3)
        XCTAssertGreaterThan(b.position.x, 1.5)
        XCTAssertEqual(b.position.z, world.terrain(b.position.x, 0), accuracy: 0.05)
    }

    /// Steeper than 55° it can't climb: it stops at the foot, however it comes at it.
    func testCantClimbA60DegreeSlope() {
        let world = ramp(60)
        for move in [SIMD2(1.0, 0), SIMD2(1, 1) / 2.0.squareRoot()] {
            var b = Body(x: -3, y: 0, world: world)
            walk(&b, world, move: move, running: true, seconds: 4)
            // Coming at it on a slant it slides along its foot, a little way up it.
            XCTAssertLessThan(b.position.z, move.y == 0 ? 0.4 : 0.6, "moving \(move)")
            XCTAssertNotEqual(b.state, .sliding)
        }
    }

    /// Nor up a face that steep built of steps it could step or hop one at a time.
    func testStepsAndHopsDontClimbASteepFace() {
        for (rise, degrees) in [(0.35, 65.0), (0.6, 62.0), (0.9, 65.0)] {
            let tread = rise / tan(degrees * .pi / 180)
            let world = WalkerWorld(terrain: { x, _ in x > 0 ? (x / tread).rounded(.up) * rise : 0 })
            var b = Body(x: -3, y: 0, world: world)
            walk(&b, world, move: SIMD2(1, 0), seconds: 6)
            XCTAssertLessThan(b.position.z, rise + 0.01, "\(rise) m steps at \(degrees)°")
        }
    }

    /// Nor down one: it stops at the top.
    func testStopsAtTheTopOfA60DegreeSlope() {
        let k = tan(60 * Double.pi / 180)
        let world = WalkerWorld(terrain: { x, _ in -Swift.max(0, x) * k })
        var b = Body(x: -3, y: 0, world: world)
        walk(&b, world, move: SIMD2(1, 0), running: true, seconds: 3)
        XCTAssertGreaterThan(b.position.z, -0.4)
        XCTAssertNotEqual(b.state, .sliding)
    }

    /// Put on ground too steep to stand on, it slides back down, facing up it, no faster
    /// than `slideSpeed`, and gets up at the bottom; it doesn't flicker in and out of sliding.
    func testSlidesBackDownGroundTooSteepToStandOn() {
        let k = tan(62 * Double.pi / 180)
        let world = WalkerWorld(terrain: { x, _ in Swift.max(0, x) * k })
        var b = Body(x: 6, y: 0, world: world)
        b.heading = .pi / 2
        var states: [Body.State] = [], fastest = 0.0
        for _ in 0..<(8 * 120) {
            b.update(move: SIMD2(1, 0), running: false, faceTravel: true, yaw: 0, dt: 1.0 / 120, world: world)
            if states.last != b.state { states.append(b.state) }
            fastest = Swift.max(fastest, b.speed)
            if b.state == .sliding { XCTAssertEqual(b.heading, .pi / 2, accuracy: 0.3) }
        }
        XCTAssertEqual(states.first, .sliding)
        XCTAssertEqual(states.filter { $0 == .sliding }.count, 1, "\(states)")
        XCTAssertLessThanOrEqual(fastest, Body.slideSpeed + 1e-6)
        XCTAssertGreaterThan(fastest, 1)
        XCTAssertLessThan(b.position.x, 0.5)
        XCTAssertNotEqual(b.state, .sliding)
    }

    /// Between the steepest it climbs and the steepest it stands on, it stands.
    func testStandsOnA57DegreeSlope() {
        let world = ramp(57)
        var b = Body(x: 5, y: 0, world: world)
        walk(&b, world, move: .zero, seconds: 2)
        XCTAssertEqual(b.position.x, 5, accuracy: 0.01)
        XCTAssertNotEqual(b.state, .sliding)
        // It can't go on up, but can come down.
        walk(&b, world, move: SIMD2(1, 0), seconds: 2)
        XCTAssertLessThan(b.position.x, 5.1)
        walk(&b, world, move: SIMD2(-1, 0), seconds: 2)
        XCTAssertLessThan(b.position.x, 4.5)
    }

    func testA75DegreeSlopeBlocksWithoutJitter() {
        let world = ramp(75)
        var b = Body(x: -3, y: 0, world: world)
        walk(&b, world, move: SIMD2(1, 0), seconds: 4)
        XCTAssertLessThan(b.position.x, 0)
        XCTAssertLessThan(b.position.z, 0.3)
        // Held against it, it stays put.
        let x = b.position.x
        walk(&b, world, move: SIMD2(1, 0), seconds: 1)
        XCTAssertEqual(b.position.x, x, accuracy: 1e-6)
        // Walking diagonally into it, it slides along its foot.
        walk(&b, world, move: SIMD2(1, 1) / 2.0.squareRoot(), seconds: 2)
        XCTAssertGreaterThan(b.position.y, 1)
        XCTAssertLessThan(b.position.x, 0)
    }

    /// Flat ground with a rise of `height` east of x = 0.
    func ledge(_ height: Double) -> WalkerWorld {
        WalkerWorld(terrain: { x, _ in x > 0 ? height : 0 })
    }

    func testStepsUpA30CentimetreStepWithoutAHop() {
        let world = ledge(0.3)
        var b = Body(x: -2, y: 0, world: world)
        var hopped = false
        for _ in 0..<(3 * 120) {
            b.update(move: SIMD2(1, 0), running: false, faceTravel: true, yaw: 0, dt: 1.0 / 120, world: world)
            hopped = hopped || b.state == .hopping
        }
        XCTAssertFalse(hopped)
        XCTAssertGreaterThan(b.position.x, 1)
        XCTAssertEqual(b.position.z, 0.3, accuracy: 1e-6)
    }

    func testHopsUpAn80CentimetreLedge() {
        let world = ledge(0.8)
        var b = Body(x: -2, y: 0, world: world)
        var hopped = false, longest = 0.0, hopTime = 0.0
        for _ in 0..<(3 * 120) {
            b.update(move: SIMD2(1, 0), running: false, faceTravel: true, yaw: 0, dt: 1.0 / 120, world: world)
            if b.state == .hopping { hopped = true; hopTime += 1.0 / 120 } else { longest = Swift.max(longest, hopTime) }
            // Never inside the ledge.
            if b.position.x > 0.05 { XCTAssertGreaterThan(b.position.z, 0.1) }
        }
        XCTAssertTrue(hopped)
        // The flight (0.4–0.6 s) after a crouch of up to 0.16 s.
        XCTAssertGreaterThanOrEqual(longest, 0.39)
        XCTAssertLessThanOrEqual(longest, 0.61 + 0.16)
        XCTAssertGreaterThan(b.position.x, 1)
        XCTAssertEqual(b.position.z, 0.8, accuracy: 1e-6)
    }

    func testA150CentimetreLedgeBlocks() {
        let world = ledge(1.5)
        var b = Body(x: -2, y: 0, world: world)
        walk(&b, world, move: SIMD2(1, 0), seconds: 3)
        XCTAssertLessThan(b.position.x, 0)
        XCTAssertEqual(b.position.z, 0, accuracy: 1e-6)
    }

    /// Flat ground at 0 west of x = 0 dropping `depth` east of it.
    func drop(_ depth: Double) -> WalkerWorld {
        WalkerWorld(terrain: { x, _ in x > 0 ? -depth : 0 })
    }

    func testStopsAtTheEdgeOfA150CentimetreDrop() {
        let world = drop(1.5)
        var b = Body(x: -2, y: 0, world: world)
        walk(&b, world, move: SIMD2(1, 0), running: true, seconds: 3)
        XCTAssertLessThan(b.position.x, 0)
        XCTAssertGreaterThan(b.position.x, -1)
        XCTAssertEqual(b.position.z, 0, accuracy: 1e-6)
        XCTAssertEqual(b.state, .walking)
    }

    func testHopsDownAn80CentimetreDrop() {
        let world = drop(0.8)
        var b = Body(x: -2, y: 0, world: world)
        var hopped = false
        for _ in 0..<(3 * 120) {
            b.update(move: SIMD2(1, 0), running: false, faceTravel: true, yaw: 0, dt: 1.0 / 120, world: world)
            hopped = hopped || b.state == .hopping
        }
        XCTAssertTrue(hopped)
        XCTAssertGreaterThan(b.position.x, 1)
        XCTAssertEqual(b.position.z, -0.8, accuracy: 1e-6)
    }

    func testHopsAcrossAGap() {
        // A trench 0.7 m wide and 3 m deep.
        let world = WalkerWorld(terrain: { x, _ in x > 0 && x < 0.7 ? -3 : 0 })
        var b = Body(x: -2, y: 0, world: world)
        var lowest = 0.0
        for _ in 0..<(3 * 120) {
            b.update(move: SIMD2(1, 0), running: false, faceTravel: true, yaw: 0, dt: 1.0 / 120, world: world)
            lowest = Swift.min(lowest, b.position.z)
        }
        XCTAssertGreaterThan(b.position.x, 1.5)
        XCTAssertEqual(b.position.z, 0, accuracy: 1e-6)
        XCTAssertGreaterThan(lowest, -0.05)
    }

    func testStandsOnALowColliderAndIsBlockedByATallOne() {
        // A 0.6 m crate (hopped onto) and, 6 m north, a block taller than it climbs.
        let crate = ColliderBox(centre: SIMD2(2, 0), axis: SIMD2(1, 0), half: SIMD2(1, 1), bottom: 0, top: 0.6)
        let block = ColliderBox(centre: SIMD2(2, 6), axis: SIMD2(1, 0), half: SIMD2(1, 1), bottom: 0, top: Body.highestClimb + 0.5)
        let world = WalkerWorld(terrain: { _, _ in 0 }, boxes: [crate, block])
        var b = Body(x: -1, y: 0, world: world)
        walk(&b, world, move: SIMD2(1, 0), seconds: 1.8)
        XCTAssertEqual(b.position.z, 0.6, accuracy: 1e-6)
        XCTAssertTrue(crate.contains(b.position.x, b.position.y))
        var c = Body(x: -1, y: 6, world: world)
        walk(&c, world, move: SIMD2(1, 0), seconds: 3)
        XCTAssertLessThanOrEqual(c.position.x, 1 - Body.radius + 1e-6)
        XCTAssertEqual(c.position.z, 0, accuracy: 1e-6)
    }

    func testSlidesAlongAWall() {
        // A wall along x = 1 (10 cm thick): walking north-east into it, the body stops short
        // of it and slides north.
        let wall = WallSegment(a: SIMD2(1, -20), b: SIMD2(1, 20), halfThickness: 0.05)
        let world = WalkerWorld(terrain: { _, _ in 0 }, walls: [wall])
        var b = Body(x: 0, y: 0, world: world)
        var lastX = 0.0
        for k in 0..<(3 * 120) {
            b.update(move: SIMD2(1, 1) / 2.0.squareRoot(), running: false, faceTravel: true, yaw: 0, dt: 1.0 / 120,
                     world: world)
            XCTAssertLessThanOrEqual(b.position.x, 1 - 0.05 - Body.radius + 1e-6)
            // Once against it, it doesn't bounce off.
            if k > 240 { XCTAssertEqual(b.position.x, lastX, accuracy: 1e-3) }
            lastX = b.position.x
        }
        XCTAssertGreaterThan(b.position.y, 2)
    }

    func testTrunksBlock() {
        let world = WalkerWorld(terrain: { _, _ in 0 }, trunks: [Trunk(x: 0, y: 3, radius: 0.3)])
        var b = Body(x: 0.05, y: 0, world: world)
        for _ in 0..<(4 * 120) {
            b.update(move: SIMD2(0, 1), running: false, faceTravel: true, yaw: 0, dt: 1.0 / 120, world: world)
            for c in b.footprint() {
                XCTAssertGreaterThanOrEqual(hypot(c.x, c.y - 3), 0.3 + Body.radius - 1e-6)
            }
        }
        // It slips round the trunk (it was a little off centre) and goes on.
        XCTAssertGreaterThan(b.position.y, 4)
    }

    func testWadesSlowerAndStopsInDeepWater() {
        // A beach sloping into the sea at 1 in 10 east of x = 0.
        let world = WalkerWorld(terrain: { x, _ in -0.1 * x }, seaLevel: 0)
        var b = Body(x: -2, y: 0, world: world)
        walk(&b, world, move: SIMD2(1, 0), seconds: 12)
        XCTAssertEqual(b.state, .wading)
        XCTAssertLessThan(b.speed, 0.01)
        XCTAssertEqual(b.depth, Body.deepestWading, accuracy: 0.06)
        XCTAssertLessThanOrEqual(b.depth, Body.deepestWading + 1e-6)
        // Knee deep it goes slower than on land.
        var c = Body(x: 4, y: 0, world: world)
        walk(&c, world, move: SIMD2(0, 1), seconds: 2)
        XCTAssertEqual(c.state, .wading)
        XCTAssertLessThan(c.speed, 0.8 * Body.walkSpeed)
        XCTAssertGreaterThan(c.speed, 0.3 * Body.walkSpeed)
    }

    func testFallsToTheGroundWhenDropped() {
        var b = Body(x: 0, y: 0, world: Self.flat)
        b.position.z = 5
        walk(&b, Self.flat, move: .zero, seconds: 0.2)
        XCTAssertEqual(b.state, .falling)
        walk(&b, Self.flat, move: .zero, seconds: 2)
        XCTAssertEqual(b.position.z, 0, accuracy: 1e-9)
        XCTAssertEqual(b.state, .walking)
    }

    func testWalksDownhillWithoutLeavingTheGround() {
        let world = ramp(35)
        var b = Body(x: 6, y: 0, world: world)
        for _ in 0..<(2 * 120) {
            b.update(move: SIMD2(-1, 0), running: true, faceTravel: true, yaw: 0, dt: 1.0 / 120, world: world)
            if b.position.x > 0.5 {
                XCTAssertNotEqual(b.state, .falling)
                XCTAssertEqual(b.position.z, world.terrain(b.position.x, 0), accuracy: 0.01)
            }
        }
    }

    func testBodyPitchFollowsTheSlope() {
        let world = ramp(30)
        var b = Body(x: 3, y: 0, world: world)
        b.heading = .pi / 2   // east, uphill
        let pose = b.pose(world: world)
        XCTAssertEqual(pose.pitch, 30 * .pi / 180, accuracy: 0.02)
        XCTAssertEqual(pose.roll, 0, accuracy: 0.01)
    }
}
