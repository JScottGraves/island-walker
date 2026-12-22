import XCTest
import simd
@testable import Walker

/// The sprint: double-tap Shift and hold. A scaled-up macaque's flat-out gallop (Froude
/// number about 5), reached gradually, only on gentle ground, turning wider; its gait keeps
/// its feet planted and its joints no faster than the run's in proportion.
final class SprintTests: XCTestCase {
    // ---- The double tap ----

    /// Feeds (time, shift down) samples to a trigger and returns whether it sprints after each.
    func run(_ samples: [(Double, Bool)]) -> [Bool] {
        var trigger = SprintTrigger()
        return samples.map { trigger.update(shift: $0.1, time: $0.0) }
    }

    func testHoldingShiftOnceRuns() {
        XCTAssertEqual(run([(0, true), (0.5, true), (2, true)]), [false, false, false])
    }

    func testATapThenAHoldSprintsUntilShiftIsLetGo() {
        let out = run([(0, true), (0.1, false), (0.25, true), (1, true), (3, true), (3.1, false), (3.2, false)])
        XCTAssertEqual(out, [false, false, true, true, true, false, false])
    }

    func testASlowSecondPressRuns() {
        XCTAssertEqual(run([(0, true), (0.1, false), (0.1 + SprintTrigger.window + 0.05, true), (1.5, true)]).last, false)
    }

    func testALongFirstPressIsNotATap() {
        // Shift held for a second (a run), let go, pressed again at once: still a run.
        XCTAssertEqual(run([(0, true), (1, true), (1.05, false), (1.15, true), (1.5, true)]).last, false)
    }

    // ---- The body ----

    static let flat = WalkerWorld(terrain: { _, _ in 0 })

    func go(_ body: inout Body, _ world: WalkerWorld, move: SIMD2<Double>, sprinting: Bool, seconds: Double) {
        for _ in 0..<Int(seconds * 120) {
            body.update(move: move, running: true, sprinting: sprinting, faceTravel: true, yaw: 0, dt: 1.0 / 120, world: world)
        }
    }

    func testTheSprintIsAScaledUpMacaquesFlatOutGallop() {
        let fr = Body.sprintSpeed * Body.sprintSpeed / (9.81 * Gait.legLength)
        XCTAssertGreaterThan(fr, 4.5)
        XCTAssertLessThan(fr, 6)
        XCTAssertGreaterThan(Body.sprintSpeed, Body.runSpeed + 1)
    }

    func testSprintsGraduallyUpToSpeedOnTheFlat() {
        var b = Body(x: 0, y: 0, world: Self.flat)
        go(&b, Self.flat, move: SIMD2(0, 1), sprinting: false, seconds: 2)
        XCTAssertEqual(b.speed, Body.runSpeed, accuracy: 0.01)
        go(&b, Self.flat, move: SIMD2(0, 1), sprinting: true, seconds: 0.4)
        XCTAssertGreaterThan(b.speed, Body.runSpeed + 0.2)
        XCTAssertLessThan(b.speed, Body.sprintSpeed - 0.5, "it takes about a second to reach a sprint")
        go(&b, Self.flat, move: SIMD2(0, 1), sprinting: true, seconds: 1.6)
        XCTAssertEqual(b.speed, Body.sprintSpeed, accuracy: 0.01)
        // Letting go of the sprint drops back to the run.
        go(&b, Self.flat, move: SIMD2(0, 1), sprinting: false, seconds: 1.5)
        XCTAssertEqual(b.speed, Body.runSpeed, accuracy: 0.01)
    }

    func testOnlyRunsUpSteeperGround() {
        let slope = tan(32 * Double.pi / 180)
        let ramp = WalkerWorld(terrain: { x, _ in Swift.max(0, x) * slope })
        var b = Body(x: 0.5, y: 0, world: ramp)
        b.heading = .pi / 2
        go(&b, ramp, move: SIMD2(1, 0), sprinting: true, seconds: 2)
        XCTAssertLessThanOrEqual(b.speed, Body.runSpeed + 0.01)
    }

    func testTurnsWiderSprinting() {
        func turned(sprinting: Bool) -> Double {
            var b = Body(x: 0, y: 0, world: Self.flat)
            go(&b, Self.flat, move: SIMD2(0, 1), sprinting: sprinting, seconds: 2.5)
            let before = b.heading
            go(&b, Self.flat, move: SIMD2(1, 0), sprinting: sprinting, seconds: 0.1)
            return abs(b.heading - before)
        }
        XCTAssertLessThan(turned(sprinting: true), 0.8 * turned(sprinting: false))
    }

    // ---- The gait ----

    func testTheSprintGallopIsLongerAndMoreAirborne() {
        let run = Gait.parameters(speed: Body.runSpeed), sprint = Gait.parameters(speed: Body.sprintSpeed)
        XCTAssertLessThan(sprint.duty[0], run.duty[0] - 0.03)
        XCTAssertLessThan(sprint.duty[2], run.duty[2] - 0.03)
        XCTAssertGreaterThan(sprint.stride, run.stride + 0.1)
    }

    /// Sprinting on the flat: planted feet stay put, swinging feet clear the ground, and no
    /// joint turns faster than the run's fastest by more than the speeds' ratio and a margin.
    func testSprintFeetStayPlantedAndJointsKeepUp() throws {
        let s = try Skeleton.robotMacaque()
        func rotation(_ m: simd_double4x4) -> simd_double3x3 {
            simd_double3x3(SIMD3(m.columns.0.x, m.columns.0.y, m.columns.0.z), SIMD3(m.columns.1.x, m.columns.1.y, m.columns.1.z),
                           SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z))
        }
        func turn(_ a: simd_double4x4, _ b: simd_double4x4) -> Double {
            let q = rotation(a).transpose * rotation(b)
            return acos(Swift.min(Swift.max((q.columns.0.x + q.columns.1.y + q.columns.2.z - 1) / 2, -1), 1)) * 180 / .pi
        }
        func gallop(_ speed: Double) -> (slip: Double, below: Double, fastest: Double) {
            var gait = Gait(skeleton: s, position: .zero, heading: 0, ground: { _, _ in 0 })
            var planted: [SIMD3<Double>?] = Array(repeating: nil, count: 4)
            var slip = 0.0, below = 0.0, fastest = 0.0, last: [simd_double4x4]?
            let dt = 1.0 / 120
            for k in 0..<480 {
                let pose = gait.update(dt: dt, position: SIMD3(0, Double(k + 1) * speed * dt, 0), heading: 0,
                                       velocity: SIMD2(0, speed), ground: { _, _ in 0 })
                guard k > 120 else { last = pose.parts; continue }
                for l in 0..<4 {
                    let b = pose.ball[l]
                    if pose.contact[l] {
                        if let p = planted[l] { slip = Swift.max(slip, simd_distance(p, b)) } else { planted[l] = b }
                    } else {
                        planted[l] = nil
                        below = Swift.max(below, -b.z)
                    }
                }
                if let last { fastest = Swift.max(fastest, s.names.indices.map { turn(last[$0], pose.parts[$0]) / dt }.max() ?? 0) }
                last = pose.parts
            }
            return (slip, below, fastest)
        }
        let run = gallop(Body.runSpeed), sprint = gallop(Body.sprintSpeed)
        print(String(format: "fastest joint: run %.0f°/s, sprint %.0f°/s", run.fastest, sprint.fastest))
        XCTAssertLessThan(sprint.slip, 0.005)
        XCTAssertLessThan(sprint.below, 0.01)
        XCTAssertLessThan(sprint.fastest, 1.25 * run.fastest * Body.sprintSpeed / Body.runSpeed)
    }
}
