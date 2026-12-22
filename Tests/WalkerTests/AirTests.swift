import XCTest
import simd
@testable import Walker

/// Hops and falls: the body crouches, pushes off with its hind legs, tucks, lands forelimbs
/// first and absorbs; falling it reaches for the ground and lands as deep as it fell hard.
final class AirTests: XCTestCase {
    static let dt = 1.0 / 60
    static let skeleton = try! Skeleton.robotMacaque()

    struct Frame {
        var t: Double
        var body: Body
        var pose: Gait.Pose
        /// The pelvis joint's height over the feet's centre (m).
        var hips: Double
    }

    /// Runs the body and its gait as the app does (BodyAnimator) for `seconds`.
    func run(_ world: WalkerWorld, from start: SIMD3<Double>, move: SIMD2<Double>, running: Bool = false,
             seconds: Double, settle: Double = 1) -> [Frame] {
        var body = Body(x: start.x, y: start.y, world: world)
        body.position.z = Swift.max(body.position.z, start.z)
        let s = Self.skeleton
        var gait: Gait?
        var frames: [Frame] = []
        let total = Int((settle + seconds) / Self.dt)
        for k in 0..<total {
            let t = Double(k) * Self.dt - settle
            // Standing still while it settles (in the air, held there).
            if t < 0 {
                let held = body.position
                body.update(move: .zero, running: false, faceTravel: true, yaw: body.heading, dt: Self.dt, world: world)
                if start.z > 0 { body.position = held; body.verticalSpeed = 0 }
            } else {
                body.update(move: move, running: running, faceTravel: true, yaw: body.heading, dt: Self.dt, world: world)
            }
            let feet = body.position.z
            let ground = { (x: Double, y: Double) in world.ground(x, y, feet: feet) }
            if gait == nil { gait = Gait(skeleton: s, position: body.position, heading: body.heading, ground: ground) }
            let pose = gait!.update(dt: Self.dt, position: body.position, heading: body.heading, velocity: body.velocity,
                                    ground: ground, sliding: body.state == .sliding ? 1 : 0, air: t < 0 && start.z > 0 ? .fall : body.air, climb: body.climb, leap: body.hop)
            let hips = (pose.parts[s.pelvis] * SIMD4(s.pivots[s.pelvis], 1)).z
            if t >= 0 { frames.append(Frame(t: t, body: body, pose: pose, hips: hips)) }
        }
        return frames
    }

    /// The pelvis's height standing still on the flat.
    lazy var restingHips: Double = {
        run(WalkerWorld(terrain: { _, _ in 0 }), from: .zero, move: .zero, seconds: 0.1).last!.hips
    }()

    func ledge(_ height: Double) -> WalkerWorld { WalkerWorld(terrain: { x, _ in x > 0 ? height : 0 }) }

    func testHopUpCrouchesPushesOffWithTheHindLegsAndLandsForelimbsFirst() {
        let rest = restingHips
        let frames = run(ledge(0.8), from: SIMD3(-1.5, 0, 0), move: SIMD2(1, 0), seconds: 3)
        let crouch = frames.filter { if case .crouch = $0.body.air { return true } else { return false } }
        XCTAssertFalse(crouch.isEmpty, "a crouch before take-off")
        // Crouched, still moving: carried on a hand and a hind foot to the end of it (one already
        // far behind, or in the air, goes on forward for the landing), the hips lowered.
        XCTAssertTrue(crouch.last!.pose.contact[2] || crouch.last!.pose.contact[3])
        XCTAssertTrue(crouch.last!.pose.contact[0] || crouch.last!.pose.contact[1])
        XCTAssertLessThan(crouch.map(\.hips).min()!, rest - 0.05)
        // Pushing off: a hind foot on the ground after both hands have left it (the feet stand
        // one ahead of the other, as it was walking, and the one behind leaves first).
        let early = frames.filter { if case .flight(let f) = $0.body.air { return f < 0.12 } else { return false } }
        XCTAssertTrue(early.contains { ($0.pose.contact[0] || $0.pose.contact[1]) && !$0.pose.contact[2] && !$0.pose.contact[3] })
        // Mid-flight: nothing touching, the hind feet tucked up off the ground under them.
        let mid = frames.filter { if case .flight(let f) = $0.body.air { return f > 0.4 && f < 0.6 } else { return false } }
        XCTAssertFalse(mid.isEmpty)
        for f in mid {
            XCTAssertFalse(f.pose.contact.contains(true))
            for l in 0..<2 {
                let b = f.pose.ball[l]
                XCTAssertGreaterThan(b.z - ledge(0.8).ground(b.x, b.y, feet: f.body.position.z), 0.1)
            }
        }
        // Landing: both hands down before both feet.
        let landed = frames.firstIndex { $0.t > 0.2 && $0.body.position.z > 0.7 && $0.body.air == nil }!
        let hands = frames.indices.first { $0 > frames.firstIndex(where: { $0.body.air != nil })! + 10
            && frames[$0].pose.contact[2] && frames[$0].pose.contact[3] }!
        let feet = frames.indices.first { $0 > hands && frames[$0].pose.contact[0] && frames[$0].pose.contact[1] }!
        XCTAssertLessThan(hands, feet)
        XCTAssertLessThan(hands, landed)
        // The feet come down as the body does.
        for l in 0..<2 {
            let b = frames[landed].pose.ball[l]
            XCTAssertLessThan(b.z - ledge(0.8).ground(b.x, b.y, feet: 0.8), 0.04)
        }
        // Absorbing it: the hips dip, then come back up.
        let after = frames[landed...]
        XCTAssertLessThan(after.prefix(Int(0.2 / Self.dt)).map(\.hips).min()!, rest - 0.03)
        XCTAssertEqual(frames[landed + Int(0.8 / Self.dt)].hips, rest, accuracy: 0.02)
    }

    func testTheCrouchIsLongerForHigherHops() {
        func crouch(_ world: WalkerWorld) -> Double {
            Double(run(world, from: SIMD3(-1.5, 0, 0), move: SIMD2(1, 0), seconds: 3)
                .filter { if case .crouch = $0.body.air { return true } else { return false } }.count) * Self.dt
        }
        let up = crouch(ledge(0.9)), down = crouch(ledge(-0.8))
        XCTAssertGreaterThan(up, down)
        XCTAssertLessThanOrEqual(up, 0.16)
        XCTAssertGreaterThanOrEqual(down, 0.04)
    }

    /// Planted hands and feet stay put through take-off and landing (pushing off, absorbing).
    func testPlantedFeetDoNotSlipThroughAHop() {
        for world in [ledge(0.8), ledge(-0.8)] {
            let frames = run(world, from: SIMD3(-1.5, 0, 0), move: SIMD2(1, 0), seconds: 3)
            var planted: [SIMD3<Double>?] = Array(repeating: nil, count: 4)
            var worst = 0.0
            for f in frames {
                for l in 0..<4 {
                    if f.pose.contact[l] {
                        if let p = planted[l] { worst = Swift.max(worst, simd_distance(p, f.pose.ball[l])) } else { planted[l] = f.pose.ball[l] }
                    } else {
                        planted[l] = nil
                    }
                }
            }
            XCTAssertLessThan(worst, 0.005)
        }
    }

    func testFallingItReachesForTheGroundAndLandsDeeperTheHarderItFell() {
        let flat = WalkerWorld(terrain: { _, _ in 0 })
        let rest = restingHips
        let standing = Self.skeleton.neutralBall
        func fall(_ height: Double) -> (dip: Double, frames: [Frame]) {
            let frames = run(flat, from: SIMD3(0, 0, height), move: .zero, seconds: 2.5)
            let landed = frames.firstIndex { $0.body.air == nil }!
            return (rest - frames[landed...].prefix(Int(0.5 / Self.dt)).map(\.hips).min()!, frames)
        }
        let low = fall(1.2), high = fall(4)
        XCTAssertGreaterThan(low.dip, 0.03)
        XCTAssertGreaterThan(high.dip, low.dip + 0.04)
        XCTAssertLessThan(high.dip, 0.35)
        for f in high.frames where f.body.air == .fall {
            let h = f.body.position.z
            XCTAssertFalse(f.pose.contact.contains(true))
            for l in 0..<4 {
                let b = f.pose.ball[l]
                // Spread wider than it stands, reaching down below where they'd stand.
                XCTAssertGreaterThan(abs(b.x), abs(standing[l].x) * 1.1)
                if h > 1 { XCTAssertLessThan(b.z - h, -0.05) }
                // About to land: hands and feet at the ground.
                if h < 0.05 { XCTAssertLessThan(b.z, 0.08) }
            }
        }
        // Back to standing.
        XCTAssertEqual(high.frames.last!.hips, rest, accuracy: 0.02)
    }

    func testAHardLandingPausesItBriefly() {
        let flat = WalkerWorld(terrain: { _, _ in 0 })
        for (height, pause) in [(1.0, false), (4.0, true)] {
            let frames = run(flat, from: SIMD3(0, 0, height), move: SIMD2(0, 1), seconds: 2.5)
            let landed = frames.firstIndex { $0.body.air == nil && $0.body.state != .falling }!
            let soon = frames[landed + Int(0.25 / Self.dt)].body.speed
            if pause { XCTAssertLessThan(soon, 0.2, "\(height) m") } else { XCTAssertGreaterThan(soon, 0.5, "\(height) m") }
            XCTAssertGreaterThan(frames.last!.body.speed, 1.0)
        }
    }

    /// Through hops and falls no joint turns much faster than running on the flat (1,113°/s
    /// peak), none snaps, and the joints stay joined.
    func testHopsAndFallsDoNotJerkOrBreakTheJoints() {
        let s = Self.skeleton
        func turn(_ a: simd_double4x4, _ b: simd_double4x4) -> Double {
            func r(_ m: simd_double4x4) -> simd_double3x3 {
                simd_double3x3(SIMD3(m.columns.0.x, m.columns.0.y, m.columns.0.z), SIMD3(m.columns.1.x, m.columns.1.y, m.columns.1.z),
                               SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z))
            }
            let q = r(a).transpose * r(b)
            return acos(Swift.min(Swift.max((q.columns.0.x + q.columns.1.y + q.columns.2.z - 1) / 2, -1), 1)) * 180 / .pi
        }
        let cases: [(String, WalkerWorld, SIMD3<Double>, SIMD2<Double>, Bool)] = [
            ("up", ledge(0.8), SIMD3(-1.5, 0, 0), SIMD2(1, 0), false),
            ("up running", ledge(0.8), SIMD3(-3, 0, 0), SIMD2(1, 0), true),
            ("down", ledge(-0.8), SIMD3(-1.5, 0, 0), SIMD2(1, 0), false),
            ("gap", WalkerWorld(terrain: { x, _ in x > 0 && x < 0.7 ? -3 : 0 }), SIMD3(-1.5, 0, 0), SIMD2(1, 0), false),
            ("fall", WalkerWorld(terrain: { _, _ in 0 }), SIMD3(0, 0, 3), SIMD2(0, 1), false),
        ]
        for (name, world, start, move, running) in cases {
            let frames = run(world, from: start, move: move, running: running, seconds: 2.5)
            var fastest = 0.0, snap = 0.0, part = ""
            var lastRate: [Double]?
            for (a, b) in zip(frames, frames.dropFirst()) {
                let rate = s.names.indices.map { turn(a.pose.parts[$0], b.pose.parts[$0]) / Self.dt }
                if let lastRate {
                    for j in rate.indices where rate[j] > fastest { fastest = rate[j]; part = s.names[j] }
                    snap = Swift.max(snap, zip(rate, lastRate).map { abs($0 - $1) }.max()!)
                }
                lastRate = rate
                for i in s.names.indices {
                    guard let p = s.parents[i] else { continue }
                    let mine = b.pose.parts[i] * SIMD4(s.pivots[i], 1), theirs = b.pose.parts[p] * SIMD4(s.pivots[i], 1)
                    XCTAssertLessThan(simd_distance(mine, theirs), 0.002, "\(name): \(s.names[i])")
                }
            }
            print(String(format: "%@: fastest %4.0f°/s (%@), largest change %4.0f°/s", name, fastest, part, snap))
            XCTAssertLessThan(fastest, 2 * 1113, name)
            XCTAssertLessThan(snap, 2 * 799, name)
        }
    }
}
