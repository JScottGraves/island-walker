import XCTest
import simd
@testable import Walker

/// Standing up on the hind legs (Q held): the Blender clips (rise, stand, shuffle, lower)
/// played over the gait with short blends, the feet kept on the ground, and the body's limits
/// while upright.
final class StandingTests: XCTestCase {
    static let dt = 1.0 / 60
    static let skeleton = try! Skeleton.robotMacaque()
    static let clips = try! Clips.robotMacaque(skeleton: skeleton)
    static let flat = WalkerWorld(terrain: { _, _ in 0 })

    // ---- The clips ----

    func testTheFourClipsLoadWithEveryPartJoined() {
        let s = Self.skeleton, c = Self.clips
        XCTAssertEqual(c.clip(.rise).duration, 0.8, accuracy: 1e-9)
        XCTAssertEqual(c.clip(.stand).duration, 4.0, accuracy: 1e-9)
        XCTAssertEqual(c.clip(.shuffle).duration, 1.3, accuracy: 1e-9)
        XCTAssertEqual(c.clip(.lower).duration, 0.6, accuracy: 1e-9)
        for name in Clips.Name.allCases {
            let clip = c.clip(name)
            var t = 0.0
            while t <= clip.duration {
                let parts = clip.sample(at: t)
                XCTAssertEqual(parts.count, s.names.count)
                for i in s.names.indices {
                    guard let p = s.parents[i] else { continue }
                    let mine = parts[i] * SIMD4(s.pivots[i], 1), theirs = parts[p] * SIMD4(s.pivots[i], 1)
                    XCTAssertLessThan(simd_distance(mine, theirs), 0.002, "\(name) \(t) s: \(s.names[i])")
                }
                t += 0.05
            }
        }
        // Rise starts, and lower ends, in the modelled stance (all fours).
        for parts in [c.clip(.rise).sample(at: 0), c.clip(.lower).sample(at: 0.6)] {
            for i in s.names.indices {
                let p = parts[i] * SIMD4(s.pivots[i], 1)
                XCTAssertLessThan(simd_distance(SIMD3(p.x, p.y, p.z), s.pivots[i]), 0.03, s.names[i])
            }
        }
        // Standing, the head is up over the hips.
        let head = c.clip(.stand).sample(at: 0)[s.head] * SIMD4(s.pivots[s.head], 1)
        XCTAssertGreaterThan(head.z, 1.35)
        // The loops come round: their ends meet their starts. (A fraction of a degree apart
        // rebuilt from the exported frames, which carry the parts' modelled scale.)
        for name in [Clips.Name.stand, .shuffle] {
            let clip = c.clip(name)
            XCTAssertLessThan(Self.largestTurn(clip.sample(at: 0), clip.sample(at: clip.duration - 1e-6)), 2, "\(name)")
            XCTAssertLessThan(Self.largestTurn(clip.sample(at: 0.1, loop: true), clip.sample(at: clip.duration + 0.1, loop: true)), 0.5, "\(name)")
        }
    }

    // ---- The body ----

    func testHoldingQRisesStandsTallerAndLowersWhenLetGo() {
        var body = Body(x: 0, y: 0, world: Self.flat)
        XCTAssertEqual(body.stance, .fours)
        XCTAssertEqual(body.height, Body.height)
        step(&body, Self.flat, seconds: 0.4, standing: true)
        guard case .rising(let p) = body.stance else { return XCTFail("rising, not \(body.stance)") }
        XCTAssertEqual(p, 0.5, accuracy: 0.05)
        step(&body, Self.flat, seconds: 0.5, standing: true)
        XCTAssertEqual(body.stance, .upright)
        XCTAssertEqual(body.height, Body.uprightHeight)
        XCTAssertEqual(body.uprightShare, 1)
        step(&body, Self.flat, seconds: 2, standing: true)
        XCTAssertEqual(body.stance, .upright)
        step(&body, Self.flat, seconds: 0.3, standing: false)
        guard case .lowering = body.stance else { return XCTFail("lowering, not \(body.stance)") }
        step(&body, Self.flat, seconds: 0.4, standing: false)
        XCTAssertEqual(body.stance, .fours)
        XCTAssertEqual(body.height, Body.height)
    }

    func testUprightItShufflesAtHalfAMetreASecondAndShiftDropsItToAllFours() {
        var body = Body(x: 0, y: 0, world: Self.flat)
        step(&body, Self.flat, seconds: 1, standing: true)
        XCTAssertEqual(body.stance, .upright)
        var fastest = 0.0
        for _ in 0..<120 {
            step(&body, Self.flat, seconds: Self.dt, move: SIMD2(0, 1), standing: true)
            fastest = Swift.max(fastest, body.speed)
        }
        XCTAssertEqual(fastest, Body.uprightSpeed, accuracy: 1e-6)
        XCTAssertGreaterThan(body.position.y, 0.6)
        // Shift (running): down on all fours, then away at the run.
        step(&body, Self.flat, seconds: Self.dt, move: SIMD2(0, 1), running: true, standing: true)
        guard case .lowering = body.stance else { return XCTFail("lowering, not \(body.stance)") }
        step(&body, Self.flat, seconds: 2, move: SIMD2(0, 1), running: true, standing: true)
        XCTAssertEqual(body.stance, .fours)
        XCTAssertGreaterThan(body.speed, Body.runSpeed - 0.1)
    }

    func testNoStandingOnSlopesOver30DegreesOrInWaterOverHalfAMetre() {
        func slope(_ degrees: Double) -> WalkerWorld {
            let k = tan(degrees * .pi / 180)
            return WalkerWorld(terrain: { x, _ in x * k }, seaLevel: -100)
        }
        func water(_ depth: Double) -> WalkerWorld { WalkerWorld(terrain: { _, _ in -depth }) }
        for (name, world, stands) in [("25°", slope(25), true), ("35°", slope(35), false),
                                      ("0.4 m", water(0.4), true), ("0.6 m", water(0.6), false)] {
            var body = Body(x: 0, y: 0, world: world)
            step(&body, world, seconds: 1.5, standing: true)
            XCTAssertEqual(body.stance == .upright, stands, name)
            if !stands { XCTAssertEqual(body.stance, .fours, name) }
        }
        // Upright, walking on onto steeper ground (or deeper water) it drops to all fours.
        let rising = WalkerWorld(terrain: { _, y in y > 1 ? (y - 1) * tan(40 * .pi / 180) : 0 })
        var body = Body(x: 0, y: 0, world: rising)
        step(&body, rising, seconds: 1, standing: true)
        XCTAssertEqual(body.stance, .upright)
        var lowered = false
        for _ in 0..<(8 * 60) {
            step(&body, rising, seconds: Self.dt, move: SIMD2(0, 1), standing: true)
            if case .lowering = body.stance { lowered = true }
        }
        XCTAssertTrue(lowered)
        XCTAssertEqual(body.stance, .fours)
        XCTAssertGreaterThan(body.position.y, 2)
    }

    func testUprightItDoesNotHop() {
        let ledge = WalkerWorld(terrain: { _, y in y > 1 ? 0.8 : 0 })
        var body = Body(x: 0, y: 0, world: ledge)
        step(&body, ledge, seconds: 1, standing: true)
        for _ in 0..<(4 * 60) {
            step(&body, ledge, seconds: Self.dt, move: SIMD2(0, 1), standing: true)
            XCTAssertNil(body.air)
        }
        XCTAssertEqual(body.stance, .upright)
        XCTAssertLessThan(body.position.y, 1)
        XCTAssertEqual(body.position.z, 0)
    }

    // ---- The animation ----

    struct Frame {
        var t: Double
        var body: Body
        var parts: [simd_double4x4]
        var weight: Double
        var eye: SIMD3<Double>
    }

    /// The body, its gait and the standing clips over it, as the app runs them (BodyAnimator):
    /// `input(t)` says what is held when.
    func run(_ world: WalkerWorld, seconds: Double,
             input: (Double) -> (move: SIMD2<Double>, running: Bool, standing: Bool)) -> [Frame] {
        var body = Body(x: 0, y: 0, world: world)
        let s = Self.skeleton
        var gait: Gait?
        var standing = Standing(skeleton: s, clips: Self.clips)
        var frames: [Frame] = []
        for k in 0..<Int(seconds / Self.dt) {
            let t = Double(k) * Self.dt
            let i = input(t)
            body.update(move: i.move, running: i.running, standing: i.standing, faceTravel: true, yaw: body.heading,
                        dt: Self.dt, world: world)
            let feet = body.position.z
            let ground = { (x: Double, y: Double) in world.ground(x, y, feet: feet) }
            if gait == nil { gait = Gait(skeleton: s, position: body.position, heading: body.heading, ground: ground) }
            let pose = gait!.update(dt: Self.dt, position: body.position, heading: body.heading, velocity: body.velocity,
                                    ground: ground, sliding: 0, air: body.air)
            let parts = standing.update(dt: Self.dt, body: body, gait: pose.parts, ground: ground)
            frames.append(Frame(t: t, body: body, parts: parts, weight: standing.weight, eye: standing.eye))
        }
        return frames
    }

    /// Up, standing, a shuffle forward and back, turning, down again; then up and Shift.
    static func session(_ t: Double) -> (move: SIMD2<Double>, running: Bool, standing: Bool) {
        switch t {
        case ..<0.5: return (.zero, false, false)
        case ..<2.5: return (.zero, false, true)
        case ..<4.5: return (SIMD2(0, 1), false, true)
        case ..<5.5: return (SIMD2(1, 0), false, true)
        case ..<6.5: return (.zero, false, true)
        case ..<8: return (.zero, false, false)
        case ..<9.5: return (.zero, false, true)
        case ..<11: return (SIMD2(0, 1), true, true)
        default: return (.zero, false, false)
        }
    }

    func testTheBlendsInAndOutAreSmoothAndNothingJerksOrComesApart() {
        let s = Self.skeleton
        let frames = run(Self.flat, seconds: 12, input: Self.session)
        // Blended in and out: the clips' share eases (never jumps) between 0 and 1.
        XCTAssertEqual(frames.first!.weight, 0)
        XCTAssertEqual(frames.map(\.weight).max()!, 1, accuracy: 1e-9)
        XCTAssertEqual(frames.last!.weight, 0)
        for (a, b) in zip(frames, frames.dropFirst()) {
            XCTAssertLessThan(abs(b.weight - a.weight), Self.dt / Standing.blendTime * 1.6, "at \(b.t) s")
        }
        // The blend takes 0.2–0.3 s.
        XCTAssertGreaterThanOrEqual(Standing.blendTime, 0.2)
        XCTAssertLessThanOrEqual(Standing.blendTime, 0.3)
        var fastest = 0.0, snap = 0.0, part = "", when = 0.0
        var lastRate: [Double]?
        for (a, b) in zip(frames, frames.dropFirst()) {
            let rate = s.names.indices.map { Self.turn(a.parts[$0], b.parts[$0]) / Self.dt }
            if let lastRate {
                for j in rate.indices where rate[j] > fastest { fastest = rate[j]; part = s.names[j]; when = b.t }
                snap = Swift.max(snap, zip(rate, lastRate).map { abs($0 - $1) }.max()!)
            }
            lastRate = rate
            // No part leaps (a pop between poses, the clips shown, slower than the run's limbs
            // swing), and the joints stay joined.
            for i in s.names.indices {
                let pa = a.parts[i] * SIMD4(s.pivots[i], 1), pb = b.parts[i] * SIMD4(s.pivots[i], 1)
                if a.weight + b.weight > 0 && b.body.speed < 1 {
                    XCTAssertLessThan(simd_distance(pa, pb), 0.06, "\(s.names[i]) at \(b.t) s")
                }
                guard let p = s.parents[i] else { continue }
                let theirs = b.parts[p] * SIMD4(s.pivots[i], 1)
                XCTAssertLessThan(simd_distance(pb, theirs), 0.002, "\(s.names[i]) at \(b.t) s")
            }
        }
        print(String(format: "standing: fastest %4.0f°/s (%@ at %.2f s), largest change %4.0f°/s", fastest, part, when, snap))
        XCTAssertLessThan(fastest, 2 * 1113)
        XCTAssertLessThan(snap, 2 * 799)
    }

    func testUprightOnASideSlopeTheHindFeetStayOnTheGround() {
        let k = tan(20 * Double.pi / 180)
        let world = WalkerWorld(terrain: { x, _ in x * k }, seaLevel: -100)
        let s = Self.skeleton
        let frames = run(world, seconds: 3, input: { _ in (SIMD2<Double>.zero, false, true) })
        let f = frames.last!
        XCTAssertEqual(f.body.stance, .upright)
        let frame = Gait.Frame(position: f.body.position, heading: f.body.heading)
        for l in 0..<2 {
            let toes = s.limbs[l].digits
            let ball = f.parts[toes] * SIMD4(s.neutralBall[l], 1)
            let w = frame.world(SIMD3(ball.x, ball.y, ball.z))
            XCTAssertEqual(w.z, world.terrain(w.x, w.y), accuracy: 0.03, "foot \(l)")
        }
        // The legs bent to reach them, not stretched apart: thigh to ankle within their length.
        let p = f.parts[s.pelvis] * SIMD4(s.pivots[s.pelvis], 1)
        XCTAssertGreaterThan(p.z, 0.55)
    }

    // ---- The camera ----

    func testTheCameraRisesWithItAndTheEyeFollowsTheHead() {
        let frames = run(Self.flat, seconds: 2, input: { _ in (SIMD2<Double>.zero, false, true) })
        let f = frames.last!
        XCTAssertEqual(f.body.stance, .upright)
        // The upright head's eye: well above the walking eye (1 m) and back over the hips.
        XCTAssertGreaterThan(f.eye.z, 1.35)
        XCTAssertLessThan(f.eye.y, ChaseCamera.firstPersonAhead)
        var camera = ChaseCamera(yaw: 0, pitch: 0)
        var view = camera.update(body: f.body, world: Self.flat, running: false, dt: Self.dt, eye: f.eye)
        for _ in 0..<120 { view = camera.update(body: f.body, world: Self.flat, running: false, dt: Self.dt, eye: f.eye) }
        XCTAssertEqual(view.pivot.z, ChaseCamera.pivotHeight + ChaseCamera.uprightRise, accuracy: 0.01)
        camera.firstPerson = true
        for _ in 0..<60 { view = camera.update(body: f.body, world: Self.flat, running: false, dt: Self.dt, eye: f.eye) }
        XCTAssertEqual(simd_distance(view.eye, f.eye), 0, accuracy: 1e-6)
        // On all fours, as before.
        let fours = Body(x: 0, y: 0, world: Self.flat)
        var c2 = ChaseCamera(yaw: 0, pitch: 0)
        var v2 = c2.update(body: fours, world: Self.flat, running: false, dt: Self.dt)
        for _ in 0..<120 { v2 = c2.update(body: fours, world: Self.flat, running: false, dt: Self.dt) }
        XCTAssertEqual(v2.pivot.z, ChaseCamera.pivotHeight, accuracy: 0.01)
    }

    // ---- Helpers ----

    func step(_ body: inout Body, _ world: WalkerWorld, seconds: Double, move: SIMD2<Double> = .zero,
              running: Bool = false, standing: Bool) {
        var t = 0.0
        while t < seconds - 1e-9 {
            let h = Swift.min(Self.dt, seconds - t)
            body.update(move: move, running: running, standing: standing, faceTravel: true, yaw: body.heading, dt: h, world: world)
            t += h
        }
    }

    static func turn(_ a: simd_double4x4, _ b: simd_double4x4) -> Double {
        func r(_ m: simd_double4x4) -> simd_double3x3 {
            simd_double3x3(SIMD3(m.columns.0.x, m.columns.0.y, m.columns.0.z), SIMD3(m.columns.1.x, m.columns.1.y, m.columns.1.z),
                           SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z))
        }
        let q = r(a).transpose * r(b)
        return acos(Swift.min(Swift.max((q.columns.0.x + q.columns.1.y + q.columns.2.z - 1) / 2, -1), 1)) * 180 / .pi
    }

    static func largestTurn(_ a: [simd_double4x4], _ b: [simd_double4x4]) -> Double {
        zip(a, b).map { turn($0, $1) }.max()!
    }
}
