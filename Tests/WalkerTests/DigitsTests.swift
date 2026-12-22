import XCTest
import simd
import IslandCore
@testable import Walker

/// The robot's fingers, thumbs and toes: down on whatever is under them, never in it; round an
/// edge, on a wall; and closing on a bar, for the holding to come.
final class DigitsTests: XCTestCase {
    static let skeleton = try! Skeleton.robotMacaque()
    static let model = try! StructureModel.named("robot-macaque")

    /// Every vertex of a part as modelled (body frame).
    static let vertices: [[SIMD3<Double>]] = model.parts.map { part in
        model.mesh.vertices[part.vertices].map { SIMD3(Double($0.position.x), -Double($0.position.y), Double($0.position.z)) }
    }

    struct Frame {
        var t: Double
        var body: Body
        var pose: Gait.Pose
        var parts: [simd_double4x4]
        var bends: [[[Double]]]
    }

    /// The body sent along +x over `world` from `start` for `seconds`, its fingers and toes bent
    /// each frame as the app does.
    func run(_ world: WalkerWorld, from start: SIMD3<Double>, move: SIMD2<Double> = SIMD2(1, 0), running: Bool = false,
             seconds: Double, each: (Frame) -> Void) {
        let s = Self.skeleton
        var body = Body(x: start.x, y: start.y, world: world)
        body.position.z = start.z
        body.heading = .pi / 2
        var gait: Gait?, digits = Digits(skeleton: s)
        for k in 0..<Int(seconds * 60) {
            body.update(move: move, running: running, faceTravel: true, yaw: 0, dt: 1 / 60, world: world)
            let feet = body.position.z
            let ground = { (x: Double, y: Double) in world.ground(x, y, feet: feet) }
            if gait == nil { gait = Gait(skeleton: s, position: body.position, heading: body.heading, ground: ground) }
            let pose = gait!.update(dt: 1 / 60, position: body.position, heading: body.heading, velocity: body.velocity, ground: ground,
                                    air: body.air, climb: body.climb, leap: body.hop)
            let parts = digits.update(dt: 1 / 60, parts: pose.parts, holds: Digits.holds(pose), position: body.position,
                                      heading: body.heading, solid: world.solid(feet: feet))
            each(Frame(t: Double(k) / 60, body: body, pose: pose, parts: parts, bends: digits.bends!))
        }
    }

    /// The gap under a digit (m): from the nearest of its vertices down to the ground.
    func gap(_ digit: Skeleton.Digit, _ f: Frame, _ ground: (Double, Double) -> Double) -> Double {
        let frame = Gait.Frame(position: f.body.position, heading: f.body.heading)
        return digit.bones.flatMap { bone in
            Self.vertices[bone.part].map { v -> Double in
                let w = frame.world(Gait.apply(f.parts[bone.part], v))
                return w.z - ground(w.x, w.y)
            }
        }.min()!
    }

    func testEveryHandHasFourFingersAndAThumbEveryFootFiveToes() {
        for (l, digits) in Self.skeleton.digits.enumerated() {
            XCTAssertEqual(digits.count, 5)
            XCTAssertEqual(digits.filter(\.thumb).count, l < 2 ? 0 : 1)
            for d in digits {
                XCTAssertEqual(d.bones.count, d.thumb ? 3 : 2)
                XCTAssertTrue(d.bones.allSatisfy { $0.pads.count >= 3 && abs(simd_length($0.axis) - 1) < 1e-9 })
            }
        }
    }

    /// Standing and walking, on the flat, up, down and across slopes and over bumps: a planted
    /// hand's or foot's digits rest on the ground, and none ever goes into it. The big toe's
    /// rooted 6 cm behind the ball of the foot, so it leaves the ground as the heel lifts: it's
    /// to be down whenever the foot's flat, and to hang loose, not clench, when it can't reach.
    func testDigitsRestOnTheGround() {
        let bumps = { (x: Double, y: Double) in 0.04 * sin(x * 5.1) * cos(y * 4.3) + 0.01 * sin(y * 19 + x * 13) }
        let grounds: [(String, (Double, Double) -> Double, Double)] = [
            ("flat", { _, _ in 0 }, 0.95), ("up", { x, _ in 0.45 * x }, 0.9), ("down", { x, _ in -0.45 * x }, 0.8),
            ("across", { _, y in 0.45 * y }, 0.8), ("bumps", bumps, 0.8),
        ]
        for (name, ground, share) in grounds {
            for speed in [0.0, 1.0] {
                var down = 0, touching = 0, flat = 0, bigToe = 0, deepest = 0.0, where_ = ""
                let world = WalkerWorld(terrain: ground, seaLevel: -100)
                run(world, from: SIMD3(0, 0, ground(0, 0)), move: SIMD2(speed, 0), seconds: 3) { f in
                    guard f.t > 0.5, f.body.air == nil else { return }
                    for l in 0..<4 {
                        for (d, digit) in Self.skeleton.digits[l].enumerated() {
                            let g = gap(digit, f, ground)
                            if -g > deepest { deepest = -g; where_ = "limb \(l) digit \(d) at \(f.t) s" }
                            guard f.pose.contact[l] else { continue }
                            if l < 2, d == 0 {
                                if f.parts[Self.skeleton.limbs[l].end].columns.1.z > -0.05, name == "flat" {
                                    flat += 1
                                    if g < 0.006 { bigToe += 1 }
                                }
                                if g > 0.03 { XCTAssertLessThan(f.bends[l][d].reduce(0, +), 1.4, "\(name) at \(speed): clenched at \(f.t) s") }
                                continue
                            }
                            down += 1
                            if g < 0.006 { touching += 1 }
                        }
                    }
                }
                XCTAssertLessThan(deepest, 0.02, "\(name) at \(speed): \(where_)")
                XCTAssertGreaterThan(Double(touching) / Double(down), share, "\(name) at \(speed): digits on the ground")
                if name == "flat" {
                    XCTAssertGreaterThan(flat, 20)
                    XCTAssertGreaterThan(Double(bigToe) / Double(flat), 0.95, "big toe down at \(speed)")
                }
            }
        }
    }

    /// The bones stay joined, within their limits, and don't snap about.
    func testJointsHoldAndMoveSmoothly() {
        let s = Self.skeleton
        for running in [false, true] {
            var last: [[[Double]]]?, fastest = 0.0
            run(WalkerWorld(terrain: { _, _ in 0 }), from: .zero, running: running, seconds: 3) { f in
                for l in 0..<4 {
                    for (d, digit) in s.digits[l].enumerated() {
                        for (k, bone) in digit.bones.enumerated() {
                            let parent = s.parents[bone.part]!
                            let mine = Gait.apply(f.parts[bone.part], s.pivots[bone.part]), theirs = Gait.apply(f.parts[parent], s.pivots[bone.part])
                            XCTAssertLessThan(simd_distance(mine, theirs), 1e-6, s.names[bone.part])
                            let bend = f.bends[l][d][k]
                            XCTAssertTrue(bone.range.contains(bend), "\(s.names[bone.part]) bent \(bend)")
                            if let last, f.t > 0.2 { fastest = Swift.max(fastest, abs(bend - last[l][d][k])) }
                        }
                    }
                }
                last = f.bends
            }
            print(String(format: "digits: fastest %.0f° a frame%@", fastest * 180 / .pi, running ? ", running" : ""))
            XCTAssertLessThan(fastest * 180 / .pi, running ? 45 : 30)
        }
    }

    /// Up a box: the hands' fingers down on its top at the edge, the feet's outer toes on its face
    /// (stood on tiptoe there, the big toe's rooted too far back to reach it).
    func testClimbingHandsHoldTheEdgeAndToesTheWall() {
        let s = Self.skeleton
        let box = ColliderBox(centre: SIMD2(4, 0), axis: SIMD2(1, 0), half: SIMD2(4, 2), bottom: 0, top: 2.59)
        var held = 0, hands = 0, stood = 0, feet = 0
        run(WalkerWorld(terrain: { _, _ in 0 }, boxes: [box]), from: SIMD3(-1.5, 0, 0), seconds: 3) { f in
            guard let climb = f.body.climb else { return }
            let frame = Gait.Frame(position: f.body.position, heading: f.body.heading)
            func points(_ digit: Skeleton.Digit) -> [SIMD3<Double>] {
                digit.bones.flatMap { b in Self.vertices[b.part].map { frame.world(Gait.apply(f.parts[b.part], $0)) } }
            }
            for l in 0..<4 where f.pose.contact[l] {
                let at = f.pose.ball[l]
                if l >= 2, at.z > climb.top - 0.05, climb.progress > 0.35, climb.progress < 0.6 {
                    for digit in s.digits[l] where !digit.thumb {
                        hands += 1
                        if points(digit).contains(where: { $0.x > 0 && abs($0.z - climb.top) < 0.01 }) { held += 1 }
                    }
                }
                if l < 2, at.z > 0.2, at.z < climb.top - 0.1 {
                    for digit in s.digits[l].dropFirst() {
                        feet += 1
                        if points(digit).contains(where: { abs($0.x) < 0.01 }) { stood += 1 }
                    }
                }
            }
        }
        XCTAssertGreaterThan(hands, 40)
        XCTAssertGreaterThan(feet, 40)
        XCTAssertGreaterThan(Double(held) / Double(hands), 0.9, "fingers on the edge")
        XCTAssertGreaterThan(Double(stood) / Double(feet), 0.7, "toes on the wall")
    }

    /// Loose in the air, a hand's fingers curl; about to land they open.
    func testHandsCurlInTheAirAndOpenToLand() {
        let s = Self.skeleton, rest = Array(repeating: matrix_identity_double4x4, count: s.names.count)
        func bend(_ hold: Digits.Hold) -> Double {
            var digits = Digits(skeleton: s)
            _ = digits.update(dt: 1 / 60, parts: rest, holds: Array(repeating: hold, count: 4), position: .zero, heading: 0, solid: { _ in false })
            return digits.bends![2][1].reduce(0, +)
        }
        let loose = bend(.init(press: 0, open: 0)), open = bend(.init(press: 0, open: 1)), fist = bend(.grip)
        XCTAssertGreaterThan(loose, 0.8)
        XCTAssertLessThan(open, 0.3)
        XCTAssertGreaterThan(fist, 2.5)
    }

    /// Closing on a bar across the palm: the fingers wrap it, both bones on it, and the thumb
    /// comes round from the other side; nothing goes into it. (What holding things will use.)
    func testAHandClosesRoundABar() throws {
        let s = Self.skeleton
        for (l, side) in [(2, "l_"), (3, "r_")] {
            for radius in [0.02, 0.03] {
                let wrist = s.pivots[s.limbs[l].end], knuckle = s.pivots[try XCTUnwrap(s.index(side + "middle_1"))]
                let along = simd_normalize((knuckle - wrist) * SIMD3(0, 1, 1)), palm = simd_normalize(SIMD3(0, along.z, -along.y))
                let centre = knuckle + along * 0.012 + palm * (radius + 0.030)
                func from(_ p: SIMD3<Double>) -> SIMD2<Double> {
                    let d = p - centre
                    return SIMD2(simd_dot(d, along), simd_dot(d, palm))
                }
                var digits = Digits(skeleton: s)
                let parts = digits.update(dt: 1, parts: Array(repeating: matrix_identity_double4x4, count: s.names.count),
                                          holds: Array(repeating: .grip, count: 4), position: .zero, heading: 0,
                                          solid: { simd_length(from($0)) < radius })
                var touching = 0, angles: [Double] = []
                for digit in s.digits[l] {
                    for bone in digit.bones {
                        let near = bone.pads.map { from(Gait.apply(parts[bone.part], $0)) }.min { simd_length($0) < simd_length($1) }!
                        XCTAssertGreaterThan(simd_length(near), radius - 1e-3, "\(s.names[bone.part]) in the bar")
                        if simd_length(near) < radius + 0.006 {
                            touching += 1
                            angles.append(atan2(near.y, near.x) * 180 / .pi)
                        }
                    }
                }
                print("\(side)hand round a \(radius) m bar: \(touching) bones on it at", angles.map { Int($0) }, digits.bends![l].map { $0.map { Int($0 * 57.3) } })
                XCTAssertGreaterThanOrEqual(touching, 6)
            }
        }
    }
}
