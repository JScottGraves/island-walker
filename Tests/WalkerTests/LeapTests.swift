import XCTest
import simd
@testable import Walker

/// Hops and the climb down off a box (Leap): hands first, each in turn, nothing sliding,
/// snapping or going through the box, and it moves on from the landing.
final class LeapTests: XCTestCase {
    /// A box from x = −8 to 0, `top` high, its bottom at `bottom`.
    func box(top: Double, bottom: Double = 0) -> ColliderBox {
        ColliderBox(centre: SIMD2(-4, 0), axis: SIMD2(1, 0), half: SIMD2(4, 2), bottom: bottom, top: top)
    }

    struct Frame { var body: Body; var pose: Gait.Pose }

    /// Walking east, from the leap's first frame to `after` s past its end.
    func leap(_ w: WalkerWorld, from start: SIMD3<Double>, heading: SIMD2<Double> = SIMD2(1, 0), running: Bool = false,
              rate: Double = 60, after: Double = 0.8) throws -> [Frame] {
        let skeleton = try Skeleton.robotMacaque()
        var b = Body(x: start.x, y: start.y, world: w)
        b.position.z = start.z
        b.heading = atan2(heading.x, heading.y)
        var gait: Gait?
        var out: [Frame] = [], begun = false, past = 0.0
        for _ in 0..<Int(6 * rate) where past < Swift.max(after, 1e-9) {
            b.update(move: heading, running: running, faceTravel: true, yaw: 0, dt: 1 / rate, world: w)
            let feet = b.position.z
            let ground = { (x: Double, y: Double) in w.ground(x, y, feet: feet) }
            if gait == nil { gait = Gait(skeleton: skeleton, position: b.position, heading: b.heading, ground: ground) }
            let pose = gait!.update(dt: 1 / rate, position: b.position, heading: b.heading, velocity: b.velocity,
                                    ground: ground, air: b.air, climb: b.climb, leap: b.hop)
            if b.hop != nil { begun = true } else if begun { past += 1 / rate }
            if begun { out.append(Frame(body: b, pose: pose)) }
        }
        return try XCTUnwrap(begun ? out : nil, "never left the ground")
    }

    static let falls = [1.2, 1.6, 2.0, 2.59, 3.0]

    func testClimbsDownABoxHeadFirstAndWalksOn() throws {
        for top in Self.falls {
            let f = try leap(WalkerWorld(terrain: { _, _ in 0 }, boxes: [box(top: top)]), from: SIMD3(-2, 0, top))
            XCTAssertEqual(f[0].body.hop?.kind, .descent(face: true), "top \(top)")
            let down = f.filter { $0.body.hop != nil }
            // Its hands on the face, under the edge, one before the other; its nose down.
            var held: [Int?] = [nil, nil]
            for (k, x) in down.enumerated() {
                for h in 0..<2 where held[h] == nil && x.pose.contact[2 + h] && x.pose.ball[2 + h].z < top - 0.2 { held[h] = k }
            }
            XCTAssertNotNil(held[0], "top \(top)")
            XCTAssertNotNil(held[1], "top \(top)")
            XCTAssertNotEqual(held[0], held[1], "top \(top)")
            let nose = down.map { Gait.rotation($0.pose.parts[Self.pelvis]).columns.1.z }.min()!
            XCTAssertLessThan(nose, -0.6, "top \(top)")
            // The hands land before the feet.
            func landed(_ l: Int) -> Int { down.firstIndex { $0.pose.contact[l] && $0.pose.ball[l].z < 0.05 } ?? down.count }
            XCTAssertLessThan(Swift.max(landed(2), landed(3)), Swift.min(landed(0), landed(1)) + 1, "top \(top)")
            // Down on the ground clear of it, moving on.
            let end = try XCTUnwrap(f.first { $0.body.hop == nil })
            XCTAssertEqual(end.body.position.z, 0, accuracy: 1e-6)
            XCTAssertGreaterThan(end.body.position.x, 0.9)
            for x in f where x.body.hop == nil { XCTAssertGreaterThan(x.body.speed, 0.5, "top \(top)") }
        }
    }

    /// Off a roof's eaves there's no face: it springs from the edge.
    func testSpringsOffEaves() throws {
        let roof = box(top: 2.9, bottom: 2.7)
        let f = try leap(WalkerWorld(terrain: { _, _ in 0 }, boxes: [roof]), from: SIMD3(-2, 0, 2.9))
        XCTAssertEqual(f[0].body.hop?.kind, .descent(face: false))
        XCTAssertEqual(f.last!.body.position.z, 0, accuracy: 1e-6)
    }

    /// Slantways off a side it turns square to it.
    func testClimbsDownAtASlant() throws {
        let w = WalkerWorld(terrain: { _, _ in 0 }, boxes: [box(top: 2)])
        let f = try leap(w, from: SIMD3(-1.6, -1, 2), heading: simd_normalize(SIMD2(1, 0.6)))
        let end = try XCTUnwrap(f.first { $0.body.hop == nil })
        XCTAssertEqual(f[0].body.hop?.kind, .descent(face: true))
        XCTAssertEqual(end.body.position.z, 0, accuracy: 1e-6)
        XCTAssertGreaterThan(end.body.position.x, 0.9)
    }

    /// The push that took it up onto a box leaves it on top, however long it's held and
    /// whichever way it's turned; let go, and pushed again, it goes down.
    func testStaysOnTopTillPushedAgain() throws {
        let small = { (top: Double) in ColliderBox(centre: SIMD2(0.75, 0), axis: SIMD2(1, 0), half: SIMD2(0.75, 0.6), bottom: 0, top: top) }
        let long = ColliderBox(centre: SIMD2(3, 0), axis: SIMD2(1, 0), half: SIMD2(3, 1.2), bottom: 0, top: 2.59)
        for (name, b) in [("pallets", small(0.85)), ("crate", small(1.2)), ("container", long)] {
            let w = WalkerWorld(terrain: { _, _ in 0 }, boxes: [b])
            for heading in [SIMD2<Double>(1, 0), simd_normalize(SIMD2(1, 0.35))] {
                var body = Body(x: -1.5, y: -2.25 * heading.y / heading.x, world: w)
                body.heading = atan2(heading.x, heading.y)
                func push(_ d: SIMD2<Double>, _ seconds: Double) {
                    for _ in 0..<Int(seconds * 60) { body.update(move: d, running: false, faceTravel: true, yaw: 0, dt: 1 / 60, world: w) }
                }
                push(heading, 9)
                XCTAssertEqual(body.position.z, b.top, accuracy: 1e-6, "\(name), held")
                push(SIMD2(0, 1), 3)
                XCTAssertEqual(body.position.z, b.top, accuracy: 1e-6, "\(name), held and turned")
                push(.zero, 0.1)
                push(SIMD2(0, 1), 4)
                XCTAssertEqual(body.position.z, 0, accuracy: 1e-6, "\(name), pushed again")
            }
        }
    }

    /// Round the whole cargo yard (Airstrip's layout), climbing onto each piece from all round
    /// it, walking and running: held, the push never takes it down again, nor does a tap of a
    /// new one; kept up at an edge it does.
    func testStaysOnTopAllRoundTheYard() {
        func piece(_ x: Double, _ y: Double, _ turn: Double, _ half: SIMD2<Double>, _ bottom: Double, _ top: Double) -> ColliderBox {
            let a = -turn * .pi / 180
            return ColliderBox(centre: SIMD2(x, y), axis: SIMD2(cos(a), sin(a)), half: half, bottom: bottom, top: top)
        }
        let crate = SIMD2(0.75, 0.6), pallets = SIMD2(0.6, 0.5)
        let boxes = [piece(0, 0, 0, SIMD2(3.029, 1.219), 0, 2.591), piece(3.81, 0.25, 0, crate, 0, 1.2), piece(3.81, 0.25, 3, crate, 1.2, 2.4),
                     piece(5.34, 0.25, 0, crate, 0, 1.2), piece(6.72, 0.1, 0, pallets, 0, 0.85), piece(-1.3, -1.95, 6, crate, 0, 1.2),
                     piece(-3.75, -0.5, -8, pallets, 0, 0.85)]
        let w = WalkerWorld(terrain: { _, _ in 0 }, boxes: boxes)
        var climbed = 0, wentDown = 0
        for (i, b) in boxes.enumerated() {
            for degrees in stride(from: 0.0, to: 360, by: 20) {
                for (aside, running) in [(-0.3, false), (0, false), (0.3, false), (0, true)] {
                    let d = SIMD2(cos(degrees * .pi / 180), sin(degrees * .pi / 180))
                    let p = b.centre - d * 2.2 + SIMD2(-d.y, d.x) * aside
                    guard !boxes.contains(where: { simd_distance($0.closest(p), p) < 0.65 }) else { continue }
                    var body = Body(x: p.x, y: p.y, world: w)
                    body.heading = atan2(d.x, d.y)
                    var highest = 0.0
                    func push(_ move: SIMD2<Double>, _ seconds: Double) {
                        for _ in 0..<Int(seconds * 60) {
                            body.update(move: move, running: running, faceTravel: true, yaw: 0, dt: 1 / 60, world: w)
                            if body.climb == nil && body.hop == nil { highest = Swift.max(highest, body.position.z) }
                        }
                    }
                    push(d, 5)
                    guard highest > 0.5 else { continue }
                    climbed += 1
                    let name = "piece \(i) at \(degrees)°, \(aside) aside, running \(running)"
                    XCTAssertGreaterThan(body.position.z, highest - 0.5, "\(name): held")
                    let up = body.position.z
                    push(.zero, 0.3)
                    push(d, 0.3)
                    push(.zero, 0.2)
                    XCTAssertGreaterThan(body.position.z, up - 0.5, "\(name): tapped")
                    push(d, 5)
                    if body.position.z < up - 0.5 { wentDown += 1 }
                }
            }
        }
        print("round the yard: climbed \(climbed) times, went down on a new push \(wentDown)")
        XCTAssertGreaterThan(climbed, 100)
        XCTAssertGreaterThan(wentDown, climbed / 2)
    }

    /// The cargo yard's way down: off the container onto the pallets against its end, taken on
    /// the spot, then off them; never reared up or turned over.
    func testComesDownAStackInLeaps() throws {
        // As they stand in the yard: a little skew, and only half in its way.
        for (y, turn) in [(0.0, 0.0), (0.5, -8 * Double.pi / 180), (-0.5, 0.0)] {
            let pallets = ColliderBox(centre: SIMD2(0.721, y), axis: SIMD2(cos(turn), sin(turn)), half: SIMD2(0.6, 0.5), bottom: 0, top: 0.85)
            let w = WalkerWorld(terrain: { _, _ in 0 }, boxes: [box(top: 2.59), pallets])
            let f = try leap(w, from: SIMD3(-2, 0, 2.59), after: 2)
            XCTAssertEqual(f[0].body.hop?.kind, .descent(face: true))
            XCTAssertTrue(f.contains { $0.body.hop == nil && abs($0.body.position.z - 0.85) < 1e-6 })
            XCTAssertEqual(f.last!.body.position.z, 0, accuracy: 1e-6)
            var fastest = 0.0
            for (a, b) in zip(f, f.dropFirst()) {
                let up = Gait.rotation(b.pose.parts[Self.pelvis]).columns.1.z
                XCTAssertLessThan(up, 0.6, "reared up at \(b.body.position)")
                for (m, n) in zip(a.pose.parts, b.pose.parts) {
                    let r = Gait.rotation(m).transpose * Gait.rotation(n)
                    fastest = Swift.max(fastest, acos(Swift.min(Swift.max((r.columns.0.x + r.columns.1.y + r.columns.2.z - 1) / 2, -1), 1)) * 180 / .pi)
                }
            }
            print(String(format: "down the stack at %.1f: fastest %.0f° a frame", y, fastest))
            XCTAssertLessThan(fastest, 50)
        }
    }

    static let pelvis = try! Skeleton.robotMacaque().index("pelvis")!

    func cases() -> [(String, WalkerWorld, SIMD3<Double>, Bool)] {
        let step = { (h: Double) in WalkerWorld(terrain: { x, _ in x > 0 ? h : 0 }) }
        var out: [(String, WalkerWorld, SIMD3<Double>, Bool)] = [
            ("up", step(0.85), SIMD3(-2.3, 0, 0), false), ("up a little", step(0.5), SIMD3(-2.1, 0, 0), false),
            ("up running", step(0.85), SIMD3(-4, 0, 0), true), ("from a stand", step(0.85), SIMD3(-0.65, 0, 0), false),
            ("down", step(-0.85), SIMD3(-2.2, 0, 0), false),
            ("gap", WalkerWorld(terrain: { x, _ in x > 0 && x < 0.7 ? -3 : 0 }), SIMD3(-2, 0, 0), false),
            ("eaves", WalkerWorld(terrain: { _, _ in 0 }, boxes: [box(top: 2.9, bottom: 2.7)]), SIMD3(-2, 0, 2.9), false),
        ]
        for top in Self.falls {
            for back in [2.0, 2.3] {
                out.append(("off \(top) from \(back)", WalkerWorld(terrain: { _, _ in 0 }, boxes: [box(top: top)]), SIMD3(-back, 0, top), false))
            }
        }
        return out
    }

    /// Hands and feet that are down stay where they are; no part snaps or jumps.
    func testNothingSlidesOrSnaps() throws {
        for (name, w, start, running) in cases() {
            let f = try leap(w, from: start, running: running)
            var fastest = 0.0, slip = 0.0, jump = 0.0, at = 0.0
            for (a, b) in zip(f, f.dropFirst()) {
                for (m, n) in zip(a.pose.parts, b.pose.parts) {
                    let r = Gait.rotation(m).transpose * Gait.rotation(n)
                    let turn = acos(Swift.min(Swift.max((r.columns.0.x + r.columns.1.y + r.columns.2.z - 1) / 2, -1), 1)) * 180 / .pi
                    if turn > fastest { fastest = turn; at = b.body.hop?.elapsed ?? -1 }
                }
                for l in 0..<4 {
                    let moved = simd_distance(a.pose.ball[l], b.pose.ball[l])
                    jump = Swift.max(jump, moved)
                    if a.pose.contact[l] && b.pose.contact[l] { slip = Swift.max(slip, moved) }
                }
            }
            print(String(format: "%@: fastest %.0f° a frame at %.2f s, slip %.3f m, furthest %.3f m", name, fastest, at, slip, jump))
            XCTAssertLessThan(fastest, 50, name)
            XCTAssertLessThan(slip, 0.012, name)
            XCTAssertLessThan(jump, 0.3, name)
        }
    }

    /// The trunk, knees and elbows stay out of the box all the way down it.
    func testStaysOutOfTheBox() throws {
        let s = try Skeleton.robotMacaque()
        let joints = ["pelvis", "chest", "head", "l_shank", "r_shank", "l_forearm", "r_forearm", "l_foot", "r_foot", "l_hand", "r_hand"].map { s.index($0)! }
        for top in Self.falls {
            let f = try leap(WalkerWorld(terrain: { _, _ in 0 }, boxes: [box(top: top)]), from: SIMD3(-2, 0, top), after: 0)
            for x in f {
                let p = x.body.position, h = x.body.heading
                for i in joints {
                    let q = Gait.apply(x.pose.parts[i], s.pivots[i])
                    let w = p + SIMD3(cos(h), -sin(h), 0) * q.x + SIMD3(sin(h), cos(h), 0) * q.y + SIMD3(0, 0, q.z)
                    XCTAssertFalse(w.x < -0.03 && w.z < top - 0.03, "top \(top): \(s.names[i]) in the box at \(x.body.hop?.elapsed ?? -1)")
                }
            }
        }
    }
}
