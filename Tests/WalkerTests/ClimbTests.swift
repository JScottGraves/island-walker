import XCTest
import simd
@testable import Walker

/// Climbing colliders 1–3 m high (crates, a shipping container, a shed's roof) and dropping off them.
final class ClimbTests: XCTestCase {
    static let dt = 1.0 / 120

    /// A box east of x = 0.5 (its west face there), `length` deep, 3 m wide, on flat ground.
    func box(top: Double, length: Double = 2, width: Double = 3) -> ColliderBox {
        ColliderBox(centre: SIMD2(0.5 + length / 2, 0), axis: SIMD2(1, 0), half: SIMD2(length / 2, width / 2), bottom: 0, top: top)
    }

    func world(_ boxes: ColliderBox...) -> WalkerWorld { WalkerWorld(terrain: { _, _ in 0 }, boxes: boxes) }

    /// Walks `move` for `seconds` (standing still once up a climb, `stopOnTop`: not walking on
    /// off a narrow top's far side), checking the trunk never passes through the box below its top.
    @discardableResult
    func walk(_ b: inout Body, _ w: WalkerWorld, move: SIMD2<Double>, seconds: Double, stopOnTop: Bool = false) -> [Body.State] {
        var states: [Body.State] = []
        for _ in 0..<Int(seconds / Self.dt) {
            let up = stopOnTop && states.contains(.climbing) && b.climb == nil
            b.update(move: up ? .zero : move, running: false, faceTravel: true, yaw: 0, dt: Self.dt, world: w)
            if states.last != b.state { states.append(b.state) }
            for x in w.boxes where x.contains(b.position.x, b.position.y) && b.position.z < x.top - 1e-6 {
                XCTAssertGreaterThan(b.position.z + Climb.middle, x.top, "trunk inside the box")
            }
        }
        return states
    }

    func testClimbsACrateTallerThanAHop() {
        let w = world(box(top: 1.2, length: 8))
        var b = Body(x: -1.5, y: 0, world: w)
        let states = walk(&b, w, move: SIMD2(1, 0), seconds: 4)
        XCTAssertTrue(states.contains(.climbing))
        XCTAssertFalse(states.contains(.hopping))
        XCTAssertEqual(b.position.z, 1.2, accuracy: 1e-6)
        XCTAssertGreaterThan(b.position.x, 1.0)
    }

    func testClimbsAShippingContainer() {
        let w = world(box(top: 2.59, length: 6.06, width: 2.44))
        var b = Body(x: -1.5, y: 0, world: w)
        let states = walk(&b, w, move: SIMD2(1, 0), seconds: 4.5)
        XCTAssertTrue(states.contains(.climbing))
        XCTAssertEqual(b.position.z, 2.59, accuracy: 1e-6)
    }

    func testTheClimbTakesLongerTheHigherItIs() {
        let low = Climb(from: .zero, to: SIMD3(1.15, 0, 1.2), face: SIMD2(0.5, 0), inward: SIMD2(1, 0), top: 1.2)
        let high = Climb(from: .zero, to: SIMD3(1.15, 0, 2.6), face: SIMD2(0.5, 0), inward: SIMD2(1, 0), top: 2.6)
        XCTAssertGreaterThan(high.duration, low.duration)
        XCTAssertGreaterThan(high.pitch(at: 0.4), low.pitch(at: 0.4))
        // The path starts where it stands and ends on the top, rising all the way.
        XCTAssertEqual(simd_distance(high.position(at: 0), .zero), 0, accuracy: 1e-9)
        var z = -1.0
        for k in 0...50 {
            let p = high.position(at: Double(k) / 50)
            XCTAssertGreaterThanOrEqual(p.z, z - 1e-9)
            z = p.z
        }
        XCTAssertEqual(z, 2.6, accuracy: 1e-9)
    }

    func testDoesntClimbBeyondItsReach() {
        let w = world(box(top: 3.2))
        var b = Body(x: -1.5, y: 0, world: w)
        let states = walk(&b, w, move: SIMD2(1, 0), seconds: 3)
        XCTAssertFalse(states.contains(.climbing))
        XCTAssertLessThanOrEqual(b.position.x, 0.5 - Body.radius + 1e-6)
        XCTAssertEqual(b.position.z, 0, accuracy: 1e-6)
    }

    func testDoesntClimbATopTooSmallToStandOn() {
        // A 1.5 m post 0.6 m across.
        let post = ColliderBox(centre: SIMD2(0.8, 0), axis: SIMD2(1, 0), half: SIMD2(0.3, 0.3), bottom: 0, top: 1.5)
        let w = world(post)
        var b = Body(x: -1.5, y: 0, world: w)
        let states = walk(&b, w, move: SIMD2(1, 0), seconds: 3)
        XCTAssertFalse(states.contains(.climbing))
        XCTAssertEqual(b.position.z, 0, accuracy: 1e-6)
    }

    func testDoesntClimbWalkingAlongAFace() {
        let w = world(box(top: 1.5, length: 2, width: 20))
        var b = Body(x: -0.1, y: -5, world: w)
        // North, along the west face, nudging a little into it.
        let states = walk(&b, w, move: simd_normalize(SIMD2(0.25, 1)), seconds: 3)
        XCTAssertFalse(states.contains(.climbing))
        XCTAssertEqual(b.position.z, 0, accuracy: 1e-6)
    }

    func testClimbsAStackOneCrateAtATime() {
        // A 1.2 m crate, and beyond it two stacked (2.4 m): onto the first, then up again.
        let one = ColliderBox(centre: SIMD2(1.25, 0), axis: SIMD2(1, 0), half: SIMD2(0.75, 1.5), bottom: 0, top: 1.2)
        let two = ColliderBox(centre: SIMD2(7, 0), axis: SIMD2(1, 0), half: SIMD2(5, 1.5), bottom: 0, top: 2.4)
        let w = world(one, two)
        var b = Body(x: -1.5, y: 0, world: w)
        walk(&b, w, move: SIMD2(1, 0), seconds: 6)
        XCTAssertEqual(b.position.z, 2.4, accuracy: 1e-6)
    }

    func testClimbsFromACrateOntoAContainerBesideIt() {
        // A crate (1.2 m) 0.2 m short of the container's side; stood on it, walking on at the
        // container: across the gap and up (the crate's edge stops it short of the container).
        let crate = ColliderBox(centre: SIMD2(0, 0), axis: SIMD2(1, 0), half: SIMD2(0.6, 0.75), bottom: 0, top: 1.2)
        let container = ColliderBox(centre: SIMD2(0.8 + 1.219, 0), axis: SIMD2(1, 0), half: SIMD2(1.219, 3.029), bottom: 0, top: 2.591)
        let w = world(crate, container)
        var b = Body(x: -0.1, y: 0, world: w)
        b.position.z = 1.2
        b.heading = .pi / 2
        // (Stopping once up: walking on, it would cross the 2.4 m top and drop off its far side.)
        let states = walk(&b, w, move: SIMD2(1, 0), seconds: 3, stopOnTop: true)
        XCTAssertTrue(states.contains(.climbing))
        XCTAssertFalse(states.contains(.hopping))
        XCTAssertEqual(b.position.z, 2.591, accuracy: 1e-6)
    }

    func testClimbsAShedRoofOverItsEaves() {
        // Walls 3 m deep east of x = 0.5, 2.45 m high; over them a lean-to roof in four strips,
        // its eaves 0.35 m out, 2.9 m at the front (west) falling 0.1 m a strip.
        let walls = ColliderBox(centre: SIMD2(2, 0), axis: SIMD2(1, 0), half: SIMD2(1.5, 2.1), bottom: 0, top: 2.45)
        let roof = (0..<4).map { k in
            ColliderBox(centre: SIMD2(0.6 + 0.9 * Double(k), 0), axis: SIMD2(1, 0), half: SIMD2(0.45, 2.3),
                        bottom: 2.6 - 0.1 * Double(k) - 0.3, top: 2.9 - 0.1 * Double(k))
        }
        let w = WalkerWorld(terrain: { _, _ in 0 }, boxes: [walls] + roof)
        var b = Body(x: -1.5, y: 0, world: w)
        var footing: Double?
        var climbed = false
        for _ in 0..<Int(6 / Self.dt) {
            // Stopping once it's up.
            if let c = b.climb { footing = c.footing; climbed = true } else if climbed { break }
            b.update(move: SIMD2(1, 0), running: false, faceTravel: true, yaw: 0, dt: Self.dt, world: w)
        }
        // In under the eaves, its feet on the wall 0.35 m in from them; up on the roof.
        XCTAssertEqual(try XCTUnwrap(footing), 0.35, accuracy: 1e-6)
        XCTAssertGreaterThan(b.position.z, 2.75)
        XCTAssertGreaterThan(b.position.x, 0.5)
    }

    func testDropsOffTheTopOfAContainer() {
        let c = box(top: 2.59, length: 6.06, width: 2.44)
        let w = world(c)
        var b = Body(x: 3.5, y: 0, world: w)
        b.position.z = 2.59
        XCTAssertEqual(b.position.z, w.ground(3.5, 0, feet: 2.59))
        // West, off its end.
        let states = walk(&b, w, move: SIMD2(-1, 0), seconds: 4)
        XCTAssertTrue(states.contains(.hopping))
        XCTAssertFalse(states.contains(.falling))
        XCTAssertEqual(b.position.z, 0, accuracy: 1e-6)
        XCTAssertLessThan(b.position.x, 0.5)
    }

    func testStillStopsAtTheEdgeOfATerrainDrop() {
        let w = WalkerWorld(terrain: { x, _ in x > 0 ? -2 : 0 })
        var b = Body(x: -2, y: 0, world: w)
        walk(&b, w, move: SIMD2(1, 0), seconds: 3)
        XCTAssertEqual(b.position.z, 0, accuracy: 1e-6)
        XCTAssertLessThan(b.position.x, 0)
    }

    /// The gait on a climb: the hands on the top edge while it pulls itself up, every part's
    /// pose finite, and the feet planted on the top once it's up.
    func testHandsGripTheEdgeWhileItPullsUp() throws {
        let skeleton = try Skeleton.robotMacaque()
        for top in [1.2, 2.59, 2.9] {
            let w = world(box(top: top, length: 3))
            var b = Body(x: -1.5, y: 0, world: w)
            var gait: Gait?
            var gripped = 0, frames = 0
            var last: Gait.Pose?
            var climbed = false, up = false
            for _ in 0..<Int(6 / Self.dt) {
                // Stopping once it's up (not walking on off the far side).
                if b.climb != nil { climbed = true } else if climbed { up = true }
                b.update(move: up ? .zero : SIMD2(1, 0), running: false, faceTravel: true, yaw: 0, dt: Self.dt, world: w)
                let feet = b.position.z
                let ground = { (x: Double, y: Double) in w.ground(x, y, feet: feet) }
                if gait == nil { gait = Gait(skeleton: skeleton, position: b.position, heading: b.heading, ground: ground) }
                let pose = gait!.update(dt: Self.dt, position: b.position, heading: b.heading, velocity: b.velocity,
                                        ground: ground, air: b.air, climb: b.climb, leap: b.hop)
                for m in pose.parts { for c in 0..<4 { for r in 0..<4 { XCTAssertTrue(m[c][r].isFinite) } } }
                // (From the reach on: on a high edge the hands get there as the spring does.)
                if let c = b.climb, c.progress > 0.32, c.progress < 0.64 {
                    frames += 1
                    // Both hands within 6 cm of the edge (in reach: not pulled off it by the arm).
                    if [2, 3].allSatisfy({ abs(pose.ball[$0].z - top) < 0.06 && abs(pose.ball[$0].x - 0.5) < 0.15 }) { gripped += 1 }
                }
                last = pose
            }
            XCTAssertGreaterThan(frames, 10)
            XCTAssertGreaterThan(Double(gripped) / Double(frames), 0.9, "top \(top)")
            XCTAssertEqual(b.position.z, top, accuracy: 1e-6)
            for l in 0..<4 { XCTAssertEqual(last!.ball[l].z, top, accuracy: 0.05) }
        }
    }

    /// Every frame of a climb of `top` m, and a second of walking on after it.
    func frames(top: Double, rate: Double = 120) throws -> [(body: Body, pose: Gait.Pose, down: [Bool])] {
        let skeleton = try Skeleton.robotMacaque()
        let w = world(box(top: top, length: 8))
        var b = Body(x: -1.5, y: 0, world: w)
        var gait: Gait?
        var out: [(body: Body, pose: Gait.Pose, down: [Bool])] = []
        var after = 0.0, climbed = false
        for _ in 0..<Int(8 * rate) where after < 1 {
            b.update(move: SIMD2(1, 0), running: false, faceTravel: true, yaw: 0, dt: 1 / rate, world: w)
            let feet = b.position.z
            let ground = { (x: Double, y: Double) in w.ground(x, y, feet: feet) }
            if gait == nil { gait = Gait(skeleton: skeleton, position: b.position, heading: b.heading, ground: ground) }
            let pose = gait!.update(dt: 1 / rate, position: b.position, heading: b.heading, velocity: b.velocity,
                                    ground: ground, air: b.air, climb: b.climb, leap: b.hop)
            if b.climb != nil { climbed = true } else if climbed { after += 1 / rate }
            if climbed { out.append((b, pose, pose.contact)) }
        }
        return out
    }

    /// Hands and feet that are down stay where they are, on the ground, the face and the top.
    func testNothingSlidesOnTheClimb() throws {
        for top in [1.2, 1.6, 2.0, 2.59, 3.0] {
            let f = try frames(top: top)
            for (a, b) in zip(f, f.dropFirst()) where b.body.climb != nil {
                for l in 0..<4 where a.down[l] && b.down[l] && b.body.climb!.progress > 0.07 {
                    XCTAssertLessThan(simd_distance(a.pose.ball[l], b.pose.ball[l]), 0.012,
                                      "top \(top) limb \(l) at \(b.body.climb!.progress)")
                }
            }
        }
    }

    /// No joint snaps: no part turns more than 75° in a sixtieth of a second, climbing or as
    /// the walk picks up from it, and the hands and feet don't jump.
    func testTheClimbIsSmooth() throws {
        for top in [1.2, 1.6, 2.0, 2.59, 3.0] {
            let f = try frames(top: top, rate: 60)
            for (a, b) in zip(f, f.dropFirst()) {
                let at = b.body.climb.map { "\($0.progress)" } ?? "after"
                for (i, (m, n)) in zip(a.pose.parts, b.pose.parts).enumerated() {
                    let r = Gait.rotation(m).transpose * Gait.rotation(n)
                    let c = (r.columns.0.x + r.columns.1.y + r.columns.2.z - 1) / 2
                    let turn = acos(Swift.min(Swift.max(c, -1), 1)) * 180 / .pi
                    XCTAssertLessThan(turn, 75, "top \(top) part \(i) at \(at)")
                }
                for l in 0..<4 { XCTAssertLessThan(simd_distance(a.pose.ball[l], b.pose.ball[l]), 0.25, "top \(top) limb \(l) at \(at)") }
            }
        }
    }

    /// One hand catches the edge before the other, and the hind feet push in turn; it walks on
    /// off the climb without stopping.
    func testLimbsMoveInTurnAndItWalksOn() throws {
        for top in [1.2, 2.59] {
            let f = try frames(top: top)
            var caught: [Double?] = [nil, nil]
            for x in f {
                guard let c = x.body.climb, c.progress > 0.1 else { continue }
                for h in 0..<2 where caught[h] == nil && x.down[2 + h] && x.pose.ball[2 + h].z > top - 0.1 { caught[h] = c.elapsed }
            }
            let left = try XCTUnwrap(caught[0]), right = try XCTUnwrap(caught[1])
            XCTAssertGreaterThan(abs(left - right), 0.04, "top \(top)")
            for x in f where x.body.climb == nil { XCTAssertGreaterThan(x.body.speed, 0.5, "top \(top)") }
        }
    }
}
