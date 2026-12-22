import XCTest
import simd
@testable import Walker

/// Climbing colliders 1–2.7 m high (crates, a shipping container) and dropping off them.
final class ClimbTests: XCTestCase {
    static let dt = 1.0 / 120

    /// A box east of x = 0.5 (its west face there), `length` deep, 3 m wide, on flat ground.
    func box(top: Double, length: Double = 2, width: Double = 3) -> ColliderBox {
        ColliderBox(centre: SIMD2(0.5 + length / 2, 0), axis: SIMD2(1, 0), half: SIMD2(length / 2, width / 2), bottom: 0, top: top)
    }

    func world(_ boxes: ColliderBox...) -> WalkerWorld { WalkerWorld(terrain: { _, _ in 0 }, boxes: boxes) }

    /// Walks `move` for `seconds`, checking the trunk never passes through the box below its top.
    @discardableResult
    func walk(_ b: inout Body, _ w: WalkerWorld, move: SIMD2<Double>, seconds: Double) -> [Body.State] {
        var states: [Body.State] = []
        for _ in 0..<Int(seconds / Self.dt) {
            b.update(move: move, running: false, faceTravel: true, yaw: 0, dt: Self.dt, world: w)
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
        let w = world(box(top: 3))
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
        for top in [1.2, 2.59] {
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
                                        ground: ground, air: b.air, climb: b.climb)
                for m in pose.parts { for c in 0..<4 { for r in 0..<4 { XCTAssertTrue(m[c][r].isFinite) } } }
                if let c = b.climb, c.progress > 0.35, c.progress < 0.7 {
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
}
