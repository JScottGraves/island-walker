import XCTest
import simd
@testable import Walker

final class ChaseCameraTests: XCTestCase {
    static let flat = WalkerWorld(terrain: { _, _ in 0 })

    func settle(_ camera: inout ChaseCamera, _ body: Body, _ world: WalkerWorld, seconds: Double = 3,
                running: Bool = false) -> ChaseCamera.View {
        var view = camera.update(body: body, world: world, running: running, dt: 1.0 / 60)
        for _ in 0..<Int(seconds * 60) { view = camera.update(body: body, world: world, running: running, dt: 1.0 / 60) }
        return view
    }

    func testSitsBehindAndAboveTheBody() {
        let body = Body(x: 0, y: 0, world: Self.flat)
        var camera = ChaseCamera(yaw: 0, pitch: -0.2)
        let view = settle(&camera, body, Self.flat)
        // Looking north: behind is south; over the right shoulder, east of the body.
        XCTAssertLessThan(view.eye.y, -3)
        XCTAssertGreaterThan(view.eye.x, 0.2)
        XCTAssertGreaterThan(view.eye.z, 1.6)
        let pivot = SIMD3<Double>(0.4, 0, 1.6)
        XCTAssertEqual(simd_length(view.eye - pivot), 3.5, accuracy: 0.05)
        XCTAssertGreaterThan(view.forward.y, 0.9)
        XCTAssertEqual(view.bodyOpacity, 1)
    }

    /// Stood at the foot of a container with it behind: the camera rises over it rather than
    /// closing in on the body, looking down at it.
    func testRisesOverAColliderBehindTheBody() {
        // A 2.6 m container south of y = -0.7, the body facing north.
        let container = ColliderBox(centre: SIMD2(0, -2.0), axis: SIMD2(1, 0), half: SIMD2(3, 1.3), bottom: 0, top: 2.6)
        let world = WalkerWorld(terrain: { _, _ in 0 }, boxes: [container])
        let body = Body(x: 0, y: 0, world: world)
        var camera = ChaseCamera(yaw: 0, pitch: -0.2)
        let view = settle(&camera, body, world)
        XCTAssertGreaterThan(view.distance, ChaseCamera.nearest)
        XCTAssertGreaterThan(view.eye.z, 2.6 + ChaseCamera.clearance)
        XCTAssertEqual(view.bodyOpacity, 1)
        // At its foot it sees the pivot over the container's far edge, not just the roof.
        XCTAssertFalse(Self.hidden(by: container, from: view.eye, to: view.pivot))
        // Walked 2.5 m on, it sees the body down to its hips (`sightDrop` under the pivot).
        var c3 = ChaseCamera(yaw: 0, pitch: -0.2)
        let on = settle(&c3, Body(x: 0, y: 1.8, world: world), world)
        XCTAssertFalse(Self.hidden(by: container, from: on.eye, to: on.pivot - SIMD3(0, 0, ChaseCamera.sightDrop)))
        // Looking down towards the pivot.
        XCTAssertLessThan(view.forward.z, sin(-0.2))
        // A block too tall to rise over still pulls it in.
        let tall = ColliderBox(centre: SIMD2(0, -2.0), axis: SIMD2(1, 0), half: SIMD2(3, 1.3), bottom: 0, top: 8)
        let walled = WalkerWorld(terrain: { _, _ in 0 }, boxes: [tall])
        var c2 = ChaseCamera(yaw: 0, pitch: -0.2)
        XCTAssertLessThan(settle(&c2, Body(x: 0, y: 0, world: walled), walled).distance, 1.5)
    }

    func testStaysUnderTheCeilingIndoors() {
        // A room: floor above at 2.8–3.0 m, a wall 2 m behind the body up to it, the body
        // facing north. The camera pulls in under the ceiling; it never rises over the wall
        // into the room above.
        let ceiling = ColliderBox(centre: SIMD2(0, 0), axis: SIMD2(1, 0), half: SIMD2(4, 4), bottom: 2.8, top: 3.0)
        // Behind it a wall, or a solid block (a stair's side), near enough that the camera
        // can't stand far enough back under the ceiling.
        for (wall, y) in [(true, -2.1), (false, -2.1), (true, -1.2), (false, -1.2)] {
            let behind = ColliderBox(centre: SIMD2(0, y), axis: SIMD2(1, 0), half: SIMD2(4, 0.1), bottom: 0, top: 3.0, wall: wall)
            let world = WalkerWorld(terrain: { _, _ in 0 }, boxes: [ceiling, behind])
            for pitch in [-0.6, -0.2, 0.3] {
                var camera = ChaseCamera(yaw: 0, pitch: pitch)
                let view = settle(&camera, Body(x: 0, y: 0, world: world), world)
                XCTAssertLessThan(view.eye.z, 2.8, "wall \(wall) at \(y), pitch \(pitch)")
                XCTAssertGreaterThan(view.eye.y, y + 0.1, "wall \(wall) at \(y), pitch \(pitch)")
            }
        }
        // A crate under the ceiling (no wall): risen over only as far as the ceiling allows.
        let crate = ColliderBox(centre: SIMD2(0, -2.0), axis: SIMD2(1, 0), half: SIMD2(3, 1.3), bottom: 0, top: 1.2)
        let room = WalkerWorld(terrain: { _, _ in 0 }, boxes: [ceiling, crate])
        var camera = ChaseCamera(yaw: 0, pitch: -0.2)
        XCTAssertLessThan(settle(&camera, Body(x: 0, y: 0, world: room), room).eye.z, 2.8)
    }

    func testKeepsClearOfAWallAtTheShoulder() {
        // A wall along the body's right side (x = 0.45..0.65): the over-the-shoulder pivot
        // would be in it. The camera keeps its clearance from the wall, never inside.
        let wall = ColliderBox(centre: SIMD2(0.55, 0), axis: SIMD2(1, 0), half: SIMD2(0.1, 6), bottom: 0, top: 3.0, wall: true)
        let world = WalkerWorld(terrain: { _, _ in 0 }, boxes: [wall])
        for pitch in [-0.6, -0.2, 0.3] {
            var camera = ChaseCamera(yaw: 0, pitch: pitch)
            let view = settle(&camera, Body(x: 0, y: 0, world: world), world)
            XCTAssertLessThan(view.eye.x, 0.45 - ChaseCamera.clearance + 1e-6, "pitch \(pitch)")
        }
    }

    func testGoesFirstPersonWhereCrampedAndBackOut() {
        // Indoors, a wall 0.8 m behind the body: no room to stand back, so first person on its own.
        let wall = ColliderBox(centre: SIMD2(0, -0.9), axis: SIMD2(1, 0), half: SIMD2(4, 0.1), bottom: 0, top: 3, wall: true)
        let ceiling = ColliderBox(centre: SIMD2(0, 0), axis: SIMD2(1, 0), half: SIMD2(4, 4), bottom: 2.8, top: 3.0)
        let tight = WalkerWorld(terrain: { _, _ in 0 }, boxes: [wall, ceiling])
        var camera = ChaseCamera(yaw: 0, pitch: -0.2)
        let view = settle(&camera, Body(x: 0, y: 0, world: tight), tight)
        XCTAssertTrue(camera.cramped)
        XCTAssertEqual(view.bodyOpacity, 0)
        // In the open again: back out behind the body, drawn solid.
        let open = settle(&camera, Body(x: 0, y: 0, world: Self.flat), Self.flat)
        XCTAssertFalse(camera.cramped)
        XCTAssertEqual(open.bodyOpacity, 1)
        XCTAssertGreaterThan(open.distance, 3)
        // Outdoors by the same wall: third person, pulled in.
        let outside = WalkerWorld(terrain: { _, _ in 0 }, boxes: [wall])
        var c2 = ChaseCamera(yaw: 0, pitch: -0.2)
        let pinned = settle(&c2, Body(x: 0, y: 0, world: outside), outside)
        XCTAssertFalse(c2.cramped)
        // ...looking down past the head from over it, the body drawn whole (not see-through).
        XCTAssertEqual(pinned.bodyOpacity, 1, accuracy: 0.02)
        XCTAssertTrue(c2.clear(pinned.eye, world: outside, clearance: 0.46))
        // V's first person isn't left by the room coming back.
        camera.firstPerson = true
        XCTAssertEqual(settle(&camera, Body(x: 0, y: 0, world: Self.flat), Self.flat).bodyOpacity, 0)
    }

    /// In first person facing a wall close in front (under a window), the eye is drawn back
    /// into the body until the near plane clears the wall: no seeing into it.
    func testTheFirstPersonEyeKeepsOffAWall() {
        let wall = ColliderBox(centre: SIMD2(0, 0.85), axis: SIMD2(1, 0), half: SIMD2(4, 0.1), bottom: 0, top: 3, wall: true)
        let ceiling = ColliderBox(centre: SIMD2(0, 0), axis: SIMD2(1, 0), half: SIMD2(4, 4), bottom: 2.8, top: 3.0)
        let room = WalkerWorld(terrain: { _, _ in 0 }, boxes: [wall, ceiling])
        var camera = ChaseCamera(yaw: 0, pitch: 0)
        camera.firstPerson = true
        // Settled in first person in the room without the wall, then the wall comes up.
        let open = WalkerWorld(terrain: { _, _ in 0 }, boxes: [ceiling])
        var last: SIMD3<Double>? = settle(&camera, Body(x: 0, y: 0, world: open), open).eye
        XCTAssertFalse(camera.clear(last!, world: room, clearance: 0.46), "the head's eye would see into the wall")
        var worst = 0.0
        let body = Body(x: 0, y: 0, world: room)
        for _ in 0..<120 {
            let view = camera.update(body: body, world: room, running: false, dt: 1.0 / 60)
            if let last { worst = Swift.max(worst, simd_length(view.eye - last)) }
            last = view.eye
        }
        XCTAssertTrue(camera.clear(last!, world: room, clearance: 0.46))
        XCTAssertLessThan(worst, 0.1, "drawn back smoothly")
    }

    func testStandsCloserUnderACeiling() {
        let ceiling = ColliderBox(centre: SIMD2(0, 0), axis: SIMD2(1, 0), half: SIMD2(20, 20), bottom: 2.8, top: 3.0)
        let hall = WalkerWorld(terrain: { _, _ in 0 }, boxes: [ceiling])
        var camera = ChaseCamera(yaw: 0, pitch: 0)
        let view = settle(&camera, Body(x: 0, y: 0, world: hall), hall)
        XCTAssertEqual(view.distance, ChaseCamera.indoorDistance, accuracy: 0.05)
        XCTAssertFalse(camera.cramped)
    }

    /// Whether the sight line from a to b passes through box.
    static func hidden(by box: ColliderBox, from a: SIMD3<Double>, to b: SIMD3<Double>) -> Bool {
        (0...200).contains { k in
            let q = a + (b - a) * (Double(k) / 200)
            return box.contains(q.x, q.y) && q.z < box.top && q.z > box.bottom
        }
    }

    func testScrollKeepsTheDistanceInItsRange() {
        var camera = ChaseCamera(yaw: 0, pitch: 0)
        camera.zoom(by: 100)
        XCTAssertEqual(camera.distance, ChaseCamera.farthest)
        camera.zoom(by: -100)
        XCTAssertEqual(camera.distance, ChaseCamera.nearest)
    }

    func testPulledInFastByAWallBehindAndEasesOutSlowly() {
        let wall = WallSegment(a: SIMD2(-10, -2), b: SIMD2(10, -2), halfThickness: 0.1, top: 5)
        let world = WalkerWorld(terrain: { _, _ in 0 }, walls: [wall])
        let body = Body(x: 0, y: 0, world: world)
        var camera = ChaseCamera(yaw: 0, pitch: 0)
        let view = settle(&camera, body, world)
        XCTAssertGreaterThan(view.eye.y, -2 + 0.1)
        // The wall gone: the camera backs out over a second or more, not at once.
        var open = camera
        let next = open.update(body: body, world: Self.flat, running: false, dt: 1.0 / 60)
        XCTAssertLessThan(simd_length(next.eye - view.eye), 0.1)
        let later = settle(&open, body, Self.flat)
        XCTAssertLessThan(later.eye.y, -3)
    }

    func testNeverSeesThroughASlopeBehind() {
        // A 60° bank rising behind (south of) the body from 1 m away.
        let world = WalkerWorld(terrain: { _, y in Swift.max(0, -y - 1) * tan(60 * Double.pi / 180) })
        let body = Body(x: 0, y: 0, world: world)
        var camera = ChaseCamera(yaw: 0, pitch: -0.1)
        let view = settle(&camera, body, world)
        let eye = view.eye
        for k in 0..<16 {
            let a = Double(k) * .pi / 8
            for r in [0.2, 0.4, Walker.nearClearance] {
                XCTAssertGreaterThan(eye.z, world.terrain(eye.x + r * sin(a), eye.y + r * cos(a)) + 0.3)
            }
        }
    }

    func testFirstPersonPutsTheEyeInTheHead() {
        var body = Body(x: 0, y: 0, world: Self.flat)
        body.heading = 0
        var camera = ChaseCamera(yaw: 0, pitch: 0)
        _ = settle(&camera, body, Self.flat)
        camera.firstPerson = true
        let halfway = settle(&camera, body, Self.flat, seconds: 0.15)
        XCTAssertGreaterThan(halfway.eye.z, ChaseCamera.firstPersonEye + 0.05)
        let view = settle(&camera, body, Self.flat, seconds: 0.5)
        XCTAssertEqual(view.eye.z, ChaseCamera.firstPersonEye, accuracy: 1e-6)
        XCTAssertEqual(view.eye.x, 0, accuracy: 1e-6)
        XCTAssertGreaterThan(view.eye.y, 0.3)
        XCTAssertEqual(view.bodyOpacity, 0)
    }

    func testSwingsBehindWhenRunningWithoutTheMouse() {
        var body = Body(x: 0, y: 0, world: Self.flat)
        body.heading = .pi / 2   // running east
        body.velocity = SIMD2(Body.runSpeed, 0)
        var camera = ChaseCamera(yaw: 0, pitch: 0)
        _ = settle(&camera, body, Self.flat, seconds: 4, running: true)
        XCTAssertEqual(camera.yaw, .pi / 2, accuracy: 0.05)
        // Walking, it leaves the view alone.
        var still = ChaseCamera(yaw: 0, pitch: 0)
        _ = settle(&still, body, Self.flat, seconds: 4)
        XCTAssertEqual(still.yaw, 0, accuracy: 1e-9)
    }

    func testLooksOverTheBodyWithAWallRightBehind() {
        // Outdoors, a wall right behind: the camera can't stand back, so it climbs over the
        // head and looks down past it, the body drawn whole rather than faded see-through.
        let wall = WallSegment(a: SIMD2(-10, -0.7), b: SIMD2(10, -0.7), halfThickness: 0.05, top: 5)
        let world = WalkerWorld(terrain: { _, _ in 0 }, walls: [wall])
        let body = Body(x: 0, y: 0, world: world)
        var camera = ChaseCamera(yaw: 0, pitch: -0.3)
        let view = settle(&camera, body, world)
        XCTAssertEqual(view.bodyOpacity, 1, accuracy: 0.02)
        XCTAssertGreaterThan(view.eye.z, body.position.z + body.height + 0.5)
        XCTAssertFalse(camera.cramped)
    }
}
