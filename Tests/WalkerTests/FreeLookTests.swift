import XCTest
import simd
@testable import Walker

/// Left button held: the camera orbits freely while steering keeps the heading it had at the
/// press; let go, it swings back behind the body.
final class FreeLookTests: XCTestCase {
    static let flat = WalkerWorld(terrain: { _, _ in 0 })
    let dt = 1.0 / 60

    func angle(_ a: Double, _ b: Double) -> Double {
        var d = (a - b).truncatingRemainder(dividingBy: 2 * .pi)
        if d > .pi { d -= 2 * .pi } else if d < -.pi { d += 2 * .pi }
        return d
    }

    func testSteeringStaysFrozenWhileTheCameraOrbits() {
        var camera = ChaseCamera(yaw: 0.3, pitch: -0.2)
        XCTAssertEqual(camera.steeringYaw, 0.3)
        camera.beginFreeLook()
        XCTAssertTrue(camera.freeLooking)
        camera.look(yaw: 2.0, pitch: 0.3)
        camera.look(yaw: 0.5, pitch: 0)
        XCTAssertEqual(camera.yaw, 2.8, accuracy: 1e-9)
        XCTAssertEqual(camera.steeringYaw, 0.3, accuracy: 1e-9)
    }

    func testTheBodyKeepsWalkingTheFrozenWayWhileTheCameraLooksAside() {
        let world = Self.flat
        var body = Body(x: 0, y: 0, world: world)
        var camera = ChaseCamera(yaw: 0, pitch: -0.2)
        camera.beginFreeLook()
        camera.look(yaw: 1.6, pitch: 0)  // looking east
        for _ in 0..<180 {
            let y = camera.steeringYaw
            body.update(move: SIMD2(sin(y), cos(y)), running: false, faceTravel: true, yaw: y, dt: dt, world: world)
            _ = camera.update(body: body, world: world, running: false, dt: dt)
        }
        // Still heading north.
        XCTAssertGreaterThan(body.position.y, 2)
        XCTAssertLessThan(abs(body.position.x), 0.05)
        XCTAssertEqual(camera.yaw, 1.6, accuracy: 1e-9)
    }

    func testRunningDoesNotSwingTheCameraWhileHeld() {
        let world = Self.flat
        var body = Body(x: 0, y: 0, world: world)
        var camera = ChaseCamera(yaw: 0, pitch: -0.2)
        camera.beginFreeLook()
        camera.look(yaw: 2.5, pitch: 0)
        for _ in 0..<300 {
            body.update(move: SIMD2(0, 1), running: true, faceTravel: true, yaw: 0, dt: dt, world: world)
            _ = camera.update(body: body, world: world, running: true, dt: dt)
        }
        XCTAssertEqual(camera.yaw, 2.5, accuracy: 1e-9)
    }

    func testReleaseSwingsBackBehindEasedTheShortWayRound() {
        let world = Self.flat
        let body = Body(x: 0, y: 0, world: world)  // heading north
        var camera = ChaseCamera(yaw: 0, pitch: -0.2)
        camera.beginFreeLook()
        camera.look(yaw: 4.0, pitch: 0)  // 4 rad clockwise: back is 2.28 rad anticlockwise... the short way
        XCTAssertEqual(angle(camera.yaw, 0), 4.0 - 2 * .pi, accuracy: 1e-9)
        camera.endFreeLook()
        XCTAssertFalse(camera.freeLooking)
        var offsets = [angle(camera.yaw, body.heading)]
        for _ in 0..<Int(ChaseCamera.swingBack / dt) + 2 {
            _ = camera.update(body: body, world: world, running: false, dt: dt)
            offsets.append(angle(camera.yaw, body.heading))
        }
        // Not a snap: the first frame moves little (eased in).
        XCTAssertLessThan(abs(offsets[1] - offsets[0]), 0.05)
        // Monotonic towards zero from the negative side: the short way, never overshooting.
        for (a, b) in zip(offsets, offsets.dropFirst()) {
            XCTAssertGreaterThanOrEqual(b, a - 1e-9)
            XCTAssertLessThanOrEqual(b, 1e-9)
        }
        // Halfway through, about half way back; done by the end.
        let half = Int(ChaseCamera.swingBack / 2 / dt)
        XCTAssertEqual(offsets[half] / offsets[0], 0.5, accuracy: 0.1)
        XCTAssertEqual(offsets.last!, 0, accuracy: 1e-6)
        XCTAssertGreaterThanOrEqual(ChaseCamera.swingBack, 0.4)
        XCTAssertLessThanOrEqual(ChaseCamera.swingBack, 0.6)
    }

    func testSteeringHandsBackToTheCameraOnceTheSwingEnds() {
        let world = Self.flat
        let body = Body(x: 0, y: 0, world: world)
        var camera = ChaseCamera(yaw: 0, pitch: -0.2)
        camera.beginFreeLook()
        camera.look(yaw: 1.0, pitch: 0)
        camera.endFreeLook()
        _ = camera.update(body: body, world: world, running: false, dt: dt)
        // Mid-swing: still the frozen heading, so held keys don't lurch with the camera.
        XCTAssertEqual(camera.steeringYaw, 0, accuracy: 1e-9)
        for _ in 0..<60 { _ = camera.update(body: body, world: world, running: false, dt: dt) }
        XCTAssertEqual(camera.steeringYaw, camera.yaw, accuracy: 1e-9)
        // Back to normal: the mouse steers again.
        camera.look(yaw: 0.4, pitch: 0)
        XCTAssertEqual(camera.steeringYaw, camera.yaw, accuracy: 1e-9)
    }

    func testTheMouseDuringTheSwingTakesOverAtOnce() {
        let world = Self.flat
        let body = Body(x: 0, y: 0, world: world)
        var camera = ChaseCamera(yaw: 0, pitch: -0.2)
        camera.beginFreeLook()
        camera.look(yaw: 1.0, pitch: 0)
        camera.endFreeLook()
        _ = camera.update(body: body, world: world, running: false, dt: dt)
        camera.look(yaw: 0.2, pitch: 0)
        let yaw = camera.yaw
        _ = camera.update(body: body, world: world, running: false, dt: dt)
        XCTAssertEqual(camera.yaw, yaw, accuracy: 1e-9)
        XCTAssertEqual(camera.steeringYaw, camera.yaw, accuracy: 1e-9)
    }
}
