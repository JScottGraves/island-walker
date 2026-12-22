import XCTest
import simd
@testable import Walker

/// Standing up on a box: every hand and foot on its top and the trunk level, wherever on it
/// and whichever way it stops.
final class StanceTests: XCTestCase {
    /// Climbs a side of a crate from `start` (its own frame), wanders on the top by `pushes`
    /// (direction, seconds, running), stopping after each, and hands each stop to `check`.
    private func wander(box: ColliderBox, from start: SIMD2<Double>, pushes: [(Double, Double, Bool)], skeleton: Skeleton,
                        check: (Body, Gait.Pose, String) -> Void) {
        let w = WalkerWorld(terrain: { _, _ in 0 }, boxes: [box])
        let at = box.world(start), toward = simd_normalize(box.centre - at)
        var b = Body(x: at.x, y: at.y, world: w)
        b.heading = atan2(toward.x, toward.y)
        var gait = Gait(skeleton: skeleton, position: b.position, heading: b.heading, ground: { _, _ in 0 })
        func run(_ move: SIMD2<Double>, _ seconds: Double, _ running: Bool = false) -> Gait.Pose {
            var pose: Gait.Pose!
            for _ in 0..<Swift.max(Int(seconds * 60), 1) {
                b.update(move: move, running: running, faceTravel: true, yaw: 0, dt: 1 / 60, world: w)
                let feet = b.position.z
                pose = gait.update(dt: 1 / 60, position: b.position, heading: b.heading, velocity: b.velocity,
                                   ground: { w.ground($0, $1, feet: feet) }, air: b.air, climb: b.climb, leap: b.hop)
            }
            return pose
        }
        var k = 0
        while k < 300, b.climb != nil || b.position.z < box.top - 0.01 { _ = run(toward, 1 / 60); k += 1 }
        for (n, (angle, seconds, running)) in pushes.enumerated() {
            _ = run(SIMD2(cos(angle), sin(angle)), seconds, running)
            let pose = run(.zero, 1.6)
            guard abs(b.position.z - box.top) < 0.01, b.climb == nil, b.hop == nil else { return }
            check(b, pose, "from \(start), \(pushes[...n])")
        }
    }

    func testStandsWithEveryFootOnTheBox() throws {
        let skeleton = try Skeleton.robotMacaque()
        let sizes = [SIMD3(0.75, 0.6, 1.2), SIMD3(0.6, 0.5, 0.85), SIMD3(3.029, 1.219, 2.591)]
        var stops = 0
        for (n, size) in sizes.enumerated() {
            let box = ColliderBox(centre: SIMD2(0.3, -0.2), axis: SIMD2(cos(0.4), sin(0.4)), half: SIMD2(size.x, size.y), bottom: 0, top: size.z)
            for k in 0..<48 {
                let across = k % 4 < 2, side = k % 2 == 0 ? 1.0 : -1.0, along = Double(k % 3 - 1) * 0.3
                let start = across ? SIMD2(along, side * (size.y + 1.2)) : SIMD2(side * (size.x + 1.2), along)
                let turn = Double(k) * 2.399963
                let pushes = [(turn, 0.15 + Double(k % 5) * 0.1, false), (turn + 2.1, 0.3, k % 6 == 0), (turn + 3.9, 0.12, false), (turn - 0.8, 0.5, false)]
                wander(box: box, from: start, pushes: pushes, skeleton: skeleton) { b, pose, how in
                    stops += 1
                    let foot = pose.ball.allSatisfy { box.contains($0.x, $0.y) && abs($0.z - box.top) < 0.12 }
                    // How the trunk lies: its forward axis' slope and its side axis'.
                    let trunk = pose.parts[skeleton.pelvis]
                    let tilt = Swift.max(abs(asin(trunk.columns.1.z)), abs(asin(trunk.columns.0.z))) * 180 / .pi
                    XCTAssertTrue(foot, "box \(n) \(how): feet \(pose.ball)")
                    XCTAssertLessThan(tilt, 12, "box \(n) \(how)")
                }
            }
        }
        XCTAssertGreaterThan(stops, 200)
    }
}
