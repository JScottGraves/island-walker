import XCTest
import simd
@testable import Walker

/// `POSE_DUMP=DIR swift test --filter PoseDumpTests` writes the body's pose, frame by frame
/// (60 a second), for a few hops and falls on made-up ground, as JSON for
/// `scripts/pose_replay.py` to render in Blender. Skipped otherwise.
final class PoseDumpTests: XCTestCase {
    func testDump() throws {
        guard let dir = ProcessInfo.processInfo.environment["POSE_DUMP"] else { throw XCTSkip("POSE_DUMP not set") }
        let air = AirTests()
        let cases: [(String, Double, SIMD3<Double>, SIMD2<Double>, Bool, Double)] = [
            ("hop-up", 0.8, SIMD3(-2.5, 0, 0), SIMD2(1, 0), false, 3.5),
            ("hop-up-run", 0.8, SIMD3(-5, 0, 0), SIMD2(1, 0), true, 2.5),
            ("hop-down", -0.8, SIMD3(-2.5, 0, 0), SIMD2(1, 0), false, 3.5),
            ("fall", 0, SIMD3(0, 0, 3), SIMD2(0, 0), false, 2.5),
        ]
        for (name, ledge, start, move, running, seconds) in cases {
            let frames = air.run(air.ledge(ledge), from: start, move: move, running: running, seconds: seconds, settle: 0.5)
            let rows = frames.map { f -> [String: Any] in
                [
                    "t": f.t, "air": f.body.air.map { "\($0)" } ?? "", "position": [f.body.position.x, f.body.position.y, f.body.position.z],
                    "heading": f.body.heading,
                    "parts": f.pose.parts.map { m in (0..<4).flatMap { c in (0..<4).map { r in m[c][r] } } },
                ]
            }
            let json: [String: Any] = ["name": name, "ledge": ledge, "names": AirTests.skeleton.names, "frames": rows]
            let data = try JSONSerialization.data(withJSONObject: json)
            try data.write(to: URL(fileURLWithPath: dir).appendingPathComponent(name + ".json"))
        }
    }
}
