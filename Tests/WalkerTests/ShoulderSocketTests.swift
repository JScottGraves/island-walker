import XCTest
import simd
import IslandCore
@testable import Walker

/// The Meshy arms' shoulder balls sit in the Meshy chest's round shoulder sockets and turn
/// about their own centres: ball centre, socket centre and shoulder joint are one point, at
/// rest and in every pose.
final class ShoulderSocketTests: XCTestCase {
    static let model = try! StructureModel.named("robot-macaque")
    static let skeleton = try! Skeleton.robotMacaque()

    /// A part's vertices in the body frame (x right, y forward, z up).
    static func vertices(_ name: String) -> [SIMD3<Double>] {
        let part = model.parts.first { $0.name == name }!
        return part.vertices.map { i in
            let p = model.mesh.vertices[i].position
            return SIMD3(Double(p.x), -Double(p.y), Double(p.z))
        }
    }

    /// Least-squares sphere (centre, radius) through points.
    static func sphere(_ p: [SIMD3<Double>]) -> (SIMD3<Double>, Double) {
        // |p|² = 2 c·p + (r² − |c|²): solve the 4×4 normal equations.
        var a = simd_double4x4(), b = SIMD4<Double>()
        for q in p {
            let row = SIMD4(2 * q.x, 2 * q.y, 2 * q.z, 1)
            a += simd_double4x4(rows: [row * row.x, row * row.y, row * row.z, row * row.w])
            b += row * simd_length_squared(q)
        }
        let x = a.inverse * b
        let c = SIMD3(x.x, x.y, x.z)
        return (c, (x.w + simd_length_squared(c)).squareRoot())
    }

    /// Least-squares circle (centre (y, z), radius) through points' y and z.
    static func circle(_ p: [SIMD3<Double>]) -> SIMD2<Double> {
        var a = simd_double3x3(), b = SIMD3<Double>()
        for q in p {
            let row = SIMD3(2 * q.y, 2 * q.z, 1)
            a += simd_double3x3(rows: [row * row.x, row * row.y, row * row.z])
            b += row * (q.y * q.y + q.z * q.z)
        }
        let x = a.inverse * b
        return SIMD2(x.x, x.y)
    }

    /// The ball on top of an upper arm: a sphere fitted to the arm's vertices within 6 cm of
    /// the top of the arm (the ball's radius is 5 cm, and nothing else is up there).
    static func ball(_ side: String) -> (centre: SIMD3<Double>, radius: Double) {
        let v = vertices(side + "upper_arm")
        let top = v.map(\.z).max()!
        return sphere(v.filter { $0.z > top - 0.06 })
    }

    /// The socket on the chest's side: the circle of its rim (the chest's outermost 1.5 cm on
    /// that side, all of it the socket's rim and lip) and the rim's face.
    static func socket(_ sign: Double) -> (yz: SIMD2<Double>, x: Double) {
        let v = vertices("chest").filter { $0.x * sign > 0 }
        let out = v.map { $0.x * sign }.max()!
        let rim = v.filter { $0.x * sign > out - 0.015 }
        return (circle(rim), rim.map { $0.x * sign }.reduce(0, +) / Double(rim.count))
    }

    func testEachBallIsCentredInItsSocketOnTheShoulderJoint() throws {
        let s = Self.skeleton
        for (side, sign) in [("l_", 1.0), ("r_", -1.0)] {
            let (ball, radius) = Self.ball(side)
            let (yz, rimX) = Self.socket(sign)
            let joint = s.pivots[try XCTUnwrap(s.index(side + "upper_arm"))]
            print(String(format: "%@shoulder: ball (%.4f %.4f %.4f) r %.4f, joint (%.4f %.4f %.4f), socket rim y %.4f z %.4f face x %.4f",
                         side, ball.x, ball.y, ball.z, radius, joint.x, joint.y, joint.z, yz.x, yz.y, rimX))
            XCTAssertEqual(radius, 0.05, accuracy: 0.005, side)
            // The ball turns about its own centre: the joint.
            XCTAssertLessThan(simd_distance(ball, joint), 0.01, "\(side) ball \(ball) vs joint \(joint)")
            // Centred on the socket's rim, seated in it: its centre just out from the rim's face.
            XCTAssertLessThan(simd_distance(SIMD2(ball.y, ball.z), yz), 0.01, "\(side) ball \(ball) vs socket \(yz)")
            XCTAssertEqual(ball.x * sign - rimX, 0.0075, accuracy: 0.0075, "\(side) ball \(ball.x) vs rim face \(rimX)")
        }
    }

    /// Walking, galloping, sprinting, sliding and standing (the clips), the ball stays in the socket.
    func testTheBallStaysInTheSocketInEveryPose() throws {
        let s = Self.skeleton
        var widest = 0.0
        func check(_ parts: [simd_double4x4], _ what: String) {
            for (side, sign) in [("l_", 1.0), ("r_", -1.0)] {
                let ball = Self.ball(side).centre, (yz, _) = Self.socket(sign)
                let socket = SIMD3(ball.x, yz.x, yz.y)
                let a = parts[s.index(side + "upper_arm")!] * SIMD4(ball, 1), b = parts[s.chest] * SIMD4(socket, 1)
                widest = Swift.max(widest, simd_distance(a, b))
                XCTAssertLessThan(simd_distance(a, b), 0.01, "\(side) \(what)")
            }
        }
        for speed in [1.6, 4.5, 6.3] {
            var gait = Gait(skeleton: s, position: .zero, heading: 0, ground: { _, _ in 0 })
            var y = 0.0
            for k in 0..<240 {
                y += speed / 120
                let pose = gait.update(dt: 1.0 / 120, position: SIMD3(0, y, 0), heading: 0, velocity: SIMD2(0, speed),
                                       ground: { _, _ in 0 })
                if k % 4 == 0 { check(pose.parts, "at \(speed) m/s") }
            }
        }
        // Sliding down a 62° slope, scrabbling.
        let k = tan(62 * Double.pi / 180)
        let slope: (Double, Double) -> Double = { _, y in Swift.max(y, -6) * k }
        var gait = Gait(skeleton: s, position: .zero, heading: 0, ground: slope)
        var y = 0.0
        for i in 0..<240 {
            y -= 2.0 / 60
            let pose = gait.update(dt: 1.0 / 60, position: SIMD3(0, y, slope(0, y)), heading: 0, velocity: SIMD2(0, -2),
                                   ground: slope, sliding: 1)
            if i % 4 == 0 { check(pose.parts, "sliding") }
        }
        let clips = try Clips.robotMacaque(skeleton: s)
        for name in Clips.Name.allCases {
            let clip = clips.clip(name)
            var t = 0.0
            while t <= clip.duration { check(clip.sample(at: t), "\(name) \(t) s"); t += 0.1 }
        }
        print(String(format: "shoulder: ball to socket at most %.1f mm", widest * 1000))
    }
}
