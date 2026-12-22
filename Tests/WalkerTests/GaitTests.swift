import XCTest
import simd
@testable import Walker

/// The robot macaque's gait: timing from macaque data (research/macaque-gait.md), feet that
/// stay put in stance and clear the ground in swing, joints that stay joined.
final class GaitTests: XCTestCase {
    typealias Limb = Gait.Limb

    /// Walks (or runs) the gait in a straight line at `speed` along `direction` (heading,
    /// radians) for `seconds` at 120 Hz over `ground`, calling `each` with every pose.
    func stride(speed: Double, heading: Double = 0, seconds: Double, ground: @escaping (Double, Double) -> Double,
                start: SIMD2<Double> = .zero, each: (Double, SIMD3<Double>, Gait.Pose) -> Void) throws {
        let skeleton = try Skeleton.robotMacaque()
        let d = SIMD2(sin(heading), cos(heading))
        var p = start
        var gait = Gait(skeleton: skeleton, position: SIMD3(p.x, p.y, ground(p.x, p.y)), heading: heading, ground: ground)
        let dt = 1.0 / 120
        for k in 0..<Int(seconds * 120) {
            p += d * speed * dt
            let position = SIMD3(p.x, p.y, ground(p.x, p.y))
            let pose = gait.update(dt: dt, position: position, heading: heading, velocity: d * speed, ground: ground)
            each(Double(k) * dt, position, pose)
        }
    }

    static let flat: (Double, Double) -> Double = { _, _ in 0 }

    func testSkeletonComesFromTheModel() throws {
        let s = try Skeleton.robotMacaque()
        // 17 of the trunk, head and limbs (no battery pack), 11 bones a hand, 10 a foot, and the
        // four undrawn joints the hands and feet roll over.
        XCTAssertEqual(s.names.count, 17 + 2 * 11 + 2 * 10 + 4)
        let shank = try XCTUnwrap(s.index("l_shank"))
        // Body frame: x right, y forward, z up (Blender's frame): the left knee is ahead of the hip.
        XCTAssertEqual(s.pivots[shank], SIMD3(0.19, -0.10, 0.46), accuracy: 1e-4)
        XCTAssertEqual(s.parents[shank], s.index("l_thigh"))
    }

    /// At the measured walk (Fr 0.31): duty factors 0.59 fore and 0.575 hind, limb phase 0.66,
    /// footfalls in diagonal sequence (a hind foot, then the opposite forefoot).
    func testWalkTimingIsTheMacaques() {
        let v = (0.31 * 9.81 * Gait.legLength).squareRoot()
        let p = Gait.parameters(speed: v)
        XCTAssertEqual(p.froude, 0.31, accuracy: 1e-6)
        XCTAssertEqual(p.duty[Limb.leftFore.rawValue], 0.59, accuracy: 0.01)
        XCTAssertEqual(p.duty[Limb.leftHind.rawValue], 0.575, accuracy: 0.01)
        let lh = p.touchdown[Limb.leftHind.rawValue], lf = p.touchdown[Limb.leftFore.rawValue]
        var limbPhase = (lf - lh).truncatingRemainder(dividingBy: 1)
        if limbPhase < 0 { limbPhase += 1 }
        XCTAssertEqual(limbPhase, 0.66, accuracy: 0.01)
        // After the left hind: right fore, right hind, left fore.
        let order = Limb.allCases.sorted { a, b in
            func after(_ l: Limb) -> Double { var x = (p.touchdown[l.rawValue] - lh).truncatingRemainder(dividingBy: 1); if x < 0 { x += 1 }; return x }
            return after(a) < after(b)
        }
        XCTAssertEqual(order, [.leftHind, .rightFore, .rightHind, .leftFore])
        XCTAssertEqual(p.gallop, 0)
    }

    /// Slower walks stand longer on each foot (towards a primate's 0.75); the run is a gallop,
    /// every duty factor under a half, with a moment all four are off the ground.
    func testDutyFactorFallsWithSpeedIntoAGallop() {
        let slow = Gait.parameters(speed: 0.5), walk = Gait.parameters(speed: 1.6), run = Gait.parameters(speed: 4.5)
        XCTAssertGreaterThan(slow.duty[0], walk.duty[0] + 0.05)
        XCTAssertGreaterThan(slow.duty[0], 0.68)
        XCTAssertEqual(walk.froude, 1.6 * 1.6 / (9.81 * Gait.legLength), accuracy: 1e-9)
        XCTAssertEqual(walk.gallop, 0)
        XCTAssertEqual(run.gallop, 1)
        XCTAssertTrue(run.duty.allSatisfy { $0 < 0.5 })
        // Some phase of the stride with no limb in stance.
        let airborne = (0..<200).contains { k -> Bool in
            let t = Double(k) / 200
            return Limb.allCases.allSatisfy { l in
                var x = (t - run.touchdown[l.rawValue]).truncatingRemainder(dividingBy: 1)
                if x < 0 { x += 1 }
                return x >= run.duty[l.rawValue]
            }
        }
        XCTAssertTrue(airborne)
        XCTAssertGreaterThan(run.stride, walk.stride)
        XCTAssertGreaterThan(run.frequency, walk.frequency)
        XCTAssertEqual(walk.stride * walk.frequency, 1.6, accuracy: 1e-9)
    }

    /// A part's joint is where its parent puts it, in every pose: limbs stay attached.
    func testJointsStayJoined() throws {
        let s = try Skeleton.robotMacaque()
        for speed in [0.0, 1.6, 4.5] {
            try stride(speed: speed, seconds: 3, ground: Self.flat) { _, _, pose in
                for i in s.names.indices {
                    guard let p = s.parents[i] else { continue }
                    let mine = pose.parts[i] * SIMD4(s.pivots[i], 1), theirs = pose.parts[p] * SIMD4(s.pivots[i], 1)
                    XCTAssertLessThan(simd_distance(mine, theirs), 0.002, "\(s.names[i]) at \(speed) m/s")
                }
            }
        }
    }

    /// Feet and hands stay where they landed for the whole of each stance, and clear the
    /// ground in swing: on the flat, up and across a 30° slope, walking and running.
    func testStanceFeetDoNotSlide() throws {
        let slope = tan(30 * Double.pi / 180)
        let grounds: [(String, (Double, Double) -> Double, Double)] = [
            ("flat", Self.flat, 0), ("uphill", { x, y in y * slope }, 0), ("across", { x, _ in x * slope }, 0),
        ]
        for (name, ground, heading) in grounds {
            for speed in [1.6, 4.5] {
                var planted: [SIMD3<Double>?] = Array(repeating: nil, count: 4)
                var worst = 0.0, highest = Array(repeating: -1.0, count: 4), below = 0.0
                try stride(speed: speed, heading: heading, seconds: 4, ground: ground) { t, _, pose in
                    guard t > 1 else { return }
                    for l in 0..<4 {
                        let b = pose.ball[l]
                        if pose.contact[l] {
                            if let p = planted[l] { worst = Swift.max(worst, simd_distance(p, b)) } else { planted[l] = b }
                        } else {
                            planted[l] = nil
                            highest[l] = Swift.max(highest[l], b.z - ground(b.x, b.y))
                            below = Swift.max(below, ground(b.x, b.y) - b.z)
                        }
                    }
                }
                XCTAssertLessThan(worst, 0.005, "\(name) \(speed) m/s: a planted foot moved \(worst) m")
                XCTAssertLessThan(below, 0.01, "\(name) \(speed) m/s: a swinging foot went \(below) m into the ground")
                XCTAssertTrue(highest.allSatisfy { $0 > 0.04 }, "\(name) \(speed) m/s: swing heights \(highest)")
            }
        }
    }

    /// On bumpy ground each planted foot or hand rests on the ground under it.
    func testFeetReachBumpyGround() throws {
        let bumpy: (Double, Double) -> Double = { x, y in 0.05 * sin(x * 3.1) * cos(y * 2.3) + 0.03 * sin(y * 7.0) }
        var worst = 0.0
        try stride(speed: 1.6, seconds: 4, ground: bumpy) { t, _, pose in
            guard t > 1 else { return }
            for l in 0..<4 where pose.contact[l] {
                let b = pose.ball[l]
                worst = Swift.max(worst, abs(b.z - bumpy(b.x, b.y)))
            }
        }
        XCTAssertLessThan(worst, 0.01)
    }

    /// Stopped, it settles: within a couple of seconds every limb is down and the pose holds.
    func testComesToRest() throws {
        let skeleton = try Skeleton.robotMacaque()
        var gait = Gait(skeleton: skeleton, position: .zero, heading: 0, ground: Self.flat)
        var y = 0.0
        for _ in 0..<240 {
            y += 1.6 / 120
            _ = gait.update(dt: 1.0 / 120, position: SIMD3(0, y, 0), heading: 0, velocity: SIMD2(0, 1.6), ground: Self.flat)
        }
        var last: Gait.Pose?
        for _ in 0..<360 { last = gait.update(dt: 1.0 / 120, position: SIMD3(0, y, 0), heading: 0, velocity: .zero, ground: Self.flat) }
        let still = try XCTUnwrap(last)
        XCTAssertEqual(still.contact, [true, true, true, true])
        let next = gait.update(dt: 1.0 / 120, position: SIMD3(0, y, 0), heading: 0, velocity: .zero, ground: Self.flat)
        for i in still.parts.indices {
            XCTAssertLessThan(simd_distance(still.parts[i].columns.3, next.parts[i].columns.3), 1e-4)
        }
        // And the feet came back under the body.
        for l in 0..<4 {
            let neutral = skeleton.neutralBall[l] + SIMD3(0, y, 0)
            XCTAssertLessThan(simd_distance(SIMD2(still.ball[l].x, still.ball[l].y), SIMD2(neutral.x, neutral.y)), 0.2)
        }
    }

    /// Turning on the spot steps the feet round with the body instead of wringing the legs.
    func testTurningOnTheSpotSteps() throws {
        let skeleton = try Skeleton.robotMacaque()
        var gait = Gait(skeleton: skeleton, position: .zero, heading: 0, ground: Self.flat)
        var pose: Gait.Pose?
        for k in 0..<480 {
            let heading = Swift.min(Double(k) / 120, 1.5)   // a quarter turn and a bit, then hold
            pose = gait.update(dt: 1.0 / 120, position: .zero, heading: heading, velocity: .zero, ground: Self.flat)
        }
        let p = try XCTUnwrap(pose)
        let h = 1.5
        for l in 0..<4 {
            let n = skeleton.neutralBall[l]
            let world = SIMD2(n.x * cos(h) + n.y * sin(h), -n.x * sin(h) + n.y * cos(h))
            XCTAssertLessThan(simd_distance(SIMD2(p.ball[l].x, p.ball[l].y), world), 0.2, "limb \(l)")
        }
    }

    /// Setting off from standing as the body does (10 m/s² up to a walk or a run), the trunk
    /// keeps its height: no limb is left so far behind that the body drops to reach it.
    func testSettingOffKeepsItsHeight() throws {
        let skeleton = try Skeleton.robotMacaque()
        for top in [1.6, 4.5] {
            var gait = Gait(skeleton: skeleton, position: .zero, heading: 0, ground: Self.flat)
            var y = 0.0, v = 0.0, lowest = Double.infinity, when = 0.0
            let dt = 1.0 / 120
            for k in 0..<Int(3 * 120) {
                v = Swift.min(v + 10 * dt, top)
                y += v * dt
                let pose = gait.update(dt: dt, position: SIMD3(0, y, 0), heading: 0, velocity: SIMD2(0, v), ground: Self.flat)
                let chest = pose.parts[skeleton.chest] * SIMD4(skeleton.pivots[skeleton.chest], 1)
                let hips = pose.parts[skeleton.pelvis] * SIMD4(skeleton.pivots[skeleton.pelvis], 1)
                let h = Swift.min(chest.z - skeleton.pivots[skeleton.chest].z, hips.z - skeleton.pivots[skeleton.pelvis].z)
                if h < lowest { lowest = h; when = Double(k) * dt }
            }
            XCTAssertGreaterThan(lowest, -0.15, "at \(top) m/s the trunk drops \(lowest) m at \(when) s")
        }
    }

    /// Run steadily, each limb's measured share of the stride on the ground and its touchdown
    /// (phase after the left hind's) are the data's. With GAIT_CSV=path set it writes the
    /// footfalls for scripts/gait_diagram.py: speed, time, stride phase, four contacts.
    func testFootfallsFollowTheData() throws {
        var csv = "speed,time,phase,lh,rh,lf,rf\n"
        for speed in [1.6, 4.5] {
            let target = Gait.parameters(speed: speed)
            var contacts: [(Double, [Bool])] = []
            try stride(speed: speed, seconds: 6, ground: Self.flat) { t, _, pose in
                guard t >= 3 else { return }
                contacts.append((t, pose.contact))
            }
            let period = 1 / target.frequency
            // Touchdowns: a limb's contact turning on.
            var downs = [[Double]](repeating: [], count: 4)
            for k in 1..<contacts.count {
                for l in 0..<4 where contacts[k].1[l] && !contacts[k - 1].1[l] { downs[l].append(contacts[k].0) }
            }
            for l in 0..<4 {
                let duty = Double(contacts.filter { $0.1[l] }.count) / Double(contacts.count)
                XCTAssertEqual(duty, target.duty[l], accuracy: 0.04, "\(speed) m/s limb \(l) duty")
                let first = try XCTUnwrap(downs[0].first)
                let mine = try XCTUnwrap(downs[l].first { $0 >= first })
                var offset = ((mine - first) / period).truncatingRemainder(dividingBy: 1)
                let expected = target.touchdown[l]
                if offset - expected > 0.5 { offset -= 1 }
                XCTAssertEqual(offset, expected, accuracy: 0.04, "\(speed) m/s limb \(l) touchdown")
            }
            for (t, c) in contacts {
                let phase = ((t - (downs[0].first ?? 0)) / period).truncatingRemainder(dividingBy: 1)
                csv += String(format: "%.1f,%.4f,%.4f,", speed, t, phase < 0 ? phase + 1 : phase)
                csv += c.map { $0 ? "1" : "0" }.joined(separator: ",") + "\n"
            }
        }
        if let path = ProcessInfo.processInfo.environment["GAIT_CSV"] {
            try csv.write(toFile: path, atomically: true, encoding: .utf8)
        }
    }

    /// Each joint turns no further from the modelled stance than a macaque's can bend:
    /// the limits of the skeletal macaque model in Leszczyk (2026, Appendix A), the largest
    /// of each joint's flexion and extension (hip 95°, knee 95°, ankle 60°, toes 85°, shoulder
    /// 120°, elbow 140°, wrist 90°, fingers 90°, lumbar 15° a segment, neck 30°), walking and
    /// galloping on the flat and up a 30° slope.
    func testJointsStayWithinAMacaquesRange() throws {
        let s = try Skeleton.robotMacaque()
        let limits: [String: Double] = [
            "thigh": 95, "shank": 95, "foot": 60, "toes": 85, "upper_arm": 120, "forearm": 140, "hand": 90,
            "fingers": 90, "abdomen": 15, "chest": 15, "neck": 30, "head": 30,
        ]
        let slope = tan(30 * Double.pi / 180)
        var widest: [String: Double] = [:]
        for (ground, speed) in [(Self.flat, 1.6), (Self.flat, 4.5), ({ (_: Double, y: Double) in y * slope }, 1.6)] {
            try stride(speed: speed, seconds: 4, ground: ground) { t, _, pose in
                guard t > 1 else { return }
                for (k, name) in s.names.enumerated() {
                    guard let parent = s.parents[k],
                          let limit = limits.first(where: { name.hasSuffix($0.key) })?.value else { continue }
                    // The joint's turn: the child's rotation relative to its parent's.
                    let a = pose.parts[parent], b = pose.parts[k]
                    let ra = simd_double3x3(SIMD3(a.columns.0.x, a.columns.0.y, a.columns.0.z),
                                            SIMD3(a.columns.1.x, a.columns.1.y, a.columns.1.z),
                                            SIMD3(a.columns.2.x, a.columns.2.y, a.columns.2.z))
                    let rb = simd_double3x3(SIMD3(b.columns.0.x, b.columns.0.y, b.columns.0.z),
                                            SIMD3(b.columns.1.x, b.columns.1.y, b.columns.1.z),
                                            SIMD3(b.columns.2.x, b.columns.2.y, b.columns.2.z))
                    let r = ra.transpose * rb
                    let trace = r.columns.0.x + r.columns.1.y + r.columns.2.z
                    let angle = acos(Swift.min(Swift.max((trace - 1) / 2, -1), 1)) * 180 / .pi
                    widest[name] = Swift.max(widest[name] ?? 0, angle)
                    XCTAssertLessThan(angle, limit, "\(name) turns \(angle)° at \(speed) m/s")
                }
            }
        }
        print("widest joint turns:", widest.sorted { $0.key < $1.key }.map { "\($0.key) \(Int($0.value))°" }.joined(separator: ", "))
    }

    /// On a 60° slope, up, down and across it, walking and scrambling, no part turns much
    /// faster than it does running on the flat, nor snaps from one frame to the next. (Up a
    /// steep slope the strides had grown quick and short, the trunk dropped and popped back
    /// as feet landed and lifted, and knees flipped from side to side: 7,500–10,000°/s.)
    func testSteepSlopesDoNotJerkTheJoints() throws {
        let s = try Skeleton.robotMacaque()
        func turn(_ a: simd_double4x4, _ b: simd_double4x4) -> Double {
            func r(_ m: simd_double4x4) -> simd_double3x3 {
                simd_double3x3(SIMD3(m.columns.0.x, m.columns.0.y, m.columns.0.z), SIMD3(m.columns.1.x, m.columns.1.y, m.columns.1.z),
                               SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z))
            }
            let q = r(a).transpose * r(b)
            return acos(Swift.min(Swift.max((q.columns.0.x + q.columns.1.y + q.columns.2.z - 1) / 2, -1), 1)) * 180 / .pi
        }
        // Fastest and largest change from frame to frame (deg/s, at 60 frames a second).
        func fastest(slope: Double, heading: Double, speed: Double) -> (speed: Double, snap: Double, part: String) {
            let k = tan(slope * Double.pi / 180)
            let ground: (Double, Double) -> Double = { _, y in y * k }
            let d = SIMD2(sin(heading), cos(heading)), dt = 1.0 / 60
            var p = SIMD2<Double>(0, 0)
            var gait = Gait(skeleton: s, position: .zero, heading: heading, ground: ground)
            var last: [simd_double4x4]?, lastRate: [Double]?
            var top = (speed: 0.0, snap: 0.0, part: "")
            for i in 0..<300 {
                p += d * speed * dt
                let pose = gait.update(dt: dt, position: SIMD3(p.x, p.y, ground(p.x, p.y)), heading: heading, velocity: d * speed, ground: ground)
                if let last {
                    let rate = s.names.indices.map { turn(last[$0], pose.parts[$0]) / dt }
                    if i > 60, let lastRate {
                        for j in rate.indices {
                            if rate[j] > top.speed { top.speed = rate[j]; top.part = s.names[j] }
                            top.snap = Swift.max(top.snap, abs(rate[j] - lastRate[j]))
                        }
                    }
                    lastRate = rate
                }
                last = pose.parts
            }
            return top
        }
        let flat = fastest(slope: 0, heading: 0, speed: 4.5)
        for heading in [0.0, 90, 180] {
            for speed in [0.8, 1.6, 2.25] {
                let steep = fastest(slope: 60, heading: heading * Double.pi / 180, speed: speed)
                print(String(format: "60° heading %3.0f° %.1f m/s: fastest %4.0f°/s (%@), largest change %4.0f°/s; running on the flat %4.0f, %4.0f",
                             heading, speed, steep.speed, steep.part, steep.snap, flat.speed, flat.snap))
                XCTAssertLessThan(steep.speed, 2 * flat.speed, "60° heading \(heading)° at \(speed) m/s: \(steep.part)")
                XCTAssertLessThan(steep.snap, 2 * flat.snap, "60° heading \(heading)° at \(speed) m/s")
            }
        }
    }

    /// Sliding back down a 62° slope it flattens against it and scrabbles, its hands and feet
    /// dragging with it, then catches itself and walks on: no joint much faster than running
    /// on the flat, none snapping, through the blends in and out.
    func testSlidingScrabblesThenRecovers() throws {
        let s = try Skeleton.robotMacaque()
        func turn(_ a: simd_double4x4, _ b: simd_double4x4) -> Double {
            func r(_ m: simd_double4x4) -> simd_double3x3 {
                simd_double3x3(SIMD3(m.columns.0.x, m.columns.0.y, m.columns.0.z), SIMD3(m.columns.1.x, m.columns.1.y, m.columns.1.z),
                               SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z))
            }
            let q = r(a).transpose * r(b)
            return acos(Swift.min(Swift.max((q.columns.0.x + q.columns.1.y + q.columns.2.z - 1) / 2, -1), 1)) * 180 / .pi
        }
        let k = tan(62 * Double.pi / 180)
        // 62° below y = 0... and level below y = -6, where it recovers.
        let ground: (Double, Double) -> Double = { _, y in Swift.max(y, -6) * k }
        let dt = 1.0 / 60
        var gait = Gait(skeleton: s, position: SIMD3(0, 0, 0), heading: 0, ground: ground)
        var y = 0.0, v = 0.0
        var last: [simd_double4x4]?, lastRate: [Double]?
        var fastest = 0.0, snap = 0.0, dragged = 0.0
        var lastBall: [SIMD3<Double>]?
        for i in 0..<360 {
            // Sliding, building to 2.5 m/s, till the ground under it (over a metre) is under 50°
            // at the foot; then it stops.
            let sliding = y > -5.5
            v = sliding ? Swift.min(v + 4 * dt, 2.5) : Swift.max(v - 8 * dt, 0)
            y -= v * dt
            let pose = gait.update(dt: dt, position: SIMD3(0, y, ground(0, y)), heading: 0, velocity: SIMD2(0, -v),
                                   ground: ground, sliding: sliding ? 1 : 0)
            if let last {
                let rate = s.names.indices.map { turn(last[$0], pose.parts[$0]) / dt }
                if let lastRate, i > 10 {
                    fastest = Swift.max(fastest, rate.max()!)
                    snap = Swift.max(snap, zip(rate, lastRate).map { abs($0 - $1) }.max()!)
                }
                lastRate = rate
            }
            if let lastBall, i > 90, y > -5 {
                for l in 0..<4 where pose.contact[l] { dragged = Swift.max(dragged, simd_distance(lastBall[l], pose.ball[l]) / dt) }
            }
            last = pose.parts
            lastBall = pose.ball
        }
        print("sliding: fastest \(Int(fastest))°/s, largest change \(Int(snap))°/s, touching feet dragged at up to \(dragged) m/s")
        XCTAssertLessThan(fastest, 2 * 1090)
        XCTAssertLessThan(snap, 2 * 799)
        XCTAssertGreaterThan(dragged, 1.5, "hands and feet on the ground slide with it")
    }
}

private func XCTAssertEqual(_ a: SIMD3<Double>, _ b: SIMD3<Double>, accuracy: Double, file: StaticString = #filePath, line: UInt = #line) {
    XCTAssertLessThan(simd_distance(a, b), accuracy, "\(a) vs \(b)", file: file, line: line)
}
