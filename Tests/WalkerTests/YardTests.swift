import XCTest
import simd
@testable import Walker

/// The cargo yard on the apron (s42), its colliders as the game builds them, round the
/// container's centre: climbs onto the crates beside one another.
final class YardTests: XCTestCase {
    static let origin = SIMD2(21277.44, 17757.22), ground = 35.25
    static let raw: [[Double]] = [
        [21274.738257561847, 17754.514115724218, 0.5, 0.8660254037844387, 0.6000000238418579, 0.5, 35.23608941768213, 36.087398240313966],
        [21275.104012583666, 17757.33745120978, 0.6946583704589973, 0.7193398003386512, 0.75, 0.6000000238418579, 35.24593743413711, 36.44593748182083],
        [21277.440993471126, 17757.161325312583, 0.6156614753256582, 0.788010753606722, 3.0290000438690186, 1.218999981880188, 35.25116291225608, 37.84216299236472],
        [21279.983666380518, 17760.009730914993, 0.6156614753256582, 0.788010753606722, 0.75, 0.6000000238418579, 35.26647758274321, 36.46647763042692],
        [21279.983666380518, 17760.009730914993, 0.6560590289905072, 0.754709580222772, 0.75, 0.6000000238418579, 36.46647758274321, 37.666477630426925],
        [21280.925628437766, 17761.21538736801, 0.6156614753256582, 0.788010753606722, 0.75, 0.6000000238418579, 35.27262756852937, 36.47262761621309],
        [21281.657039660673, 17762.395191429285, 0.6156614753256582, 0.788010753606722, 0.6000000238418579, 0.5, 35.27817461453258, 36.12948343716442],
    ]
    static let boxes = raw.map { r in
        ColliderBox(centre: SIMD2(r[0], r[1]) - origin, axis: SIMD2(r[2], r[3]), half: SIMD2(r[4], r[5]),
                    bottom: r[6] - ground, top: r[7] - ground)
    }
    static let world = WalkerWorld(terrain: { _, _ in 0 }, boxes: boxes)

    /// From the crate pushed against the container's long side up onto the container (a
    /// 1.4 m climb that starts on the crate's top): the hands reach up and grip the
    /// container's edge, also when that climb starts the moment the one onto the crate ends
    /// (the game's frames can carry it straight from one into the other).
    func testFromTheSideCrateTheHandsReachUpToTheContainersEdge() throws {
        let skeleton = try Skeleton.robotMacaque()
        let w = Self.world, crate = Self.boxes[1], container = Self.boxes[2]
        // Walking at the crate's free side, away from the container, and on up.
        let toward = SIMD2(crate.axis.y, -crate.axis.x)
        let start = crate.centre - toward * 2.6
        var b = Body(x: start.x, y: start.y, world: w)
        b.heading = atan2(toward.x, toward.y)
        var walk: [Body] = []
        for _ in 0..<(8 * 60) {
            b.update(move: toward, running: false, faceTravel: true, yaw: 0, dt: 1 / 60, world: w)
            walk.append(b)
        }
        let onto = { (top: Double) in walk.filter { $0.climb.map { abs($0.top - top) < 0.02 } ?? false } }
        let first = onto(crate.top), second = onto(container.top)
        XCTAssertFalse(first.isEmpty)
        XCTAssertFalse(second.isEmpty)
        // As walked, and with the frames between the climbs left out.
        for (name, frames) in [("walked", Array(walk[..<walk.lastIndex { $0.climb != nil }!])), ("chained", first + second)] {
            var gait: Gait?
            var reaching = 0, gripped = 0, lowest = Double.infinity
            for x in frames {
                let feet = x.position.z
                let ground = { (u: Double, v: Double) in w.ground(u, v, feet: feet) }
                if gait == nil { gait = Gait(skeleton: skeleton, position: x.position, heading: x.heading, ground: ground) }
                let pose = gait!.update(dt: 1 / 60, position: x.position, heading: x.heading, velocity: x.velocity,
                                        ground: ground, air: x.air, climb: x.climb, leap: x.hop)
                guard let c = x.climb, abs(c.top - container.top) < 0.02 else { continue }
                if c.progress < 0.64 { lowest = Swift.min(lowest, pose.ball[2].z, pose.ball[3].z) }
                if c.progress > 0.32, c.progress < 0.64 {
                    reaching += 1
                    if [2, 3].allSatisfy({ abs(pose.ball[$0].z - container.top) < 0.06 }) { gripped += 1 }
                }
            }
            XCTAssertGreaterThan(reaching, 10, name)
            XCTAssertGreaterThan(Double(gripped) / Double(Swift.max(reaching, 1)), 0.9, "\(name): hands on the edge")
            // Never down below the crate's top it started on.
            XCTAssertGreaterThan(lowest, crate.top - 0.05, name)
        }
    }

    /// Pushed about at random on each box's top (turned, stopped, let go, pushed again): while
    /// it stands on a top, no foot is below it.
    func testWanderingOnTheTopsNoFootHangsBelow() throws {
        let skeleton = try Skeleton.robotMacaque()
        let w = Self.world
        var seed: UInt64 = 42
        func next() -> Double { seed = seed &* 6364136223846793005 &+ 1442695040888963407; return Double(seed >> 11) / Double(1 << 53) }
        var bad: [String] = []
        for (i, box) in Self.boxes.enumerated() where box.top - box.bottom > 0.5 {
            for run in 0..<12 {
                let q = SIMD2(next() * 2 - 1, next() * 2 - 1) * box.half * 0.6
                let p = box.centre + box.axis * q.x + SIMD2(box.axis.y, -box.axis.x) * q.y
                var b = Body(x: p.x, y: p.y, world: w)
                b.position.z = box.top
                b.heading = next() * 2 * .pi
                var gait: Gait?
                var move = SIMD2<Double>(0, 0), change = 0.0, worst = 0.0, at = ""
                for n in 0..<(10 * 60) {
                    let t = Double(n) / 60
                    if t >= change {
                        let a = next() * 2 * .pi
                        move = next() < 0.25 ? .zero : SIMD2(sin(a), cos(a))
                        change = t + 0.2 + next() * 1.2
                    }
                    b.update(move: move, running: false, faceTravel: true, yaw: 0, dt: 1 / 60, world: w)
                    let feet = b.position.z
                    let ground = { (u: Double, v: Double) in w.ground(u, v, feet: feet) }
                    if gait == nil { gait = Gait(skeleton: skeleton, position: b.position, heading: b.heading, ground: ground) }
                    let pose = gait!.update(dt: 1 / 60, position: b.position, heading: b.heading, velocity: b.velocity,
                                            ground: ground, air: b.air, climb: b.climb, leap: b.hop)
                    guard t > 1.5, b.climb == nil, b.hop == nil, b.state == .walking,
                          let on = w.boxes.first(where: { $0.contains(b.position.x, b.position.y) && abs($0.top - b.position.z) < 1e-6 }) else { continue }
                    for l in 0..<4 {
                        // (A hand or foot may be on something beside it a step lower.)
                        let under = ground(pose.ball[l].x, pose.ball[l].y)
                        let off = (on.top - under <= Body.highestStep ? Swift.min(under, on.top) : on.top) - pose.ball[l].z
                        if off > worst { worst = off; at = String(format: "limb %d at %.2f s, %@", l, t, pose.contact[l] ? "down" : "up") }
                    }
                }
                if worst > 0.08 { bad.append(String(format: "box %d run %d: a foot %.2f m below the top, %@", i, run, worst, at)) }
            }
        }
        XCTAssertEqual(bad, [])
    }

    /// From the last crate of the row onto the pallets at its end with the push held, then let
    /// go and pushed away from the crate again: it crosses to them and stands on them with its
    /// trunk level, and gets down off the far side, whatever its line and however slanted.
    func testGetsDownOffTheEndPallets() throws {
        let skeleton = try Skeleton.robotMacaque()
        let w = Self.world, crate = Self.boxes[5], pallets = Self.boxes[6]
        let away = simd_normalize(pallets.centre - crate.centre), side = SIMD2(away.y, -away.x)
        for slant in stride(from: -40.0, through: 40, by: 10) {
            for off in [-0.2, 0, 0.2] {
                let name = "slant \(slant), \(off) m off the middle"
                let a = slant * .pi / 180, push = away * cos(a) + side * sin(a)
                let p = crate.centre + side * off
                var b = Body(x: p.x, y: p.y, world: w)
                b.position.z = crate.top
                b.perch = .held
                b.heading = atan2(away.x, away.y)
                var gait: Gait?
                for n in 0..<(8 * 60) {
                    let t = Double(n) / 60
                    let move = t < 1 ? away : t < 4 ? push : t < 4.5 ? .zero : push
                    b.update(move: move, running: false, faceTravel: true, yaw: 0, dt: 1 / 60, world: w)
                    let feet = b.position.z
                    let ground = { (u: Double, v: Double) in w.ground(u, v, feet: feet) }
                    if gait == nil { gait = Gait(skeleton: skeleton, position: b.position, heading: b.heading, ground: ground) }
                    let pose = gait!.update(dt: 1 / 60, position: b.position, heading: b.heading, velocity: b.velocity,
                                            ground: ground, air: b.air, climb: b.climb, leap: b.hop)
                    if t > 3, t < 4 {
                        XCTAssertEqual(b.position.z, pallets.top, accuracy: 0.01, "\(name): on the pallets")
                        let trunk = pose.parts[skeleton.pelvis]
                        XCTAssertLessThan(abs(asin(trunk.columns.1.z)) * 180 / .pi, 12, "\(name): level")
                    }
                }
                XCTAssertLessThan(b.position.z, 0.1, "\(name): down")
                XCTAssertGreaterThan(((SIMD2(b.position.x, b.position.y) - pallets.centre) * push).sum(), 0.9, "\(name): on past them")
            }
        }
    }
}
