import Foundation
import simd

/// The limbs on a hop and on the climb down off a box (Body's `Leap`), after how monkeys leap
/// and land (research/climbing-motion.md): the hind legs push off and tuck, the hands reach
/// for the landing and take it one after the other, and the feet come down behind them. Climbing down,
/// the hands go over the edge first and walk down the face, the feet step over onto it after
/// them and push off.
///
/// Everything here is in the leap's own frame (`Leap.local`), at a time (s) into it.
extension Gait {
    /// A move of one hand or foot: off where it was at `window`'s start, along a cubic Bézier
    /// (`a`, `b` its middle points), down on `target` at its end, laid at `posture`.
    struct LeapMove {
        var window: ClosedRange<Double>
        var target: SIMD3<Double>
        var posture: SIMD3<Double>
        var midway: SIMD3<Double>
        /// How it gets there: past two points off the hip (shoulder) a third and two thirds of
        /// the way, carried with the body; or bent by these from its start and its target.
        var past: (SIMD3<Double>, SIMD3<Double>)?
        var bent: (SIMD3<Double>, SIMD3<Double>) = (.zero, .zero)
        var a = SIMD3<Double>.zero, b = SIMD3<Double>.zero
    }

    struct LeapPlan {
        /// Which leap it's for (where it started).
        var from: SIMD3<Double>
        /// The hind foot further forward as it began.
        var lead: Int
        var start: [SIMD3<Double>]
        var base: [Double]
        var posture: [SIMD3<Double>]
        var moves: [[LeapMove]] = [[], [], [], []]
        /// The walk's carriage as it began, faded out.
        var lift: Double, pitch: Double, roll: Double
        var drop: [Double]
        var bend: [SIMD3<Double>]?
    }

    private static let degree = Double.pi / 180
    /// The walk's carriage fades out over this (s); a foot in mid-swing comes down in `settle`.
    private static let fade = 0.1
    private static let settle = 0.05
    /// A hand on its way is kept about this far from its shoulder (m) or further, so the elbow
    /// doesn't fold shut and whip open as it goes by.
    private static let nearest = 0.3
    /// On a face head down: the sole turned to it, the toes (fingers) pointing down it.
    private static let downTheFace = SIMD3<Double>(-82, 0, 0) * degree
    /// Its toes gripping the edge, the heel up.
    private static let onTheEdge = SIMD3<Double>(0, 38, 38) * degree

    private func ramp(_ x: Double) -> Double {
        let t = Swift.min(Swift.max(x, 0), 1)
        return t * t * (3 - 2 * t)
    }

    func leapTrunk(_ leap: Leap, at t: Double) -> ClimbTrunk {
        ClimbTrunk(pitch: Climb.monotone(leap.pitch, t), flex: Climb.monotone(leap.flex, t), roll: 0, yaw: 0, sway: 0,
                   lift: Climb.monotone(leap.sink, t), lean: 0)
    }

    /// Limb `l`'s hip (shoulder) at `t`, as `pose` will put it.
    func leapJoint(_ l: Int, _ leap: Leap, at t: Double) -> SIMD3<Double> {
        limbJoint(l, leapTrunk(leap, at: t), middle: leap.middle(at: t))
    }

    // ---- The moves ----

    func leapPlan(_ leap: Leap, ground: (Double, Double) -> Double) -> LeapPlan {
        let start = feet.map { leap.local($0.contact) }
        let lead = start[0].y >= start[1].y ? 0 : 1
        var plan = LeapPlan(from: leap.from, lead: lead, start: start, base: feet.map { ground($0.contact.x, $0.contact.y) },
                            posture: posture.map { SIMD3(0, $0.x, $0.y) }, lift: lift + airLift, pitch: pitch + airPitch, roll: roll, drop: drop)
        switch leap.kind {
        case .hop: hopMoves(leap, &plan, ground: ground)
        case .descent(let face): descentMoves(leap, face: face, &plan, ground: ground)
        }
        for l in 0..<4 { fitReach(l, &plan, leap, ground: ground) }
        return plan
    }

    /// Where limb `l` lands, `ahead` of where it stands at rest: on the ground there, drawn in
    /// towards the body if that's off an edge.
    private func landingSpot(_ l: Int, ahead: Double, _ leap: Leap, ground: (Double, Double) -> Double) -> SIMD3<Double> {
        let to = leap.local(leap.to), n = skeleton.neutralBall[l]
        for k in 0...8 {
            let p = to + SIMD3(n.x, n.y + ahead, 0) * (1 - Double(k) * 0.1)
            let w = leap.world(p), g = ground(w.x, w.y)
            if abs(g - leap.to.z) <= 0.25 { return SIMD3(p.x, p.y, g) }
        }
        return to + SIMD3(n.x, n.y + ahead, 0)
    }

    private func hopMoves(_ leap: Leap, _ plan: inout LeapPlan, ground: (Double, Double) -> Double) {
        let d = Self.degree, lead = plan.lead, trail = 1 - lead
        let up = Swift.max(leap.height, 0), down = Swift.max(-leap.height, 0)
        let flight = leap.duration - leap.takeoff
        func at(_ a: Double, _ b: Double) -> ClosedRange<Double> { (leap.takeoff + a * flight)...(leap.takeoff + b * flight) }
        // Out to the side by this times which side it's on.
        let out = { (l: Int) in self.skeleton.neutralBall[l].x < 0 ? -0.02 : 0.02 }
        func hand(_ l: Int, _ window: ClosedRange<Double>, ahead: Double) -> LeapMove {
            // Tucked under the chest, then reaching ahead and down for the landing.
            LeapMove(window: window, target: landingSpot(l, ahead: ahead, leap, ground: ground), posture: .zero,
                     midway: SIMD3(0, -15, -35) * d,
                     past: (SIMD3(out(l), 0.35 + 0.06 * up, -0.45 - 0.10 * down), SIMD3(out(l), 0.302, -0.575 - 0.04 * down)))
        }
        func foot(_ l: Int, _ window: ClosedRange<Double>, ahead: Double) -> LeapMove {
            // Trailing from the push, then folded up under the hips over the edge.
            LeapMove(window: window, target: landingSpot(l, ahead: ahead, leap, ground: ground), posture: .zero,
                     midway: SIMD3(0, 35, 55) * d,
                     past: (SIMD3(3 * out(l), -0.14 + 0.12 * up + 0.14 * down, -0.25 - 0.10 * down),
                            SIMD3(3 * out(l), -0.047 + 0.14 * down, -0.378 - 0.08 * down)))
        }
        let first = 2 + trail, second = 2 + lead
        plan.moves[first] = [hand(first, at(0, 0.76), ahead: 0.02)]
        plan.moves[second] = [hand(second, at(0.03, 0.84), ahead: 0.17)]
        plan.moves[trail] = [foot(trail, at(0.16, 0.93), ahead: -0.12)]
        plan.moves[lead] = [foot(lead, at(0.20, 0.995), ahead: 0.05)]
    }

    private func descentMoves(_ leap: Leap, face: Bool, _ plan: inout LeapPlan, ground: (Double, Double) -> Double) {
        let d = Self.degree, lead = plan.lead, trail = 1 - lead
        let first = 2 + trail, second = 2 + lead
        let top = leap.from.z, k = Leap.pace, off = leap.takeoff, end = leap.duration
        let x = { (l: Int) in self.skeleton.neutralBall[l].x }
        /// On the top's surface there, as drawn.
        func onTop(_ p: SIMD3<Double>) -> SIMD3<Double> {
            let w = leap.world(p), g = ground(w.x, w.y)
            return abs(g - p.z) < 0.15 ? SIMD3(p.x, p.y, g) : p
        }
        // Under the body as it is by `t` (s), where it drifts sideways to a landing.
        func onFace(_ l: Int, _ deep: Double, by t: Double) -> SIMD3<Double> {
            SIMD3(1.1 * x(l) + leap.middle(at: t).x, Self.wallStandoff, top - deep)
        }
        /// Over the edge and down onto the face.
        func reach(_ l: Int, _ a: Double, _ b: Double, _ deep: Double, out: Double, up: Double) -> LeapMove {
            LeapMove(window: (a * k)...(b * k), target: onFace(l, deep, by: b * k), posture: Self.downTheFace, midway: SIMD3(-35, -20, -35) * d,
                     bent: (SIMD3(0, 0.10, up), SIMD3(0, out + 0.12, 0.22)))
        }
        /// A foot over the edge onto the face, turning on its toes.
        func over(_ l: Int, _ a: Double, _ b: Double, _ deep: Double) -> LeapMove {
            LeapMove(window: (a * k)...(b * k), target: onFace(l, deep, by: b * k), posture: Self.downTheFace, midway: SIMD3(-45, 35, 40) * d,
                     bent: (SIMD3(0, 0.02, 0.22), SIMD3(0, 0.26, 0.12)))
        }
        /// A foot up to the edge.
        func step(_ l: Int, _ a: Double, _ b: Double, back: Double) -> LeapMove {
            LeapMove(window: (a * k)...(b * k), target: onTop(SIMD3(x(l), -back, top)), posture: Self.onTheEdge, midway: SIMD3(0, 20, 40) * d,
                     bent: (SIMD3(0, 0.06, 0.14), SIMD3(0, -0.06, 0.12)))
        }
        func land(_ l: Int, _ window: ClosedRange<Double>, ahead: Double, _ past: (y1: Double, z1: Double, y2: Double, z2: Double)) -> LeapMove {
            LeapMove(window: window, target: landingSpot(l, ahead: ahead, leap, ground: ground), posture: .zero,
                     midway: (l < 2 ? SIMD3<Double>(0, 30, 45) : SIMD3<Double>(0, -10, -30)) * d,
                     past: (SIMD3(0, past.y1, past.z1), SIMD3(0, past.y2, past.z2)))
        }
        let armsReach = (0.16, -0.60, 0.20, -0.74)
        if face && top - leap.to.z > Leap.walksDown {
            // Hand after hand and foot after foot down the face, then off it.
            let legs = (-0.19, -0.65, 0.04, -0.98)
            plan.moves[first] = [
                reach(first, 0.03, 0.27, 0.42, out: 0.16, up: 0.16),
                LeapMove(window: (0.48 * k)...(0.66 * k), target: onFace(first, 1.12, by: 0.66 * k), posture: Self.downTheFace,
                         midway: SIMD3(-60, 0, -30) * d, bent: (SIMD3(0, 0.10, -0.12), SIMD3(0, 0.12, 0.16))),
                land(first, (off + 0.02)...(end - 0.09), ahead: 0.04, armsReach),
            ]
            plan.moves[second] = [reach(second, 0.16, 0.46, 0.78, out: 0.20, up: 0.34),
                                  land(second, (off - 0.06)...(end - 0.05), ahead: 0.18, armsReach)]
            plan.moves[trail] = [step(trail, 0.08, 0.28, back: 0.16), over(trail, 0.52, 0.70, 0.22),
                                 land(trail, (off + 0.036)...(end - 0.02), ahead: -0.12, legs)]
            plan.moves[lead] = [step(lead, 0.28, 0.45, back: 0.07), over(lead, 0.66, 0.84, 0.42),
                                land(lead, (off + 0.077)...end, ahead: 0.05, legs)]
        } else {
            // Low enough to reach down from the edge, the feet pushing off from it. Off eaves,
            // the first hand on the edge too.
            let legs = (-0.17, -0.23, -0.20, -0.55)
            let hold = LeapMove(window: (0.03 * k)...(0.26 * k), target: onTop(SIMD3(1.1 * x(first), -0.05, top)), posture: SIMD3(0, -25, -25) * d,
                                midway: SIMD3(0, -15, -40) * d, bent: (SIMD3(0, 0.06, 0.14), SIMD3(0, -0.06, 0.12)))
            plan.moves[first] = [face ? reach(first, 0.03, 0.26, 0.40, out: 0.16, up: 0.16) : hold,
                                 land(first, (0.44 * k)...(end - 0.12), ahead: 0.04, armsReach)]
            plan.moves[second] = [land(second, (0.18 * k)...(end - 0.06), ahead: 0.18, (0.25, -0.45, 0.40, -0.75))]
            plan.moves[trail] = [step(trail, 0.06, 0.24, back: 0.12), land(trail, (off - 0.15)...(end - 0.02), ahead: -0.12, legs)]
            plan.moves[lead] = [step(lead, 0.24, 0.40, back: 0.06), land(lead, (off - 0.066)...end, ahead: 0.05, legs)]
        }
    }

    /// Holds limb `l`'s hand or foot down only while the limb reaches (as on a climb), and bends
    /// each move's path past where it goes.
    private func fitReach(_ l: Int, _ plan: inout LeapPlan, _ leap: Leap, ground: (Double, Double) -> Double) {
        var at = plan.start[l], posture = plan.posture[l], down = 0.0
        at.z = plan.base[l]
        func stretch(_ p: SIMD3<Double>, _ posture: SIMD3<Double>, at t: Double) -> Double {
            limbStretch(l, p, posture, from: leapJoint(l, leap, at: t))
        }
        // A hop's push ends short of a straight leg, which would stop dead as it locks.
        let hold = leap.kind == .hop ? 0.93 : Self.letGo
        for i in plan.moves[l].indices {
            var m = plan.moves[l][i]
            var lift = down
            while lift < m.window.lowerBound, stretch(at, posture, at: lift) <= hold { lift += 0.005 }
            lift = Swift.min(lift, m.window.lowerBound)
            var land = Swift.max(m.window.upperBound, lift + 0.05)
            let latest = i + 1 < plan.moves[l].count ? plan.moves[l][i + 1].window.lowerBound - 0.02 : leap.duration
            while land < latest, stretch(m.target, m.posture, at: land) > Self.takeReach { land += 0.005 }
            m.window = lift...Swift.max(Swift.min(land, leap.duration), lift + 0.02)
            if let past = m.past {
                // A third and two thirds of the way along (its easing's halfway points).
                let p = leapJoint(l, leap, at: lift + (m.window.upperBound - lift) * 0.387) + past.0
                let q = leapJoint(l, leap, at: lift + (m.window.upperBound - lift) * 0.613) + past.1
                m.a = (at * -5 + p * 18 - q * 9 + m.target * 2) / 6
                m.b = (at * 2 - p * 9 + q * 18 - m.target * 5) / 6
            } else {
                m.a = at + m.bent.0
                m.b = m.target + m.bent.1
            }
            clear(&m, from: at, leap, ground: ground)
            plan.moves[l][i] = m
            (at, posture, down) = (m.target, m.posture, m.window.upperBound)
        }
    }

    /// Where a move's path is, `e` of the way along it from `at`.
    private func along(_ m: LeapMove, from at: SIMD3<Double>, _ e: Double) -> SIMD3<Double> {
        let f = 1 - e
        return at * (f * f * f) + m.a * (3 * f * f * e) + m.b * (3 * f * e * e) + m.target * (e * e * e)
    }

    /// Bends a move's path clear of the ground and of ledges on its way: up onto one, held back
    /// till it's high enough; over the edge of one, raised.
    private func clear(_ m: inout LeapMove, from at: SIMD3<Double>, _ leap: Leap, ground: (Double, Double) -> Double) {
        func height(_ p: SIMD3<Double>, ahead: Double = 0) -> Double {
            let w = leap.world(p + SIMD3(0, ahead, 0))
            return ground(w.x, w.y)
        }
        let low = height(at)
        let climbs = low < height(m.target) - 0.3
        for _ in 0..<24 {
            let hit = (1..<20).map { Double($0) / 20 }.first { e in
                let q = along(m, from: at, e), next = height(q, ahead: 0.04)
                return height(q) > q.z + 0.001 || (e < 0.85 && next > q.z && low < next - 0.3)
            }
            guard let hit else { return }
            if climbs {
                m.a += SIMD3(0, -0.06, 0.03)
                m.b += SIMD3(0, -0.02, 0.01)
            } else {
                m.a.z += hit < 0.5 ? 0.06 : 0.03
                m.b.z += hit < 0.5 ? 0.03 : 0.06
            }
        }
    }

    /// Where limb `l`'s foot is at `t`, its posture, whether it's down, and how far through its
    /// move it is.
    func leapFoot(_ l: Int, _ plan: LeapPlan, _ leap: Leap, at t: Double,
                  ground: (Double, Double) -> Double) -> (at: SIMD3<Double>, posture: SIMD3<Double>, down: Bool, through: Double) {
        // One caught in mid-swing as it began comes down first.
        var at = plan.start[l], posture = plan.posture[l]
        let hanging = at.z - plan.base[l] > 0.002 && t < Self.settle
        at.z += (plan.base[l] - at.z) * ramp(t / Self.settle)
        for m in plan.moves[l] {
            if t >= m.window.upperBound { (at, posture) = (m.target, m.posture); continue }
            if t <= m.window.lowerBound { break }
            let u = (t - m.window.lowerBound) / (m.window.upperBound - m.window.lowerBound)
            var q = along(m, from: at, ramp(u))
            if l > 1 {
                let shoulder = leapJoint(l, leap, at: t)
                let off = q - shoulder
                let reach = Swift.max((off * off).sum().squareRoot(), 1e-6)
                if reach < 2 * Self.nearest {
                    let kept = Self.nearest + reach * reach / (4 * Self.nearest)
                    q += off / reach * (kept - reach) * ramp(u / 0.2) * ramp((1 - u) / 0.2)
                }
            }
            let w = leap.world(q)
            q.z = Swift.max(q.z, ground(w.x, w.y) + 0.01 * ramp(u / 0.1) * ramp((1 - u) / 0.1))
            let s = ramp(u / 0.5), r = ramp((u - 0.5) / 0.5)
            let mid = posture + (m.midway - posture) * s
            return (q, mid + (m.posture - mid) * r, false, u)
        }
        return (at, posture, !hanging, 0)
    }

    // ---- The frame ----

    /// One frame of a hop or a climb down.
    mutating func leaping(dt: Double, frame: Frame, leap: Leap, ground: (Double, Double) -> Double) -> Pose {
        var plan = leapPlan ?? leapPlan(leap, ground: ground)
        let t = leap.elapsed
        let trunk = leapTrunk(leap, at: t)
        let left = 1 - ramp(t / Self.fade)
        absorbing = nil
        slideMix = 0
        spread = 0
        for l in 0..<4 { postureLeft[l] = 0 }
        headUp += (Climb.monotone(leap.look, t) - headUp) * (1 - exp(-dt / 0.06))
        var ends: [SIMD3<Double>] = []
        for l in 0..<4 {
            let foot = leapFoot(l, plan, leap, at: t, ground: ground)
            var f = feet[l]
            f.contact = leap.world(foot.at)
            f.stance = foot.down
            f.swing = foot.through
            f.early = nil
            f.scrabble = nil
            if foot.down { f.planted = f.contact }
            feet[l] = f
            ends.append(foot.posture)
        }
        var extra = ClimbPose(ends: ends, bend: plan.bend, mostTurn: Self.bendSpeed * dt)
        if case .descent = leap.kind {
            // Head down on the face the knees and elbows point up, out and away from it.
            extra.pole = ramp(t / 0.35) * ramp((leap.duration + 0.02 - t) / 0.22)
            extra.toward = (0..<4).map { l -> SIMD3<Double> in
                let out = skeleton.neutralBall[l].x < 0 ? -0.8 : 0.8
                return l < 2 ? SIMD3<Double>(out, 0.45, 0.5) : SIMD3<Double>(out, 0.6, 0.35)
            }
        }
        lift = plan.lift * left
        pitch = plan.pitch * left
        roll = plan.roll * left
        airLift = trunk.lift
        airPitch = trunk.pitch
        let posed = pose(frame: frame, ground: ground, lift: lift + airLift, pitch: pitch + airPitch, roll: roll, flex: trunk.flex,
                         drop: plan.drop.map { $0 * left }, headUp: headUp, airborne: true, fitReach: false, climbing: extra)
        drop = posed.drop
        posture = posed.posture
        plan.bend = posed.bend
        leapPlan = plan
        return posed
    }

    /// Down from a leap, moving at `speed` (m/s) and having come down at `falling`: every hand
    /// and foot planted where it is, the walk picked up in step at the leading foot's
    /// touchdown, and the landing absorbed.
    mutating func endLeap(speed: Double, falling: Double, ground: (Double, Double) -> Double, frame: Frame? = nil) {
        let lead = leapPlan?.lead ?? 0
        leapPlan = nil
        lift = 0
        pitch = 0
        roll = 0
        groundPitch = 0
        for l in 0..<4 { feet[l].stance = false }
        timing = Self.parameters(speed: speed)
        phase = timing.touchdown[lead]
        land(ground: ground, speed: falling, frame: frame)
    }
}
