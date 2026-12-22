import Foundation
import simd

/// The limbs on a climb (Body's `Climb`), after how macaques climb and how people get over a
/// wall (research/climbing-motion.md). One hand leads and the other follows; the hind foot
/// across the body from the leading hand is first onto the face. The hind feet push the body
/// up in turn while the hands hold the edge; as the shoulders come over it the arms go from
/// pulling to pressing down, the chest curls over, and the feet step up onto the top one
/// after the other, falling into the walk that carries on.
///
/// Everything here is in the climb's own frame (`Climb.local`): x along the face, y into it, z up.
extension Gait {
    /// A move of one hand or foot, off where it was at `window`'s start and down on `target`
    /// at its end (progress), its foot then laid at `posture` (tilt, heel lift, digits' curl).
    struct ClimbMove {
        enum Kind { case edge, wall, over, step }
        var window: ClosedRange<Double>
        var target: SIMD3<Double>
        var kind: Kind
        var posture: SIMD3<Double>
    }

    struct ClimbPlan {
        /// The hind foot first onto the face (0 left, 1 right).
        var lead: Int
        /// Where each foot was as the climb began, the ground under it, and its posture then.
        var start: [SIMD3<Double>]
        var base: [Double]
        var posture: [SIMD3<Double>]
        var moves: [[ClimbMove]] = [[], [], [], []]
        /// The walk's lift, pitch, roll and girdles' lowering as the climb began, faded out.
        var lift: Double, pitch: Double, roll: Double
        var drop: [Double]
        var bend: [SIMD3<Double>]?
        /// The climb it's for (where it set off from, and the top).
        var from = SIMD3<Double>.zero, top = 0.0
        func plans(_ climb: Climb) -> Bool { from == climb.from && top == climb.top }
    }

    private static let degree = Double.pi / 180
    /// The hands and feet this far out from a wall going head first down it, and the ball of a
    /// foot stepping up it, near enough for its toes to grip (m).
    static let wallStandoff = 0.045, soleStandoff = 0.012
    /// Standing on the wall: the sole turned up to face it, the heel off it.
    private static let onWall = SIMD3<Double>(74, 8, 30) * degree
    /// Hanging from the edge: the wrist below the fingers hooked over it; and pressing down on
    /// it once the shoulder's over the hand.
    private static let hanging = SIMD3<Double>(0, -50, -50) * degree
    private static let pressing = SIMD3<Double>(0, 8, 8) * degree
    /// A planted hand or foot lets go when the limb is stretched this far (share of its
    /// length), and takes hold only within `takeReach`.
    static let letGo = 0.99
    static let takeReach = 0.985
    /// The knees and elbows swing round no faster than this (rad/s).
    static let bendSpeed = 900 * degree
    /// The trunk leaning on the leg that's pushing: rolled and turned this far (rad) and
    /// shifted (m).
    private static let lean = (roll: 0.10, yaw: 0.10, sway: 0.05)

    private func ramp(_ x: Double) -> Double {
        let t = Swift.min(Swift.max(x, 0), 1)
        return t * t * (3 - 2 * t)
    }
    private func mix(_ a: SIMD3<Double>, _ b: SIMD3<Double>, _ t: Double) -> SIMD3<Double> { a + (b - a) * t }

    // ---- The trunk ----

    struct ClimbTrunk { var pitch, flex, roll, yaw, sway, lift, lean: Double }

    /// The trunk at progress `p`: on the climb's pitch, arched as it reaches and curled as it
    /// rolls over the edge, leaning from one pushing leg to the other.
    func climbTrunk(_ climb: Climb, lead: Int, at p: Double) -> ClimbTrunk {
        let d = Self.degree
        let flex = Climb.monotone([(0, 0), (0.10, 8 * d), (0.27, -10 * d), (0.5, 0), (0.68, 20 * d), (0.84, 16 * d), (1, 0)], p)
        let side = Climb.monotone([(0, 0), (0.12, -0.5), (0.27, -0.3), (0.42, 1), (0.58, -1), (0.72, 0.6), (0.84, -0.8), (1, 0)], p)
        // Towards the leading foot's side for positive.
        let lean = side * ramp(p / 0.12) * ramp((1 - p) / 0.12) * (skeleton.neutralBall[lead].x < 0 ? -1 : 1)
        return ClimbTrunk(pitch: climb.pitch(at: p), flex: flex, roll: Self.lean.roll * lean, yaw: -Self.lean.yaw * lean,
                          sway: Self.lean.sway * lean, lift: -climb.gather(at: p), lean: lean)
    }

    /// Limb `l`'s hip (shoulder) at progress `p` (climb frame), as `pose` will put it.
    func climbJoint(_ l: Int, _ climb: Climb, lead: Int, at p: Double) -> SIMD3<Double> {
        limbJoint(l, climbTrunk(climb, lead: lead, at: p), middle: SIMD3(0, -climb.out(at: p), climb.centre(at: p).z))
    }

    /// Limb `l`'s hip (shoulder) with the trunk carried as `t` and its middle at `middle`.
    func limbJoint(_ l: Int, _ t: ClimbTrunk, middle: SIMD3<Double>) -> SIMD3<Double> {
        let s = skeleton
        let centre = SIMD3<Double>(0, 0, Climb.middle)
        let crouchPitch = atan2(Self.crouchFore - Self.crouchHind, s.pivots[s.chest].y - s.pivots[s.pelvis].y)
        var m = Self.rigid(Self.rotZ(t.yaw) * Self.rotX(t.pitch - crouchPitch) * Self.rotY(t.roll), from: centre,
                           to: centre + SIMD3(t.sway, 0, t.lift - (Self.crouchFore + Self.crouchHind) / 2))
        if l >= 2 {
            for i in [s.abdomen, s.chest] { m = m * Self.rigid(Self.rotX(-t.flex * 0.5), from: s.pivots[i], to: s.pivots[i]) }
        }
        return Self.apply(m, s.pivots[s.limbs[l].upper]) + middle - centre
    }

    /// How far limb `l` has to stretch (share of its length) at progress `p` for its foot on
    /// `contact`, laid at `posture`.
    func climbStretch(_ l: Int, _ contact: SIMD3<Double>, _ posture: SIMD3<Double>, _ climb: Climb, lead: Int, at p: Double) -> Double {
        limbStretch(l, contact, posture, from: climbJoint(l, climb, lead: lead, at: p))
    }

    /// The same from its hip (shoulder) at `joint`.
    func limbStretch(_ l: Int, _ contact: SIMD3<Double>, _ posture: SIMD3<Double>, from joint: SIMD3<Double>) -> Double {
        let s = skeleton, limb = s.limbs[l]
        let length = simd_distance(s.pivots[limb.upper], s.pivots[limb.lower]) + simd_distance(s.pivots[limb.lower], s.pivots[limb.end])
        // (All three turns are about x.)
        let digits = Self.rotX(posture.x - posture.y + posture.z), end = Self.rotX(posture.x - posture.y)
        let ankle = contact + digits * (s.pivots[limb.digits] - s.neutralBall[l]) + end * (s.pivots[limb.end] - s.pivots[limb.digits])
        return simd_distance(ankle, joint) / length
    }

    // ---- The moves ----

    /// What each hand and foot does on `climb`, from where the feet are now.
    func climbPlan(_ climb: Climb, ground: (Double, Double) -> Double) -> ClimbPlan {
        let s = skeleton
        let start = feet.map { climb.local($0.contact) }
        // The hind foot further back swings through onto the face; the other pushes off.
        let lead = start[0].y <= start[1].y ? 0 : 1
        var plan = ClimbPlan(lead: lead, start: start, base: feet.map { ground($0.contact.x, $0.contact.y) },
                             posture: posture.map { SIMD3(0, $0.x, $0.y) }, lift: lift, pitch: pitch, roll: roll, drop: drop)
        (plan.from, plan.top) = (climb.from, climb.top)
        let trail = 1 - lead
        // The hand across from the leading foot goes first.
        let first = 2 + trail, second = 2 + lead
        let top = climb.top, x = { (l: Int) in s.neutralBall[l].x }
        func wall(_ l: Int, _ z: Double) -> SIMD3<Double> { SIMD3(x(l) * 1.25, climb.footing - Self.soleStandoff, z) }
        func edge(_ l: Int, _ wide: Double, _ inset: Double) -> SIMD3<Double> { SIMD3(x(l) * wide, inset, climb.surface(in: inset)) }
        // On the top, `ahead` of where the foot stands at rest once it's there: spaced as the
        // walk it falls into has them (`endClimb`).
        func stand(_ l: Int, ahead: Double) -> SIMD3<Double> {
            let y = Swift.max(climb.landing + s.neutralBall[l].y + ahead, 0.1)
            return SIMD3(x(l), y, climb.surface(in: y))
        }
        // Up the face to this far under the hips at `p`.
        func foothold(_ l: Int, under: Double, at p: Double, clear: Double) -> SIMD3<Double> {
            let z = climbJoint(lead, climb, lead: lead, at: p).z - under
            return wall(l, Swift.max(Swift.min(z, top - clear), climb.from.z + 0.25))
        }
        let flat = SIMD3<Double>(0, 0, 0)
        plan.moves[first] = [
            ClimbMove(window: 0.07...0.25, target: edge(first, 0.95, 0.07), kind: .edge, posture: Self.hanging),
            ClimbMove(window: 0.66...0.78, target: stand(first, ahead: -0.28), kind: .step, posture: flat),
        ]
        plan.moves[second] = [
            ClimbMove(window: 0.10...0.30, target: edge(second, 1.15, 0.05), kind: .edge, posture: Self.hanging),
            ClimbMove(window: 0.79...0.91, target: stand(second, ahead: 0), kind: .step, posture: flat),
        ]
        let lastStep = ClimbMove(window: 0.80...0.985, target: stand(lead, ahead: 0.10), kind: .over, posture: flat)
        if climb.rise > 1.75 {
            // Three steps up the face, then over.
            plan.moves[lead] = [
                ClimbMove(window: 0.17...0.33, target: foothold(lead, under: 0.42, at: 0.36, clear: 0.35), kind: .wall, posture: Self.onWall),
                ClimbMove(window: 0.50...0.61, target: foothold(lead, under: 0.40, at: 0.62, clear: 0.22), kind: .wall, posture: Self.onWall),
                lastStep,
            ]
            plan.moves[trail] = [
                ClimbMove(window: 0.24...0.46, target: foothold(trail, under: 0.40, at: 0.48, clear: 0.30), kind: .wall, posture: Self.onWall),
                ClimbMove(window: 0.64...0.79, target: stand(trail, ahead: -0.22), kind: .over, posture: flat),
            ]
        } else {
            // One step on the face, the other foot from the ground straight up to the edge.
            plan.moves[lead] = [
                ClimbMove(window: 0.19...0.38, target: foothold(lead, under: 0.42, at: 0.42, clear: 0.35), kind: .wall, posture: Self.onWall),
                lastStep,
            ]
            plan.moves[trail] = [
                ClimbMove(window: 0.44...0.66, target: stand(trail, ahead: -0.22), kind: .over, posture: flat),
            ]
        }
        // Down on what's drawn of the top.
        for l in 0..<4 {
            for i in plan.moves[l].indices where plan.moves[l][i].kind != .wall { plan.moves[l][i].target.z -= climb.sunk(plan.moves[l][i].target) }
        }
        for l in 0..<4 { fitReach(l, &plan, climb) }
        return plan
    }

    /// Holds limb `l`'s hand or foot down only while the limb reaches: off sooner if it would
    /// be stretched out straight, down later if it isn't within reach yet.
    private func fitReach(_ l: Int, _ plan: inout ClimbPlan, _ climb: Climb) {
        var at = plan.start[l], posture = plan.posture[l], down = 0.0
        at.z = plan.base[l]
        for i in plan.moves[l].indices {
            let m = plan.moves[l][i]
            var lift = down
            while lift < m.window.lowerBound,
                  climbStretch(l, at, posture, climb, lead: plan.lead, at: lift) <= Self.letGo { lift += 0.005 }
            lift = Swift.min(lift, m.window.lowerBound)
            var land = m.window.upperBound
            let latest = (i + 1 < plan.moves[l].count ? plan.moves[l][i + 1].window.lowerBound : 1) - 0.02
            while land < latest, climbStretch(l, m.target, m.posture, climb, lead: plan.lead, at: land) > Self.takeReach { land += 0.005 }
            plan.moves[l][i].window = lift...Swift.max(land, lift + 0.05)
            (at, posture, down) = (m.target, m.posture, plan.moves[l][i].window.upperBound)
        }
    }

    /// A hand hanging from the edge turns to press down on it as its shoulder rises over it.
    private func gripPosture(_ l: Int, _ posture: SIMD3<Double>, _ climb: Climb, lead: Int, at p: Double) -> SIMD3<Double> {
        guard l >= 2, posture.y < -10 * Self.degree else { return posture }
        let over = climbJoint(l, climb, lead: lead, at: p).z - climb.top
        return mix(posture, Self.pressing, ramp((over + 0.35) / 0.7))
    }

    /// Where limb `l`'s foot is at progress `p` (climb frame), its posture, whether it's down, and
    /// how far through its move it is.
    func climbFoot(_ l: Int, _ plan: ClimbPlan, _ climb: Climb, at p: Double) -> (at: SIMD3<Double>, posture: SIMD3<Double>, down: Bool, through: Double) {
        // One caught in mid-swing as the climb began comes down first.
        var at = plan.start[l], posture = plan.posture[l]
        at.z += (plan.base[l] - at.z) * ramp(p / 0.06)
        let out = skeleton.neutralBall[l].x < 0 ? -1.0 : 1.0
        let d = Self.degree
        for m in plan.moves[l] {
            if p >= m.window.upperBound { (at, posture) = (m.target, m.posture); continue }
            if p <= m.window.lowerBound { return (at, gripPosture(l, posture, climb, lead: plan.lead, at: p), true, 0) }
            posture = gripPosture(l, posture, climb, lead: plan.lead, at: m.window.lowerBound)
            let u = (p - m.window.lowerBound) / (m.window.upperBound - m.window.lowerBound)
            let t = m.target, top = climb.top, rise = t.z - at.z
            // One smooth curve from here to there (a cubic Bézier), and the posture midway.
            let a: SIMD3<Double>, b: SIMD3<Double>, midway: SIMD3<Double>
            switch m.kind {
            case .edge:
                // Up past the shoulder on the outside, then down over the edge from above it.
                a = SIMD3(at.x + 0.34 * out, Swift.max(at.y, -0.12), at.z + 0.4 * rise)
                b = SIMD3(t.x + 0.24 * out, -0.17, top + 0.22)
                midway = SIMD3<Double>(20, -35, -60) * d
            case .wall:
                // Off the ground back and up; from one hold to the next close to the wall.
                a = at + SIMD3(0, at.z < climb.from.z + 0.1 ? -0.16 : -0.02, 0.12 + 0.2 * rise)
                b = t + SIMD3(0, -0.20, 0.06)
                midway = SIMD3<Double>(35, 25, 25) * d
            case .over:
                // The knee swung out to the side and the foot over the edge (round the eaves).
                let over = climb.footing
                a = SIMD3(at.x + 0.30 * out, -0.30 - 1.4 * over, at.z + (top - at.z) * (0.7 - over))
                b = SIMD3(t.x + 0.22 * out, Swift.min(t.y - 0.2, 0.08) - 1.1 * over, top + 0.32)
                midway = SIMD3<Double>(20, 30, 45) * d
            case .step:
                a = at + SIMD3(0, 0.02, 0.16)
                b = t + SIMD3(0, -0.10, 0.16)
                midway = SIMD3<Double>(0, 10, 25) * d
            }
            let e = ramp(pow(u, 0.9)), f = 1 - e
            let q = at * (f * f * f) + a * (3 * f * f * e) + b * (3 * f * e * e) + t * (e * e * e)
            return (q, mix(mix(posture, midway, ramp(u / 0.5)), m.posture, ramp((u - 0.5) / 0.5)), false, u)
        }
        return (at, gripPosture(l, posture, climb, lead: plan.lead, at: p), true, 0)
    }

    /// Which way limb `l`'s knee (elbow) bends climbing, off the hip-ankle line `dir` (unit,
    /// body frame), from `rest`: the knees up and out, clear of the wall; the elbows down, out
    /// and back from it, and up over the edge as the chest comes over. Turned at most
    /// `mostTurn` from last frame's. (`toward` says where instead, on a leap.)
    static func climbBend(_ l: Int, _ rest: SIMD3<Double>, along dir: SIMD3<Double>, _ c: ClimbPose, outward: Double) -> SIMD3<Double> {
        var pole = c.toward.map { $0[l] } ?? (l < 2 ? SIMD3<Double>(0.55 * outward, 0.30, 0.75) : SIMD3<Double>(0.75 * outward, -0.5, -0.5 + 0.75 * c.raised[l]))
        pole -= dir * simd_dot(pole, dir)
        var side = rest
        if simd_length(pole) > 1e-6 {
            side = rest * (1 - c.pole) + simd_normalize(pole) * c.pole
            side -= dir * simd_dot(side, dir)
        }
        side = simd_length(side) > 1e-6 ? simd_normalize(side) : rest
        if let last = c.bend?[l] {
            let from = last - dir * simd_dot(last, dir)
            if simd_length(from) > 1e-3 {
                let q = simd_normalize(from)
                let turn = atan2(simd_dot(simd_cross(q, side), dir), simd_dot(q, side))
                if abs(turn) > c.mostTurn { side = rotation(axis: dir, angle: turn < 0 ? -c.mostTurn : c.mostTurn) * q }
            }
        }
        return side
    }

    /// One frame of the climb.
    mutating func climbing(dt: Double, frame: Frame, climb: Climb, ground: (Double, Double) -> Double) -> Pose {
        var plan = climbPlan ?? climbPlan(climb, ground: ground)
        let p = climb.progress
        let trunk = climbTrunk(climb, lead: plan.lead, at: p)
        // What was left of the walk's own carriage fades out as it gathers itself.
        let left = 1 - ramp(p / 0.1)
        airLift = 0
        airPitch = 0
        absorbing = nil
        slideMix = 0
        spread = 0
        // Looking up at the edge while it reaches and pulls, then ahead; turned a little to the
        // hand that's moving.
        let look = Climb.monotone([(0, 0.2), (0.10, 0.85), (0.45, 0.5), (0.66, 0.1), (1, 0)], p)
        headUp += (look - headUp) * (1 - exp(-dt / 0.06))
        var ends: [SIMD3<Double>] = [], raised: [Double] = []
        for l in 0..<4 {
            let foot = climbFoot(l, plan, climb, at: p)
            var f = feet[l]
            f.contact = climb.world(foot.at)
            f.stance = foot.down
            f.swing = foot.through
            f.early = nil
            f.scrabble = nil
            if foot.down { f.planted = f.contact }
            feet[l] = f
            ends.append(foot.posture)
            let j = climbJoint(l, climb, lead: plan.lead, at: p), over = j.z - climb.top
            raised.append(ramp((over + 0.3) / 0.3) * (1 - ramp((over - 0.25) / 0.2)) * ramp((0.36 + j.y) / 0.14))
        }
        let extra = ClimbPose(yaw: trunk.yaw, sway: trunk.sway, headYaw: -0.25 * trunk.lean, ends: ends,
                              pole: ramp(p / 0.1) * ramp((1 - p) / 0.15), raised: raised, bend: plan.bend, mostTurn: Self.bendSpeed * dt)
        let posed = pose(frame: frame, ground: ground, lift: trunk.lift + plan.lift * left, pitch: trunk.pitch + plan.pitch * left,
                         roll: trunk.roll + plan.roll * left, flex: trunk.flex, drop: plan.drop.map { $0 * left }, headUp: headUp,
                         airborne: true, fitReach: false, climbing: extra)
        lift = trunk.lift + plan.lift * left
        pitch = trunk.pitch + plan.pitch * left
        roll = trunk.roll + plan.roll * left
        drop = posed.drop
        posture = posed.posture
        plan.bend = posed.bend
        climbPlan = plan
        return posed
    }

    /// Off the climb, up on the top: every foot planted where it is, and the walk picked up in
    /// step, at the leading foot's touchdown.
    mutating func endClimb(ground: (Double, Double) -> Double) {
        let lead = climbPlan?.lead ?? 0
        climbPlan = nil
        lift = 0
        pitch = 0
        roll = 0
        groundPitch = 0
        timing = Self.parameters(speed: Climb.exitSpeed)
        phase = timing.touchdown[lead]
        for l in 0..<4 {
            var f = feet[l]
            f.planted = SIMD3(f.contact.x, f.contact.y, ground(f.contact.x, f.contact.y))
            f.contact = f.planted
            // One whose turn it is to swing lifts from where it stands (as after a landing).
            let p = limbPhase(l)
            f.early = p >= timing.duty[l] ? p : nil
            f.stance = f.early == nil
            f.swing = 0
            feet[l] = f
            easePosture(l)
        }
    }
}
