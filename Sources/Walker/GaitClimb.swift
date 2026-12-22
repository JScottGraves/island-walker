import Foundation
import simd

/// The limbs on a climb (Body's `Climb`): the hands reach up and grab the top edge, the hind
/// feet step in to the face and walk up it while the body pulls itself up, then the hands and
/// the feet step over the edge onto the top, where the walk carries on from them.
extension Gait {
    /// A move of one hand or foot: during `window` (progress) to `target`, arcing `arc` (m)
    /// up and out from the face; `overEdge`, first up past the top beside the face, then in.
    struct ClimbMove {
        var window: ClosedRange<Double>
        var target: SIMD3<Double>
        var arc = 0.06
        var overEdge = false
    }

    /// The hind feet's toes this far out from the face standing on it (m), the hands this far
    /// in from its edge gripping it.
    static let wallStandoff = 0.1
    static let gripInset = 0.05

    /// Limb `l`'s hip (shoulder) at progress `p` of `climb` (world): the trunk on the climb's
    /// path, pitched about its middle.
    func climbJoint(_ l: Int, _ climb: Climb, at p: Double) -> SIMD3<Double> {
        let r = skeleton.pivots[skeleton.limbs[l].upper] - SIMD3(0, 0, Climb.middle)
        let a = climb.pitch(at: p)
        let y = r.y * cos(a) - r.z * sin(a), z = r.y * sin(a) + r.z * cos(a)
        let c = climb.centre(at: p)
        let xy = SIMD2(c.x, c.y) + climb.along * r.x + climb.inward * y
        return SIMD3(xy.x, xy.y, c.z + z)
    }

    /// The first progress from `earliest` (up to `latest`) at which limb `l` reaches its foot
    /// (hand) put at `contact`: its ankle (wrist) within `reachShare` of its length from the hip
    /// (shoulder).
    func climbReachable(_ l: Int, _ contact: SIMD3<Double>, _ climb: Climb, earliest: Double, latest: Double) -> Double {
        let s = skeleton, limb = s.limbs[l]
        let length = simd_distance(s.pivots[limb.upper], s.pivots[limb.lower]) + simd_distance(s.pivots[limb.lower], s.pivots[limb.end])
        let o = s.pivots[limb.end] - s.neutralBall[l]
        let xy = SIMD2(contact.x, contact.y) + climb.along * o.x + climb.inward * o.y
        let end = SIMD3(xy.x, xy.y, contact.z + o.z)
        var p = earliest
        while p < latest, simd_distance(climbJoint(l, climb, at: p), end) > Self.reachShare * length { p += 0.01 }
        return Swift.min(p, latest)
    }

    /// A limb reaches for a hold or a footing when it's within this share of its length.
    static let reachShare = 0.95

    /// Each limb's moves on `climb`, from where its foot was when the climb began.
    func climbMoves(_ climb: Climb) -> [[ClimbMove]] {
        let s = skeleton
        let end = Frame(position: climb.to, heading: climb.heading)
        // The hip's height at progress p: the trunk's middle pitched up about itself.
        let hipRel = s.pivots[s.limbs[0].upper] - SIMD3(0, 0, Climb.middle)
        func hipZ(_ p: Double) -> Double {
            let a = climb.pitch(at: p)
            return climb.centre(at: p).z + hipRel.y * sin(a) + hipRel.z * cos(a)
        }
        let base = climb.from.z, top = climb.top
        return (0..<4).map { l in
            let hind = l < 2
            let side = s.neutralBall[l].x
            // The right limbs a little after the left.
            let lag = side < 0 ? 1.0 : 0.0
            let stand = { () -> SIMD3<Double> in var p = end.world(s.neutralBall[l]); p.z = climb.to.z; return p }()
            if hind {
                // The wall they walk up: the face, or under eaves the wall in from it.
                let foot = climb.face + climb.inward * climb.footing
                func wall(_ z: Double) -> SIMD3<Double> {
                    let xy = foot + climb.along * side - climb.inward * Self.wallStandoff
                    return SIMD3(xy.x, xy.y, z)
                }
                let near = foot + climb.along * side - climb.inward * 0.42
                let o = 0.06 * lag
                let first = Swift.min(Swift.max(hipZ(0.44 + o) - 0.45, base + 0.2), top - 0.15)
                let second = Swift.min(Swift.max(hipZ(0.66 + o) - 0.45, first + 0.1), top - 0.15)
                // In to the foot of the wall; springing for a high edge, the hips already too
                // high to stand there, straight up onto the wall instead.
                let ground = SIMD3(near.x, near.y, base)
                var moves: [ClimbMove] = []
                if climbReachable(l, ground, climb, earliest: 0.2 + o, latest: 0.21 + o) <= 0.2 + o {
                    moves.append(ClimbMove(window: (0.06 + o)...(0.2 + o), target: ground))
                    // Up the face only as high as it'll be useful (a low crate: once).
                    moves.append(ClimbMove(window: (0.32 + o)...(0.44 + o), target: wall(first)))
                } else {
                    moves.append(ClimbMove(window: (0.12 + o)...(0.44 + o), target: wall(first), arc: 0.1))
                }
                if second < top - 0.2 { moves.append(ClimbMove(window: (0.54 + o)...(0.66 + o), target: wall(second))) }
                moves.append(ClimbMove(window: (0.82 + o * 0.5)...(0.97 + o * 0.5), target: stand, arc: 0.08, overEdge: true))
                return moves
            } else {
                let o = 0.04 * lag
                let g = climb.face + climb.along * (side * 0.9) + climb.inward * Self.gripInset
                let grip = SIMD3(g.x, g.y, top)
                // Up beside the face to clear the edge (`climbFoot`) no sooner than the arm
                // reaches there, and onto the edge no sooner than it reaches that: on a high one
                // the hand waits for the spring rather than curling over thin air.
                let start = 0.05 + o, arc = 0.1
                let besideXY = g - climb.inward * (Self.gripInset + 0.15)
                let beside = SIMD3(besideXY.x, besideXY.y, top + arc)
                let overTop = climbReachable(l, beside, climb, earliest: start, latest: 0.5)
                let onEdge = climbReachable(l, grip, climb, earliest: start, latest: 0.5)
                let finish = Swift.max(0.22 + o, onEdge, start + (overTop - start) / 0.6)
                return [
                    ClimbMove(window: start...Swift.min(finish, 0.5), target: grip, arc: arc, overEdge: true),
                    ClimbMove(window: (0.78 + o)...(0.9 + o), target: stand, arc: 0.08),
                ]
            }
        }
    }

    /// Where a limb's foot is at progress `p` on its moves from `start`, and whether it's down.
    func climbFoot(_ moves: [ClimbMove], from start: SIMD3<Double>, at p: Double, climb: Climb) -> (SIMD3<Double>, Bool) {
        var at = start
        for m in moves {
            if p >= m.window.upperBound { at = m.target; continue }
            guard p > m.window.lowerBound else { return (at, true) }
            let u = (p - m.window.lowerBound) / (m.window.upperBound - m.window.lowerBound)
            let out = -climb.inward
            if m.overEdge {
                // Up beside the face to clear the top, then in over it and down.
                let beside2 = SIMD2(m.target.x, m.target.y)
                    + out * (((SIMD2(m.target.x, m.target.y) - climb.face) * climb.inward).sum() + 0.15)
                let lift = climb.top + m.arc
                let wp = SIMD3(beside2.x, beside2.y, Swift.max(lift, at.z + m.arc))
                if u < 0.6 {
                    let e = smooth(u / 0.6)
                    var q = at + (wp - at) * e
                    q += SIMD3(out.x, out.y, 0) * 0.05 * sin(Double.pi * e)
                    return (q, false)
                }
                let e = smooth((u - 0.6) / 0.4)
                return (wp + (m.target - wp) * e, false)
            }
            let e = smooth(u)
            var q = at + (m.target - at) * e
            q += (SIMD3(0, 0, 1) + SIMD3(out.x, out.y, 0) * 0.5) * m.arc * sin(Double.pi * u)
            return (q, false)
        }
        return (at, true)
    }

    /// One frame of the climb.
    mutating func climbing(dt: Double, frame: Frame, climb: Climb, ground: (Double, Double) -> Double) -> Pose {
        if climbFrom == nil {
            climbFrom = feet.map(\.contact)
            for l in 0..<4 { easePosture(l) }
        }
        let p = climb.progress
        let alpha = climb.pitch(at: p)
        let b = 1 - exp(-dt / 0.08)
        // The trunk on the climb's pitch; nothing else of the walk's.
        pitch = alpha
        roll += (0 - roll) * b
        lift += (0 - lift) * b
        airLift = 0
        airPitch = 0
        absorbing = nil
        slideMix = 0
        // Looking up at the edge while it reaches and pulls, then ahead.
        headUp += ((p < 0.6 ? 0.5 : 0) - headUp) * (1 - exp(-dt / 0.15))
        spread += (0 - spread) * b
        let moves = climbMoves(climb)
        for l in 0..<4 {
            let (q, down) = climbFoot(moves[l], from: climbFrom![l], at: p, climb: climb)
            var f = feet[l]
            if down != f.stance { easePosture(l) }
            f.contact = q
            f.stance = down
            f.swing = down ? 0 : 0.5
            f.early = nil
            f.scrabble = nil
            if down { f.planted = q }
            feet[l] = f
        }
        let posed = pose(frame: frame, ground: ground, lift: 0, pitch: alpha, roll: roll, flex: 0, drop: [0, 0, 0, 0],
                         headUp: headUp, airborne: true, fitReach: false)
        drop = posed.drop
        posture = posed.posture
        return posed
    }

    /// Off the climb, stood on the top: every foot planted where it is, the walk going on from there.
    mutating func endClimb(ground: (Double, Double) -> Double) {
        climbFrom = nil
        for l in 0..<4 {
            var f = feet[l]
            f.planted = SIMD3(f.contact.x, f.contact.y, ground(f.contact.x, f.contact.y))
            f.contact = f.planted
            f.stance = true
            f.early = nil
            f.swing = 0
            feet[l] = f
            easePosture(l)
        }
    }
}
