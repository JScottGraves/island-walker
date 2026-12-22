import Foundation
import simd
import IslandCore

/// What fingers and toes touch: whether a point (world) is inside something solid. The ground
/// and the boxes on it (`WalkerWorld.solid`); for a hand closing on something it's to hold,
/// that thing's own shape.
public typealias Solid = (SIMD3<Double>) -> Bool

extension Skeleton {
    /// One bone of a finger, thumb or toe.
    struct Bone: Sendable {
        /// Its part, turning about its joint (the part's pivot).
        var part: Int
        /// The axis it bends about, as modelled (body frame, unit): closing for positive angles,
        /// down onto the ground, or in towards the palm.
        var axis: SIMD3<Double>
        /// How far it bends from as it's modelled, stood on level ground (rad).
        var range: ClosedRange<Double>
        /// Points of its underside and tip that touch first, as modelled (body frame).
        var pads: [SIMD3<Double>]
    }

    /// A finger, a thumb or a toe: its bones, root to tip.
    struct Digit: Sendable {
        var bones: [Bone]
        var thumb: Bool
        /// How far it's splayed as modelled, from straight ahead of the hand (rad, to the left).
        var splay: Double
    }

    /// Each limb's digits (Gait.Limb order; none for a model whose hands are in one piece), from
    /// the parts named l_index_1, l_index_2 … l_toe5_2.
    static func digits(of model: StructureModel, pivots: [SIMD3<Double>], index: [String: Int],
                       ends: [(end: Int, digits: Int)]) -> [[Digit]] {
        var out: [[Digit]] = []
        for (l, side) in ["l_", "r_", "l_", "r_"].enumerated() {
            let hind = l < 2
            let names = hind ? (1...5).map { "toe\($0)" } : ["thumb", "index", "middle", "ring", "little"]
            // The way the hand points, from the wrist to its middle knuckle.
            let knuckle = index[side + "middle_1"] ?? ends[l].digits
            let palm = simd_normalize(pivots[knuckle] - pivots[ends[l].end])
            var digits: [Digit] = []
            for name in names {
                let parts = (1...3).compactMap { index["\(side)\(name)_\($0)"] }
                guard parts.count >= 2 else { continue }
                let thumb = name == "thumb"
                let bones = parts.indices.map { k -> Bone in
                    let next = k + 1 < parts.count ? pivots[parts[k + 1]] : nil
                    return bone(k, part: parts[k], next: next, of: model, pivots: pivots, hind: hind, thumb: thumb, palm: palm)
                }
                let along = pivots[parts[1]] - pivots[parts[0]]
                digits.append(Digit(bones: bones, thumb: thumb, splay: atan2(-along.x, along.y)))
            }
            out.append(digits)
        }
        return out
    }

    /// The `k`th bone of a digit, on to the joint at `next` (nil: its last).
    private static func bone(_ k: Int, part: Int, next: SIMD3<Double>?, of model: StructureModel, pivots: [SIMD3<Double>],
                             hind: Bool, thumb: Bool, palm: SIMD3<Double>) -> Bone {
        let up = SIMD3<Double>(0, 0, 1), joint = pivots[part]
        let vertices = model.parts[part].vertices.map { i -> SIMD3<Double> in
            let p = model.mesh.vertices[i].position
            return SIMD3(Double(p.x), -Double(p.y), Double(p.z))
        }
        // To its next joint, or its far end.
        let far = next ?? vertices.max { simd_distance($0, joint) < simd_distance($1, joint) } ?? joint
        var ahead = far - joint
        ahead.z = 0
        ahead = simd_normalize(ahead)
        var axis = simd_cross(up, ahead)
        // The thumb's root swings it round under the palm, about the hand's length.
        if thumb, k == 0 { axis = simd_dot(axis, palm) < 0 ? -palm : palm }
        let most: (Double, Double)
        switch (hind, thumb, k) {
        case (true, _, 0): most = (-45, 65)
        case (true, _, _): most = (-15, 75)
        case (_, true, 0): most = (-30, 75)
        case (_, true, 1): most = (-25, 60)
        case (_, true, _): most = (-15, 80)
        case (_, _, 0): most = (-50, 95)
        default: most = (-10, 115)
        }
        let across = simd_cross(ahead, up)
        var ways: [SIMD3<Double>] = [-up]
        ways.append(across * 0.6 - up)
        ways.append(across * -0.6 - up)
        ways.append(ahead * 0.8 - up)
        ways.append(ahead * 2.5 - up)
        ways.append(ahead * -0.6 - up)
        var pads: [SIMD3<Double>] = []
        for way in ways {
            guard let p = vertices.max(by: { simd_dot($0, way) < simd_dot($1, way) }) else { continue }
            if !pads.contains(where: { simd_distance($0, p) < 0.003 }) { pads.append(p) }
        }
        let degree = Double.pi / 180
        return Bone(part: part, axis: axis, range: (most.0 * degree)...(most.1 * degree), pads: pads)
    }
}

/// The robot's fingers, thumbs and toes, bent to whatever they touch. Over the gait (or the
/// standing clips) once it has put the hands and feet where they go: each digit closes, root
/// bone first, till it touches; then the next bone closes till that does. On flat ground they
/// lie flat; on a slope, a bump or a rock each finds its own way down; over an edge they hook
/// round it, and as the heel of a hand or foot lifts they stay down and roll off their tips.
/// In the air they hang loosely curled, and open for the landing.
///
/// Closing till it touches is a grip too: a hand closed on a bar's `Solid` wraps it, the thumb
/// from the other side (`close`), so holding things needs only somewhere to put the hand and
/// what it's to hold (`Hold.grip`).
public struct Digits: Sendable {
    /// What a hand or foot is doing.
    public struct Hold: Sendable, Equatable {
        /// How firmly its digits press to what's under them: 0 in the air, 1 down.
        public var press: Double
        /// How far they open to meet what they're reaching for (0 loose, 1 open).
        public var open: Double
        /// Closing on something to hold it: all the way, whether or not it meets anything.
        public var gripping: Bool
        public init(press: Double, open: Double, gripping: Bool = false) {
            self.press = press
            self.open = open
            self.gripping = gripping
        }
        /// Closed as far as it goes, or round whatever's in it.
        public static let grip = Hold(press: 1, open: 0, gripping: true)
    }

    let skeleton: Skeleton
    /// Each bone's bend (rad), as shown last frame: by limb, digit, bone. Nil before the first.
    private(set) var bends: [[[Double]]]?
    /// How splayed each limb's fingers are (1 as modelled, stood on them), and each hand's turn
    /// at the wrist.
    private var splayed = [1.0, 1.0, 1.0, 1.0]
    private(set) var wrist = [0.0, 0.0, 0.0, 0.0]

    private static let degree = Double.pi / 180
    /// A digit bends to a new shape over about this long (s), pressing on something and in the
    /// air; a wrist pushed back by what the hand runs into gives in `pushed`.
    static let ease = (pressing: 0.035, loose: 0.08, pushed: 0.012)
    /// Loosely curled in the air, by bone (rad from as modelled): fingers, thumb, toes.
    static let loose = (finger: [28 * degree, 45 * degree], thumb: [10 * degree, 15 * degree, 25 * degree],
                        toe: [8 * degree, 18 * degree])
    /// Open, about to land.
    static let open = (finger: [-8 * degree, 14 * degree], thumb: [-12 * degree, 0, 5 * degree], toe: [-10 * degree, 0])
    /// Fingers in the air close together this much (share of their splay as modelled).
    static let gathered = 0.45
    /// The most a hand bends back at the wrist to bring its knuckles up out of what it's on.
    static let mostWrist = 35 * degree

    public init(skeleton: Skeleton) { self.skeleton = skeleton }

    /// What each limb's doing in a pose of the gait's, `upright` (0…1) stood up on its hind legs
    /// with its hands free.
    public static func holds(_ pose: Gait.Pose, upright: Double = 0) -> [Hold] {
        (0..<4).map { l in
            // Up on its hind legs both feet are the clips', on the ground or a little off it.
            let down = pose.contact[l] ? 1.0 : 0.0
            let press = l < 2 ? Swift.max(down, upright) : down * (1 - upright)
            let x = Swift.min(Swift.max((pose.swing[l] - 0.45) / 0.35, 0), 1)
            return Hold(press: press, open: pose.contact[l] ? 0 : x * x * (3 - 2 * x) * (1 - upright))
        }
    }

    /// The pose with its digits bent: `parts` in the frame of a body at `position` facing
    /// `heading`, `dt` seconds on from the last.
    public mutating func update(dt: Double, parts: [simd_double4x4], holds: [Hold], position: SIMD3<Double>, heading: Double,
                                solid: Solid) -> [simd_double4x4] {
        let frame = Gait.Frame(position: position, heading: heading)
        let inside = { (p: SIMD3<Double>) in solid(frame.world(p)) }
        var out = parts, now = bends ?? skeleton.digits.map { $0.map { $0.bones.map { _ in 0 } } }
        let fresh = bends == nil
        func share(_ time: Double) -> Double { fresh ? 1 : 1 - exp(-dt / time) }
        for (l, digits) in skeleton.digits.enumerated() where !digits.isEmpty {
            let hold = holds[l], end = skeleton.limbs[l].end
            if l >= 2 {
                let bent = clearWrist(l, out[end], inside)
                wrist[l] += (bent - wrist[l]) * share(bent > wrist[l] ? Self.ease.pushed : Self.ease.loose)
                out[end] = Self.bentBack(out[end], about: skeleton.pivots[end], by: wrist[l])
            }
            let splay = Self.gathered + (1 - Self.gathered) * Swift.max(hold.press, hold.open)
            splayed[l] += (splay - splayed[l]) * share(Self.ease.loose)
            for (d, digit) in digits.enumerated() {
                let root = out[end] * splayTurn(digit, splayed[l])
                let was = now[l][d]
                var aim = Self.aim(digit, hind: l < 2, hold), time = share(hold.press > 0.5 ? Self.ease.pressing : Self.ease.loose)
                // One that can't reach what the rest are on (the big toe, rooted far back, once
                // the heel's up) hangs loose rather than clenching.
                if hold.press > 0, !hold.gripping,
                   !Self.close(digit, root: root, pivots: skeleton.pivots, to: aim, inside).contains(where: \.touching) {
                    aim = Self.aim(digit, hind: l < 2, Hold(press: 0, open: hold.open))
                    time = share(Self.ease.loose)
                }
                // Eased to where it closes to, but never on into what stopped it; the next bone
                // closes from where this one is now.
                now[l][d] = Self.close(digit, root: root, pivots: skeleton.pivots, to: aim, inside) { k, bend, touching in
                    touching && bend < was[k] ? bend : was[k] + (bend - was[k]) * time
                }.map(\.bend)
                var m = root
                for (k, bone) in digit.bones.enumerated() {
                    m = m * Self.turn(bone, now[l][d][k], skeleton.pivots)
                    out[bone.part] = m
                }
            }
        }
        bends = now
        return out
    }

    // ---- Closing ----

    /// How far each bone would close with nothing in its way.
    static func aim(_ digit: Skeleton.Digit, hind: Bool, _ hold: Hold) -> [Double] {
        let loose = hind ? Self.loose.toe : digit.thumb ? Self.loose.thumb : Self.loose.finger
        let open = hind ? Self.open.toe : digit.thumb ? Self.open.thumb : Self.open.finger
        return digit.bones.indices.map { k in
            let free = loose[k] + (open[k] - loose[k]) * hold.open
            return free + (digit.bones[k].range.upperBound - free) * hold.press
        }
    }

    /// Closes a digit whose hand (foot) is at `root` on whatever `inside` says is solid: each
    /// bone in turn from wide open till it, or a bone beyond it held out straight, touches, or
    /// till it's bent to `aim`. How far each bone bends, and whether something stopped it.
    /// `eased` says how far a bone that would close to there gets this time.
    static func close(_ digit: Skeleton.Digit, root: simd_double4x4, pivots: [SIMD3<Double>], to aim: [Double],
                      _ inside: (SIMD3<Double>) -> Bool,
                      eased: (_ bone: Int, _ bend: Double, _ touching: Bool) -> Double = { _, bend, _ in bend })
        -> [(bend: Double, touching: Bool)] {
        var out: [(bend: Double, touching: Bool)] = [], base = root
        for k in digit.bones.indices {
            let bone = digit.bones[k]
            /// Whether this bone bent to `a`, or one beyond it open, is in something.
            func touches(_ a: Double) -> Bool {
                var m = base * turn(bone, a, pivots)
                if bone.pads.contains(where: { inside(Gait.apply(m, $0)) }) { return true }
                for next in digit.bones[(k + 1)...] {
                    m = m * turn(next, next.range.lowerBound, pivots)
                    if next.pads.contains(where: { inside(Gait.apply(m, $0)) }) { return true }
                }
                return false
            }
            let lo = bone.range.lowerBound, hi = Swift.min(Swift.max(aim[k], lo), bone.range.upperBound)
            var clear = lo, hit: Double?
            if touches(lo) { hit = lo } else {
                let steps = Swift.max(Int(((hi - lo) / (12 * degree)).rounded(.up)), 1)
                for i in 1...steps {
                    let a = lo + (hi - lo) * Double(i) / Double(steps)
                    if touches(a) { hit = a; break }
                    clear = a
                }
            }
            if var stop = hit, stop > lo {
                for _ in 0..<6 {
                    let mid = (clear + stop) / 2
                    if touches(mid) { stop = mid } else { clear = mid }
                }
            }
            let bend = eased(k, clear, hit != nil)
            out.append((bend, hit != nil))
            base = base * turn(bone, bend, pivots)
        }
        return out
    }

    /// The bone's turn by `angle` about its joint, as modelled.
    static func turn(_ bone: Skeleton.Bone, _ angle: Double, _ pivots: [SIMD3<Double>]) -> simd_double4x4 {
        Gait.rigid(Gait.rotation(axis: bone.axis, angle: angle), from: pivots[bone.part], to: pivots[bone.part])
    }

    /// A finger's turn about its knuckle to lie `share` as splayed as it's modelled.
    private func splayTurn(_ digit: Skeleton.Digit, _ share: Double) -> simd_double4x4 {
        guard !digit.thumb, let root = digit.bones.first else { return matrix_identity_double4x4 }
        let p = skeleton.pivots[root.part]
        return Gait.rigid(Gait.rotZ(-digit.splay * (1 - share)), from: p, to: p)
    }

    // ---- The wrist ----

    /// A hand at `end` bent back about its wrist.
    private static func bentBack(_ end: simd_double4x4, about wrist: SIMD3<Double>, by angle: Double) -> simd_double4x4 {
        end * Gait.rigid(Gait.rotX(angle), from: wrist, to: wrist)
    }

    /// How far a hand has to bend back at the wrist for its knuckles to be clear of what's
    /// under them (a rise ahead, an edge's lip).
    private func clearWrist(_ l: Int, _ end: simd_double4x4, _ inside: (SIMD3<Double>) -> Bool) -> Double {
        let s = skeleton
        let knuckles = s.digits[l].filter { !$0.thumb }.map { s.pivots[$0.bones[0].part] - SIMD3(0, 0, Self.knuckleRadius) }
        func buried(_ a: Double) -> Bool {
            let m = Self.bentBack(end, about: s.pivots[s.limbs[l].end], by: a)
            return knuckles.contains { inside(Gait.apply(m, $0)) }
        }
        guard buried(0) else { return 0 }
        guard !buried(Self.mostWrist) else { return Self.mostWrist }
        var out = 0.0, clear = Self.mostWrist
        for _ in 0..<7 {
            let mid = (out + clear) / 2
            if buried(mid) { out = mid } else { clear = mid }
        }
        return clear
    }
    /// From a knuckle's joint to its underside (m).
    static let knuckleRadius = 0.02
}

extension WalkerWorld {
    /// What the walker's fingers and toes touch: under the ground, or in a structure's collider, as
    /// its top is drawn.
    public func solid() -> Solid {
        { p in
            p.z < self.terrain(p.x, p.y)
                || self.boxes.contains { p.z < $0.top && p.z > $0.bottom && $0.contains(p.x, p.y) && p.z < $0.top - $0.deep(p.x, p.y) }
        }
    }
}
