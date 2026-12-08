import Foundation
import simd
import IslandCore

/// The robot macaque's skeleton: its parts as modelled (models/robot_macaque.py), each
/// turning about its joint (the part's origin), in the body frame (x right, y forward, z up,
/// the feet's centre on the ground at the origin), and which part each hangs from.
public struct Skeleton: Sendable {
    public let names: [String]
    /// Each part's joint, body frame, in the modelled stance.
    public let pivots: [SIMD3<Double>]
    public let parents: [Int?]
    /// For each limb (Gait.Limb order): the girdle it hangs from (pelvis or chest) and its
    /// segments root to tip (thigh, shank, foot, toes; upper arm, forearm, hand, fingers).
    let limbs: [(girdle: Int, upper: Int, lower: Int, end: Int, digits: Int)]
    let pelvis: Int, abdomen: Int, chest: Int, neck: Int, head: Int
    /// Where each foot or hand meets the ground in the modelled stance: under the ball of the
    /// foot (the toes' joint) or the knuckles (the fingers' joint), on the ground (z = 0).
    public let neutralBall: [SIMD3<Double>]

    public enum Missing: Error { case part(String) }

    /// The model's parts (StructureModel's (u, v, up) is the body frame's (x, −y, z)).
    public init(model: StructureModel) throws {
        names = model.parts.map(\.name)
        pivots = model.parts.map { SIMD3($0.pivot.x, -$0.pivot.y, $0.pivot.z) }
        let index = Dictionary(names.enumerated().map { ($1, $0) }, uniquingKeysWith: { a, _ in a })
        parents = model.parts.map { $0.parent.flatMap { index[$0] } }
        func i(_ name: String) throws -> Int {
            guard let k = index[name] else { throw Missing.part(name) }
            return k
        }
        pelvis = try i("pelvis")
        abdomen = try i("abdomen")
        chest = try i("chest")
        neck = try i("neck")
        head = try i("head")
        let pelvis = self.pelvis, chest = self.chest
        limbs = try [("l_", true), ("r_", true), ("l_", false), ("r_", false)].map { side, hind in
            hind ? (pelvis, try i(side + "thigh"), try i(side + "shank"), try i(side + "foot"), try i(side + "toes"))
                 : (chest, try i(side + "upper_arm"), try i(side + "forearm"), try i(side + "hand"), try i(side + "fingers"))
        }
        let pivots = self.pivots
        neutralBall = limbs.map { SIMD3(pivots[$0.digits].x, pivots[$0.digits].y, 0) }
    }

    public static func robotMacaque() throws -> Skeleton {
        try Skeleton(model: StructureModel.named("robot-macaque"))
    }

    public func index(_ name: String) -> Int? { names.firstIndex(of: name) }
}

/// A procedural gait for the robot macaque, timed from measurements of real macaques and
/// scaled to the robot by dynamic similarity (research/macaque-gait.md): a primate's
/// diagonal-sequence walk, turning into a transverse gallop above a Froude number of 0.5.
/// Each frame it places the four feet (planted ones stay put on the ground, swinging ones
/// arc to where they'll land), fits the body over them, bends each limb to its foot (two-bone
/// IK) and returns every part's rigid transform.
public struct Gait: Sendable {
    public enum Limb: Int, CaseIterable, Sendable { case leftHind, rightHind, leftFore, rightFore }

    /// The robot's leg length for the Froude number (m): hip to the ball of the foot in
    /// stance, as the macaque studies measure it.
    public static let legLength = 0.75
    static let g = 9.81

    // ---- Timing from the data ----

    /// The gait at a speed: its Froude number, stride (m) and stride frequency (Hz), each
    /// limb's duty factor (share of the stride on the ground) and touchdown (phase of the
    /// stride its stance starts, left hind at 0), and how far it has turned into the gallop.
    public struct Parameters: Sendable, Equatable {
        public var froude: Double
        public var stride: Double
        public var frequency: Double
        public var duty: [Double]
        public var touchdown: [Double]
        public var gallop: Double
    }

    /// Hip-to-ankle reach the stride may use (fraction of the leg's length), and how much
    /// lower than the modelled stance the hips and shoulders are carried (the measured
    /// crouched, compliant walk).
    static let reachUse = 0.96
    /// How far behind its neutral spot a planted foot may lag (share of its stance sweep)
    /// before it lifts off its timing.
    static let lagLimit = 0.65
    /// How much a slope shortens the stride: 1 + this × tan(slope).
    static let slopeShortening = 1.2
    static let crouchHind = 0.05
    static let crouchFore = 0.10

    /// The largest stride the robot's limbs allow at duty factors `duty`: each limb's
    /// stance sweep (from its foot landing ahead of its neutral spot to lifting off as far
    /// behind) within reach of its hip or shoulder, crouched.
    static let reachStride: (Skeleton) -> [Double] = { s in
        s.limbs.enumerated().map { l, limb in
            let hind = l < 2
            let joint = s.pivots[limb.upper] - SIMD3(0, 0, hind ? crouchHind : crouchFore)
            let a = simd_distance(s.pivots[limb.upper], s.pivots[limb.lower])
            let b = simd_distance(s.pivots[limb.lower], s.pivots[limb.end])
            let ankle = s.pivots[limb.end]
            var best = 0.0
            for k in 0...200 {
                let half = Double(k) * 0.005
                let ahead = simd_distance(joint, ankle + SIMD3(0, half, 0)), behind = simd_distance(joint, ankle - SIMD3(0, half, 0))
                if Swift.max(ahead, behind) > reachUse * (a + b) { break }
                best = half
            }
            return 2 * best
        }
    }

    /// The robot macaque's stance sweep per limb (m), computed once.
    static let sweep: [Double] = (try? Skeleton.robotMacaque()).map { reachStride($0) } ?? [0.72, 0.72, 0.76, 0.76]

    /// The walk at Froude number `fr` (data: research/macaque-gait.md). Duty factors 0.59 fore
    /// and 0.575 hind at Fr 0.31, rising linearly to a slow primate walk's 0.75 at Fr 0.05;
    /// limb phase 0.66 at Fr 0.31, rising with duty factor; stride 2.6 leg lengths at Fr 0.31,
    /// growing as Fr^0.3.
    static func walk(_ fr: Double) -> (duty: [Double], touchdown: [Double], stride: Double) {
        func line(_ at031: Double) -> Double {
            Swift.max(at031 + (0.75 - at031) * (0.31 - fr) / 0.26, 0.52)
        }
        let fore = Swift.min(line(0.593), 0.78), hind = Swift.min(line(0.575), 0.78)
        let limbPhase = Swift.min(Swift.max(0.659 + 0.25 * ((fore + hind) / 2 - 0.584), 0.55), 0.75)
        let stride = 2.6 * legLength * pow(Swift.max(fr, 1e-6) / 0.31, 0.3)
        // Left hind at 0, right hind half a stride on; each fore foot `limbPhase` after the
        // hind foot of its side: left hind, right fore, right hind, left fore.
        return ([hind, hind, fore, fore], [0, 0.5, limbPhase, limbPhase - 0.5], stride)
    }

    /// The gallop: transverse (left hind, right hind, left fore, right fore), duty factors
    /// 0.30 hind and 0.34 fore, stride by Alexander & Jayes' fit (2.3 Fr^0.3 leg lengths).
    static func gallop(_ fr: Double) -> (duty: [Double], touchdown: [Double], stride: Double) {
        ([0.30, 0.30, 0.34, 0.34], [0, 0.10, 0.42, 0.52], 2.3 * legLength * pow(Swift.max(fr, 1e-6), 0.3))
    }

    /// Below this stride frequency (Hz) the stride shortens instead: stepping on the spot,
    /// or creeping, still steps at a walking pace.
    static let slowestFrequency = 0.8

    public static func parameters(speed: Double) -> Parameters {
        let v = Swift.max(speed, 0)
        let fr = v * v / (g * legLength)
        // Walk → gallop between the lemurs' canter onset (Fr 0.5) and Fr 0.9, short of their
        // aerial phase at 1.0.
        let x = Swift.min(Swift.max((fr - 0.5) / 0.4, 0), 1)
        let blend = x * x * (3 - 2 * x)
        let w = walk(fr), r = gallop(fr)
        func mix(_ a: Double, _ b: Double) -> Double { a + (b - a) * blend }
        let duty = (0..<4).map { mix(w.duty[$0], r.duty[$0]) }
        let touchdown = (0..<4).map { mix(w.touchdown[$0], r.touchdown[$0]) }
        // The data's stride, capped by the robot's reach (its stance sweep over its duty factor).
        let cap = (0..<4).map { sweep[$0] / duty[$0] }.min() ?? 1
        var stride = Swift.min(mix(w.stride, r.stride), cap)
        var frequency = v / Swift.max(stride, 1e-9)
        if frequency < slowestFrequency {
            frequency = slowestFrequency
            stride = v / frequency
        }
        return Parameters(froude: fr, stride: stride, frequency: frequency, duty: duty, touchdown: touchdown, gallop: blend)
    }

    // ---- State ----

    public let skeleton: Skeleton
    /// Phase of the stride (left hind touching down at 0).
    public private(set) var phase = 0.0
    /// The timing in use, eased towards the speed's.
    public private(set) var timing: Parameters
    struct Foot {
        var stance = true
        /// Where it's planted (world), or where it lifted off.
        var planted: SIMD3<Double>
        /// Where it is now (world).
        var contact: SIMD3<Double>
        /// How far through its swing (0...1) while in the air.
        var swing = 0.0
        /// Lifted early, off its timing (left too far behind, setting off): the limb's phase
        /// when it lifted; it comes down at its timed touchdown.
        var early: Double?
    }
    var feet: [Foot]
    /// Body height and tilt from the ground under the feet, eased.
    var lift = 0.0, pitch = 0.0, roll = 0.0

    /// A pose: each part's rigid transform in the body frame (at the body's position, turned
    /// to its heading; it maps the modelled stance to the pose), and per limb whether it's on
    /// the ground and where its ball or knuckles are (world).
    public struct Pose: Sendable {
        public var parts: [simd_double4x4]
        public var contact: [Bool]
        public var ball: [SIMD3<Double>]
    }

    public init(skeleton: Skeleton, position: SIMD3<Double>, heading: Double, ground: (Double, Double) -> Double) {
        self.skeleton = skeleton
        timing = Self.parameters(speed: 0)
        let frame = Frame(position: position, heading: heading)
        feet = skeleton.neutralBall.map { n in
            var p = frame.world(n)
            p.z = ground(p.x, p.y)
            return Foot(stance: true, planted: p, contact: p)
        }
    }

    /// The body frame: at the body's position, turned to its heading (clockwise from north).
    struct Frame {
        var position: SIMD3<Double>
        var heading: Double
        var right: SIMD3<Double> { SIMD3(cos(heading), -sin(heading), 0) }
        var forward: SIMD3<Double> { SIMD3(sin(heading), cos(heading), 0) }
        func world(_ b: SIMD3<Double>) -> SIMD3<Double> { position + right * b.x + forward * b.y + SIMD3(0, 0, b.z) }
        func body(_ w: SIMD3<Double>) -> SIMD3<Double> {
            let d = w - position
            return SIMD3(simd_dot(d, right), simd_dot(d, forward), d.z)
        }
        func bodyDirection(_ w: SIMD3<Double>) -> SIMD3<Double> { SIMD3(simd_dot(w, right), simd_dot(w, forward), w.z) }
    }

    /// How far a limb's phase is into its stride, from its touchdown (0..<1).
    func limbPhase(_ l: Int) -> Double {
        let x = (phase - timing.touchdown[l]).truncatingRemainder(dividingBy: 1)
        return x < 0 ? x + 1 : x
    }

    /// Advances `dt` seconds with the body at `position` (feet's centre on the ground) facing
    /// `heading`, moving at `velocity` (world, m/s), over `ground`.
    public mutating func update(dt: Double, position: SIMD3<Double>, heading: Double, velocity: SIMD2<Double>,
                                ground: (Double, Double) -> Double) -> Pose {
        let frame = Frame(position: position, heading: heading)
        let speed = simd_length(velocity)
        // Timing eased over about a quarter of a second, so speeding up blends the gaits.
        var target = Self.parameters(speed: speed)
        // On a slope the feet behind (uphill) or ahead (downhill) sit further from the hips:
        // shorter, quicker strides, as primates take on inclines.
        let shorten = 1 + Self.slopeShortening * abs(tan(2 * pitch))
        target.stride /= shorten
        target.frequency *= shorten
        let k = 1 - exp(-dt / 0.25)
        func ease(_ a: Double, _ b: Double) -> Double { a + (b - a) * k }
        timing.froude = target.froude
        timing.stride = ease(timing.stride, target.stride)
        timing.frequency = ease(timing.frequency, target.frequency)
        timing.gallop = ease(timing.gallop, target.gallop)
        for l in 0..<4 {
            timing.duty[l] = ease(timing.duty[l], target.duty[l])
            timing.touchdown[l] = ease(timing.touchdown[l], target.touchdown[l])
        }
        // Step while moving, or while a foot is still in the air or planted away from where
        // it stands at rest (stopping, turning on the spot); otherwise stand.
        let moving = speed > 0.05
        let restless = feet.enumerated().contains { l, f in
            !f.stance || simd_distance(SIMD2(f.planted.x, f.planted.y),
                                       { let n = frame.world(skeleton.neutralBall[l]); return SIMD2(n.x, n.y) }()) > 0.12
        }
        let rate = moving || restless ? timing.frequency : 0
        phase = (phase + rate * dt).truncatingRemainder(dividingBy: 1)

        // The feet.
        let clearance = 0.07 + 0.05 * timing.gallop
        for l in 0..<4 {
            let p = limbPhase(l), duty = timing.duty[l]
            let stance = p < duty
            // Where it lands: ahead of its neutral spot by half its stance sweep, where the
            // body will be by then.
            let untilDown = rate > 0 ? (1 - p) / rate : 0
            let halfSweep = moving ? 0.5 * duty * timing.stride : 0
            let ahead = frame.position + SIMD3(velocity.x, velocity.y, 0) * untilDown
            let landing = Frame(position: ahead, heading: heading)
            var target = landing.world(skeleton.neutralBall[l] + SIMD3(0, halfSweep, 0))
            target.z = ground(target.x, target.y)
            var f = feet[l]
            func swingTo(_ s: Double, _ target: SIMD3<Double>) {
                let e = s * s * (3 - 2 * s)
                var c = f.planted + (target - f.planted) * e
                c.z = Swift.max(c.z, ground(c.x, c.y)) + clearance * sin(Double.pi * s)
                f.contact = c
                f.swing = s
            }
            func touchDown() {
                var down = f.contact
                down.z = ground(down.x, down.y)
                f.planted = down
                f.contact = down
                f.stance = true
                f.swing = 0
            }
            if let lifted = f.early {
                // Swinging since it lifted off at phase `lifted`, slower than a timed swing,
                // to come down at its timed touchdown.
                if p < lifted {
                    touchDown()
                    f.early = nil
                } else {
                    swingTo((p - lifted) / Swift.max(1 - lifted, 1e-6), target)
                }
            } else if stance {
                // Touchdown (early if the timing moved under it): where it came down.
                if !f.stance { touchDown() }
                f.contact = f.planted
            } else {
                f.stance = false   // lift-off from where it was planted
                swingTo((p - duty) / Swift.max(1 - duty, 1e-6), target)
            }
            // A planted foot left further behind than its stance ever takes it (setting off,
            // speeding up): lifted now rather than dragging the body down to reach it.
            if f.stance, moving, -(frame.body(f.planted) - skeleton.neutralBall[l]).y > Self.lagLimit * Self.sweep[l] {
                f.stance = false
                f.early = p
                f.swing = 0
            }
            feet[l] = f
        }

        // The body: lifted and tilted to the ground under where the feet stand at rest, eased,
        // with the gait's own bob and sway.
        let neutralGround = skeleton.neutralBall.map { n -> Double in
            let w = frame.world(n)
            return ground(w.x, w.y) - position.z
        }
        let hindY = (skeleton.neutralBall[0].y + skeleton.neutralBall[1].y) / 2
        let foreY = (skeleton.neutralBall[2].y + skeleton.neutralBall[3].y) / 2
        let width = skeleton.neutralBall[0].x - skeleton.neutralBall[1].x
        let groundPitch = atan2((neutralGround[2] + neutralGround[3] - neutralGround[0] - neutralGround[1]) / 2, foreY - hindY)
        let groundRoll = atan2((neutralGround[0] + neutralGround[2] - neutralGround[1] - neutralGround[3]) / 2, width)
        let b = 1 - exp(-dt / 0.15)
        lift += (neutralGround.reduce(0, +) / 4 - lift) * b
        // Half the slope: legs stay nearer the vertical than the ground's normal.
        pitch += (0.5 * groundPitch - pitch) * b
        roll += (0.5 * groundRoll - roll) * b
        let gal = timing.gallop
        let cycle = 2 * Double.pi * phase
        let heave = (1 - gal) * -0.012 * cos(2 * cycle) + gal * 0.04 * sin(cycle - 2 * Double.pi * 0.6)
        let sway = gal * 5 * Double.pi / 180 * sin(cycle - 2 * Double.pi * 0.35)
        let flex = gal * 7 * Double.pi / 180 * sin(cycle - 2 * Double.pi * 0.1)

        return pose(frame: frame, ground: ground, lift: lift + heave, pitch: pitch + sway, roll: roll, flex: flex)
    }

    // ---- Posing ----

    /// Rotation about the body's x axis (nose up for positive angles), y (right side down) and
    /// a rigid transform turning by `r` about `pivot` after `before`.
    static func rotX(_ a: Double) -> simd_double3x3 {
        simd_double3x3(columns: (SIMD3(1, 0, 0), SIMD3(0, cos(a), sin(a)), SIMD3(0, -sin(a), cos(a))))
    }
    static func rotY(_ a: Double) -> simd_double3x3 {
        simd_double3x3(columns: (SIMD3(cos(a), 0, -sin(a)), SIMD3(0, 1, 0), SIMD3(sin(a), 0, cos(a))))
    }
    /// x ↦ to + r (x − from).
    static func rigid(_ r: simd_double3x3, from: SIMD3<Double>, to: SIMD3<Double>) -> simd_double4x4 {
        let t = to - r * from
        return simd_double4x4(columns: (SIMD4(r.columns.0, 0), SIMD4(r.columns.1, 0), SIMD4(r.columns.2, 0), SIMD4(t, 1)))
    }
    static func apply(_ m: simd_double4x4, _ p: SIMD3<Double>) -> SIMD3<Double> {
        let q = m * SIMD4(p, 1)
        return SIMD3(q.x, q.y, q.z)
    }
    static func rotation(_ m: simd_double4x4) -> simd_double3x3 {
        simd_double3x3(columns: (SIMD3(m.columns.0.x, m.columns.0.y, m.columns.0.z),
                                 SIMD3(m.columns.1.x, m.columns.1.y, m.columns.1.z),
                                 SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z)))
    }
    /// The rotation about unit `axis` by `angle`.
    static func rotation(axis: SIMD3<Double>, angle: Double) -> simd_double3x3 {
        simd_double3x3(simd_quatd(angle: angle, axis: simd_normalize(axis)))
    }
    /// The smallest rotation taking +z to unit `n`.
    static func tilt(to n: SIMD3<Double>) -> simd_double3x3 {
        let z = SIMD3<Double>(0, 0, 1)
        let axis = simd_cross(z, n)
        let s = simd_length(axis)
        guard s > 1e-9 else { return matrix_identity_double3x3 }
        return rotation(axis: axis / s, angle: atan2(s, simd_dot(z, n)))
    }

    func pose(frame: Frame, ground: (Double, Double) -> Double, lift: Double, pitch: Double, roll: Double,
              flex: Double) -> Pose {
        let s = skeleton
        var parts = Array(repeating: matrix_identity_double4x4, count: s.names.count)
        var set = Array(repeating: false, count: s.names.count)
        func put(_ i: Int, _ m: simd_double4x4) { parts[i] = m; set[i] = true }

        // Trunk: lifted, crouched (more at the shoulders) and tilted about the middle of the body.
        let centre = SIMD3<Double>(0, 0, 0.85)
        let crouchPitch = atan2(Self.crouchFore - Self.crouchHind, s.pivots[s.chest].y - s.pivots[s.pelvis].y)
        let crouch = (Self.crouchFore + Self.crouchHind) / 2
        var root = Self.rigid(Self.rotX(pitch - crouchPitch) * Self.rotY(roll), from: centre,
                              to: centre + SIMD3(0, 0, lift - crouch))

        // Each foot (hand) laid on the ground or swinging, before the leg is bent to it: how
        // its digits and itself turn, and where that puts its ankle (wrist).
        let ends = s.limbs.enumerated().map { l, limb -> (simd_double3x3, simd_double3x3, SIMD3<Double>, SIMD3<Double>,
                                                           simd_double4x4, SIMD3<Double>, simd_double4x4, SIMD3<Double>) in
            let foot = feet[l]
            let p = limbPhase(l), duty = timing.duty[l]
            let hind = l < 2
            // The ground's slope under the foot, in the body frame.
            let c = foot.contact
            let e = 0.08
            let gx = (ground(c.x + e, c.y) - ground(c.x - e, c.y)) / (2 * e)
            let gy = (ground(c.x, c.y + e) - ground(c.x, c.y - e)) / (2 * e)
            let normal = simd_normalize(frame.bodyDirection(simd_normalize(SIMD3(-gx, -gy, 1))))
            // Heel (palm) lift: late in stance it peels up about the ball; in swing it starts
            // lifted and flattens out, the toes (fingers) curled.
            let lift = (hind ? 32.0 : 26.0) * Double.pi / 180 * (1 + 0.4 * timing.gallop)
            var heel = 0.0, curl = 0.0
            var base = Self.tilt(to: normal)
            if foot.stance {
                let x = Swift.min(Swift.max((p / duty - 0.55) / 0.45, 0), 1)
                heel = lift * x * x * (3 - 2 * x)
            } else {
                let sw = foot.swing
                heel = lift * pow(1 - sw, 1.6) - 6 * Double.pi / 180 * sw
                curl = 30 * Double.pi / 180 * sin(Double.pi * Swift.min(sw * 1.3, 1))
                base = matrix_identity_double3x3 + (base - matrix_identity_double3x3) * (1 - sw)
                base = Self.tilt(to: simd_normalize(base * SIMD3(0, 0, 1)))
            }
            let lateral = base * SIMD3<Double>(1, 0, 0)
            let digitsTurn = foot.stance ? base : Self.rotation(axis: lateral, angle: -heel + curl) * base
            let endTurn = Self.rotation(axis: lateral, angle: -heel) * base
            // Digits: their contact point (under the ball at rest) on the foot's contact.
            let restContact = s.neutralBall[l]
            let contactBody = frame.body(c)
            let digits = Self.rigid(digitsTurn, from: restContact, to: contactBody)
            let ballJoint = Self.apply(digits, s.pivots[limb.digits])
            let end = Self.rigid(endTurn, from: s.pivots[limb.digits], to: ballJoint)
            let ankle = Self.apply(end, s.pivots[limb.end])
            return (digitsTurn, endTurn, restContact, contactBody, digits, ballJoint, end, ankle)
        }

        // Keep each limb within reach of its foot: lower the hips or shoulders if a foot is
        // further than the stride allows (a long stride on a slope).
        for _ in 0..<2 {
            var drop = [0.0, 0.0]
            // Only planted feet hold the body down; a swinging one is drawn in towards the hip.
            for (l, limb) in s.limbs.enumerated() where feet[l].stance {
                let joint = Self.apply(root, s.pivots[limb.upper])
                let ankle = ends[l].7
                let a = simd_distance(s.pivots[limb.upper], s.pivots[limb.lower]), b = simd_distance(s.pivots[limb.lower], s.pivots[limb.end])
                let reach = 0.985 * (a + b)
                let d = ankle - joint
                let horizontal = simd_length(SIMD2(d.x, d.y))
                if simd_length(d) > reach, horizontal < reach {
                    drop[l < 2 ? 0 : 1] = Swift.max(drop[l < 2 ? 0 : 1], -d.z - (reach * reach - horizontal * horizontal).squareRoot())
                }
            }
            if drop[0] <= 0 && drop[1] <= 0 { break }
            let span = s.pivots[s.chest].y - s.pivots[s.pelvis].y
            let extra = Self.rigid(Self.rotX((drop[0] - drop[1]) / span), from: centre,
                                   to: centre - SIMD3(0, 0, (drop[0] + drop[1]) / 2 + 0.002))
            root = extra * root
        }

        put(s.pelvis, root)
        let abdomen = root * Self.rigid(Self.rotX(-flex * 0.5), from: s.pivots[s.abdomen], to: s.pivots[s.abdomen])
        put(s.abdomen, abdomen)
        let chest = abdomen * Self.rigid(Self.rotX(-flex * 0.5), from: s.pivots[s.chest], to: s.pivots[s.chest])
        put(s.chest, chest)
        // The head held level: the neck and head take back most of the chest's pitch.
        let chestPitch = atan2(Self.rotation(chest).columns.1.z, Self.rotation(chest).columns.1.y)
        let neck = chest * Self.rigid(Self.rotX(-0.45 * chestPitch), from: s.pivots[s.neck], to: s.pivots[s.neck])
        put(s.neck, neck)
        put(s.head, neck * Self.rigid(Self.rotX(-0.45 * chestPitch), from: s.pivots[s.head], to: s.pivots[s.head]))

        // Limbs.
        var ball = Array(repeating: SIMD3<Double>.zero, count: 4)
        for (l, limb) in s.limbs.enumerated() {
            let girdle = parts[limb.girdle]
            let hind = l < 2
            let (digitsTurn, endTurn, restContact, contactBody, _, _, _, _) = ends[l]
            var (digits, ballJoint, end, ankle) = (ends[l].4, ends[l].5, ends[l].6, ends[l].7)
            // Two-bone IK from the hip (shoulder) to the ankle (wrist), bending towards where
            // the knee (elbow) points in the modelled stance, turned with the girdle.
            let j0 = s.pivots[limb.upper], j1 = s.pivots[limb.lower], j2 = s.pivots[limb.end]
            let a = simd_distance(j0, j1), b = simd_distance(j1, j2)
            let hip = Self.apply(girdle, j0)
            var d = ankle - hip
            var dist = simd_length(d)
            let reach = 0.9995 * (a + b), shortest = abs(a - b) + 0.01
            if dist > reach || dist < shortest {
                // Out of reach: the foot follows the leg instead (it slips).
                let fixed = hip + d / Swift.max(dist, 1e-9) * Swift.min(Swift.max(dist, shortest), reach)
                let shift = fixed - ankle
                digits = Self.rigid(digitsTurn, from: restContact, to: contactBody + shift)
                ballJoint += shift
                end = Self.rigid(endTurn, from: s.pivots[limb.digits], to: ballJoint)
                ankle = fixed
                d = ankle - hip
                dist = simd_length(d)
            }
            let dir = d / dist
            let restBend = j1 - j0 - (j2 - j0) * (simd_dot(j1 - j0, j2 - j0) / simd_length_squared(j2 - j0))
            let pole = Self.rotation(girdle) * simd_normalize(restBend)
            var side = pole - dir * simd_dot(pole, dir)
            if simd_length(side) < 1e-6 { side = Self.rotation(girdle) * SIMD3(0, hind ? 1 : -1, 0) }
            side = simd_normalize(side)
            let along = (a * a - b * b + dist * dist) / (2 * dist)
            let knee = hip + dir * along + side * (Swift.max(a * a - along * along, 0)).squareRoot()
            // Each segment turned from its modelled direction and bending plane to its posed ones.
            let restNormal = simd_normalize(simd_cross(j2 - j0, j1 - j0))
            let posedNormal = simd_normalize(simd_cross(ankle - hip, knee - hip))
            func turn(_ r0: SIMD3<Double>, _ r1: SIMD3<Double>, _ p0: SIMD3<Double>, _ p1: SIMD3<Double>) -> simd_double3x3 {
                let u = simd_normalize(r1 - r0), up = simd_normalize(p1 - p0)
                let rest = simd_double3x3(columns: (u, simd_cross(restNormal, u), restNormal))
                let posed = simd_double3x3(columns: (up, simd_cross(posedNormal, up), posedNormal))
                return posed * rest.transpose
            }
            put(limb.upper, Self.rigid(turn(j0, j1, hip, knee), from: j0, to: hip))
            put(limb.lower, Self.rigid(turn(j1, j2, knee, ankle), from: j1, to: knee))
            put(limb.end, end)
            put(limb.digits, digits)
            ball[l] = frame.world(Self.apply(digits, restContact))
        }
        // Anything else (the battery) rides on its parent.
        for i in s.names.indices where !set[i] {
            var p = s.parents[i]
            while let q = p, !set[q] { p = s.parents[q] }
            if let q = p { parts[i] = parts[q] }
        }
        return Pose(parts: parts, contact: feet.map(\.stance), ball: ball)
    }
}
