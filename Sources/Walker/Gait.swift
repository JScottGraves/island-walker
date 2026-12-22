import Foundation
import simd
import IslandCore

/// The robot macaque's skeleton: its parts as modelled (models/robot_macaque.py), each
/// turning about its joint (the part's origin), in the body frame (x right, y forward, z up,
/// the feet's centre on the ground at the origin), and which part each hangs from. After them
/// its undrawn joints (the balls of the hands and feet), posed the same way.
public struct Skeleton: Sendable {
    public let names: [String]
    /// Each part's joint, body frame, in the modelled stance.
    public let pivots: [SIMD3<Double>]
    public let parents: [Int?]
    /// For each limb (Gait.Limb order): the girdle it hangs from (pelvis or chest) and its
    /// segments root to tip (thigh, shank, foot; upper arm, forearm, hand), and the joint its
    /// weight rolls over as the heel or palm lifts (toes, fingers), its digits' own bones apart.
    let limbs: [(girdle: Int, upper: Int, lower: Int, end: Int, digits: Int)]
    let pelvis: Int, abdomen: Int, chest: Int, neck: Int, head: Int
    /// Each limb's fingers and thumb, or toes (Digits).
    let digits: [[Digit]]
    /// Where each foot or hand meets the ground in the modelled stance: under the ball of the
    /// foot (the toes' joint) or the middle of the fingers (the fingers' joint), on the ground (z = 0).
    public let neutralBall: [SIMD3<Double>]

    public enum Missing: Error { case part(String) }

    /// The model's parts (StructureModel's (u, v, up) is the body frame's (x, −y, z)).
    public init(model: StructureModel) throws {
        let nodes = model.parts + model.joints
        names = nodes.map(\.name)
        pivots = nodes.map { SIMD3($0.pivot.x, -$0.pivot.y, $0.pivot.z) }
        let index = Dictionary(names.enumerated().map { ($1, $0) }, uniquingKeysWith: { a, _ in a })
        parents = nodes.map { $0.parent.flatMap { index[$0] } }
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
        digits = Self.digits(of: model, pivots: pivots, index: index, ends: limbs.map { ($0.end, $0.digits) })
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
    /// The trunk's lowering to reach planted feet: eased over this (s), and at most this deep (m).
    static let dropEase = (down: 0.06, up: 0.12, roll: 0.4)
    static let deepestDrop = 0.3
    /// The body is raised at a girdle (up to `highestRaise`, m) rather than let a foot come
    /// nearer its hip (shoulder) than this share of the leg's length.
    static let foldedLeg = 0.45
    static let highestRaise = 0.45
    /// The share of the ground's slope the trunk pitches and rolls with: most of a gentle one
    /// (the legs a little nearer the vertical than the ground's normal, the hips within a
    /// macaque's range), nearly all of a steep one (else the uphill feet come up past the hips).
    static func slopeShare(_ slope: Double) -> Double {
        let x = Swift.min(Swift.max((abs(slope) - Double.pi / 6) / (Double.pi / 6), 0), 1)
        return 0.6 + 0.3 * x * x * (3 - 2 * x)
    }
    /// Slopes steeper than this (rad) time the gait as this one.
    static let steepest = 70 * Double.pi / 180
    static let crouchHind = 0.05
    /// A foot steps up or down at most this (m) from the body's level; a ledge is hopped.
    static let highestStep = 0.4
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
    /// 0.30 hind and 0.34 fore at the run (Fr 2.75), stride by Alexander & Jayes' fit (2.3
    /// Fr^0.3 leg lengths). Faster, into the sprint, the duty factors keep falling as they do
    /// in galloping mammals (to 0.23 and 0.27 by Fr 5.5): more of the stride airborne, and the
    /// stride lengthens within the limbs' reach.
    static func gallop(_ fr: Double) -> (duty: [Double], touchdown: [Double], stride: Double) {
        let faster = Swift.min(Swift.max((fr - 2.75) / 2.75, 0), 1) * 0.07
        return ([0.30 - faster, 0.30 - faster, 0.34 - faster, 0.34 - faster], [0, 0.10, 0.42, 0.52],
                2.3 * legLength * pow(Swift.max(fr, 1e-6), 0.3))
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
    public internal(set) var phase = 0.0
    /// The timing in use, eased towards the speed's.
    public internal(set) var timing: Parameters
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
        /// Scrabbling (sliding), how far through its stroke (0…1: pulling down the slope on
        /// the ground to ½, then reaching up it in the air).
        var scrabble: Double?
    }
    var feet: [Foot]
    /// Body height and tilt from the ground under the feet, eased.
    var lift = 0.0, pitch = 0.0, roll = 0.0
    /// The ground's pitch under the feet, eased.
    var groundPitch = 0.0
    /// How far into sliding (0…1, eased) and the scrabble's phase (cycles).
    var slideMix = 0.0, scrabblePhase = 0.0
    /// How far the body is lowered at each limb's girdle (hips, shoulders; left, right) to
    /// reach planted feet, as eased last frame.
    var drop = [0.0, 0.0, 0.0, 0.0]
    /// Leaps and falls: whether it was falling last frame, where it was (for its velocity),
    /// the trunk's extra lowering and pitch (eased), and the landing it's absorbing (how deep,
    /// how far into it, how long it takes to come back up).
    var falling = false
    var last: SIMD3<Double>?
    var airVelocity = SIMD3<Double>(0, 0, 0)
    var airLift = 0.0, airPitch = 0.0, headUp = 0.0, spread = 0.0, flail = 0.0
    var absorbing: (depth: Double, t: Double, back: Double)?
    /// Climbing (Climb): what each hand and foot does on it, and how the trunk was carried as
    /// it began; nil when not climbing.
    var climbPlan: ClimbPlan?
    /// The same for a hop or a climb down (Leap).
    var leapPlan: LeapPlan?
    /// Each foot's posture as last posed, and, after a take-off or landing, the one it's
    /// eased from (and how much of it is left, 1…0) so a foot doesn't snap flat or curled.
    var posture = Array(repeating: SIMD2<Double>(0, 0), count: 4)
    var postureFrom = Array(repeating: SIMD2<Double>(0, 0), count: 4)
    var postureLeft = [0.0, 0.0, 0.0, 0.0]
    /// Legs folded nearer than the usual limit while a landing is absorbed (share of the leg).
    var fold = Gait.foldedLeg

    /// A take-off or landing for foot `l`: its posture eased from what it was.
    mutating func easePosture(_ l: Int) {
        postureFrom[l] = posture[l]
        postureLeft[l] = 1
    }

    /// A pose: each part's rigid transform in the body frame (at the body's position, turned
    /// to its heading; it maps the modelled stance to the pose), and per limb whether it's on
    /// the ground and where its ball or knuckles are (world).
    public struct Pose: Sendable {
        public var parts: [simd_double4x4]
        public var contact: [Bool]
        public var ball: [SIMD3<Double>]
        /// How far through its swing each foot is (0 on the ground … 1 coming down).
        public var swing = [0.0, 0.0, 0.0, 0.0]
        /// How far the body was lowered at each limb's girdle to reach planted feet (m).
        var drop = [0.0, 0.0, 0.0, 0.0]
        /// Each foot's heel lift and digits' curl (rad), as posed.
        var posture = Array(repeating: SIMD2<Double>(0, 0), count: 4)
        /// Which way each knee (elbow) bends off the hip-ankle line (body frame, unit).
        var bend = Array(repeating: SIMD3<Double>(0, 0, 0), count: 4)
    }

    /// What climbing adds to a pose: the trunk turned (rad, to the left) and shifted (m, right),
    /// the head turned, each foot laid as the climb has it, and where the knees and elbows point.
    struct ClimbPose {
        var yaw = 0.0, sway = 0.0, headYaw = 0.0
        /// Each foot's tilt (its sole turned up to face a wall, rad), heel lift and digits' curl.
        var ends: [SIMD3<Double>]
        /// How much the knees and elbows point as they do climbing (0…1), not as at rest.
        var pole = 0.0
        /// Each elbow raised to clear the edge (0…1).
        var raised = [0.0, 0.0, 0.0, 0.0]
        /// The bends last frame, and the most they may turn from them (rad).
        var bend: [SIMD3<Double>]?
        var mostTurn = 0.0
        /// Where each knee and elbow points instead of as on a climb (body frame).
        var toward: [SIMD3<Double>]?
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
    /// `sliding` (0 or 1): sliding back down ground too steep to stand on, it flattens against
    /// it and scrabbles (blended in and out).
    public mutating func update(dt: Double, position: SIMD3<Double>, heading: Double, velocity moving: SIMD2<Double>,
                                ground: (Double, Double) -> Double, sliding: Double = 0, air now: Body.Air? = nil,
                                climb: Climb? = nil, leap: Leap? = nil) -> Pose {
        let frame = Frame(position: position, heading: heading)
        if let climb {
            if let last, dt > 0 { airVelocity = (position - last) / dt }
            last = position
            falling = false
            leapPlan = nil
            // Straight on from one climb into the next (off a crate's top up onto what it's
            // against): up on the first one's top, then planned afresh for the second.
            if let plan = climbPlan, !plan.plans(climb) { endClimb(ground: ground) }
            return climbing(dt: dt, frame: frame, climb: climb, ground: ground)
        }
        if climbPlan != nil { endClimb(ground: ground) }
        // Its velocity from frame to frame (the leap's arc, the fall).
        let before = airVelocity
        if let last, dt > 0 { airVelocity = (position - last) / dt }
        last = position
        if let plan = leapPlan, leap?.from != plan.from {
            endLeap(speed: simd_length(moving), falling: Swift.max(-before.z, 0), ground: ground, frame: frame)
        }
        if let leap {
            falling = false
            return leaping(dt: dt, frame: frame, leap: leap, ground: ground)
        }
        let landed = falling && now != .fall
        falling = now == .fall
        for l in 0..<4 { postureLeft[l] = Swift.max(postureLeft[l] - dt / Self.postureEase, 0) }
        if landed { land(ground: ground, speed: Swift.max(-before.z, -airVelocity.z, 0), frame: frame) }
        if falling { return airborne(dt: dt, frame: frame, ground: ground) }
        slideMix += (sliding - slideMix) * (1 - exp(-dt / (sliding > slideMix ? Self.slideBlend.into : Self.slideBlend.out)))
        let m = slideMix * slideMix * (3 - 2 * slideMix)
        // Sliding, the legs don't walk: the body's travel is the slide's.
        let velocity = moving * (1 - m)
        let speed = simd_length(velocity)
        // Timing eased over about a quarter of a second, so speeding up blends the gaits.
        // Up or down a slope the feet travel along the ground, further than across the map:
        // the gait is the one for that speed, its strides as long along the ground (shorter
        // across the map). (Measured across the map, a downhill stride on a steep slope
        // stretched to twice the leg's along the ground.)
        let along = cos(Swift.min(abs(groundPitch), Self.steepest))
        var target = Self.parameters(speed: speed / along)
        target.stride *= along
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
        let standing = (0..<4).map { standingSpot($0, frame: frame, ground: ground) }
        let restless = feet.enumerated().contains { l, f in
            !f.stance || simd_distance(SIMD2(f.planted.x, f.planted.y),
                                       { let n = frame.world(standing[l]); return SIMD2(n.x, n.y) }()) > 0.12
        }
        // Absorbing a landing on the spot: it stays on all fours till it's come back up.
        var holding = false
        if !moving, let a = absorbing, a.t < Self.absorbDown + 0.7 * a.back { holding = true }
        let rate = (moving || restless) && !holding ? timing.frequency : 0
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
            var target = landing.world(standing[l] + SIMD3(0, halfSweep, 0))
            target.z = ground(target.x, target.y)
            // Not up onto a ledge or down off one (the body hops those): drawn back to this
            // side of the first step in the ground (a rise or drop of over 15 cm in 5) on the
            // way from where it stands at rest.
            let home = frame.world(standing[l])
            let run = SIMD2(target.x - home.x, target.y - home.y)
            let n = Int((run * run).sum().squareRoot() / 0.05)
            if n > 0 {
                var prev = ground(home.x, home.y)
                for i in 1...n {
                    let q = SIMD2(home.x, home.y) + run * (Double(i) / Double(n))
                    let z = ground(q.x, q.y)
                    if abs(z - prev) > 0.15 {
                        let back = SIMD2(home.x, home.y) + run * (Double(i - 1) / Double(n))
                        target = SIMD3(back.x, back.y, ground(back.x, back.y))
                        break
                    }
                    prev = z
                }
            }
            var f = feet[l]
            func swingTo(_ s: Double, _ target: SIMD3<Double>) {
                let e = s * s * (3 - 2 * s)
                var c = f.planted + (target - f.planted) * e
                c.z = Swift.max(c.z, ground(c.x, c.y)) + clearance * sin(Double.pi * s)
                f.contact = c
                f.swing = s
            }
            func touchDown() {
                easePosture(l)
                var down = foothold(f.contact, frame: frame, ground: ground)
                down.z = ground(down.x, down.y)
                f.planted = down
                f.contact = down
                f.stance = true
                f.swing = 0
            }
            if holding {
                // Absorbing a landing: a foot in the air comes straight down where it is.
                if !f.stance {
                    let below = ground(f.contact.x, f.contact.y)
                    f.contact.z = below + (f.contact.z - below) * exp(-dt / 0.035)
                    if f.contact.z - below < 0.005 { touchDown(); f.early = nil }
                }
                feet[l] = f
                continue
            } else if let lifted = f.early {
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
            if f.stance, moving, -(frame.body(f.planted) - standing[l]).y > Self.lagLimit * Self.sweep[l] {
                f.stance = false
                f.early = p
                f.swing = 0
                easePosture(l)
            }
            feet[l] = f
        }
        if m > 0 { scrabble(m: m, dt: dt, frame: frame, standing: standing, ground: ground) }
        // Back from a leap or a fall, and absorbing the landing.
        airLift += (0 - airLift) * (1 - exp(-dt / 0.1))
        airPitch += (0 - airPitch) * (1 - exp(-dt / 0.1))
        headUp += (0 - headUp) * (1 - exp(-dt / 0.2))
        spread += (0 - spread) * (1 - exp(-dt / 0.2))
        var dip = 0.0
        if var a = absorbing {
            a.t += dt
            let down = Self.absorbDown
            dip = a.t < down ? smooth(a.t / down) : 1 - smooth((a.t - down) / a.back)
            dip *= -a.depth
            absorbing = a.t < down + a.back ? a : nil
        }
        // Absorbing, the legs fold further than they would stepping.
        fold = Self.foldedLeg + (Self.absorbFold - Self.foldedLeg) * Swift.min(-dip / 0.1, 1)

        // The body: lifted and tilted to the ground under where the feet stand at rest, eased,
        // with the gait's own bob and sway.
        // (Not over an edge there: a hand past the side of a box tipped the trunk down it.)
        let neutralGround = skeleton.neutralBall.map { n -> Double in
            let w = foothold(frame.world(n), frame: frame, ground: ground)
            return ground(w.x, w.y) - position.z
        }
        let hindY = (skeleton.neutralBall[0].y + skeleton.neutralBall[1].y) / 2
        let foreY = (skeleton.neutralBall[2].y + skeleton.neutralBall[3].y) / 2
        let width = skeleton.neutralBall[0].x - skeleton.neutralBall[1].x
        let newPitch = atan2((neutralGround[2] + neutralGround[3] - neutralGround[0] - neutralGround[1]) / 2, foreY - hindY)
        // Positive with the +x side (limbs 0 and 2) lower, as `rotY` turns it. (It had the sign
        // the other way: the trunk rolled against a cross slope, not with it.)
        let groundRoll = atan2((neutralGround[1] + neutralGround[3] - neutralGround[0] - neutralGround[2]) / 2, width)
        let b = 1 - exp(-dt / 0.15)
        lift += (neutralGround.reduce(0, +) / 4 - m * Self.slideFlatten - lift) * b
        let extra = airLift + dip
        // Most of the slope: the trunk lies along it, the legs a little nearer the vertical
        // than the ground's normal.
        groundPitch += (newPitch - groundPitch) * b
        // Sliding, flat against the slope.
        let share = { (a: Double) in Self.slopeShare(a) + (1 - Self.slopeShare(a)) * m }
        pitch += (share(newPitch) * newPitch - pitch) * b
        roll += (share(groundRoll) * groundRoll - roll) * b
        let gal = timing.gallop
        let cycle = 2 * Double.pi * phase
        let heave = (1 - gal) * -0.012 * cos(2 * cycle) + gal * 0.04 * sin(cycle - 2 * Double.pi * 0.6)
        let sway = gal * 5 * Double.pi / 180 * sin(cycle - 2 * Double.pi * 0.35)
        let flex = gal * 7 * Double.pi / 180 * sin(cycle - 2 * Double.pi * 0.1)

        // The trunk lowered to reach the feet: eased towards what all four would need standing
        // where they are or are coming down (a foot lifting off or landing doesn't jerk it),
        // and at once by whatever more the planted ones need (a planted foot mustn't slip).
        let wanted = pose(frame: frame, ground: ground, lift: lift + heave + extra, pitch: pitch + sway + airPitch, roll: roll,
                          flex: flex, drop: nil).drop
        // Eased as a lowering, a pitch and a roll (the roll slowly: feet landing in turn on
        // either side would rock the body from side to side).
        func basis(_ d: [Double]) -> SIMD3<Double> {
            SIMD3((d[0] + d[1] + d[2] + d[3]) / 4, (d[0] + d[1] - d[2] - d[3]) / 2, (d[0] + d[2] - d[1] - d[3]) / 2)
        }
        let from = basis(drop), to = basis(wanted)
        var eased = from
        for c in 0..<2 {
            eased[c] += (to[c] - from[c]) * (1 - exp(-dt / (to[c] > from[c] ? Self.dropEase.down : Self.dropEase.up)))
        }
        eased[2] += (to[2] - from[2]) * (1 - exp(-dt / Self.dropEase.roll))
        let held = [eased.x + eased.y / 2 + eased.z / 2, eased.x + eased.y / 2 - eased.z / 2,
                    eased.x - eased.y / 2 + eased.z / 2, eased.x - eased.y / 2 - eased.z / 2]
        let posed = pose(frame: frame, ground: ground, lift: lift + heave + extra, pitch: pitch + sway + airPitch, roll: roll,
                         flex: flex, drop: held, headUp: headUp)
        drop = posed.drop
        posture = posed.posture
        return posed
    }

    // ---- Falls and landings ----

    /// A foot's posture eased over this (s) after a take-off or landing.
    static let postureEase = 0.12
    /// How far the legs may fold absorbing a hard landing (share of the leg's length).
    static let absorbFold = 0.3

    static let reachDown = 0.12
    /// Falling, limbs spread this much wider and reaching down; the head lifted (rad).
    static let fallSpread = 1.3
    static let fallHead = 0.3
    /// A landing's absorbing dip: this deep and this much deeper per m/s it came down at
    /// (m), at most `deepestAbsorb`; reached in `absorbDown` s, back up over `absorbBack` s
    /// plus this per m/s.
    static let absorb = (least: 0.04, perSpeed: 0.025)
    static let deepestAbsorb = 0.28
    static let absorbDown = 0.1
    static let absorbBack = (least: 0.25, perSpeed: 0.05)

    func smooth(_ x: Double) -> Double {
        let t = Swift.min(Swift.max(x, 0), 1)
        return t * t * (3 - 2 * t)
    }

    /// Down: every hand and foot planted where it is (not past an edge from `frame`), and the landing absorbed as deep as it
    /// came down fast.
    mutating func land(ground: (Double, Double) -> Double, speed: Double, frame: Frame? = nil) {
        absorbing = (Swift.min(Self.absorb.least + Self.absorb.perSpeed * speed, Self.deepestAbsorb), 0,
                     Self.absorbBack.least + Self.absorbBack.perSpeed * speed)
        for l in 0..<4 {
            var f = feet[l]
            if !f.stance {
                let spot = frame.map { foothold(f.contact, frame: $0, ground: ground) } ?? f.contact
                f.planted = SIMD3(spot.x, spot.y, ground(spot.x, spot.y))
                f.contact = f.planted
                f.stance = true
            }
            // A foot whose turn it is to swing lifts from where it landed, coming down at its
            // next touchdown (as one lifted early does), rather than jumping to mid-swing.
            let p = limbPhase(l)
            f.early = p >= timing.duty[l] ? p : nil
            if f.early != nil { f.stance = false }
            f.swing = 0
            feet[l] = f
            easePosture(l)
        }
    }

    /// Falling: every limb spreads and reaches for the ground.
    mutating func airborne(dt: Double, frame: Frame, ground: (Double, Double) -> Double) -> Pose {
        let b = 1 - exp(-dt / 0.08)
        flail += dt
        absorbing = nil
        // The trunk level with the ground below, the head up.
        airLift += (0 - airLift) * (1 - exp(-dt / 0.06))
        let neutralGround = skeleton.neutralBall.map { n -> Double in
            let w = frame.world(n)
            return ground(w.x, w.y) - frame.position.z
        }
        let hindY = (skeleton.neutralBall[0].y + skeleton.neutralBall[1].y) / 2
        let foreY = (skeleton.neutralBall[2].y + skeleton.neutralBall[3].y) / 2
        let width = skeleton.neutralBall[0].x - skeleton.neutralBall[1].x
        let groundPitch = atan2((neutralGround[2] + neutralGround[3] - neutralGround[0] - neutralGround[1]) / 2, foreY - hindY)
        let groundRoll = atan2((neutralGround[1] + neutralGround[3] - neutralGround[0] - neutralGround[2]) / 2, width)
        let clampTilt = { (a: Double) in Swift.min(Swift.max(a, -0.6), 0.6) }
        pitch += (clampTilt(groundPitch) - pitch) * b
        roll += (clampTilt(groundRoll) - roll) * b
        airPitch += (0 - airPitch) * b
        headUp += (Self.fallHead - headUp) * b
        spread += (1 - spread) * (1 - exp(-dt / 0.15))
        lift += (0 - lift) * b

        let standing = (0..<4).map { standingSpot($0, frame: frame, ground: ground) }
        for l in 0..<4 {
            let hind = l < 2
            var f = feet[l]
            var spot = standing[l]
            f.stance = false
            spot.x *= 1 + (Self.fallSpread - 1) * spread
            spot.y += (hind ? -0.02 : 0.12) * spread + 0.03 * sin(2 * Double.pi * (3 * flail + Double(l) * 0.25)) * spread
            let up = -Self.reachDown * spread
            f.swing = Swift.min(f.swing + dt / 0.25, 0.55)
            var target = frame.world(spot)
            let below = ground(target.x, target.y)
            // Nose down, the hands lower and the feet higher.
            target.z = Swift.max(frame.position.z + up + sin(pitch + airPitch) * spot.y, below)
            // Carried with the body, eased from where it left the ground to where it reaches.
            let k = 1 - exp(-dt / 0.045)
            let carried = f.contact + airVelocity * dt
            var c = carried + (target - carried) * k
            // Not into a ledge's face: below its top it rises where it is till it's over it.
            if c.z < ground(c.x, c.y) - 0.02 { c.x = f.contact.x; c.y = f.contact.y }
            c.z = Swift.max(c.z, ground(c.x, c.y))
            f.contact = c
            f.planted = c
            feet[l] = f
        }

        let wanted = pose(frame: frame, ground: ground, lift: lift + airLift, pitch: pitch + airPitch, roll: roll, flex: 0,
                          drop: nil, airborne: true).drop
        func basis(_ d: [Double]) -> SIMD3<Double> {
            SIMD3((d[0] + d[1] + d[2] + d[3]) / 4, (d[0] + d[1] - d[2] - d[3]) / 2, (d[0] + d[2] - d[1] - d[3]) / 2)
        }
        let from = basis(drop), to = basis(wanted)
        var eased = from
        for c in 0..<3 { eased[c] += (to[c] - from[c]) * (1 - exp(-dt / 0.08)) }
        let held = [eased.x + eased.y / 2 + eased.z / 2, eased.x + eased.y / 2 - eased.z / 2,
                    eased.x - eased.y / 2 + eased.z / 2, eased.x - eased.y / 2 - eased.z / 2]
        let posed = pose(frame: frame, ground: ground, lift: lift + airLift, pitch: pitch + airPitch, roll: roll, flex: 0,
                         drop: held, headUp: headUp, airborne: true)
        drop = posed.drop
        posture = posed.posture
        return posed
    }

    /// Where limb `l`'s foot stands at rest (body frame, on the ground): along the leg's
    /// modelled line from the hip (shoulder), turned with the trunk's pitch and roll. On a
    /// slope that's up it from straight below, the legs square to the trunk: placed straight
    /// below, the uphill feet came up past their hips and the downhill ones out of reach.
    func standingSpot(_ l: Int, frame: Frame, ground: (Double, Double) -> Double) -> SIMD3<Double> {
        let s = skeleton, limb = s.limbs[l]
        let centre = SIMD3<Double>(0, 0, 0.85)
        let turn = Self.rotX(pitch) * Self.rotY(roll)
        let hip = centre + turn * (s.pivots[limb.upper] - centre) + SIMD3(0, 0, lift)
        let line = turn * (s.neutralBall[l] - s.pivots[limb.upper])
        guard line.z < -0.1 else { return s.neutralBall[l] }
        var t = 1.0
        for _ in 0..<8 {
            let w = frame.world(hip + line * t)
            // (Past an edge, as if the level it's on went on.)
            let below = onLevel(w, frame: frame, ground: ground) ? ground(w.x, w.y) - frame.position.z : 0
            t = 0.5 * t + 0.5 * Swift.min(Swift.max((below - hip.z) / line.z, 0.3), 2)
        }
        let spot = frame.body(foothold(frame.world(hip + line * t), frame: frame, ground: ground))
        return SIMD3(spot.x, spot.y, 0)
    }

    /// Whether the ground at `w` goes on from under the body: not over an edge higher than a
    /// step (a box's side, a ledge), or than `step`, between.
    func onLevel(_ w: SIMD3<Double>, frame: Frame, ground: (Double, Double) -> Double,
                 step: Double = Gait.highestStep) -> Bool {
        let from = SIMD2(frame.position.x, frame.position.y), way = SIMD2(w.x, w.y) - from
        guard abs(ground(w.x, w.y) - frame.position.z) > step else { return true }
        let n = Swift.max(Int((way * way).sum().squareRoot() / 0.05), 1)
        var last = frame.position.z, run = 0.0
        for i in 1...n {
            let q = from + way * (Double(i) / Double(n)), z = ground(q.x, q.y)
            let jump = z - last
            run = abs(jump) > Self.ledge ? run + jump : 0
            if abs(run) > step { return false }
            last = z
        }
        return true
    }

    /// A rise or drop of this in 5 cm is an edge, not a slope (m).
    static let ledge = 0.15
    /// How far inside an edge a foot is set down (m).
    static let edgeMargin = 0.06

    /// Where a foot meant for `w` goes: there, or, if that's over an edge from the body, the
    /// nearest place on this side of it.
    func foothold(_ w: SIMD3<Double>, frame: Frame, ground: (Double, Double) -> Double) -> SIMD3<Double> {
        if onLevel(w, frame: frame, ground: ground) { return w }
        // On the top the body's on, not a step down onto something beside it.
        func level(_ q: SIMD3<Double>) -> Bool {
            abs(ground(q.x, q.y) - frame.position.z) <= Self.highestStep
                && onLevel(q, frame: frame, ground: ground, step: Self.ledge)
        }
        for ring in 1...16 {
            let far = Double(ring) * 0.04
            var best: SIMD3<Double>?, nearest = Double.infinity
            for k in 0..<24 {
                let a = Double(k) * Double.pi / 12, d = SIMD3(sin(a), cos(a), 0)
                let q = w + d * far
                guard level(q) else { continue }
                // Back to where the edge is, then in from it.
                var out = far - 0.04, on = far
                for _ in 0..<5 {
                    let mid = (out + on) / 2
                    if level(w + d * mid) { on = mid } else { out = mid }
                }
                if on < nearest { nearest = on; best = w + d * (on + Self.edgeMargin) }
            }
            if let best, level(best) { return best }
        }
        return w
    }

    // ---- Sliding ----

    /// Blending into and out of a slide (s).
    static let slideBlend = (into: 0.2, out: 0.4)
    /// Sliding: the body this much lower (m), its limbs this much wider and reaching up and
    /// down the slope, scrabbling (`scrabbleRate` strokes a second, ±`scrabbleReach` m).
    static let slideFlatten = 0.12
    static let slideSplay = 1.35
    static let scrabbleRate = 3.0
    static let scrabbleReach = 0.11

    /// Hands and feet splayed and scrabbling at the slope as it slides: each in turn reaches
    /// up it (lifted) and pulls down it on the ground, dragging with the body rather than
    /// planted. Blended by `m` with where the gait put them; a foot on the ground stays
    /// where it is when the slide ends (it catches there) and the gait walks on from it.
    mutating func scrabble(m: Double, dt: Double, frame: Frame, standing: [SIMD3<Double>], ground: (Double, Double) -> Double) {
        scrabblePhase = (scrabblePhase + Self.scrabbleRate * dt).truncatingRemainder(dividingBy: 1)
        // Left hind, right fore, right hind, left fore: a diagonal sequence.
        let offsets = [0.0, 0.5, 0.75, 0.25]
        for l in 0..<4 {
            let q = (scrabblePhase + offsets[l]).truncatingRemainder(dividingBy: 1)
            let pulling = q < 0.5
            // Along the body: up the slope (+y) at the start of a pull, down at its end.
            let along = pulling ? cos(Double.pi * q / 0.5) : -cos(Double.pi * (q - 0.5) / 0.5)
            let reach = (l < 2 ? -0.05 : 0.1)
            var spot = standing[l]
            spot.x *= Self.slideSplay
            spot.y += reach + Self.scrabbleReach * along
            var w = frame.world(spot)
            w.z = ground(w.x, w.y) + (pulling ? 0 : 0.05 * sin(Double.pi * (q - 0.5) / 0.5))
            var f = feet[l]
            f.contact = f.contact + (w - f.contact) * m
            f.scrabble = q
            // The gait goes on from where the foot is now (lifting off from it, or planted on
            // it): blending out, it catches itself there.
            f.planted = SIMD3(f.contact.x, f.contact.y, ground(f.contact.x, f.contact.y))
            feet[l] = f
        }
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
    /// About z (up): to the left for positive angles.
    static func rotZ(_ a: Double) -> simd_double3x3 {
        simd_double3x3(columns: (SIMD3(cos(a), sin(a), 0), SIMD3(-sin(a), cos(a), 0), SIMD3(0, 0, 1)))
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
    /// The smallest rotation taking unit vector `a` to unit vector `b`.
    static func shortestTurn(from a: SIMD3<Double>, to b: SIMD3<Double>) -> simd_double3x3 {
        let axis = simd_cross(a, b), c = simd_dot(a, b)
        guard simd_length(axis) > 1e-9 else { return c > 0 ? matrix_identity_double3x3 : rotation(axis: SIMD3(1, 0, 0), angle: .pi) }
        return rotation(axis: simd_normalize(axis), angle: atan2(simd_length(axis), c))
    }

    static func tilt(to n: SIMD3<Double>) -> simd_double3x3 {
        let z = SIMD3<Double>(0, 0, 1)
        let axis = simd_cross(z, n)
        let s = simd_length(axis)
        guard s > 1e-9 else { return matrix_identity_double3x3 }
        return rotation(axis: axis / s, angle: atan2(s, simd_dot(z, n)))
    }

    /// Where a foot's arch and heel are behind its ball, and how wide its sole is (m).
    static let sole = (arch: 0.09, heel: 0.18, width: 0.10)

    /// The way up from a foot's sole (world), its ball on the ground at `c`: as steep as it can
    /// lie with neither heel nor arch in the ground. Nil over an edge.
    func soleTilt(at c: SIMD3<Double>, frame: Frame, ground: (Double, Double) -> Double) -> SIMD3<Double>? {
        let f = frame.forward, r = frame.right, here = ground(c.x, c.y)
        func height(_ back: Double, _ side: Double) -> Double {
            ground(c.x - f.x * back + r.x * side, c.y - f.y * back + r.y * side)
        }
        let arch = height(Self.sole.arch, 0), heel = height(Self.sole.heel, 0)
        let left = height(Self.sole.arch, -Self.sole.width / 2), right = height(Self.sole.arch, Self.sole.width / 2)
        guard abs(here - arch) < 2 * Self.sole.arch, abs(arch - heel) < 2 * Self.sole.arch,
              abs(right - left) < 2 * Self.sole.width else { return nil }
        let along = Swift.min((here - arch) / Self.sole.arch, (here - heel) / Self.sole.heel)
        let across = (right - left) / Self.sole.width
        return SIMD3(0, 0, 1) - f * along - r * across
    }

    func pose(frame: Frame, ground: (Double, Double) -> Double, lift: Double, pitch: Double, roll: Double,
              flex: Double, drop held: [Double]?, headUp: Double = 0, airborne: Bool = false, fitReach: Bool = true,
              climbing: ClimbPose? = nil) -> Pose {
        let s = skeleton
        var parts = Array(repeating: matrix_identity_double4x4, count: s.names.count)
        var set = Array(repeating: false, count: s.names.count)
        func put(_ i: Int, _ m: simd_double4x4) { parts[i] = m; set[i] = true }

        // Trunk: lifted, crouched (more at the shoulders) and tilted about the middle of the body.
        let centre = SIMD3<Double>(0, 0, 0.85)
        let crouchPitch = atan2(Self.crouchFore - Self.crouchHind, s.pivots[s.chest].y - s.pivots[s.pelvis].y)
        let crouch = (Self.crouchFore + Self.crouchHind) / 2
        var root = Self.rigid(Self.rotZ(climbing?.yaw ?? 0) * Self.rotX(pitch - crouchPitch) * Self.rotY(roll), from: centre,
                              to: centre + SIMD3(climbing?.sway ?? 0, 0, lift - crouch))

        // Each foot (hand) laid on the ground or swinging, before the leg is bent to it: how
        // its digits and itself turn, and where that puts its ankle (wrist).
        var postures = Array(repeating: SIMD2<Double>(0, 0), count: 4)
        let ends = s.limbs.enumerated().map { l, limb -> (simd_double3x3, simd_double3x3, SIMD3<Double>, SIMD3<Double>,
                                                           simd_double4x4, SIMD3<Double>, simd_double4x4, SIMD3<Double>) in
            let foot = feet[l]
            let p = limbPhase(l), duty = timing.duty[l]
            let hind = l < 2
            // The ground's slope under the foot, in the body frame.
            let c = foot.contact
            let e = 0.08
            // At a step's edge (a ledge's lip) the slope either side, the gentler: across the
            // edge itself it would tip the foot on end.
            func slope(_ ahead: Double, _ here: Double, _ behind: Double) -> Double {
                let centred = (ahead - behind) / (2 * e)
                if abs(centred) < 2 { return centred }
                let a = (ahead - here) / e, b = (here - behind) / e
                return abs(a) < abs(b) ? a : b
            }
            let here = ground(c.x, c.y)
            let gx = slope(ground(c.x + e, c.y), here, ground(c.x - e, c.y))
            let gy = slope(ground(c.x, c.y + e), here, ground(c.x, c.y - e))
            var rise = SIMD3(-gx, -gy, 1)
            // A foot's sole reaches back from its ball: it lies on the ground under its heel and
            // its arch too, level across them (unless it's over an edge there).
            if hind, let sole = soleTilt(at: c, frame: frame, ground: ground) { rise = sole }
            // (In the air a foot isn't laid to the ground: a ledge's edge under it would twist it.)
            let normal = airborne && !foot.stance ? SIMD3<Double>(0, 0, 1)
                : simd_normalize(frame.bodyDirection(simd_normalize(rise)))
            // Heel (palm) lift: late in stance it peels up about the ball; in swing it starts
            // lifted and flattens out, the toes (fingers) curled.
            let lift = (hind ? 32.0 : 26.0) * Double.pi / 180 * (1 + 0.4 * timing.gallop)
            let base = climbing.map { Self.rotX($0.ends[l].x) } ?? Self.tilt(to: normal)
            // The heel's lift and the digits' (curl = heel: flat on the ground), on the ground
            // `through` its stance, or in the air `sw` through its swing.
            func posture(stance: Bool, through: Double, sw: Double) -> (heel: Double, curl: Double) {
                if stance {
                    let x = Swift.min(Swift.max((through - 0.55) / 0.45, 0), 1)
                    let heel = lift * x * x * (3 - 2 * x)
                    return (heel, heel)
                }
                let heel = lift * pow(1 - sw, 1.6) - 6 * Double.pi / 180 * sin(Double.pi * sw)
                // The toes (fingers) leave the ground flat, as they stood at lift-off, then
                // curl; they don't take the heel's turn at once.
                let unflat = Swift.min(sw / 0.3, 1)
                return (heel, heel * (1 - unflat * unflat * (3 - 2 * unflat))
                    + 30 * Double.pi / 180 * sin(Double.pi * Swift.min(sw * 1.3, 1)))
            }
            var (heel, curl) = posture(stance: foot.stance, through: p / duty, sw: foot.swing)
            // Eased from its posture at a take-off or landing.
            if postureLeft[l] > 0 {
                let k = postureLeft[l] * postureLeft[l] * (3 - 2 * postureLeft[l])
                heel += (postureFrom[l].x - heel) * k
                curl += (postureFrom[l].y - curl) * k
            }
            // Scrabbling (sliding), blended in.
            if let q = foot.scrabble, slideMix > 0 {
                let k = slideMix * slideMix * (3 - 2 * slideMix)
                let other = posture(stance: q < 0.5, through: q / 0.5, sw: (q - 0.5) / 0.5)
                heel += (other.heel - heel) * k
                curl += (other.curl - curl) * k
            }
            if let climbing {
                heel = climbing.ends[l].y
                curl = climbing.ends[l].z
            }
            let lateral = base * SIMD3<Double>(1, 0, 0)
            let digitsTurn = Self.rotation(axis: lateral, angle: -heel + curl) * base
            let endTurn = Self.rotation(axis: lateral, angle: -heel) * base
            // Digits: their contact point (under the ball at rest) on the foot's contact.
            let restContact = s.neutralBall[l]
            let contactBody = frame.body(c)
            let digits = Self.rigid(digitsTurn, from: restContact, to: contactBody)
            let ballJoint = Self.apply(digits, s.pivots[limb.digits])
            let end = Self.rigid(endTurn, from: s.pivots[limb.digits], to: ballJoint)
            let ankle = Self.apply(end, s.pivots[limb.end])
            postures[l] = SIMD2(heel, curl)
            return (digitsTurn, endTurn, restContact, contactBody, digits, ballJoint, end, ankle)
        }

        // Keep each limb within reach of its foot: lower the body at the hips or shoulders, the
        // left or right, if a planted foot is further than the leg reaches (a long stride on a
        // slope, a downhill foot across one). Lowered as a tilt, not straight down: lowering
        // the whole body for a downhill foot would fold the uphill leg up against its hip.
        var applied = [0.0, 0.0, 0.0, 0.0]
        let span = s.pivots[s.chest].y - s.pivots[s.pelvis].y
        let width = s.pivots[s.limbs[0].upper].x - s.pivots[s.limbs[1].upper].x
        func lower(_ drop: [Double]) {
            let hind = (drop[0] + drop[1]) / 2, fore = (drop[2] + drop[3]) / 2
            let left = (drop[0] + drop[2]) / 2, right = (drop[1] + drop[3]) / 2
            let extra = Self.rigid(Self.rotX(atan2(hind - fore, span)) * Self.rotY(atan2(left - right, width)), from: centre,
                                   to: centre - SIMD3(0, 0, drop.reduce(0, +) / 4))
            root = extra * root
        }
        // The spine's flex (galloping) carries the shoulders with the chest.
        let spine = Self.rigid(Self.rotX(-flex * 0.5), from: s.pivots[s.abdomen], to: s.pivots[s.abdomen])
            * Self.rigid(Self.rotX(-flex * 0.5), from: s.pivots[s.chest], to: s.pivots[s.chest])
        // From where it was held (eased since last frame) as little more as the planted feet
        // need to reach; or, to ease towards (`drop: nil`), from level as the feet would have
        // it, planted or coming down, and raised wherever a foot (an uphill one) would fold its
        // leg up against the hip (where the knee's bend is ill-defined and flips).
        if let held {
            lower(held)
            applied = held
        }
        for _ in 0..<(fitReach ? 4 : 0) {
            var drop = [0.0, 0.0, 0.0, 0.0]
            for (l, limb) in s.limbs.enumerated() {
                let joint = Self.apply(l < 2 ? root : root * spine, s.pivots[limb.upper])
                let a = simd_distance(s.pivots[limb.upper], s.pivots[limb.lower]), b = simd_distance(s.pivots[limb.lower], s.pivots[limb.end])
                let reach = 0.985 * (a + b), folded = fold * (a + b)
                var d = ends[l].7 - joint
                let horizontal = simd_length(SIMD2(d.x, d.y))
                if held == nil, horizontal < folded, d.z > -(folded * folded - horizontal * horizontal).squareRoot() {
                    drop[l] = Swift.max(-d.z - (folded * folded - horizontal * horizontal).squareRoot(), -Self.highestRaise - applied[l])
                    continue
                }
                // Planted feet hold the body down; a swinging one is drawn in towards the hip,
                // but late in its swing what it'll need on landing is looked ahead to.
                guard feet[l].stance || (held == nil && feet[l].swing > 0.6) else { continue }
                if !feet[l].stance { d.z += ground(feet[l].contact.x, feet[l].contact.y) - feet[l].contact.z }
                if simd_length(d) > reach, horizontal < reach {
                    drop[l] = Swift.min(-d.z - (reach * reach - horizontal * horizontal).squareRoot(), Self.deepestDrop - applied[l])
                }
            }
            if drop.allSatisfy({ abs($0) <= 1e-4 }) { break }
            drop = drop.map { abs($0) > 1e-4 ? $0 + 0.002 * ($0 > 0 ? 1 : -1) : 0 }
            for l in 0..<4 { applied[l] += drop[l] }
            lower(drop)
        }

        put(s.pelvis, root)
        let abdomen = root * Self.rigid(Self.rotX(-flex * 0.5), from: s.pivots[s.abdomen], to: s.pivots[s.abdomen])
        put(s.abdomen, abdomen)
        let chest = abdomen * Self.rigid(Self.rotX(-flex * 0.5), from: s.pivots[s.chest], to: s.pivots[s.chest])
        put(s.chest, chest)
        // The head held level: the neck and head take back most of the chest's pitch.
        let chestPitch = atan2(Self.rotation(chest).columns.1.z, Self.rotation(chest).columns.1.y)
        let look = Self.rotZ((climbing?.headYaw ?? 0) / 2)
        let neck = chest * Self.rigid(look * Self.rotX(-0.45 * chestPitch + 0.5 * headUp), from: s.pivots[s.neck], to: s.pivots[s.neck])
        put(s.neck, neck)
        put(s.head, neck * Self.rigid(look * Self.rotX(-0.45 * chestPitch + 0.5 * headUp), from: s.pivots[s.head], to: s.pivots[s.head]))

        // Limbs.
        var ball = Array(repeating: SIMD3<Double>.zero, count: 4)
        var bends = ball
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
            // The knee (elbow) bends the way it does at rest, carried round by the shortest turn
            // that takes the modelled hip-ankle line to the posed one, a hip swinging without
            // twisting. (Aiming it at a pole, or keeping the modelled plane, flipped it from side
            // to side whenever the foot came round in line with the pole or the plane's normal:
            // a far-forward foot up a steep slope, an uphill foot drawn in beside the hip across one.)
            let restLine = Self.rotation(girdle) * simd_normalize(j2 - j0)
            let restBend = Self.rotation(girdle) * (j1 - j0 - (j2 - j0) * (simd_dot(j1 - j0, j2 - j0) / simd_length_squared(j2 - j0)))
            var side = Self.shortestTurn(from: restLine, to: dir) * restBend
            side -= dir * simd_dot(side, dir)
            if simd_length(side) < 1e-6 { side = Self.rotation(girdle) * SIMD3(0, hind ? 1 : -1, 0) }
            side = simd_normalize(side)
            if let climbing { side = Self.climbBend(l, side, along: dir, climbing, outward: restContact.x < 0 ? -1 : 1) }
            bends[l] = side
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
        // Anything else (the fingers and toes, till Digits bends them) rides on its parent.
        for i in s.names.indices where !set[i] {
            var p = s.parents[i]
            while let q = p, !set[q] { p = s.parents[q] }
            if let q = p { parts[i] = parts[q] }
        }
        let contact = feet.map { f in slideMix > 0.5 ? (f.scrabble ?? 0) < 0.5 : f.stance }
        let swing = feet.map { f in slideMix > 0.5 ? Swift.max((f.scrabble ?? 0) * 2 - 1, 0) : f.stance ? 0 : f.swing }
        return Pose(parts: parts, contact: contact, ball: ball, swing: swing, drop: applied, posture: postures, bend: bends)
    }
}
