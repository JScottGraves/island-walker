import Foundation

/// Climbing a structure's collider (a crate, a stack of them, a shipping container) taller
/// than a hop and up to `Body.highestClimb`: walking into its side, the body gathers itself,
/// springs up the face and catches the top edge one hand after the other, walks its hind feet
/// up the face as it pulls, rolls its chest over the edge and steps up onto the top, walking on
/// (research/climbing-motion.md).
///
/// The body's path (`centre(at:)`, its trunk's middle) and the trunk's pitch (`pitch(at:)`)
/// are keyed at the gather, the catch, the pull and the mantle and eased between (a monotone
/// cubic, so nothing overshoots). It carries the speed it came at into the climb and leaves it
/// walking (`exitSpeed`). The gait places the hands and feet along it (`Gait`).
public struct Climb: Sendable {
    /// The feet's centre where it starts and where it stands on the top at the end.
    public let from: SIMD3<Double>
    public let to: SIMD3<Double>
    /// The point of the face on the body's line (xy) and the unit vector into the collider,
    /// square to that face.
    public let face: SIMD2<Double>
    public let inward: SIMD2<Double>
    /// Along the face (unit, the body's right as it faces the collider).
    public var along: SIMD2<Double> { SIMD2(inward.y, -inward.x) }
    /// The collider's top (m).
    public let top: Double
    /// How far in from the face the wall the hind feet walk up is (m): 0 for a box's own side,
    /// more under a roof's overhang (the face is the eaves' edge, the wall behind it).
    public let footing: Double
    /// The top's height every `surfaceStep` in from the edge (a roof falls away in steps);
    /// empty for a level one.
    let surface: [Double]
    /// The colliders whose tops the hands and feet come down on.
    let tops: [ColliderBox]
    static let surfaceStep = 0.1
    /// How long the whole climb takes (s) and how far into it (s).
    public let duration: Double
    public internal(set) var elapsed = 0.0

    /// How far through it (0…1).
    public var progress: Double { Swift.min(Swift.max(elapsed / duration, 0), 1) }
    /// Which way it faces: square to the face.
    public var heading: Double {
        let h = atan2(inward.x, inward.y)
        return h < 0 ? h + 2 * .pi : h
    }
    /// The height climbed (m).
    public var rise: Double { top - from.z }
    /// How far its landing is in from the face (m).
    var landing: Double { ((SIMD2(to.x, to.y) - face) * inward).sum() }

    /// The trunk's middle over the feet's centre (the pose turns the trunk about it).
    public static let middle = 0.85
    /// Hanging from a high edge, the trunk's middle this far below it (m): the arms nearly
    /// straight, the shoulders 0.3 m above the middle at the reach's pitch.
    public static let reachBelow = 0.92
    /// Climb time: this, and this more a metre climbed (s).
    public static let time = (least: 0.75, perMetre: 0.5)
    /// Reared up at the catch: the trunk pitched this far (rad) for a 1 m climb, up to
    /// `steepestPitch` for a 2.6 m one.
    public static let leastPitch = 48 * Double.pi / 180
    public static let steepestPitch = 72 * Double.pi / 180
    /// It comes off the climb walking on at this speed (m/s).
    public static let exitSpeed = 0.9

    /// The keys: progress, the middle's distance out from the face (m, positive outside),
    /// its height (m) and the trunk's pitch (rad, nose up).
    let keys: [(s: Double, out: Double, z: Double, pitch: Double)]
    /// How fast `out` changes at the start and end (m per unit of progress).
    let slopes: (start: Double, end: Double)
    /// How far between a 1 m climb (0) and a 2.6 m one (1).
    let tallness: Double

    /// `speed`: how fast it was closing on the face (m/s).
    public init(from: SIMD3<Double>, to: SIMD3<Double>, face: SIMD2<Double>, inward: SIMD2<Double>, top: Double,
                footing: Double = 0, speed: Double = 0, surface: [Double] = [], tops: [ColliderBox] = []) {
        self.from = from
        self.to = to
        self.face = face
        self.inward = inward
        self.top = top
        self.footing = footing
        self.surface = surface
        self.tops = tops
        let rise = top - from.z
        duration = Self.time.least + Self.time.perMetre * rise
        slopes = (-Swift.max(speed, 0) * duration, -Self.exitSpeed * duration)
        let out0 = ((face - SIMD2(from.x, from.y)) * inward).sum()
        let outEnd = -((SIMD2(to.x, to.y) - face) * inward).sum()
        let h = Swift.min(Swift.max((rise - 1) / 1.6, 0), 1)
        tallness = h
        func mix(_ low: Double, _ high: Double) -> Double { low + (high - low) * h }
        let reach = mix(Self.leastPitch, Self.steepestPitch)
        let degree = Double.pi / 180
        let m = Self.middle, stood = from.z + m
        // Hanging: `reachBelow` under a high edge; at a low one barely above standing.
        let hang = Swift.max(stood + 0.12, top - Self.reachBelow)
        let caught = hang + mix(0.10, 0.03), pulled = Swift.max(top - 0.42 * h, caught)
        keys = [
            // Walking up to the face.
            (0, out0, stood, 0),
            // Gathered to spring (the gait lowers the hips; `gather`).
            (0.10, Swift.min(0.60, out0), stood, mix(14, 10) * degree),
            // Sprung, the hands catching the edge.
            (0.27, Swift.min(mix(0.42, 0.38), out0), hang, reach),
            // Hanging a moment, the first foot finding the face.
            (0.36, Swift.min(mix(0.38, 0.36), out0), caught, reach + 2 * degree),
            // Pushed up off it, pulling.
            (0.50, Swift.min(0.34, out0), pulled, reach - mix(8, 0) * degree),
            // The chest over the edge, the arms pressing down on it.
            (0.66, Swift.min(0.29, out0), top + mix(0.28, 0.12), mix(36, 54) * degree),
            // Rolling over it, the hips coming up.
            (0.82, -0.1, top + 0.60, 30 * degree),
            // Walking on the top.
            (1, outEnd, to.z + m, 0),
        ]
    }

    /// How far the hips and shoulders sink as it gathers itself to spring (m, down): the gait's
    /// (the body's own path never dips under the ground).
    func gather(at s: Double) -> Double {
        let deep = 0.1 * (0.6 + 0.4 * tallness)
        return Self.monotone([(0, 0), (0.10, deep), (0.24, 0)], s)
    }

    /// The trunk's middle (world) at `s` (0…1).
    public func centre(at s: Double) -> SIMD3<Double> {
        let out = self.out(at: s)
        let z = Self.monotone(keys.map { ($0.s, $0.z) }, s)
        let xy = face - inward * out
        return SIMD3(xy.x, xy.y, z)
    }

    /// The trunk's middle's distance out from the face (m) at `s`.
    func out(at s: Double) -> Double { Self.monotone(keys.map { ($0.s, $0.out) }, s, slopes: slopes) }

    /// The trunk's pitch (rad, nose up) at `s`.
    public func pitch(at s: Double) -> Double { Self.monotone(keys.map { ($0.s, $0.pitch) }, s) }

    /// The feet's centre at `s`: the middle less its height over them.
    public func position(at s: Double) -> SIMD3<Double> {
        s >= 1 ? to : centre(at: s) - SIMD3(0, 0, Self.middle)
    }

    /// The top's height this far in from the edge (m).
    func surface(in d: Double) -> Double {
        guard !surface.isEmpty else { return top }
        return surface[Swift.min(Swift.max(Int((d / Self.surfaceStep).rounded()), 0), surface.count - 1)]
    }

    /// How far under the box's top a hand or foot put down at `p` (climb frame) comes to rest.
    func sunk(_ p: SIMD3<Double>) -> Double {
        let w = world(p)
        return tops.filter { abs($0.top - p.z) < 0.02 && $0.contains(w.x, w.y) }.map { $0.sunk(w.x, w.y) }.min() ?? 0
    }

    /// The climb's own frame: x along the face from the body's line, y into the collider from
    /// the face, z up (world).
    func local(_ w: SIMD3<Double>) -> SIMD3<Double> {
        let d = SIMD2(w.x, w.y) - face
        return SIMD3((d * along).sum(), (d * inward).sum(), w.z)
    }
    func world(_ p: SIMD3<Double>) -> SIMD3<Double> {
        let xy = face + along * p.x + inward * p.y
        return SIMD3(xy.x, xy.y, p.z)
    }

    /// A monotone cubic (Fritsch–Carlson) through `points` (x ascending) at `x`, held at the
    /// ends; `slopes` there as near those given as stays monotone.
    static func monotone(_ points: [(Double, Double)], _ x: Double, slopes: (start: Double, end: Double) = (0, 0)) -> Double {
        let n = points.count
        guard x > points[0].0 else { return points[0].1 }
        guard x < points[n - 1].0 else { return points[n - 1].1 }
        var d = [Double](repeating: 0, count: n - 1)
        for i in 0..<(n - 1) { d[i] = (points[i + 1].1 - points[i].1) / (points[i + 1].0 - points[i].0) }
        var m = [Double](repeating: 0, count: n)
        if slopes.start * d[0] > 0 { m[0] = slopes.start }
        if slopes.end * d[n - 2] > 0 { m[n - 1] = slopes.end }
        for i in 1..<(n - 1) { m[i] = d[i - 1] * d[i] <= 0 ? 0 : (d[i - 1] + d[i]) / 2 }
        for i in 0..<(n - 1) where d[i] == 0 { m[i] = 0; m[i + 1] = 0 }
        for i in 0..<(n - 1) where d[i] != 0 {
            let a = m[i] / d[i], b = m[i + 1] / d[i]
            let r = a * a + b * b
            if r > 9 {
                let t = 3 / r.squareRoot()
                m[i] = t * a * d[i]
                m[i + 1] = t * b * d[i]
            }
        }
        var k = 0
        while x > points[k + 1].0 { k += 1 }
        let h = points[k + 1].0 - points[k].0, t = (x - points[k].0) / h
        let t2 = t * t, t3 = t2 * t
        return (2 * t3 - 3 * t2 + 1) * points[k].1 + (t3 - 2 * t2 + t) * h * m[k]
            + (-2 * t3 + 3 * t2) * points[k + 1].1 + (t3 - t2) * h * m[k + 1]
    }
}

extension Body {
    /// How far into a climb from the face its landing on the top is (m): the footprint's back
    /// end then just clear of the edge.
    static let climbLanding = 0.65
    /// It climbs a face it comes at within this of square-on (rad) and within this of its front
    /// (m); stood on another box's top, across a gap up to `climbAcross` from its front (the
    /// edge stops it a little short of a box beside it).
    static let climbAngle = 50 * Double.pi / 180
    static let climbReach = 0.12
    static let climbAcross = 0.4
    /// A roof's eaves (a collider clear of the ground) are climbed over the wall under them, if
    /// the wall's face is at most this far in from theirs (m).
    static let deepestEaves = 0.6
    /// How far inside the top's edges the footprint's circles' centres must be to stand on it (m).
    static let climbFooting = 0.2

    /// A climb up the side of a collider it is pushing into along `d`: one 1–3 m above its
    /// feet, met square-on enough within `climbReach` of its front (`climbAcross` stood on a
    /// box), whose top has room for the body where it would land. The collider reaches down to
    /// the feet, or it is a roof clear of the ground over a wall (the eaves: the hands grab
    /// their edge, the hind feet walk up the wall under them). The nearest such; nil if none.
    func climbStart(direction d: SIMD2<Double>, world: WalkerWorld) -> Climb? {
        let p = SIMD2(position.x, position.y), z = position.z
        let front = frontExtent(d)
        let onBox = world.boxes.contains { $0.contains(p.x, p.y) && abs($0.top - z) < 0.02 }
        let reach = onBox ? Body.climbAcross : Body.climbReach
        // Where the ray along d enters a box (from the centre), through which of its sides; nil
        // if it misses.
        func entry(_ b: ColliderBox) -> (t: Double, side: Int, dl: SIMD2<Double>)? {
            let q = b.local(p)
            let dl = SIMD2((d * b.axis).sum(), d.x * b.axis.y - d.y * b.axis.x)
            var enter = -Double.infinity, leave = Double.infinity, side = -1
            for i in 0..<2 {
                if abs(dl[i]) < 1e-9 {
                    if abs(q[i]) >= b.half[i] { return nil }
                    continue
                }
                let t1 = (-b.half[i] - q[i]) / dl[i], t2 = (b.half[i] - q[i]) / dl[i]
                if Swift.min(t1, t2) > enter { enter = Swift.min(t1, t2); side = i }
                leave = Swift.min(leave, Swift.max(t1, t2))
            }
            return side >= 0 && enter <= leave ? (enter, side, dl) : nil
        }
        var best: (t: Double, climb: Climb)?
        for b in world.boxes where !b.wall {
            let rise = b.top - z
            guard rise > Body.highestHop + 1e-6, rise <= Body.highestClimb + 1e-6, let (enter, side, dl) = entry(b) else { continue }
            // Down to the feet, or eaves: the wall it walks up the nearest collider under them
            // that blocks the body, its face at most `deepestEaves` in.
            var footing = 0.0
            if b.bottom > z + Body.highestStep {
                let walls = world.boxes.compactMap { w -> Double? in
                    guard w != b, !w.wall, world.blocks(w, feet: z), w.top >= b.bottom - 0.5, w.top < b.top,
                          let e = entry(w), e.t >= enter - 1e-6, e.t - enter <= Body.deepestEaves else { return nil }
                    return e.t - enter
                }
                guard let wall = walls.min() else { continue }
                footing = wall
            }
            // Its front up to the face (or under the eaves to the wall).
            guard enter + footing >= -0.05, enter + footing <= front + reach else { continue }
            // Into the box square to that side (world).
            var n = SIMD2<Double>(0, 0)
            n[side] = dl[side] > 0 ? 1 : -1
            let inward = b.axis * n.x + SIMD2(b.axis.y, -b.axis.x) * n.y
            guard (d * inward).sum() >= cos(Body.climbAngle) else { continue }
            // The face's point on the body's line, far enough from the side's ends for both hands.
            // The side it enters is the near one: −n in the box's frame.
            let out = ((b.world(SIMD2(-n.x * b.half.x, -n.y * b.half.y)) - p) * inward).sum()
            let face = p + inward * out
            let other = 1 - side
            guard abs(b.local(face)[other]) <= b.half[other] - 0.25 else { continue }
            // Eaves are a roof's edge with the sky in front of them: not where one strip of a
            // roof meets the next over a room (inside the pilot shack, under its roof).
            if b.bottom > z + Body.highestStep {
                let before = face - inward * 0.05
                guard !world.boxes.contains(where: { $0 != b && !$0.wall && $0.contains(before.x, before.y)
                    && $0.bottom > z + Body.highestStep && $0.bottom < b.top }) else { continue }
            }
            // Its edge open: no collider over it lower than the body is tall (the walls under a
            // roof aren't climbed: the roof is).
            let lip = face + inward * 0.05
            guard !world.boxes.contains(where: { $0 != b && $0.contains(lip.x, lip.y) && $0.top > b.top + 1e-6
                && $0.bottom < b.top + Body.height }) else { continue }
            // The landing: `climbLanding` in (past the wall under eaves), else the middle of a
            // shallow top. The footprint's three circles stood on it: each, and `climbFooting`
            // round it on b's axes, over this top or another within a step of it (a roof
            // stepped along its slope); a post's top has the centres on it but not the body.
            let spine = inward * Body.halfSpine
            let k = Body.climbFooting
            let around = [SIMD2<Double>(0, 0), b.axis * k, -b.axis * k, SIMD2(b.axis.y, -b.axis.x) * k, SIMD2(-b.axis.y, b.axis.x) * k]
            func supported(_ land: SIMD2<Double>) -> Bool {
                [land - spine, land, land + spine].allSatisfy { c in
                    around.allSatisfy {
                        let g = world.ground(c.x + $0.x, c.y + $0.y, feet: b.top)
                        return abs(g - b.top) <= Body.highestStep
                    }
                }
            }
            guard let land = [Body.climbLanding + footing, b.half[side]].lazy.map({ face + inward * $0 }).first(where: supported)
            else { continue }
            let landZ = world.ground(land.x, land.y, feet: b.top)
            var landed = self
            landed.position = SIMD3(land.x, land.y, landZ)
            landed.heading = atan2(inward.x, inward.y)
            guard !landed.overlaps(world: world) else { continue }
            if best == nil || enter < best!.t {
                // The top as it lies under the hands and feet.
                let surface = (0..<16).map { k -> Double in
                    let q = face + inward * Swift.max(Double(k) * Climb.surfaceStep, 0.02)
                    let g = world.ground(q.x, q.y, feet: b.top)
                    return abs(g - b.top) <= Body.highestHop ? g : b.top
                }
                best = (enter, Climb(from: position, to: SIMD3(land.x, land.y, landZ), face: face, inward: inward, top: b.top,
                                     footing: footing, speed: (velocity * inward).sum(), surface: surface,
                                     tops: world.boxes.filter { $0.relief != nil && abs($0.top - b.top) <= Body.highestHop }))
            }
        }
        return best?.climb
    }

    mutating func startClimb(_ c: Climb) {
        climb = c
        state = .climbing
        velocity = .zero
        verticalSpeed = 0
    }

    /// A step of the climb: along its path, turning square to the face; up on the top at the
    /// end, walking on.
    mutating func advanceClimb(h: Double, world: WalkerWorld) {
        guard var c = climb else { return }
        c.elapsed += h
        let s = c.progress
        position = c.position(at: s)
        var diff = (c.heading - heading).truncatingRemainder(dividingBy: 2 * .pi)
        if diff > .pi { diff -= 2 * .pi } else if diff < -.pi { diff += 2 * .pi }
        heading += diff * (1 - exp(-12 * h))
        heading = heading.truncatingRemainder(dividingBy: 2 * .pi)
        if heading < 0 { heading += 2 * .pi }
        if s >= 1 {
            climb = nil
            position = c.to
            heading = c.heading
            velocity = c.inward * Climb.exitSpeed
            state = .walking
            perch = .held
            classify(world)
        } else {
            climb = c
        }
    }
}
