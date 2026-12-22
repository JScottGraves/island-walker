import Foundation

/// Climbing a structure's collider (a crate, a stack of them, a shipping container) taller
/// than a hop and up to `Body.highestClimb`: walking into its side, the body rears up against
/// the face, grabs the top edge with both hands (springing up for it on a tall one), walks its
/// hind feet up the face while it pulls itself up, and rolls over the edge onto the top.
///
/// The body's path (`centre(at:)`, its trunk's middle) and the trunk's pitch (`pitch(at:)`)
/// are keyed at the reach, the pull and the mantle and eased between (a monotone cubic, so
/// nothing overshoots); the gait places the hands and feet along it (`Gait`).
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

    /// The trunk's middle over the feet's centre (the pose turns the trunk about it).
    public static let middle = 0.85
    /// Climb time: this, and this more a metre climbed (s).
    public static let time = (least: 0.9, perMetre: 0.4)
    /// Rearing up against the face: the trunk pitched this far (rad) for a 1 m climb, up to
    /// `steepestPitch` for a 2.6 m one.
    public static let leastPitch = 40 * Double.pi / 180
    public static let steepestPitch = 72 * Double.pi / 180

    /// The keys: progress, the middle's distance out from the face (m, positive outside),
    /// its height (m) and the trunk's pitch (rad, nose up).
    let keys: [(s: Double, out: Double, z: Double, pitch: Double)]

    public init(from: SIMD3<Double>, to: SIMD3<Double>, face: SIMD2<Double>, inward: SIMD2<Double>, top: Double) {
        self.from = from
        self.to = to
        self.face = face
        self.inward = inward
        self.top = top
        let rise = top - from.z
        duration = Self.time.least + Self.time.perMetre * rise
        let out0 = ((face - SIMD2(from.x, from.y)) * inward).sum()
        let outEnd = -((SIMD2(to.x, to.y) - face) * inward).sum()
        let reach = Self.leastPitch + (Self.steepestPitch - Self.leastPitch) * Swift.min(Swift.max((rise - 1) / 1.6, 0), 1)
        let m = Self.middle
        keys = [
            // Standing where it walked up to the face.
            (0, out0, from.z + m, 0),
            // Reared up, hands on the edge (springing for a high one: shoulders ~1.15 m below it).
            (0.24, Swift.min(0.32, out0), Swift.max(from.z + m + 0.05, top - 1.15), reach),
            // Pulled up, the chest at the edge.
            (0.62, Swift.min(0.26, out0), top - 0.12, reach - 6 * Double.pi / 180),
            // Rolling over the edge, the hips coming up over it.
            (0.84, -0.2, top + 0.62, 22 * Double.pi / 180),
            // Stood on the top.
            (1, outEnd, to.z + m, 0),
        ]
    }

    /// The trunk's middle (world) at `s` (0…1).
    public func centre(at s: Double) -> SIMD3<Double> {
        let out = Self.monotone(keys.map { ($0.s, $0.out) }, s)
        let z = Self.monotone(keys.map { ($0.s, $0.z) }, s)
        let xy = face - inward * out
        return SIMD3(xy.x, xy.y, z)
    }

    /// The trunk's pitch (rad, nose up) at `s`.
    public func pitch(at s: Double) -> Double { Self.monotone(keys.map { ($0.s, $0.pitch) }, s) }

    /// The feet's centre at `s`: the middle less its height over them.
    public func position(at s: Double) -> SIMD3<Double> {
        s >= 1 ? to : centre(at: s) - SIMD3(0, 0, Self.middle)
    }

    /// A monotone cubic (Fritsch–Carlson) through `points` (x ascending) at `x`, held at the ends.
    static func monotone(_ points: [(Double, Double)], _ x: Double) -> Double {
        let n = points.count
        guard x > points[0].0 else { return points[0].1 }
        guard x < points[n - 1].0 else { return points[n - 1].1 }
        var d = [Double](repeating: 0, count: n - 1)
        for i in 0..<(n - 1) { d[i] = (points[i + 1].1 - points[i].1) / (points[i + 1].0 - points[i].0) }
        var m = [Double](repeating: 0, count: n)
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
    /// It climbs a face it comes at within this of square-on (rad) and within this of its front (m).
    static let climbAngle = 50 * Double.pi / 180
    static let climbReach = 0.12
    /// How far inside the top's edges the footprint's circles' centres must be to stand on it (m).
    static let climbFooting = 0.2

    /// A climb up the side of a collider it is pushing into along `d`: one 1–2.7 m above its
    /// feet, reaching down to them, met square-on enough within `climbReach` of its front,
    /// whose top has room for the body where it would land. The nearest such; nil if none.
    func climbStart(direction d: SIMD2<Double>, world: WalkerWorld) -> Climb? {
        let p = SIMD2(position.x, position.y), z = position.z
        let front = frontExtent(d)
        var best: (t: Double, climb: Climb)?
        for b in world.boxes {
            let rise = b.top - z
            guard rise > Body.highestHop + 1e-6, rise <= Body.highestClimb + 1e-6, b.bottom <= z + Body.highestStep else { continue }
            // The ray along d in the box's frame: where it enters, through which side.
            let q = b.local(p)
            let dl = SIMD2((d * b.axis).sum(), d.x * b.axis.y - d.y * b.axis.x)
            var enter = -Double.infinity, leave = Double.infinity, side = -1
            for i in 0..<2 {
                if abs(dl[i]) < 1e-9 {
                    if abs(q[i]) >= b.half[i] { enter = .infinity }
                    continue
                }
                let t1 = (-b.half[i] - q[i]) / dl[i], t2 = (b.half[i] - q[i]) / dl[i]
                if Swift.min(t1, t2) > enter { enter = Swift.min(t1, t2); side = i }
                leave = Swift.min(leave, Swift.max(t1, t2))
            }
            guard side >= 0, enter <= leave, enter >= -0.05, enter <= front + Body.climbReach else { continue }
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
            // The landing: `climbLanding` in, or the middle of a shallow top; the footprint's
            // three circles over the top (nothing taller there), clear of whatever blocks.
            let depth = 2 * b.half[side]
            let inset = depth >= 2 * Body.climbLanding ? Body.climbLanding : depth / 2
            let land = face + inward * inset
            let spine = inward * Body.halfSpine
            // Each circle's centre at least `climbFooting` inside the top's edges (a post's top
            // has the centres on it but not the body).
            let supported = [land - spine, land, land + spine].allSatisfy {
                let q = b.local($0)
                return abs(q.x) <= b.half.x - Body.climbFooting && abs(q.y) <= b.half.y - Body.climbFooting
                    && abs(world.ground($0.x, $0.y, feet: b.top) - b.top) < 0.02
            }
            guard supported else { continue }
            var landed = self
            landed.position = SIMD3(land.x, land.y, b.top)
            landed.heading = atan2(inward.x, inward.y)
            guard !landed.overlaps(world: world) else { continue }
            if best == nil || enter < best!.t {
                best = (enter, Climb(from: position, to: SIMD3(land.x, land.y, b.top), face: face, inward: inward, top: b.top))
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

    /// A step of the climb: along its path, turning square to the face; stood on the top at
    /// the end, walking on.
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
            state = .walking
            classify(world)
        } else {
            climb = c
        }
    }
}
