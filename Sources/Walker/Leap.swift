import Foundation

/// Off the ground on purpose: a hop (up onto a ledge, down off one, across a gap) or the climb
/// down off a structure's collider taller than a hop (research/climbing-motion.md).
///
/// A hop carries the speed it came at: it sinks onto its legs still moving, springs off its
/// hind feet, and is thrown to its landing, the hands first. Climbing down, it reaches over the
/// edge a hand at a time, follows its hands down the face head first, its feet stepping over
/// onto it, and pushes off to land on its hands clear of the box.
///
/// The body's path (`middle(at:)`, its trunk's middle) and carriage are functions of the time
/// into it (s); the gait places the hands and feet along it (`Gait`).
public struct Leap: Sendable {
    public enum Kind: Sendable, Equatable {
        case hop
        /// Climbing down off a box; `face`: there's a side for its hands and feet to walk down
        /// (not under a roof's eaves: it springs from the edge).
        case descent(face: Bool)
    }
    public let kind: Kind
    /// The feet's centre where it starts and where it lands.
    public let from: SIMD3<Double>
    public let to: SIMD3<Double>
    /// Which way it faces: a hop, as it was going; climbing down, square to the edge.
    public let heading: Double
    /// How long it takes (s), when it leaves the ground (or the box) and how far into it.
    public let duration: Double
    public let takeoff: Double
    public internal(set) var elapsed = 0.0
    /// Its velocity as it lands, horizontal (m/s, world).
    public let exit: SIMD2<Double>

    /// The origin of its own frame (x to the right, y the way it faces, z up, world): where a
    /// hop starts, or the edge it climbs down from.
    let origin: SIMD2<Double>
    /// The keys: time and value. A descent's `y` and `z` are its middle's up to `takeoff`.
    let y, z, pitch, flex, look, sink: [(Double, Double)]
    /// How far to its right a descent lands of where it left the top (m).
    let aside: Double
    /// The velocity along the path at the start and at the take-off (m/s), and up at the
    /// take-off; a hop's share of a standing start (0 carried through at an even speed).
    let speed: (start: Double, takeoff: Double, up: Double)
    let standing: Double
    /// A hop's run and the arc's extra height at its middle (m).
    let run: SIMD2<Double>
    let lift: Double
    /// How high it hops (−1…1 for 0.85 m down…up); how tall a face it climbs down (0…1).
    let height: Double

    /// The take-off crouch of a hop: this long (s), and this much longer a metre up.
    public static let crouchTime = (least: 0.10, perMetre: 0.05)
    /// A running start takes off for a ledge this far ahead of it (s of its travel, at most m).
    static let anticipation = (time: 0.28, most: 0.6)
    private static let middle = Climb.middle
    private static let degree = Double.pi / 180

    // ---- Hops ----

    /// A hop from `from` to `to`, its arc clearing `top` on the way, coming at `velocity`.
    public init(hopFrom from: SIMD3<Double>, to: SIMD3<Double>, over top: Double, heading: Double, velocity: SIMD2<Double>) {
        kind = .hop
        self.from = from
        self.to = to
        self.heading = heading
        aside = 0
        origin = SIMD2(from.x, from.y)
        let across = SIMD2(to.x - from.x, to.y - from.y)
        let distance = Swift.max((across * across).sum().squareRoot(), 1e-6)
        let direction = across / distance
        let right = SIMD2(cos(heading), -sin(heading)), forward = SIMD2(sin(heading), cos(heading))
        run = SIMD2((across * right).sum(), (across * forward).sum())
        let rise = to.z - from.z
        height = Swift.min(Swift.max(rise / 0.85, -1), 1)
        let up = Swift.max(height, 0), down = Swift.max(-height, 0)

        let flight: Double
        if -rise > Body.highestHop + 1e-9 {
            // Up a little (`dropLift`), then falling freely: as long as that takes.
            let v = (2 * Body.gravity * Body.dropLift).squareRoot()
            flight = (v + (v * v - 2 * Body.gravity * rise).squareRoot()) / Body.gravity
            lift = Body.gravity * flight * flight / 8
        } else {
            flight = Swift.min(Swift.max(0.4 + 0.08 * distance + 0.06 * abs(rise), 0.4), 0.6)
            // Up over the top of what it hops onto (with 10 cm to spare) by the arc's middle,
            // and a little arc however it goes.
            lift = Swift.max(0.2, top + 0.1 - 0.5 * (from.z + to.z))
        }
        let crouch = Self.crouchTime.least + Self.crouchTime.perMetre * Swift.min(Swift.max(rise, 0), Body.highestHop)
        takeoff = crouch
        duration = crouch + flight
        // Carried on at the speed it came at, gathering to the flight's; from a stand it moves
        // off more up than along.
        let v0 = Swift.max((velocity * direction).sum(), 0)
        standing = 0.8 * (1 - Swift.min(v0 / Body.walkSpeed, 1))
        let flown = Swift.max(distance - crouch * v0 / 2, 0) / (1 + crouch * (1 - standing) / (2 * flight))
        let v = (1 - standing) * flown / flight
        speed = (v0, v, 0)
        exit = direction * Swift.min(v, Swift.max(v0, Body.walkSpeed))

        let d = Self.degree
        func f(_ share: Double) -> Double { crouch + share * flight }
        pitch = [(0, 0), (f(-0.02), (5 + 3 * up - 9 * down) * d), (f(0.22), (14 + 18 * up - 16 * down) * d),
                 (f(0.5), (4 + 8 * up - 16 * down) * d), (f(0.8), (-13 + 3 * up - 14 * down) * d), (f(1), (-7 + 3 * up - 5 * down) * d)]
        flex = [(0, 0), (f(0), 12 * d), (f(0.25), -12 * d), (f(0.65), 14 * d), (f(0.85), 7 * d), (f(1), 0)]
        sink = [(0, 0), (f(0), -0.08 - 0.05 * up), (f(0.2), 0.02), (f(0.6), 0), (f(1), -0.04)]
        look = [(0, 0), (f(0.1), 0.25 * up - 0.3 * down), (f(0.7), -0.25 + 0.1 * height), (f(1), -0.1)]
        y = []
        z = []
    }

    // ---- Climbing down ----

    /// Climbing down off an edge at `edge` (on the body's line), its side facing `outward`, from
    /// `from` on the top to `to` in front of it.
    public init(downFrom from: SIMD3<Double>, to: SIMD3<Double>, edge: SIMD2<Double>, outward: SIMD2<Double>, face: Bool, speed v0: Double) {
        kind = .descent(face: face)
        self.from = from
        self.to = to
        let h = atan2(outward.x, outward.y)
        heading = h < 0 ? h + 2 * .pi : h
        origin = edge
        aside = (SIMD2(to.x - edge.x, to.y - edge.y) * SIMD2(outward.y, -outward.x)).sum()
        run = .zero
        lift = 0
        standing = 0
        let top = from.z, fall = top - to.z
        let start = ((SIMD2(from.x, from.y) - edge) * outward).sum(), land = ((SIMD2(to.x, to.y) - edge) * outward).sum()
        height = face ? Self.tallness(fall) : 0
        let tall = height
        func mix(_ low: Double, _ high: Double) -> Double { low + (high - low) * tall }
        // The last push: from here, thrown to the landing.
        let k = Self.pace
        let release = mix(0.62, 0.90) * k
        let off = (y: mix(0.52, 0.50), z: top + mix(0.06, -0.42))
        let vz = -mix(1.0, 2.3)
        let drop = Swift.max(off.z - to.z - Self.middle, 0.05)
        let flight = (vz + (vz * vz + 2 * Body.gravity * drop).squareRoot()) / Body.gravity
        let vy = (land - off.y) / flight
        speed = (Swift.max(v0, 0), vy, vz)
        takeoff = release
        duration = release + flight
        exit = outward * Swift.min(vy, Climb.exitSpeed * 1.3)
        // Up to the edge, the chest over it, then head first down the face.
        let reach = 0.28 * mix(0.9, 1) * k, over = mix(0.42, 0.50) * k, along = mix(0.55, 0.72) * k, end = release + flight
        y = [(0, start), (reach, Swift.max(-0.18, start + 0.05)), (over, 0.14), (along, mix(0.40, 0.42)), (release, off.y)]
        z = [(0, top + Self.middle), (reach, top + 0.72), (over, top + mix(0.48, 0.42)), (along, top + mix(0.19, 0)), (release, off.z)]
        let d = Self.degree
        pitch = [(0, 0), (0.12, 3 * d), (reach, -22 * d), (over, mix(-46, -56) * d), (release * 0.85, mix(-52, -78) * d),
                 (release + 0.02, mix(-48, -76) * d), (end - 0.02, -20 * d), (end, -17 * d)]
        flex = [(0, 0), (0.2, 16 * d), (release * 0.6, 18 * d), (release, -8 * d), (end - 0.08, 8 * d), (end, 0)]
        look = [(0, 0), (0.12, -0.5), (0.5, -0.35), (release, 0.1), (end, -0.1)]
        sink = [(0, 0), (end, 0)]
    }

    /// Everything up to the push off the face is stretched by this.
    static let pace = 1.18
    /// How far between a 1 m face (0) and a 2.6 m one (1).
    static func tallness(_ fall: Double) -> Double { Swift.min(Swift.max((fall - 1) / 1.6, 0), 1) }
    /// Its landing out from the edge (m).
    static func landing(_ fall: Double) -> Double { 1.0 + 0.08 * tallness(fall) }
    /// A face taller than this (m) its feet walk down too.
    static let walksDown = 1.75

    // ---- The path ----

    /// The trunk's middle at `t` seconds into it (its own frame), less how far it sinks onto
    /// its legs (`sink`).
    func middle(at t: Double) -> SIMD3<Double> {
        let t = Swift.min(Swift.max(t, 0), duration)
        switch kind {
        case .hop:
            let flight = duration - takeoff
            let s = Swift.max(t - takeoff, 0) / flight
            let distance = Swift.max((run * run).sum().squareRoot(), 1e-9)
            let along: Double
            if t < takeoff {
                along = speed.start * t + (speed.takeoff - speed.start) / takeoff * t * t / 2
            } else {
                let begun = takeoff * (speed.start + speed.takeoff) / 2
                let eased = s * s * (3 - 2 * s)
                along = begun + (distance - begun) * (s + (eased - s) * standing)
            }
            let p = run / distance * along
            return SIMD3(p.x, p.y, from.z + Self.middle + (to.z - from.z) * s + 4 * lift * s * (1 - s))
        case .descent:
            let along = t / duration, x = aside * along * along * (3 - 2 * along)
            if t < takeoff {
                return SIMD3(x, Climb.monotone(y, t, slopes: (speed.start, speed.takeoff)), Climb.monotone(z, t, slopes: (0, speed.up)))
            }
            let u = t - takeoff
            let landed = to.z + Self.middle
            return SIMD3(x, y[y.count - 1].1 + speed.takeoff * u,
                         Swift.max(z[z.count - 1].1 + speed.up * u - Body.gravity * u * u / 2, landed))
        }
    }

    /// The feet's centre at `t` (world): the middle less its height over them.
    public func position(at t: Double) -> SIMD3<Double> {
        t >= duration ? to : world(middle(at: t)) - SIMD3(0, 0, Self.middle)
    }

    private var axes: (right: SIMD2<Double>, forward: SIMD2<Double>) {
        (SIMD2(cos(heading), -sin(heading)), SIMD2(sin(heading), cos(heading)))
    }
    func local(_ w: SIMD3<Double>) -> SIMD3<Double> {
        let d = SIMD2(w.x, w.y) - origin, a = axes
        return SIMD3((d * a.right).sum(), (d * a.forward).sum(), w.z)
    }
    func world(_ p: SIMD3<Double>) -> SIMD3<Double> {
        let a = axes, xy = origin + a.right * p.x + a.forward * p.y
        return SIMD3(xy.x, xy.y, p.z)
    }
}

extension Body {
    /// It climbs down square to a side it walks off within this of square-on (rad).
    static let descentAngle = 60 * Double.pi / 180
    /// How far out from a box's side a hop off it lands (m).
    static let hopLanding = 0.65

    /// Off the box it stands on, going along `d`: over the side it's walking off, or the one
    /// next to that, if that's near enough square-on, with room for both hands on it and level
    /// ground in front to land on. Climbing down, or a hop if it's no higher than one (or onto
    /// a box beside it about as high). Nil if there isn't (it jumps down as it is).
    func descent(direction d: SIMD2<Double>, world: WalkerWorld) -> Leap? {
        let p = SIMD2(position.x, position.y), z = position.z
        for b in world.boxes where b.contains(p.x, p.y) && abs(b.top - z) < 0.02 {
            guard let first = b.side(from: p, along: d) else { continue }
            // The other side it's going towards (none if it's going square to the first).
            let rest = d - first.outward * (d * first.outward).sum()
            let second = (rest * rest).sum() > 1e-6 ? b.side(from: p, along: rest) : nil
            for (side, out, outward) in [first, second].compactMap({ $0 }) where (d * outward).sum() >= cos(Self.descentAngle) && out < 0.9 {
                // Not over a wall or a railing standing at the edge (a floor's edge in a building).
                if let wall = wallDistance(along: outward, world: world), wall < out + 0.5 { continue }
                if let leap = leap(off: b, side: side, out: out, outward: outward, world: world) { return leap }
            }
        }
        return nil
    }

    /// Off box `b` it stands on, over its side `side` (`out` m off, facing `outward`).
    private func leap(off b: ColliderBox, side: Int, out: Double, outward: SIMD2<Double>, world: WalkerWorld) -> Leap? {
        let p = SIMD2(position.x, position.y), z = position.z
        let edge = p + outward * out, across = SIMD2(outward.y, -outward.x), other = 1 - side
        func ground(_ x: Double, _ y: Double) -> Double {
            let g = edge + outward * y + across * x
            return world.ground(g.x, g.y, feet: z)
        }
        // Level under its hands and feet where it lands, the box's side above its way there.
        func landing(_ x: Double, _ land: Double?) -> SIMD3<Double>? {
            guard abs(b.local(edge + across * x)[other]) <= b.half[other] - 0.3 else { return nil }
            let low = ground(x, land ?? 1), fall = z - low
            guard fall >= -Body.highestStep, fall <= Body.highestClimb + Body.highestStep else { return nil }
            let hop = fall <= Body.highestHop
            guard hop || out > 0.2 else { return nil }
            let y = land ?? (hop ? Self.hopLanding : Leap.landing(fall))
            for side in [-0.25, 0, 0.25] {
                for ahead in stride(from: -0.4, through: 0.401, by: 0.1) where abs(ground(x + side, y + ahead) - low) > Body.highestStep { return nil }
            }
            for ahead in stride(from: 0.1, to: y - 0.4, by: 0.1) where ground(x, ahead) > low + Body.highestStep { return nil }
            let at = edge + outward * y + across * x
            guard world.depth(at.x, at.y) <= Body.deepestWading else { return nil }
            var landed = self
            landed.position = SIMD3(at.x, at.y, low)
            landed.heading = atan2(outward.x, outward.y)
            return landed.overlaps(world: world) ? nil : landed.position
        }
        // As far out as it would, else nearer in on something small, else to one side.
        let nearest = Body.radius + Body.halfSpine + 0.05
        var to: SIMD3<Double>?
        search: for x in [0, 0.15, -0.15, 0.3, -0.3, 0.45, -0.45] {
            for land in [nil, 0.95, 0.85, 0.75, nearest] {
                to = landing(x, land)
                if to != nil { break search }
            }
        }
        guard let to else { return nil }
        if z - to.z <= Body.highestHop {
            guard out < 0.75 else { return nil }
            return Leap(hopFrom: position, to: to, over: z, heading: atan2(outward.x, outward.y), velocity: velocity)
        }
        // A side to walk down as far as the hands and feet reach (this box's, or one under
        // it), or eaves over nothing.
        let inside = edge - outward * 0.1
        let face = [0.4, 0.8, 1.2].allSatisfy { deep in
            z - deep < to.z + 0.1 || world.boxes.contains { $0.contains(inside.x, inside.y) && $0.bottom <= z - deep && $0.top >= z - deep }
        }
        return Leap(downFrom: position, to: to, edge: edge, outward: outward, face: face, speed: (velocity * outward).sum())
    }

    /// Goes off on `leap`.
    mutating func start(_ leap: Leap) {
        hop = leap
        state = .hopping
        verticalSpeed = 0
    }

    mutating func startHop(to: SIMD3<Double>, over top: Double, world: WalkerWorld) {
        let across = SIMD2(to.x - position.x, to.y - position.y)
        let distance = Swift.max((across * across).sum().squareRoot(), 1e-9)
        if position.z - to.z > Body.highestHop, let down = descent(direction: across / distance, world: world) {
            start(down)
        } else {
            start(Leap(hopFrom: position, to: to, over: top, heading: heading, velocity: velocity))
        }
    }

    /// A step of the hop or the climb down: along its path, turning square to the edge;
    /// moving on from where it lands.
    mutating func advanceHop(h: Double, world: WalkerWorld) {
        guard var leap = hop else { return }
        leap.elapsed += h
        position = leap.position(at: leap.elapsed)
        var diff = (leap.heading - heading).truncatingRemainder(dividingBy: 2 * .pi)
        if diff > .pi { diff -= 2 * .pi } else if diff < -.pi { diff += 2 * .pi }
        heading += diff * (1 - exp(-12 * h))
        heading = heading.truncatingRemainder(dividingBy: 2 * .pi)
        if heading < 0 { heading += 2 * .pi }
        if leap.elapsed >= leap.duration {
            hop = nil
            if leap.to.z > leap.from.z + Body.highestStep { perch = .held }
            velocity = leap.exit
            sinceLanding = 0
            state = .walking
            classify(world)
        } else {
            hop = leap
        }
    }
}
