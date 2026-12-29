import Foundation

/// The walker's body for the third-person view: a man-sized robot on all fours (for now a
/// grey stand-in block). Its feet's centre is `position`; its footprint is a capsule of
/// radius `radius` lying along `heading`, which collides with walls, colliders and trunks.
///
/// The ground ahead decides how it moves, looked at along its travel:
///  * slopes (over about a metre) up to 40° are walked, 40–55° scrambled on all fours at half
///    the walk slowing to under a third; steeper ones (over a metre ahead, or two for a hop)
///    it neither climbs nor goes down: it stops at their foot or top, sliding along;
///  * on ground steeper than 58° (put there, or the ground under it steepening) it slides
///    back down, facing up the slope, at up to `slideSpeed`, until it is under 50°;
///  * a rise steeper than 70° (a step, a ledge, a cliff) is stepped up to 0.4 m, hopped
///    up to 1 m, and blocks beyond (the body slides along it);
///  * a drop steeper than 70° is stepped down to 0.4 m and hopped down to 1 m; the body stops
///    at the edge of a deeper one, unless the ground comes back within 1 m (a gap, hopped across);
///  * a structure's collider (a crate, a container, a shed's roof) 1–3 m high is climbed:
///    walking into its side it rears up, grabs the top edge, walks its hind feet up the face
///    and pulls itself over (`Climb`); off the top of one it drops down to the ground (a long hop);
///  * water slows it and stops it `deepestWading` deep. No swimming, no jump button.
public struct Body: Sendable {
    public enum State: String, Sendable {
        case walking, scrambling, wading, hopping, falling, sliding, climbing
    }

    /// Feet: x, y and the height of the ground they stand on (m).
    public var position: SIMD3<Double>
    /// Horizontal velocity (m/s).
    public var velocity = SIMD2<Double>(0, 0)
    /// Vertical speed while falling (m/s, up positive).
    public var verticalSpeed = 0.0
    /// Which way the body faces: radians clockwise from north, like the camera's yaw.
    public var heading = 0.0
    public internal(set) var state = State.walking
    /// Steepness of the ground under it over about a metre (degrees) and the water's depth (m).
    public private(set) var slope = 0.0
    public private(set) var depth = 0.0

    // Size and gait.
    public static let radius = 0.4
    /// Half the distance between the footprint capsule's two end circles' centres.
    public static let halfSpine = 0.2
    public static let height = 1.0
    public static let walkSpeed = 1.6
    public static let runSpeed = 4.5
    /// The sprint (Shift double-tapped and held): a macaque's flat-out gallop scaled up to the
    /// robot by its Froude number, v² / (g L). Quadrupeds sprint at Fr 3–8; at Fr 5.4 a
    /// 0.33 m macaque leg runs about 4 m/s, and the robot's 0.75 m leg 6.3 m/s (the run, 4.5,
    /// is Fr 2.75, where primates settle into a gallop). Only on ground up to `sprintSlope`,
    /// reached at `sprintAcceleration` above the run (about a second), turning wider.
    public static let sprintSpeed = 6.3
    public static let sprintSlope = 25.0
    public static let sprintAcceleration = 2.0
    /// Scrambling speed, a share of the walk's: this at `walkableSlope`, falling to
    /// `slowestScramble` at `steepestClimb`.
    public static let scrambleFactor = 0.5
    public static let slowestScramble = 0.3
    /// Sliding back down ground too steep to stand on: at most this fast along it (m/s).
    public static let slideSpeed = 2.5
    public static let acceleration = 10.0
    public static let deceleration = 8.0
    /// Turning towards its travel: the share of the remaining angle closed per second (rate).
    public static let turnRate = 10.0
    public static let gravity = 9.81
    // What it climbs.
    // Slopes (degrees). A person walks up about 30° and scrambles, using their hands, to
    // 40–45°; the robot on all fours does a little better.
    public static let walkableSlope = 40.0
    /// The steepest slope (over a metre ahead; two before a hop) it goes up or down.
    public static let steepestClimb = 55.0
    /// Steeper than this under it, it slides back down; it stops sliding under `steadySlope`.
    public static let slidingSlope = 58.0
    public static let steadySlope = 50.0
    /// Steeper than this over a few centimetres is a step's or a ledge's face, not a slope.
    public static let steepestSlope = 70.0
    public static let highestStep = 0.4
    public static let highestHop = 1.0
    /// The highest collider it climbs (a 20 ft shipping container is 2.59 m, the pilot shack's
    /// roof 2.9 m at its eaves), and how high dropping off one it springs before it falls (m).
    public static let highestClimb = 3.0
    public static let dropLift = 0.1
    public static let widestGap = 1.0
    public static let deepestWading = 0.9
    /// How far the probe ahead steps (m).
    static let probeStep = 0.05

    /// Stands it on the ground at (x, y).
    public init(x: Double, y: Double, world: WalkerWorld) {
        let t = world.terrain(x, y)
        position = SIMD3(x, y, world.ground(x, y, feet: t))
    }

    public var speed: Double { (velocity * velocity).sum().squareRoot() }

    /// The footprint's circle centres (each `radius` round): the capsule's ends and middle.
    public func footprint() -> [SIMD2<Double>] {
        let f = SIMD2(sin(heading), cos(heading)) * Body.halfSpine
        let c = SIMD2(position.x, position.y)
        return [c - f, c, c + f]
    }

    // ---- Hops ----

    /// The hop, or the climb down off a box, under way (`Leap`), or nil.
    public internal(set) var hop: Leap?
    /// How long since it landed from one (s), and how long it takes that landing on the spot
    /// before it leaps again (straight off a small top it came down on).
    var sinceLanding = Double.infinity
    static let landingPause = 0.25
    /// Up on a box it climbed or hopped onto, it stays on top, stopping at the edges, while the
    /// push that took it up there is held. Once that's let go, a new push takes it down when
    /// it's kept up at an edge for `leanTime`.
    enum Perch: Equatable { case held, released(leaning: Double) }
    var perch: Perch?
    static let leanTime = 0.4
    /// The climb under way (`Climb`), or nil.
    public internal(set) var climb: Climb?

    /// How far along its hop's flight (0…1), or nil when not hopping (0 while crouching).
    public var hopProgress: Double? { hop.map { Swift.min(Swift.max($0.elapsed - $0.takeoff, 0) / ($0.duration - $0.takeoff), 1) } }

    /// Off the ground, or about to be: crouching before a hop, or on its way down a box's side
    /// (how far through that, 0…1), in a hop's flight (how far through it), or falling.
    public enum Air: Equatable, Sendable {
        case crouch(Double), flight(Double), fall
    }
    public var air: Air? {
        if let hop {
            return hop.elapsed < hop.takeoff ? .crouch(hop.elapsed / hop.takeoff)
                : .flight(Swift.min((hop.elapsed - hop.takeoff) / (hop.duration - hop.takeoff), 1))
        }
        return state == .falling ? .fall : nil
    }

    /// Landing faster than this (m/s, a fall of about 2 m), it stays put this long (s) to recover.
    public static let hardLanding = 6.3
    public static let recoveryTime = 0.4
    /// How long it has left to recover from a hard landing (s).
    public private(set) var recovering = 0.0

    // ---- Standing up ----

    /// On all fours, or up on the hind legs (Q held): rising (how far, 0…1), upright, lowering.
    public enum Stance: Equatable, Sendable {
        case fours, rising(Double), upright, lowering(Double)
    }
    public private(set) var stance = Stance.fours
    /// Rising and lowering take this long (s): the standing clips' (Clips).
    public static let riseTime = 0.8
    public static let lowerTime = 0.6
    /// Upright it shuffles at up to this (m/s, the shuffle clip's pace); Shift drops it to all fours.
    public static let uprightSpeed = 0.5
    /// It stands only on ground up to this steep (degrees) and in water up to this deep (m).
    public static let uprightSlope = 30.0
    public static let uprightDepth = 0.5
    /// Its height upright (m), for what it bumps its head on and the camera.
    public static let uprightHeight = 1.5

    /// How far up it is (0 on all fours, 1 upright), eased through rising and lowering.
    public var uprightShare: Double {
        func ease(_ x: Double) -> Double { x * x * (3 - 2 * x) }
        switch stance {
        case .fours: return 0
        case .rising(let p): return ease(p)
        case .upright: return 1
        case .lowering(let p): return 1 - ease(p)
        }
    }
    /// Its height now (m): `Body.height` on all fours, `uprightHeight` upright.
    public var height: Double { Body.height + (Body.uprightHeight - Body.height) * uprightShare }

    /// Whether the ground and water here let it stand: on its feet (not hopping, falling,
    /// sliding, scrambling or recovering), ground up to `uprightSlope`, water up to `uprightDepth`.
    public var canStand: Bool {
        hop == nil && recovering == 0 && (state == .walking || state == .wading)
            && slope <= Body.uprightSlope && depth <= Body.uprightDepth
    }

    /// Rises while `standing` is held (not running) where it can stand, lowers when let go,
    /// on Shift or where it can't; a rise or a lowering, once begun, runs its course.
    mutating func advanceStance(standing: Bool, running: Bool, h: Double) {
        switch stance {
        case .fours:
            if standing && !running && canStand { stance = .rising(0) }
        case .rising(let p):
            let q = p + h / Body.riseTime
            stance = q >= 1 ? .upright : .rising(q)
        case .upright:
            if !standing || running || !canStand { stance = .lowering(0) }
        case .lowering(let p):
            let q = p + h / Body.lowerTime
            stance = q >= 1 ? .fours : .lowering(q)
        }
    }

    // ---- Moving ----

    /// One frame. `move`: the wanted direction in world xy (length ≤ 1, camera-relative input
    /// already turned into the world); `faceTravel`: the body turns towards its travel (third
    /// person), else it faces `yaw` (first person, following the mouse).
    /// `sprinting`: Shift double-tapped and held (`SprintTrigger`), on top of `running`.
    /// `standing`: Q held, up on the hind legs (`stance`).
    public mutating func update(move: SIMD2<Double>, running: Bool, sprinting: Bool = false, standing: Bool = false,
                                faceTravel: Bool, yaw: Double, dt: Double, world: WalkerWorld) {
        guard dt > 0 else { return }
        // Small substeps: the probe and collisions see at most a few centimetres of travel.
        let steps = Swift.max(1, Int((dt * 120).rounded(.up)), Int((Body.sprintSpeed * dt / 0.04).rounded(.up)))
        let h = dt / Double(steps)
        for _ in 0..<steps {
            step(move: move, running: running, sprinting: sprinting, standing: standing, faceTravel: faceTravel, yaw: yaw,
                 h: h, world: world)
        }
    }

    mutating func step(move: SIMD2<Double>, running: Bool, sprinting: Bool = false, standing: Bool = false,
                       faceTravel: Bool, yaw: Double, h: Double, world: WalkerWorld) {
        if (move * move).sum() < 0.01, perch != nil, climb == nil, hop == nil { perch = .released(leaning: 0) }
        if climb != nil {
            advanceClimb(h: h, world: world)
            return
        }
        if hop != nil {
            advanceHop(h: h, world: world)
            return
        }
        if !faceTravel { heading = yaw }
        let ground = world.ground(position.x, position.y, feet: position.z)
        if state == .falling || position.z > ground + 1e-9 {
            // Off the ground: snap back down a slope it is walking down, else fall.
            let snap = speed * h * tan(Body.steepestSlope * .pi / 180) + 0.02
            if state != .falling && position.z - ground <= snap {
                position.z = ground
            } else {
                state = .falling
                stance = .fours
                verticalSpeed -= Body.gravity * h
                position.z += verticalSpeed * h
                moveHorizontally(by: velocity * h, world: world)
                let below = world.ground(position.x, position.y, feet: position.z)
                if position.z <= below {
                    position.z = below
                    if -verticalSpeed > Body.hardLanding {
                        recovering = Body.recoveryTime
                        velocity = .zero
                    }
                    verticalSpeed = 0
                    state = .walking
                    classify(world)
                }
                return
            }
        }
        classify(world)
        if state == .sliding {
            stance = .fours
            slide(h: h, world: world)
            return
        }
        // Recovering from a hard landing: it stays put, turning and starting only once it's done.
        if recovering > 0 {
            recovering = Swift.max(recovering - h, 0)
            return
        }
        sinceLanding += h
        advanceStance(standing: standing, running: running, h: h)
        // Rising or lowering it stands still (it may stop, not start or turn).
        let shifting: Bool
        switch stance {
        case .rising, .lowering: shifting = true
        default: shifting = false
        }
        let move = shifting ? .zero : move

        // Pushing into a collider's side that it can climb: up it.
        let pushing = (move * move).sum().squareRoot()
        if pushing > 0.3, stance == .fours, state != .wading, let c = climbStart(direction: move / pushing, world: world) {
            startClimb(c)
            return
        }

        // Sprinting only on gentle ground, walking (not scrambling or wading).
        let sprint = sprinting && state == .walking && slope <= Body.sprintSlope
        let pace = stance == .upright ? Body.uprightSpeed : sprint ? Body.sprintSpeed : running ? Body.runSpeed : Body.walkSpeed

        // Turn towards the travel (or the wanted travel, starting off).
        if faceTravel && !shifting {
            let wanted = (move * move).sum() > 0.01 ? move : (speed > 0.05 ? velocity : .zero)
            if (wanted * wanted).sum() > 0 {
                let target = atan2(wanted.x, wanted.y)
                var diff = (target - heading).truncatingRemainder(dividingBy: 2 * .pi)
                if diff > .pi { diff -= 2 * .pi } else if diff < -.pi { diff += 2 * .pi }
                // Sprinting it turns wider: its turn rate falls with the square of its pace.
                let wide = sprint ? pow(Body.runSpeed / Body.sprintSpeed, 2) : 1
                heading += diff * (1 - exp(-Body.turnRate * wide * h))
                heading = heading.truncatingRemainder(dividingBy: 2 * .pi)
                if heading < 0 { heading += 2 * .pi }
            }
        }

        // Speed up or slow down towards the wanted velocity.
        var factor = state == .scrambling ? Body.scrambleFactor(slope: slope) : 1
        factor *= Body.wadingFactor(depth: depth)
        let length = (move * move).sum().squareRoot()
        let wanted = length > 1e-9 ? move / Swift.max(length, 1) * pace * factor : SIMD2<Double>(0, 0)
        let dv = wanted - velocity
        let change = (dv * dv).sum().squareRoot()
        let speeding = (wanted * wanted).sum() >= (velocity * velocity).sum()
        let rate = !speeding ? Body.deceleration : speed >= Body.runSpeed - 1e-9 ? Body.sprintAcceleration : Body.acceleration
        velocity += change > rate * h ? dv / change * rate * h : dv
        if speed < 1e-9 { velocity = .zero; return }

        // What lies ahead: walk on, hop, or slide along what blocks (twice: after sliding the
        // new direction may meet something else).
        for _ in 0..<3 {
            let s = speed
            guard s > 1e-9 else { break }
            var ahead = probe(direction: velocity / s, reach: s * h, world: world)
            if ahead == .free, let normal = sideBlock(h: h, world: world) { ahead = .blocked(normal: normal) }
            if perch != nil, stay(at: ahead, going: velocity / s, pushing: pushing > 0.3 ? move / pushing : nil, h: h, world: world) { return }
            // Off a box it climbs down all the same: slantways, when its side meets the edge
            // first, or onto something lower that a hop wouldn't land on.
            if case .blocked(let normal) = ahead, stance == .fours, pushing > 0.3, sinceLanding >= Body.landingPause,
               let down = descent(direction: velocity / s, world: world), (down.exit * normal).sum() < 0 {
                start(down)
                return
            }
            // Coming at a ledge with some speed it springs before it's up against it.
            if ahead == .free, stance == .fours, pushing > 0.3, s > 0.5 {
                let early = Swift.min(s * Leap.anticipation.time, Leap.anticipation.most)
                let further = probe(direction: velocity / s, reach: early, world: world)
                if case .hop(let to, _) = further, to.z > position.z + Body.highestStep { ahead = further }
            }
            if case .blocked = ahead {} else if let normal = tooSteep(direction: velocity / s, hop: ahead != .free, world: world) {
                ahead = .blocked(normal: normal)
            }
            switch ahead {
            case .free:
                moveHorizontally(by: velocity * h, world: world)
                let g = world.ground(position.x, position.y, feet: position.z)
                // Up a step at once, down a slope with it; off a step it falls (next substep).
                let snap = speed * h * tan(Body.steepestSlope * .pi / 180) + 0.02
                if g > position.z || position.z - g <= snap { position.z = g }
                return
            case .hop(let to, let top):
                // Upright it doesn't hop: it stops at the ledge.
                guard stance == .fours else { velocity = .zero; return }
                guard sinceLanding >= Body.landingPause else {
                    // Just landed on something short: it takes up its speed over its hands
                    // before going on, rather than stopping dead.
                    // Not so far that its hands come off the edge.
                    let hands = SIMD2(position.x, position.y) + velocity / s * 0.5
                    if abs(world.ground(hands.x, hands.y, feet: position.z) - position.z) > Body.highestStep { velocity = .zero; return }
                    velocity *= exp(-h / 0.06)
                    moveHorizontally(by: velocity * h, world: world)
                    return
                }
                startHop(to: to, over: top, world: world)
                return
            case .blocked(let normal):
                let into = (velocity * normal).sum()
                if into < 0 { velocity -= normal * into }
            }
        }
        velocity = .zero
    }

    /// Keeps it on top of the box it's perched on, going along `way` with that `ahead` and
    /// pushed along `push` (nil if it isn't): true if that would take it down over an edge, and
    /// it stopped there instead.
    mutating func stay(at ahead: Ahead, going way: SIMD2<Double>, pushing push: SIMD2<Double>?, h: Double, world: WalkerWorld) -> Bool {
        let p = SIMD2(position.x, position.y)
        guard let b = world.boxes.first(where: { $0.contains(p.x, p.y) && abs($0.top - position.z) < 0.02 }) else {
            perch = nil
            return false
        }
        var down = false
        switch ahead {
        case .free: break
        case .hop(let to, _): down = to.z < position.z - Body.highestStep
        case .blocked: down = [push, way].contains {
                $0.flatMap { descent(direction: $0, world: world) }.map { $0.to.z < position.z - Body.highestStep } ?? false
            }
        }
        if case .released(let leaning) = perch {
            perch = .released(leaning: down && push != nil ? leaning + h : 0)
            if down, push != nil, leaning >= Body.leanTime {
                perch = nil
                return false
            }
        }
        guard down else { return false }
        // Slowing down till its hands are by the edge, then no further.
        let outward = b.side(from: p, along: way)?.outward ?? way
        let hands = p + outward * 0.5
        if (velocity * outward).sum() > 0, abs(world.ground(hands.x, hands.y, feet: position.z) - position.z) <= Body.highestStep {
            velocity *= exp(-h / 0.06)
            moveHorizontally(by: velocity * h, world: world)
        } else {
            velocity = .zero
        }
        return true
    }

    /// Scrambling's share of the walk's speed on a slope of `slope` degrees.
    public static func scrambleFactor(slope: Double) -> Double {
        let x = Swift.min(Swift.max((slope - walkableSlope) / (steepestClimb - walkableSlope), 0), 1)
        return scrambleFactor + (slowestScramble - scrambleFactor) * x
    }

    /// The ground's slope along `d` (rise over run) over `run` metres ahead of the centre,
    /// or up to a rise or drop too high to step (a ledge's face, a cliff: the probe's to judge)
    /// if one comes first; nil if that leaves under half a metre.
    func gradeAhead(_ d: SIMD2<Double>, run: Double, world: WalkerWorld) -> Double? {
        let p = SIMD2(position.x, position.y), z = position.z
        var last = 0.0, reached = 0.0
        for i in 1...Int((run / Body.probeStep).rounded()) {
            let q = p + d * (Double(i) * Body.probeStep)
            let rel = world.ground(q.x, q.y, feet: z + 2 * run) - z
            if abs(rel - last) > Body.highestStep { break }
            last = rel
            reached = Double(i) * Body.probeStep
        }
        return reached >= 0.5 ? last / reached : nil
    }

    /// The normal to slide along if going on along `d` would take it up or down ground
    /// steeper than `steepestClimb`: over a metre ahead, or two before a hop (so hops and steps
    /// don't climb a face a ledge at a time). Nil if it may go on.
    func tooSteep(direction d: SIMD2<Double>, hop: Bool, world: WalkerWorld) -> SIMD2<Double>? {
        let limit = tan(Body.steepestClimb * .pi / 180)
        let grade: Double
        if hop {
            let q = SIMD2(position.x, position.y) + d * 2
            grade = (world.ground(q.x, q.y, feet: position.z + 4) - position.z) / 2
            guard grade > limit else { return nil }
        } else if let g = gradeAhead(d, run: 1, world: world), abs(g) > limit {
            grade = g
        } else {
            // Nor at a slant: onto ground that steep (over a metre) any higher than here.
            let q = SIMD2(position.x, position.y) + d * 0.3
            let e = 0.5
            let g = SIMD2(world.terrain(q.x + e, q.y) - world.terrain(q.x - e, q.y),
                          world.terrain(q.x, q.y + e) - world.terrain(q.x, q.y - e))
            let rise = world.ground(q.x, q.y, feet: position.z + 1) - position.z
            guard (g * g).sum().squareRoot() > limit, rise > 0.01 else { return nil }
            grade = rise / 0.3
        }
        // Going down off ground already that steep (stood on between `steepestClimb` and
        // `slidingSlope`) is let be.
        if grade < 0, slope > Body.steepestClimb { return nil }
        let p = SIMD2(position.x, position.y) + d * 0.5
        let e = 0.5
        let g = SIMD2(world.terrain(p.x + e, p.y) - world.terrain(p.x - e, p.y),
                      world.terrain(p.x, p.y + e) - world.terrain(p.x, p.y - e))
        let n = grade > 0 ? -g : g
        let l = (n * n).sum().squareRoot()
        if l > 1e-9, (n / l * d).sum() < -0.05 { return n / l }
        return -d
    }

    /// Sliding back down: down the slope, faster up to `slideSpeed`, facing up it.
    mutating func slide(h: Double, world: WalkerWorld) {
        let x = position.x, y = position.y
        let g = SIMD2(world.terrain(x + 0.5, y) - world.terrain(x - 0.5, y), world.terrain(x, y + 0.5) - world.terrain(x, y - 0.5))
        let l = (g * g).sum().squareRoot()
        guard l > 1e-9 else { state = .walking; return }
        let down = -g / l
        let angle = atan(l)
        // Gravity along the slope less a scrabbling grip.
        let pull = Body.gravity * (sin(angle) - 0.45 * cos(angle))
        // (`slideSpeed` along the slope: less across the map.)
        let along = Swift.min((velocity * down).sum() + Swift.max(pull, 0.5) * cos(angle) * h, Body.slideSpeed * cos(angle))
        velocity = down * along
        // Facing up it.
        let target = atan2(-down.x, -down.y)
        var diff = (target - heading).truncatingRemainder(dividingBy: 2 * .pi)
        if diff > .pi { diff -= 2 * .pi } else if diff < -.pi { diff += 2 * .pi }
        heading += diff * (1 - exp(-Body.turnRate * h))
        heading = heading.truncatingRemainder(dividingBy: 2 * .pi)
        if heading < 0 { heading += 2 * .pi }
        moveHorizontally(by: velocity * h, world: world)
        let ground = world.ground(position.x, position.y, feet: position.z)
        let snap = speed * h * tan(Body.steepestSlope * .pi / 180) + 0.02
        if position.z - ground <= snap { position.z = ground }
    }

    /// Slower the deeper the water: full speed to 10 cm, a third of it at the deepest.
    static func wadingFactor(depth: Double) -> Double {
        1 - 0.65 * Swift.min(Swift.max((depth - 0.1) / (deepestWading - 0.1), 0), 1)
    }

    /// Slope, depth and the state that follows from them (on the ground).
    mutating func classify(_ world: WalkerWorld) {
        let x = position.x, y = position.y
        // Over a metre of the terrain (colliders are steps, not slopes).
        let gx = world.terrain(x + 0.5, y) - world.terrain(x - 0.5, y)
        let gy = world.terrain(x, y + 0.5) - world.terrain(x, y - 0.5)
        slope = atan((gx * gx + gy * gy).squareRoot()) * 180 / .pi
        depth = world.seaLevel - world.ground(x, y, feet: position.z)
        if depth > 0.1 {
            state = .wading
        } else if slope > Body.slidingSlope || (state == .sliding && slope > Body.steadySlope) {
            state = .sliding
        } else if slope > Body.walkableSlope + 0.5 {
            state = .scrambling
        } else {
            state = .walking
        }
    }

    enum Ahead: Equatable {
        case free
        /// Hop to there, the arc clearing `top`.
        case hop(to: SIMD3<Double>, top: Double)
        /// Can't go on: the unit normal (horizontal, towards the body) of what blocks.
        case blocked(normal: SIMD2<Double>)
    }

    /// How far the footprint reaches from its centre along `d`.
    func frontExtent(_ d: SIMD2<Double>) -> Double {
        let f = SIMD2(sin(heading), cos(heading))
        return Body.radius + Body.halfSpine * abs((f * d).sum())
    }

    /// Looks along `d` from the centre for a rise or drop steeper than 70° that the front
    /// meets within `reach`, and for water too deep to wade.
    func probe(direction d: SIMD2<Double>, reach: Double, world: WalkerWorld) -> Ahead {
        let p = SIMD2(position.x, position.y)
        let z = position.z
        let ds = Body.probeStep
        let front = frontExtent(d)
        // The centre may not go into water deeper than the body wades.
        let next = p + d * reach
        if world.depth(next.x, next.y) > Body.deepestWading
            && world.depth(next.x, next.y) > world.depth(p.x, p.y) {
            return .blocked(normal: shoreNormal(at: next, d: d, world: world))
        }
        var rel: [Double] = []
        func at(_ i: Int) -> Double {
            while rel.count <= i {
                let q = p + d * (Double(rel.count) * ds)
                rel.append(world.ground(q.x, q.y, feet: z) - z)
            }
            return rel[i]
        }
        let steep = tan(Body.steepestSlope * .pi / 180) * ds
        let last = Int(((front + reach) / ds).rounded(.up))
        var k = -1
        for i in 0..<last where abs(at(i + 1) - at(i)) > steep {
            k = i
            break
        }
        guard k >= 0 else { return .free }
        // The whole steep run: the edge's height.
        let up = at(k + 1) > at(k)
        let farthest = Int(((front + reach + Body.widestGap + 1.2) / ds).rounded(.up))
        var m = k + 1
        while m < farthest, abs(at(m + 1) - at(m)) > steep, (at(m + 1) > at(m)) == up { m += 1 }
        let rise = at(m) - at(k)
        if abs(rise) <= Body.highestStep { return .free }
        let edge = p + d * (Double(k) * ds + 0.5 * ds)
        // A wall (a railing) before the edge: it's what stops the body (`penetration`), not
        // a ledge to hop up or off over it.
        if let wall = wallDistance(along: d, world: world), wall < Double(k) * ds + 0.5 * ds { return .free }

        /// A landing `beyond` metres past index j along d, on ground at most a step from
        /// where it lands and clear of every obstacle; nil if there's none.
        func landing(from j: Int, beyond: Double = 0.5) -> SIMD3<Double>? {
            let end = j + Int((beyond / ds).rounded())
            for i in j..<end where abs(at(i + 1) - at(i)) > steep { return nil }
            let q = p + d * (Double(end) * ds)
            let g = z + at(end)
            if world.depth(q.x, q.y) > Body.deepestWading { return nil }
            var landed = self
            landed.position = SIMD3(q.x, q.y, g)
            landed.heading = atan2(d.x, d.y)
            if landed.overlaps(world: world) { return nil }
            return SIMD3(q.x, q.y, g)
        }

        /// The faster it comes the further in it lands, if the ground goes on level past there.
        func carried(from j: Int, _ least: Double) -> SIMD3<Double>? {
            let extra = Swift.min(Swift.max((speed - Body.walkSpeed) * 0.2, 0), 0.6)
            if extra > 0, let to = landing(from: j, beyond: least + extra), landing(from: j, beyond: least + extra + 0.3) != nil { return to }
            return landing(from: j, beyond: least) ?? landing(from: j)
        }

        if up {
            if rise <= Body.highestHop, let to = carried(from: m, 0.5) { return .hop(to: to, top: z + rise) }
        } else {
            // A gap: the ground back within a step of this level within a metre.
            var j = m
            while j < farthest - 12, Double(j - k) * ds <= Body.widestGap {
                if abs(at(j)) <= Body.highestStep && abs(at(j + 1) - at(j)) <= steep {
                    if let to = carried(from: j, 0.5) { return .hop(to: to, top: z + Swift.max(at(j), 0)) }
                    break
                }
                j += 1
            }
            if -rise <= Body.highestHop, let to = carried(from: m, 0.65) { return .hop(to: to, top: z) }
            // Off the top of a collider it could climb: down it (`descent`), or dropped from it.
            // The collider blocks at the foot of its side (unlike a ledge a hop high), so it
            // lands with its whole footprint clear of it.
            if -rise <= Body.highestClimb, world.boxes.contains(where: { $0.contains(p.x, p.y) && abs($0.top - z) < 0.02 }),
               let to = landing(from: m, beyond: Body.radius + Body.halfSpine + 0.05) {
                return .hop(to: to, top: z)
            }
        }
        return .blocked(normal: edgeNormal(at: edge, d: d, up: up, world: world))
    }

    /// How far along `d` from the centre the first collider that would block the body begins
    /// (a building's wall, a railing, a tall box), or nil if none is within 4 m.
    func wallDistance(along d: SIMD2<Double>, world: WalkerWorld) -> Double? {
        let p = SIMD2(position.x, position.y), z = position.z
        var nearest: Double?
        for b in world.boxes where world.blocks(b, feet: z, height: height) {
            let q = b.local(p)
            let dl = SIMD2((d * b.axis).sum(), d.x * b.axis.y - d.y * b.axis.x)
            var enter = -Double.infinity, leave = Double.infinity, missed = false
            for i in 0..<2 {
                if abs(dl[i]) < 1e-9 {
                    if abs(q[i]) >= b.half[i] { missed = true }
                    continue
                }
                let t1 = (-b.half[i] - q[i]) / dl[i], t2 = (b.half[i] - q[i]) / dl[i]
                enter = Swift.max(enter, Swift.min(t1, t2))
                leave = Swift.min(leave, Swift.max(t1, t2))
            }
            guard !missed, enter <= leave, leave > 0, enter < 4 else { continue }
            nearest = Swift.min(nearest ?? .infinity, Swift.max(enter, 0))
        }
        return nearest
    }

    /// Looks round the footprint (every 45°) for an edge it may not cross that the travel
    /// brings it onto: approached at a slant, the probe along the travel sees a cliff's foot
    /// only once the body is on it. Returns the normal to slide along, or nil.
    func sideBlock(h: Double, world: WalkerWorld) -> SIMD2<Double>? {
        let p = SIMD2(position.x, position.y)
        let z = position.z
        let ds = Body.probeStep
        let steep = tan(Body.steepestSlope * .pi / 180) * ds
        for k in 0..<8 {
            let a = Double(k) * .pi / 4
            let d = SIMD2(sin(a), cos(a))
            let toward = (velocity * d).sum() * h
            guard toward > 1e-9 else { continue }
            let reach = frontExtent(d) + toward
            var previous = world.ground(p.x, p.y, feet: z) - z
            var i = 1
            while Double(i - 1) * ds < reach {
                let q = p + d * (Double(i) * ds)
                let rel = world.ground(q.x, q.y, feet: z) - z
                if abs(rel - previous) > steep {
                    // The whole run: a step it may cross, else an edge.
                    var top = rel, j = i + 1, last = rel
                    while j < i + 40 {
                        let r = p + d * (Double(j) * ds)
                        let next = world.ground(r.x, r.y, feet: z) - z
                        guard abs(next - last) > steep, (next > last) == (rel > previous) else { break }
                        last = next
                        top = next
                        j += 1
                    }
                    if abs(top - previous) > Body.highestStep {
                        let edge = p + d * ((Double(i) - 0.5) * ds)
                        let normal = edgeNormal(at: edge, d: d, up: rel > previous, world: world)
                        // (Not one it's going along: on a narrow top it would never get off.)
                        if (velocity * normal).sum() < -0.01 * speed { return normal }
                    }
                    break
                }
                previous = rel
                i += 1
            }
        }
        return nil
    }

    /// The horizontal normal of a rise (pointing down it) or a drop's edge (pointing back up
    /// onto the level), towards the body; straight back along d where the ground can't tell.
    func edgeNormal(at q: SIMD2<Double>, d: SIMD2<Double>, up: Bool, world: WalkerWorld) -> SIMD2<Double> {
        let e = 0.1, z = position.z
        let g = SIMD2(world.ground(q.x + e, q.y, feet: z) - world.ground(q.x - e, q.y, feet: z),
                      world.ground(q.x, q.y + e, feet: z) - world.ground(q.x, q.y - e, feet: z))
        let n = up ? -g : g
        let l = (n * n).sum().squareRoot()
        guard l > 1e-9 else { return -d }
        let unit = n / l
        return (unit * d).sum() < -0.05 ? unit : -d
    }

    /// Towards the shore: up the sea floor.
    func shoreNormal(at q: SIMD2<Double>, d: SIMD2<Double>, world: WalkerWorld) -> SIMD2<Double> {
        let e = 0.5
        let g = SIMD2(world.terrain(q.x + e, q.y) - world.terrain(q.x - e, q.y),
                      world.terrain(q.x, q.y + e) - world.terrain(q.x, q.y - e))
        let l = (g * g).sum().squareRoot()
        guard l > 1e-9 else { return -d }
        let unit = g / l
        return (unit * d).sum() < -0.05 ? unit : -d
    }

    // ---- Collisions ----

    /// Moves by `delta`, then pushes the footprint out of walls, tall colliders and trunks;
    /// the velocity loses what pointed into them (sliding along).
    mutating func moveHorizontally(by delta: SIMD2<Double>, world: WalkerWorld) {
        position.x += delta.x
        position.y += delta.y
        for _ in 0..<4 {
            guard let push = penetration(world: world) else { break }
            position.x += push.x
            position.y += push.y
            let l = (push * push).sum().squareRoot()
            let n = push / l
            let into = (velocity * n).sum()
            if into < 0 { velocity -= n * into }
        }
    }

    func overlaps(world: WalkerWorld) -> Bool { penetration(world: world) != nil }

    /// The push that most frees the footprint from what it overlaps, or nil if it is clear.
    func penetration(world: WalkerWorld) -> SIMD2<Double>? {
        var total = SIMD2<Double>(0, 0)
        var any = false
        let z = position.z
        for c in footprint() {
            var best = SIMD2<Double>(0, 0), deepest = 0.0
            func consider(_ closest: SIMD2<Double>, _ inflate: Double) {
                let away = c - closest
                let dist = (away * away).sum().squareRoot()
                let depth = Body.radius + inflate - dist
                if depth > deepest, dist > 1e-9 {
                    deepest = depth
                    best = away / dist * depth
                }
            }
            for w in world.walls where w.top > z + Body.highestStep {
                consider(w.closest(c), w.halfThickness)
            }
            for t in world.trunks {
                consider(SIMD2(t.x, t.y), t.radius)
            }
            for b in world.boxes where world.blocks(b, feet: z, height: height) {
                let q = b.local(c)
                if abs(q.x) < b.half.x && abs(q.y) < b.half.y {
                    // Inside: out through the nearest side.
                    let gx = b.half.x - abs(q.x), gy = b.half.y - abs(q.y)
                    let out = gx < gy ? SIMD2(q.x < 0 ? -1.0 : 1.0, 0) : SIMD2(0, q.y < 0 ? -1.0 : 1.0)
                    let depth = Swift.min(gx, gy) + Body.radius
                    if depth > deepest {
                        deepest = depth
                        best = (b.world(out) - b.centre) * depth
                    }
                } else {
                    consider(b.closest(c), 0)
                }
            }
            // A ramp's sides where its top is over a hop above the feet (under a flight of
            // stairs, or beside its upper end): fended off like a tall collider.
            for r in world.ramps where r.box.bottom < z + height {
                let q = r.box.local(c)
                let inside = abs(q.x) < r.box.half.x && abs(q.y) < r.box.half.y
                let near = r.box.closest(c)
                guard r.surface(near.x, near.y) > z + Body.highestHop + 1e-6 else { continue }
                if inside {
                    let gx = r.box.half.x - abs(q.x), gy = r.box.half.y - abs(q.y)
                    let out = gx < gy ? SIMD2(q.x < 0 ? -1.0 : 1.0, 0) : SIMD2(0, q.y < 0 ? -1.0 : 1.0)
                    let depth = Swift.min(gx, gy) + Body.radius
                    if depth > deepest {
                        deepest = depth
                        best = (r.box.world(out) - r.box.centre) * depth
                    }
                } else {
                    consider(near, 0)
                }
            }
            if deepest > 1e-9 {
                // The deepest of the circles decides (summing would double-push a wall that
                // two circles touch).
                if deepest > (total * total).sum().squareRoot() { total = best }
                any = true
            }
        }
        return any ? total : nil
    }

    // ---- Pose ----

    /// How the body sits on the ground: feet's centre, heading, pitch (nose up positive) and
    /// roll (right side down positive), from the ground under its four corners.
    public struct Pose: Sendable, Equatable {
        public var position: SIMD3<Double>
        public var heading: Double
        public var pitch: Double
        public var roll: Double

        public init(position: SIMD3<Double>, heading: Double, pitch: Double = 0, roll: Double = 0) {
            self.position = position
            self.heading = heading
            self.pitch = pitch
            self.roll = roll
        }
    }

    public func pose(world: WalkerWorld) -> Pose {
        guard hop == nil, climb == nil, state != .falling else { return Pose(position: position, heading: heading) }
        let f = SIMD2(sin(heading), cos(heading)), r = SIMD2(f.y, -f.x)
        let c = SIMD2(position.x, position.y), z = position.z
        func g(_ q: SIMD2<Double>) -> Double { world.ground(q.x, q.y, feet: z) }
        let front = g(c + f * 0.5), back = g(c - f * 0.5)
        let right = g(c + r * 0.25), left = g(c - r * 0.25)
        let limit = 35 * Double.pi / 180
        let pitch = Swift.min(Swift.max(atan2(front - back, 1.0), -limit), limit)
        let roll = Swift.min(Swift.max(atan2(left - right, 0.5), -limit), limit)
        return Pose(position: position, heading: heading, pitch: pitch, roll: roll)
    }
}
