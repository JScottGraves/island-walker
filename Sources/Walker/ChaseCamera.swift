import Foundation
import simd

/// The third-person chase camera (and the first-person eye it blends into): over the body's
/// right shoulder, the mouse orbiting it, the scroll wheel setting how far back it stands.
///
/// It follows the body with a spring (it lags a little behind a sudden move) while the mouse
/// turns it at once; running with the mouse left alone, it swings round behind the body. On
/// its way back from the pivot it stops short of the ground (keeping the walker's near-plane
/// clearance, so it never looks through a cliff), walls, tall colliders and trunks: pulled in
/// at once, easing back out over a second or two. Close up the body fades out. A collider
/// behind the body it can't stand back past (the container it has just dropped off) it rises
/// over instead, up to `highestLift`, looking down at the pivot.
///
/// Indoors: under a ceiling it stands no farther back than `indoorDistance`; it eases in ahead
/// of a wall coming up behind (`softClearance`) and the pivot in off the shoulder beside one,
/// snapping only at the hard `clearance` (past the near plane's corners); a sudden pull in
/// (a doorway) glides over a few frames where the way stays clear. Indoors (a ceiling over the
/// body and round it, not a roof's eaves), where it can't stand `crampedBelow` back for a
/// moment (a stairwell) it goes to first person on its own, and back out once it could stand
/// `roomyAt` back for a moment. Outdoors it never does: on a catwalk it hangs out over the
/// railing (over a box's top it keeps only `overTop`).
///
/// Free look (left button held): the mouse orbits the camera while steering keeps the heading
/// it had at the press, and running doesn't swing it; let go and it swings back behind the body
/// over `swingBack`, eased in and out the short way round, steering handing back to the camera
/// when it gets there (or at once, if the mouse moves it first).
public struct ChaseCamera: Sendable {
    /// Where it looks: radians clockwise from north, and up from the horizon.
    public var yaw: Double
    public var pitch: Double
    /// How far behind the pivot it would stand (scroll wheel).
    public var distance = ChaseCamera.defaultDistance
    /// V: the eye in the head instead (blended over `switchTime`).
    public var firstPerson = false

    public static let defaultDistance = 3.5
    public static let nearest = 1.5
    public static let farthest = 8.0
    /// The pivot: above the feet and to the right of the view.
    public static let pivotHeight = 1.6
    public static let pivotRight = 0.4
    /// Standing up (Q) the pivot rises this much more (m), with the body's head.
    public static let uprightRise = 0.5
    /// First person: the eye in the head, ahead of the feet's centre and above them.
    public static let firstPersonEye = 1.0
    public static let firstPersonAhead = 0.45
    public static let switchTime = 0.3
    /// How far from what it may not see into the camera keeps (m): past the near plane's
    /// corners (0.3 m ahead, 60° tall at 16:9: 0.46 m from the eye), or they cut into a wall.
    public static let clearance = 0.5
    /// Nearer than this it starts easing in (or the pivot in off the shoulder) before it must
    /// (m): indoors a wall coming up behind draws it in smoothly, not with a jump.
    public static let softClearance = 0.7
    /// How far over a box's top it keeps (m).
    public static let overTop = 0.25
    /// How fast it eases in, and the pivot across, ahead of the hard limits (1/s).
    static let easeIn = 4.0
    static let pitchRange = -1.25...1.1
    /// Free look's swing back behind the body (s).
    public static let swingBack = 0.5

    /// The spring-smoothed pivot, the distance collisions leave it, and first person's share.
    var pivot: SIMD3<Double>?
    var pivotVelocity = SIMD3<Double>(0, 0, 0)
    /// The pivot's eased offset to the right of the view (m): `pivotRight` in the open, less
    /// beside a wall.
    var shoulder = ChaseCamera.pivotRight
    public private(set) var allowed = ChaseCamera.defaultDistance
    var current: Double?
    /// How far it's raised over a collider behind the body (m), eased.
    public private(set) var lift = 0.0
    /// The most it rises over a collider (m), and how fast it rises and settles back (s).
    public static let highestLift = 3.0
    static let liftEase = (up: 0.12, down: 0.8)
    /// Raised, it must see this far under the pivot (m): the body to its hips, not just the head.
    public static let sightDrop = 1.0
    var blend = 0.0
    /// Indoors where there's no room to stand back (a stairwell): first person on its own,
    /// until there's room again for long enough (`roomy`).
    public private(set) var cramped = false
    var roomy = 0.0
    /// The eye it showed last frame (before first person's blend), to glide from.
    var lastEye: SIMD3<Double>?
    /// After a pull in it can't glide (a doorway), it waits this long before easing back out,
    /// so it doesn't pump in and out (s).
    var holdOut = 0.0
    /// How long it's stood close enough behind the body to see through it (s).
    var closeFor = 0.0
    /// How far the first-person eye is drawn back from the head towards the body's middle
    /// (0–1), off a wall the head is pressed to.
    var headPull = 0.0
    /// How long it's had no room to stand back (s), and how long before that's first person.
    var tightFor = 0.0
    static let tightFor = 0.2
    /// Closer than this it goes to first person on its own (m), and back out once it could
    /// stand this far back for `roomyFor` seconds.
    public static let crampedBelow = 0.9
    public static let roomyAt = 1.4
    static let roomyFor = 0.4
    /// Under a roof or a floor above it stands no farther back than this (m), eased in.
    public static let indoorDistance = 2.2
    var idle = 0.0
    /// The heading steering keeps while free look holds or swings back.
    var frozen: Double?
    public private(set) var freeLooking = false
    /// The swing back: the offset from behind the body it started at, and how far along it is.
    var swing: (offset: Double, t: Double)?

    public init(yaw: Double, pitch: Double) {
        self.yaw = yaw
        self.pitch = pitch
    }

    /// Turns the view (radians); resets the idle clock the swing waits on.
    public mutating func look(yaw dy: Double, pitch dp: Double) {
        yaw = (yaw + dy).truncatingRemainder(dividingBy: 2 * .pi)
        if yaw < 0 { yaw += 2 * .pi }
        pitch = Swift.min(Swift.max(pitch + dp, ChaseCamera.pitchRange.lowerBound), ChaseCamera.pitchRange.upperBound)
        if dy != 0 || dp != 0 {
            idle = 0
            // The mouse during the swing back: it's the player's camera again at once.
            if swing != nil { swing = nil; frozen = nil }
        }
    }

    /// What WASD steers by: the camera's heading, or the one free look froze.
    public var steeringYaw: Double { frozen ?? yaw }

    /// Left button down: the camera orbits on its own; steering keeps its heading.
    public mutating func beginFreeLook() {
        frozen = steeringYaw
        freeLooking = true
        swing = nil
    }

    /// Left button up: swing back behind the body (in `update`).
    public mutating func endFreeLook() {
        guard freeLooking else { return }
        freeLooking = false
        swing = (Double.nan, 0)
    }

    static func wrapped(_ a: Double) -> Double {
        var d = a.truncatingRemainder(dividingBy: 2 * .pi)
        if d > .pi { d -= 2 * .pi } else if d < -.pi { d += 2 * .pi }
        return d
    }

    /// Scroll: positive moves the camera back.
    public mutating func zoom(by metres: Double) {
        distance = Swift.min(Swift.max(distance + metres, ChaseCamera.nearest), ChaseCamera.farthest)
    }

    public struct View: Sendable {
        public var eye: SIMD3<Double>
        public var forward: SIMD3<Double>
        /// 1 drawn solid, 0 not at all (dithered between).
        public var bodyOpacity: Double
        /// The pivot (smoothed) and the distance back it stands, for the debug overlay.
        public var pivot: SIMD3<Double>
        public var distance: Double
    }

    public var forward: SIMD3<Double> { SIMD3(sin(yaw) * cos(pitch), cos(yaw) * cos(pitch), sin(pitch)) }

    /// `eye`: first person's eye in the body frame (Standing's, following the head), or the
    /// walking head's (`firstPersonAhead`, `firstPersonEye`).
    public mutating func update(body: Body, world: WalkerWorld, running: Bool, dt: Double,
                                eye headEye: SIMD3<Double>? = nil) -> View {
        idle += dt
        if var sw = swing {
            // Eased (smoothstep) from where free look left it to behind the body, which it tracks.
            if sw.offset.isNaN { sw.offset = Self.wrapped(yaw - body.heading) }
            sw.t = Swift.min(sw.t + dt / ChaseCamera.swingBack, 1)
            let e = sw.t * sw.t * (3 - 2 * sw.t)
            yaw = body.heading + sw.offset * (1 - e)
            yaw = yaw.truncatingRemainder(dividingBy: 2 * .pi)
            if yaw < 0 { yaw += 2 * .pi }
            if sw.t >= 1 { swing = nil; frozen = nil; idle = 0 } else { swing = sw }
        }
        // Running with the mouse left alone: swing round behind.
        if running && body.speed > 1 && idle > 0.8 && !firstPerson && frozen == nil {
            var diff = (body.heading - yaw).truncatingRemainder(dividingBy: 2 * .pi)
            if diff > .pi { diff -= 2 * .pi } else if diff < -.pi { diff += 2 * .pi }
            yaw += diff * (1 - exp(-1.5 * dt))
        }
        let f = forward
        let right = SIMD3(cos(yaw), -sin(yaw), 0)
        let middle = body.position + SIMD3(0, 0, ChaseCamera.pivotHeight + ChaseCamera.uprightRise * body.uprightShare)
        // Over the shoulder as far as a wall beside it leaves room, eased there.
        var room = 0.0
        for k in stride(from: 4, through: 0, by: -1) {
            let o = ChaseCamera.pivotRight * Double(k) / 4
            if clear(middle + right * o, world: world, clearance: ChaseCamera.softClearance) { room = o; break }
        }
        shoulder += (room - shoulder) * (1 - exp(-ChaseCamera.easeIn * dt))
        let target = middle + right * shoulder
        // A critically damped spring after the pivot (lag, no overshoot).
        if var p = pivot {
            let omega = 12.0
            let a = (target - p) * (omega * omega) - pivotVelocity * (2 * omega)
            pivotVelocity += a * dt
            p += pivotVelocity * dt
            // Never more than a metre behind (a hop, a teleport).
            let off = target - p
            let l = simd_length(off)
            if l > 1 { p = target - off / l }
            pivot = p
        } else {
            pivot = target
        }
        var p = pivot ?? target
        // Never in a wall: the shoulder offset eases in ahead of a wall beside it; if the
        // pivot's still too near one (lagging round a corner, a wall at the body's side), it's
        // moved out from it.
        if !clear(p, world: world) {
            // Out from what it's in (continuously, so it doesn't jump), else to the middle.
            let out = pushedOut(p, world: world)
            p = clear(out, world: world) ? out : pushedOut(middle, world: world)
        }

        // How far back it may go along the view: marched out from the pivot, rising over a
        // collider in the way (not the ground, walls or trunks).
        allowed = 0
        var rise = 0.0
        // How far back it stands before anything makes it rise.
        var unraised: Double? = nil
        let step = 0.1
        var s = step
        let up = SIMD3<Double>(0, 0, 1)
        while s <= distance + 1e-9 {
            var q = p - f * s + up * rise
            if !clear(q, world: world) {
                if rise == 0 && unraised == nil { unraised = allowed }
                let more = colliderRise(q, world: world, feet: body.position.z)
                guard more > 0, rise + more <= ChaseCamera.highestLift, clear(q + up * more, world: world),
                      !Self.covered(q, by: more, world: world) else { break }
                rise += more
                q += up * more
            }
            allowed = s
            s += step
        }
        if allowed >= distance - step { allowed = distance }
        // Raised over a collider, it must also see the body past it (dropped off a container,
        // the roof's far edge would hide it): higher, then closer, until it does.
        if rise > 0 {
            let near = world.boxes.filter { b in
                let d = b.closest(SIMD2(p.x, p.y)) - SIMD2(p.x, p.y)
                return (d * d).sum().squareRoot() < distance + 1 && b.top > p.z - 3
            }
            // The hips if it can, else the pivot (at the container's very foot the hips need
            // more than `highestLift`).
            var found = false
            search: for drop in [ChaseCamera.sightDrop, 0] {
                var s = allowed
                while s >= ChaseCamera.nearest - 1e-9 {
                    var r = 0.0
                    while r <= ChaseCamera.highestLift + 1e-9 {
                        let q = p - f * s + up * r
                        if clear(q, world: world), !near.contains(where: { Self.hides($0, from: q, to: p - up * drop) }),
                           !near.contains(where: { Self.hides($0, from: q, to: p, raise: 0) }) {
                            allowed = s
                            rise = r
                            found = true
                            break search
                        }
                        r += step
                    }
                    s -= step
                }
            }
            // Nowhere raised sees the body (a ceiling over it, a narrow stairwell): pulled in
            // as close as it must be, unraised, rather than left over a roof or up through a floor.
            if !found {
                allowed = unraised ?? allowed
                rise = 0
            }
        }
        let wanted = Swift.min(distance, allowed)
        // Where it eases to: short of a wall by the soft clearance (unraised), never past the
        // hard limit, which it's held to at once.
        // Under a ceiling (a box overhead within 3 m of the pivot): closer in.
        // (The body under it and the ground a metre round it on at least two sides: not just
        // the pivot under a roof's eaves over a catwalk. A stairwell counts up to the floor two
        // storeys up.)
        let overhead = world.boxes.filter { $0.bottom > p.z && $0.bottom < p.z + 4.5 }
        func covered(_ x: Double, _ y: Double) -> Bool { overhead.contains { $0.contains(x, y) } }
        let bx = body.position.x, by = body.position.y
        let indoors = covered(bx, by)
            && [covered(bx + 1, by), covered(bx - 1, by), covered(bx, by + 1), covered(bx, by - 1)].filter { $0 }.count >= 2
        var soft = indoors ? Swift.min(wanted, ChaseCamera.indoorDistance) : wanted
        if rise == 0 {
            // Not drawn in by what's already that near the pivot (walking along a wall), only
            // by coming nearer to something.
            let margin = Swift.max(ChaseCamera.clearance, Swift.min(ChaseCamera.softClearance, gap(p, world: world) - 0.02))
            let reach = soft
            var s = step
            soft = 0
            while s <= reach + 1e-9, clear(p - f * s, world: world, clearance: margin) {
                soft = s
                s += step
            }
            soft = Swift.max(soft, Swift.min(reach, 0.6))
        }
        holdOut = Swift.max(0, holdOut - dt)
        if let c = current {
            if c < soft {
                if holdOut == 0 { current = c + (soft - c) * (1 - exp(-1.5 * dt)) }
            } else {
                current = c + (soft - c) * (1 - exp(-ChaseCamera.easeIn * dt))
            }
            current = Swift.min(current ?? wanted, wanted)
        } else {
            current = soft
        }
        // Outdoors, held under a metre behind the body (a wall at its back: facing a catwalk's
        // railing from beside the cab), it climbs over the head to look down past it, rather
        // than through it.
        if !indoors, let c = current, c < 1.0 {
            var r = rise
            while r < ChaseCamera.highestLift, Self.distanceToBody(p - f * c + up * r, body: body) < 1.0 {
                guard clear(p - f * c + up * (r + 0.1), world: world) else { break }
                r += 0.1
            }
            rise = r
        }
        lift += (rise - lift) * (1 - exp(-dt / (rise > lift ? ChaseCamera.liftEase.up : ChaseCamera.liftEase.down)))
        var eye = p - f * (current ?? wanted) + up * lift
        // Easing out (back or down) never carries it into what it may not see: then it goes
        // straight to where it may stand.
        if !clear(eye, world: world) {
            current = wanted
            lift = rise
            eye = p - f * wanted + up * rise
        }
        // The walker's near-plane rule: ground near the eye stays well below it.
        eye.z = Walker.eyeZ(x: eye.x, y: eye.y, feet: eye.z, eyeHeight: 0, ground: world.terrain)
        // A sudden pull in (through a doorway the line back from the pivot no longer clears):
        // it glides there over a few frames instead, as long as the way it goes stays clear of
        // walls by the near plane's reach and it still sees the pivot.
        if let last = lastEye, simd_length(eye - last) > 0.12 {
            let glide = last + (eye - last) * (1 - exp(-12 * dt))
            let seen = !world.boxes.contains { Self.hides($0, from: glide, to: p, raise: 0) }
            if seen && clear(glide, world: world, clearance: 0.46) { eye = glide } else { holdOut = 1.0 }
        }
        lastEye = eye

        // Cramped: first person on its own once it may stand no more than `crampedBelow` back
        // (the hard limit; easing in ahead of walls doesn't count); back out
        // when it could stand `roomyAt` back (by the hard limit) for `roomyFor`.
        // (Or held so close it would see through the body for a moment: against a wall.)
        closeFor = (current ?? wanted) < 1.0 ? closeFor + dt : 0
        tightFor = wanted < ChaseCamera.crampedBelow ? tightFor + dt : 0
        // Only indoors (a ceiling well over the body): out on a catwalk or a balcony it stays
        // third person, pulled in for a moment where a corner gets in the way.
        if !indoors { tightFor = 0; closeFor = 0 }
        if !cramped && (tightFor > ChaseCamera.tightFor || closeFor > 0.3) && Swift.min(distance, ChaseCamera.roomyAt) > ChaseCamera.crampedBelow {
            cramped = true
            roomy = 0
        } else if cramped {
            roomy = Swift.min(soft, wanted) >= Swift.min(distance, ChaseCamera.roomyAt) - 1e-9 ? roomy + dt : 0
            if roomy >= ChaseCamera.roomyFor { cramped = false }
        }
        // First person: the eye in the head, blended in and out.
        let goal = firstPerson || cramped ? 1.0 : 0.0
        let rate = dt / ChaseCamera.switchTime
        blend = blend < goal ? Swift.min(goal, blend + rate) : Swift.max(goal, blend - rate)
        let e = headEye ?? SIMD3(0, ChaseCamera.firstPersonAhead, ChaseCamera.firstPersonEye)
        var head = body.position + SIMD3(cos(body.heading), -sin(body.heading), 0) * e.x
            + SIMD3(sin(body.heading), cos(body.heading), 0) * e.y + SIMD3(0, 0, e.z)
        // The head pressed to a wall (looking out of a window under it): the eye drawn back
        // towards the body's middle, as far as the near plane's corners need to clear the wall,
        // promptly but not in one jump.
        var need = 0.0
        if blend > 0 {
            let middle = body.position + SIMD3(0, 0, e.z)
            while need < 1, !clear(head + (middle - head) * need, world: world, clearance: 0.46) { need += 0.1 }
            need = Swift.min(need, 1)
            let rate = need > headPull ? 4.0 : 1.5     // of the way back a second
            headPull = need > headPull ? Swift.min(need, headPull + rate * dt) : Swift.max(need, headPull - rate * dt)
            head += (middle - head) * headPull
        } else {
            headPull = 0
        }
        let t = blend * blend * (3 - 2 * blend)
        let shown = eye + (head - eye) * t
        // Raised, it looks down at the pivot (unraised that's the view's own direction).
        var look = f
        if lift > 1e-6, let d = Optional(p - eye), simd_length(d) > 0.5 {
            look = simd_normalize(simd_normalize(d) * (1 - t) + f * t)
        }

        // Faded out under a metre from the body, gone in first person.
        let near = Self.distanceToBody(shown, body: body)
        var opacity = Swift.min(Swift.max((near - 0.3) / 0.7, 0), 1)
        opacity *= 1 - Swift.min(blend / 0.5, 1)
        return View(eye: shown, forward: look, bodyOpacity: opacity, pivot: p, distance: current ?? wanted)
    }

    /// Whether the camera may stand at q: clear of the ground (by the near-plane clearance's
    /// headroom round it), walls, tall colliders and trunks.
    func clear(_ q: SIMD3<Double>, world: WalkerWorld, clearance: Double = ChaseCamera.clearance) -> Bool {
        if world.terrain(q.x, q.y) + Walker.headroom > q.z { return false }
        for k in 0..<8 {
            let a = Double(k) * .pi / 4
            let r = Walker.nearClearance
            if world.terrain(q.x + r * sin(a), q.y + r * cos(a)) + Walker.headroom > q.z { return false }
        }
        let xy = SIMD2(q.x, q.y)
        let c = clearance
        for w in world.walls where q.z < w.top + c {
            let d = w.closest(xy) - xy
            if (d * d).sum().squareRoot() < w.halfThickness + c { return false }
        }
        // Over a box's top it keeps only `overTop` (a railing it looks out over: the full
        // clearance there leaves no room on a narrow catwalk).
        for b in world.boxes where q.z > b.bottom - c && q.z < b.top + Swift.min(c, ChaseCamera.overTop) && b.top > q.z - 3 {
            let d = b.closest(xy) - xy
            if (d * d).sum().squareRoot() < c { return false }
        }
        for t in world.trunks {
            if hypot(t.x - q.x, t.y - q.y) < t.radius + c && q.z < world.terrain(t.x, t.y) + 4 { return false }
        }
        return true
    }

    /// How far q is from the nearest box beside, over or under it (m; up to 2).
    func gap(_ q: SIMD3<Double>, world: WalkerWorld) -> Double {
        let xy = SIMD2(q.x, q.y)
        var g = 2.0
        for w in world.walls where q.z < w.top + 2 {
            let d = w.closest(xy) - xy
            g = Swift.min(g, (d * d).sum().squareRoot() - w.halfThickness)
        }
        for b in world.boxes where q.z > b.bottom - 2 && q.z < b.top + 2 {
            let d = b.closest(xy) - xy
            g = Swift.min(g, Swift.max((d * d).sum().squareRoot(), b.bottom - q.z, q.z - b.top))
        }
        return g
    }

    /// q moved out sideways from the boxes whose sides are nearer than the clearance (not
    /// from one it's inside), to the clearance.
    func pushedOut(_ q: SIMD3<Double>, world: WalkerWorld) -> SIMD3<Double> {
        let c = ChaseCamera.clearance
        var xy = SIMD2(q.x, q.y)
        for _ in 0..<3 {
            for b in world.boxes where q.z > b.bottom - c && q.z < b.top + c {
                let d = xy - b.closest(xy)
                let l = (d * d).sum().squareRoot()
                if l > 1e-6 && l < c { xy += d / l * (c - l + 0.001) }
            }
        }
        return SIMD3(xy.x, xy.y, q.z)
    }

    /// How far q must rise to clear the colliders that keep it out (0 if none does): over the
    /// top of each, with the clearance to spare.
    func colliderRise(_ q: SIMD3<Double>, world: WalkerWorld, feet: Double = -.infinity) -> Double {
        let xy = SIMD2(q.x, q.y), c = ChaseCamera.clearance
        var rise = 0.0
        for b in world.boxes where q.z > b.bottom - c && q.z < b.top + c && b.top > q.z - 3 {
            let d = b.closest(xy) - xy
            guard (d * d).sum().squareRoot() < c else { continue }
            // Never over a wall (a building's walls run up to the floor above), nor over what
            // doesn't stand on the body's own floor: a roof's eaves, the floor above.
            if b.wall || b.bottom > feet + 0.5 { return 0 }
            rise = Swift.max(rise, b.top + c + 0.01 - q.z)
        }
        return rise
    }

    /// Whether a box hangs over q within `rise` (and the clearance) above it: a floor or a
    /// ceiling the camera would rise through.
    static func covered(_ q: SIMD3<Double>, by rise: Double, world: WalkerWorld) -> Bool {
        let c = ChaseCamera.clearance
        return world.boxes.contains { b in
            b.bottom > q.z && b.bottom < q.z + rise + c && b.contains(q.x, q.y)
        }
    }

    /// Whether box b (its top raised `raise`) stands between a and c: a slab test in its own frame.
    static func hides(_ b: ColliderBox, from a: SIMD3<Double>, to c: SIMD3<Double>, raise: Double = 0.1) -> Bool {
        func local(_ q: SIMD3<Double>) -> SIMD3<Double> {
            let l = b.local(SIMD2(q.x, q.y))
            return SIMD3(l.x, l.y, q.z)
        }
        let o = local(a), e = local(c) - o
        let lo = SIMD3(-b.half.x, -b.half.y, b.bottom), hi = SIMD3(b.half.x, b.half.y, b.top + raise)
        var t0 = 0.0, t1 = 1.0
        for i in 0..<3 {
            if abs(e[i]) < 1e-12 {
                if o[i] < lo[i] || o[i] > hi[i] { return false }
                continue
            }
            var ta = (lo[i] - o[i]) / e[i], tb = (hi[i] - o[i]) / e[i]
            if ta > tb { swap(&ta, &tb) }
            t0 = Swift.max(t0, ta)
            t1 = Swift.min(t1, tb)
            if t0 > t1 { return false }
        }
        return true
    }

    /// From q to the stand-in body's box (1.2 × 0.6 m, a metre tall, on the feet).
    static func distanceToBody(_ q: SIMD3<Double>, body: Body) -> Double {
        let f = SIMD2(sin(body.heading), cos(body.heading)), r = SIMD2(f.y, -f.x)
        let d = SIMD2(q.x - body.position.x, q.y - body.position.y)
        let along = (d * f).sum(), across = (d * r).sum()
        let up = q.z - body.position.z
        let ex = Swift.max(abs(along) - 0.6, 0), ey = Swift.max(abs(across) - 0.3, 0)
        let ez = Swift.max(Swift.max(-up, up - body.height), 0)
        return (ex * ex + ey * ey + ez * ez).squareRoot()
    }
}
