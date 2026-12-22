import Foundation
import simd
import IslandCore

/// The robot macaque's keyframed clips, made in Blender (models/robot_macaque_clips.py) and
/// exported beside its model (IslandCore's Models/robot-macaque-clips.json): for every frame
/// of each clip, each part's rigid transform in the body frame, as the gait's poses are.
///
///  * `rise` (0.8 s): from all fours up onto the hind legs;
///  * `stand` (4 s, looped): standing, the weight shifting, breathing, looking about;
///  * `shuffle` (1.3 s, looped): the slow bipedal walk at 0.5 m/s, in place;
///  * `lower` (0.6 s): back down onto the hands.
public struct Clips: Sendable {
    public enum Name: String, CaseIterable, Sendable { case rise, stand, shuffle, lower }

    public struct Clip: Sendable {
        /// Each frame's parts (the skeleton's order).
        let frames: [[simd_double4x4]]
        let fps: Double
        let skeleton: Skeleton
        /// From the first frame to the last (s). A loop's last frame is its first again.
        public var duration: Double { Double(frames.count - 1) / fps }

        /// The pose at `t` seconds, between frames (each joint's turn eased by slerp), held at
        /// the ends; a loop's time wraps round.
        public func sample(at t: Double, loop: Bool = false) -> [simd_double4x4] {
            var x = t * fps
            let last = Double(frames.count - 1)
            if loop {
                x = x.truncatingRemainder(dividingBy: last)
                if x < 0 { x += last }
            } else {
                x = Swift.min(Swift.max(x, 0), last)
            }
            let i = Swift.min(Int(x), frames.count - 2), f = x - Double(i)
            return Standing.blend(frames[i], frames[i + 1], f, skeleton: skeleton)
        }
    }

    let clips: [Name: Clip]
    public func clip(_ name: Name) -> Clip { clips[name]! }

    public enum LoadError: Error { case missing(String), malformed(String) }

    /// Reads the clips' JSON ({"fps", "parts", "clips": {name: [frame: [part: 3×4 rows]]}}),
    /// its parts matched to the skeleton's by name (any it lacks, the fingers and toes, ride
    /// on the parts they hang from).
    public init(json: Data, skeleton: Skeleton) throws {
        struct File: Decodable {
            var fps: Double
            var parts: [String]
            var clips: [String: [[[Double]]]]
        }
        let file = try JSONDecoder().decode(File.self, from: json)
        let index = file.parts.map { skeleton.index($0) }
        let given = Set(index.compactMap { $0 }), order = Standing.order(skeleton)
        var clips: [Name: Clip] = [:]
        for name in Name.allCases {
            guard let raw = file.clips[name.rawValue], raw.count >= 2 else { throw LoadError.missing(name.rawValue) }
            let frames = try raw.map { frame -> [simd_double4x4] in
                var parts = Array(repeating: matrix_identity_double4x4, count: skeleton.names.count)
                for (k, m) in frame.enumerated() {
                    guard m.count == 12 else { throw LoadError.malformed(name.rawValue) }
                    guard k < index.count, let i = index[k] else { continue }
                    parts[i] = simd_double4x4(rows: [SIMD4(m[0], m[1], m[2], m[3]), SIMD4(m[4], m[5], m[6], m[7]),
                                                     SIMD4(m[8], m[9], m[10], m[11]), SIMD4(0, 0, 0, 1)])
                }
                for i in order where !given.contains(i) {
                    if let p = skeleton.parents[i] { parts[i] = parts[p] }
                }
                return parts
            }
            clips[name] = Clip(frames: frames, fps: file.fps, skeleton: skeleton)
        }
        self.clips = clips
    }

    /// The robot macaque's clips from IslandCore's resources.
    public static func robotMacaque(skeleton: Skeleton) throws -> Clips {
        guard let url = StructureModel.resource("robot-macaque-clips", withExtension: "json") else {
            throw LoadError.missing("robot-macaque-clips.json")
        }
        return try Clips(json: Data(contentsOf: url), skeleton: skeleton)
    }
}

/// Standing up on the hind legs (Q held, Body.Stance): the clips played over the gait. As the
/// body rises the `rise` clip plays, blended in over `blendTime`; upright, `stand` and
/// `shuffle` loop, mixed by the body's speed (the shuffle's pace following it); lowering,
/// `lower` plays, and once the body is back on all fours its last frame blends out to the gait.
/// The clips stand on flat ground: the body is let down to the lower hind foot's ground and
/// the other leg bent to reach its own.
public struct Standing: Sendable {
    /// Blends between the gait and the clips (s).
    public static let blendTime = 0.25
    /// Mixing in the shuffle: fully at this speed (m/s).
    static let shuffleFull = 0.3
    /// The eye in the head, as modelled (first person upright: where the head takes it).
    static let restEye = SIMD3<Double>(0, 0.55, 1.05)

    let skeleton: Skeleton
    let clips: Clips
    /// The clips' share of the pose (0 the gait's, 1 the clips'), before easing.
    var share = 0.0
    /// The clip pose last shown (held while it blends out).
    var held: [simd_double4x4]?
    var standTime = 0.0, shuffleTime = 0.0
    /// The shuffle's share of the upright loop.
    var walking = 0.0
    /// Going from one clip to the next (rise to stand, stand to lower), the last pose of the
    /// one left, faded out over `crossfade` (s) from `fading` = 0.
    var phase = -1
    var from: [simd_double4x4]?
    var fading = 0.0
    static let crossfade = 0.2

    public init(skeleton: Skeleton, clips: Clips) {
        self.skeleton = skeleton
        self.clips = clips
    }

    /// The clips' share of the pose shown (eased: 0 the gait's).
    public var weight: Double { share * share * (3 - 2 * share) }

    /// First person's eye (body frame): in the walking head (ChaseCamera's) on all fours, in
    /// the clips' head standing, blended between.
    public private(set) var eye = SIMD3<Double>(0, ChaseCamera.firstPersonAhead, ChaseCamera.firstPersonEye)

    /// The parts for this frame: the gait's `gait` with the clips over it.
    public mutating func update(dt: Double, body: Body, gait: [simd_double4x4],
                                ground: (Double, Double) -> Double) -> [simd_double4x4] {
        var clip: [simd_double4x4]?
        switch body.stance {
        case .fours:
            clip = held
            share = Swift.max(share - dt / Self.blendTime, 0)
        case .rising(let p):
            standTime = 0
            shuffleTime = 0
            walking = 0
            clip = clips.clip(.rise).sample(at: p * clips.clip(.rise).duration)
            share = Swift.min(share + dt / Self.blendTime, 1)
        case .upright:
            let speed = body.speed
            let want = Swift.min(speed / Self.shuffleFull, 1)
            walking += (want - walking) * (1 - exp(-dt / 0.15))
            standTime += dt
            shuffleTime += dt * speed / Body.uprightSpeed
            let still = clips.clip(.stand).sample(at: standTime, loop: true)
            let step = clips.clip(.shuffle).sample(at: shuffleTime, loop: true)
            clip = Self.blend(still, step, walking * walking * (3 - 2 * walking), skeleton: skeleton)
            share = Swift.min(share + dt / Self.blendTime, 1)
        case .lowering(let p):
            clip = clips.clip(.lower).sample(at: p * clips.clip(.lower).duration)
            share = Swift.min(share + dt / Self.blendTime, 1)
        }
        if share <= 0 { held = nil }
        // A new clip starts from where the last one was left.
        let now: Int
        switch body.stance {
        case .fours: now = phase
        case .rising: now = 0
        case .upright: now = 1
        case .lowering: now = 2
        }
        if now != phase {
            from = phase >= 0 && share > 0 ? held : nil
            fading = 0
            phase = now
        }
        if let f = from, let c = clip {
            fading += dt / Self.crossfade
            if fading >= 1 { from = nil } else {
                clip = Self.blend(f, c, fading * fading * (3 - 2 * fading), skeleton: skeleton)
            }
        }
        guard var shown = clip, share > 0 else {
            eye = Self.fourEye
            return gait
        }
        if body.stance != .fours { held = shown }
        shown = footed(shown, body: body, ground: ground)
        let w = weight
        let head = Gait.apply(shown[skeleton.head], Self.restEye)
        eye = Self.fourEye + (head - Self.fourEye) * w
        return Self.blend(gait, shown, w, skeleton: skeleton)
    }

    static let fourEye = SIMD3<Double>(0, ChaseCamera.firstPersonAhead, ChaseCamera.firstPersonEye)

    // ---- Feet on the ground ----

    /// The clip pose (stood on flat ground at the feet's height) let down to the lower hind
    /// foot's ground, the other hind leg bent (two-bone IK) to lift its foot onto its own.
    func footed(_ pose: [simd_double4x4], body: Body, ground: (Double, Double) -> Double) -> [simd_double4x4] {
        let s = skeleton
        let frame = Gait.Frame(position: body.position, heading: body.heading)
        let rise = (0..<2).map { l -> Double in
            let ball = Gait.apply(pose[s.limbs[l].digits], s.neutralBall[l])
            let w = frame.world(SIMD3(ball.x, ball.y, 0))
            return ground(w.x, w.y) - body.position.z
        }
        let down = rise.min()!
        var out = pose.map { m -> simd_double4x4 in
            var m = m
            m.columns.3.z += down
            return m
        }
        for l in 0..<2 where rise[l] - down > 1e-4 {
            lift(&out, limb: l, by: rise[l] - down)
        }
        return out
    }

    /// Raises a hind foot by `by` (m), its thigh and shank turned to keep the leg joined.
    func lift(_ pose: inout [simd_double4x4], limb l: Int, by: Double) {
        let s = skeleton, limb = s.limbs[l]
        let j0 = s.pivots[limb.upper], j1 = s.pivots[limb.lower], j2 = s.pivots[limb.end]
        let hip = Gait.apply(pose[limb.upper], j0), knee = Gait.apply(pose[limb.lower], j1)
        let ankle = Gait.apply(pose[limb.end], j2)
        let a = simd_distance(hip, knee), b = simd_distance(knee, ankle)
        var target = ankle + SIMD3(0, 0, by)
        var d = target - hip
        var dist = simd_length(d)
        if dist > a + b - 1e-4 {
            d *= (a + b - 1e-4) / dist
            dist = a + b - 1e-4
            target = hip + d
        }
        let dir = d / dist
        // The knee bent the way it was, carried round with the hip-ankle line.
        let was = simd_normalize(ankle - hip)
        var side = Gait.shortestTurn(from: was, to: dir) * (knee - hip - was * simd_dot(knee - hip, was))
        side -= dir * simd_dot(side, dir)
        side = simd_length(side) > 1e-9 ? simd_normalize(side) : SIMD3(0, 1, 0)
        let along = (a * a - b * b + dist * dist) / (2 * dist)
        let newKnee = hip + dir * along + side * Swift.max(a * a - along * along, 0).squareRoot()
        let r1 = Gait.shortestTurn(from: (knee - hip) / a, to: (newKnee - hip) / a)
        let r2 = Gait.shortestTurn(from: (ankle - knee) / b, to: (target - newKnee) / b)
        pose[limb.upper] = Gait.rigid(r1 * Gait.rotation(pose[limb.upper]), from: j0, to: hip)
        pose[limb.lower] = Gait.rigid(r2 * Gait.rotation(pose[limb.lower]), from: j1, to: newKnee)
        let moved = target - ankle
        for i in [limb.end, limb.digits] { pose[i].columns.3 += SIMD4(moved, 0) }
    }

    // ---- Blending poses ----

    /// Parents before their children.
    static func order(_ s: Skeleton) -> [Int] {
        var done = Array(repeating: false, count: s.names.count), out: [Int] = []
        func visit(_ i: Int) {
            guard !done[i] else { return }
            if let p = s.parents[i] { visit(p) }
            done[i] = true
            out.append(i)
        }
        s.names.indices.forEach(visit)
        return out
    }

    /// `a` to `b` by `t`, joint by joint: each part's turn from its parent slerped, the root's
    /// joint carried straight between, and the chain built down from it, so the parts stay
    /// joined however far apart the two poses are.
    static func blend(_ a: [simd_double4x4], _ b: [simd_double4x4], _ t: Double, skeleton s: Skeleton) -> [simd_double4x4] {
        if t <= 0 { return a }
        if t >= 1 { return b }
        var out = a
        var turned = Array(repeating: matrix_identity_double3x3, count: a.count)
        for i in order(s) {
            let ra = Gait.rotation(a[i]), rb = Gait.rotation(b[i])
            let r: simd_double3x3
            let at: SIMD3<Double>
            if let p = s.parents[i] {
                let la = Gait.rotation(a[p]).transpose * ra, lb = Gait.rotation(b[p]).transpose * rb
                r = turned[p] * simd_double3x3(simd_slerp(simd_quatd(la), simd_quatd(lb), t))
                at = Gait.apply(out[p], s.pivots[i])
            } else {
                r = simd_double3x3(simd_slerp(simd_quatd(ra), simd_quatd(rb), t))
                let pa = Gait.apply(a[i], s.pivots[i]), pb = Gait.apply(b[i], s.pivots[i])
                at = pa + (pb - pa) * t
            }
            turned[i] = r
            out[i] = Gait.rigid(r, from: s.pivots[i], to: at)
        }
        return out
    }
}
