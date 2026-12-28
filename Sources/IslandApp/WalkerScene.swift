#if os(macOS)
import Foundation
import simd
import Engine
import IslandCore
import Walker

/// What the walker's body and the chase camera collide with on this island (Walker's
/// WalkerWorld): the renderer's ground, the sea, the hangar's walls, the colliders of the
/// structures modelled in Blender (low ones stood on, tall ones walls), and the trunks of the
/// trees near the body (fetched again once it has moved a few metres).
final class WalkerScene {
    let renderer: TerrainRenderer
    let walls: [WallSegment]
    let boxes: [ColliderBox]
    let ramps: [Ramp]
    private(set) var trunks: [Trunk] = []
    private var trunksAround: SIMD2<Double>?
    /// Trunks are fetched this far round the body, again once it has moved `refetch` from there.
    static let trunkRadius = 14.0
    static let refetch = 4.0

    init(renderer: TerrainRenderer, structures: [Structure]) {
        self.renderer = renderer
        var walls: [WallSegment] = [], boxes: [ColliderBox] = [], ramps: [Ramp] = []
        for s in structures {
            if let hangar = Hangar(s), s.properties["model"] == nil {
                let top = s.elevation + hangar.eaves + hangar.rise
                for w in hangar.walls() {
                    let a = s.world(u: w.a.x, v: w.a.y), b = s.world(u: w.b.x, v: w.b.y)
                    walls.append(WallSegment(a: SIMD2(a.x, a.y), b: SIMD2(b.x, b.y), halfThickness: w.halfThickness, top: top))
                }
            } else if let model = (try? Hangar.model(s)) ?? (try? StructureModel(s)) {
                let axis = SIMD2(s.axis.x, s.axis.y)
                for (c, relief) in zip(model.boxes, model.reliefs()) {
                    let mid = (c.lo + c.hi) / 2
                    let centre = s.world(u: mid.x, v: mid.y)
                    let box = ColliderBox(centre: SIMD2(centre.x, centre.y), axis: axis,
                                          half: SIMD2((c.hi.x - c.lo.x) / 2, (c.hi.y - c.lo.y) / 2),
                                          bottom: s.elevation + c.bottom, top: s.elevation + c.top, relief: relief,
                                          wall: c.kind == .wall)
                    // (u, v) is the box's own frame: along its axis and across it.
                    if c.kind == .ramp { ramps.append(Ramp(box: box, rise: c.rise)) } else { boxes.append(box) }
                }
            }
        }
        self.walls = walls
        self.boxes = boxes
        self.ramps = ramps
    }

    func ground(_ x: Double, _ y: Double) -> Double { renderer.groundHeight(x: x, y: y) }

    /// The world round (x, y), its trunks fetched again if (x, y) has moved on.
    func world(near x: Double, _ y: Double) -> WalkerWorld {
        let here = SIMD2(x, y)
        if trunksAround.map({ simd_distance($0, here) > WalkerScene.refetch }) ?? true {
            trunks = renderer.trunks(x: x, y: y, radius: WalkerScene.trunkRadius).map { Trunk(x: $0.x, y: $0.y, radius: $0.radius) }
            trunksAround = here
        }
        let renderer = self.renderer
        return WalkerWorld(terrain: { renderer.groundHeight(x: $0, y: $1) }, seaLevel: Double(renderer.seaLevel),
                           walls: walls, boxes: boxes, ramps: ramps, trunks: trunks)
    }

    /// The renderer's pose for the body, stood still as modelled, as the camera leaves it.
    static func pose(_ body: Body, world: WalkerWorld, opacity: Double) -> WalkerBodyPose {
        let p = body.pose(world: world)
        return WalkerBodyPose(position: p.position, heading: p.heading, pitch: p.pitch, roll: p.roll, opacity: opacity)
    }
}

/// The body's limbs, stepped with it (Walker's Gait: the robot macaque's walk and gallop from
/// the measured macaque gaits), its feet on the ground it stands on; standing up (Q), the
/// clips made in Blender played over the gait (Walker's Standing); and its fingers and toes
/// bent to what they touch (Walker's Digits).
struct BodyAnimator {
    static let skeleton = try? Skeleton.robotMacaque()
    static let clips = skeleton.flatMap { try? Clips.robotMacaque(skeleton: $0) }
    private var gait: Gait?
    private var standing = BodyAnimator.clips.map { Standing(skeleton: BodyAnimator.skeleton!, clips: $0) }
    private var digits = BodyAnimator.skeleton.map { Digits(skeleton: $0) }
    private var last: SIMD3<Double>?
    /// First person's eye in the body frame (in the head, as it stands), for ChaseCamera.
    var eye: SIMD3<Double>? { standing?.eye }

    /// The renderer's pose for the body after `dt` seconds more of its gait.
    mutating func pose(_ body: Body, world: WalkerWorld, opacity: Double, dt: Double) -> WalkerBodyPose {
        guard let skeleton = Self.skeleton else { return WalkerScene.pose(body, world: world, opacity: opacity) }
        let feet = body.position.z
        let ground = { (x: Double, y: Double) in world.footing(x, y, feet: feet) }
        // Set down afresh where it starts, or when it has jumped (a teleport, a new view).
        if gait == nil || last.map({ simd_distance($0, body.position) > 3 }) ?? true {
            gait = Gait(skeleton: skeleton, position: body.position, heading: body.heading, ground: ground)
            digits = Digits(skeleton: skeleton)
        }
        last = body.position
        let g = gait!.update(dt: dt, position: body.position, heading: body.heading, velocity: body.velocity, ground: ground,
                             sliding: body.state == .sliding ? 1 : 0, air: body.air, climb: body.climb, leap: body.hop)
        var parts = standing?.update(dt: dt, body: body, gait: g.parts, ground: ground) ?? g.parts
        parts = digits?.update(dt: dt, parts: parts, holds: Digits.holds(g, upright: standing?.weight ?? 0), position: body.position,
                               heading: body.heading, solid: world.solid()) ?? parts
        return WalkerBodyPose(position: body.position, heading: body.heading, opacity: opacity, parts: parts)
    }
}
#endif
