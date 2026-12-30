#if canImport(MetalKit)
import Foundation
import simd
import IslandCore

/// The walker's eyes as headlamps: a white LED spot in each camera lens of the robot macaque's
/// head, aimed where the head looks (a little down, onto the ground ahead) and moving with it
/// every frame, lit from dusk to dawn (the floodlights' photocell). They are lamps like the
/// structures' (Floodlights): the light grid, the stochastic ray-traced shadows (the buildings
/// and the walker's own arms and legs) and every surface's shading take them as they take a
/// floodlight. Their own kind (Lamp.headlamp, GPU extra.z + 4) draws no halo, throws no light
/// behind the head, and keeps the shadow denoiser's history short while the head moves.
public enum Headlamps {
    /// Each lens as modelled in the head part (body frame: x right, y forward, z up): its
    /// middle and the unit direction it looks; left eye first.
    public static let eyes: [(centre: SIMD3<Double>, axis: SIMD3<Double>)] = lenses().eyes
    /// The part the lenses are on (the head), whose transform carries them.
    public static let headPart: Int? = lenses().part

    /// Luminous intensity of each eye on its axis, renderer irradiance at 1 m (a floodlight is
    /// 40): with both eyes the ground 10 m ahead gets a little less than the apron gets 20 m
    /// from the floodlight; the light fades out by 35 m (Floodlights.headlampReach).
    public static let intensity: Float = 3
    /// Half angles of the beam: full within 10°, fading to dark at 30°.
    public static let innerCone = 10.0 * Double.pi / 180
    public static let outerCone = 30.0 * Double.pi / 180
    /// How far below the lenses' own axis the beams aim, like a headlamp tipped onto the path.
    public static let droop = 5.0 * Double.pi / 180
    /// How far (m) in front of the glass the light sits, and how far short of it the shadow
    /// rays stop (clear of the lens barrel's rim and the brow round it).
    public static let standOff = 0.03
    public static var clearance: Float { Floodlights.headlampClearance }
    /// Radiance of a lit lens's glass (renderer units), as the LEDs round it.
    public static let lensRadiance: Float = 5

    /// The two lamps for the body at `pose`.
    public static func lamps(pose: WalkerBodyPose) -> [Floodlights.Lamp] {
        guard let k = headPart else { return [] }
        let m = pose.world(k)
        return eyes.map { eye in
            let aim = drooped(eye.axis)
            let p = m * SIMD4(eye.centre + eye.axis * standOff, 1)
            let d = simd_normalize((m * SIMD4(aim, 0)).xyz)
            return Floodlights.Lamp(position: SIMD3<Float>(Float(p.x), Float(p.y), Float(p.z)), direction: SIMD3<Float>(d),
                                    cosInner: Float(cos(innerCone)), cosOuter: Float(cos(outerCone)), type: .led,
                                    intensity: intensity, headlamp: true)
        }
    }

    /// The headlamps' colour (luminance 1) at `hour` on `day`, or nil while they are off: by
    /// day (the photocell) or switched off.
    public static func light(hour: Double, day: Int, enabled: Bool) -> SIMD3<Double>? {
        guard enabled, Photocell.minutesOn(hour: hour, day: day) != nil else { return nil }
        return LampType.led.colour
    }

    /// `axis` turned `droop` down about its own horizontal.
    static func drooped(_ axis: SIMD3<Double>) -> SIMD3<Double> {
        let side = simd_normalize(simd_cross(axis, SIMD3(0, 0, 1)))
        let up = simd_cross(side, axis)
        return simd_normalize(axis * cos(droop) - up * sin(droop))
    }

    /// The lenses among the walker model's vertices (WalkerBodyRenderer.Code.lens): the part
    /// holding most of them, and on it each side's middle and mean facing.
    static func lenses() -> (part: Int?, eyes: [(centre: SIMD3<Double>, axis: SIMD3<Double>)]) {
        let vertices = WalkerBodyRenderer.model.vertices.filter { $0.position.w == WalkerBodyRenderer.Code.lens }
        var counts: [Int: Int] = [:]
        for v in vertices { counts[Int(v.pattern.w), default: 0] += 1 }
        guard let part = counts.max(by: { ($0.value, $1.key) < ($1.value, $0.key) })?.key else { return (nil, []) }
        let mine = vertices.filter { Int($0.pattern.w) == part }
        let eyes = [mine.filter { $0.position.x < 0 }, mine.filter { $0.position.x >= 0 }].compactMap { side -> (SIMD3<Double>, SIMD3<Double>)? in
            guard !side.isEmpty else { return nil }
            let centre = WalkerBodyRenderer.middle(side.map { SIMD3<Double>(Double($0.position.x), Double($0.position.y), Double($0.position.z)) })
            // The glass faces outwards; its barrel's sides cancel in the sum.
            let sum = side.reduce(SIMD3<Double>.zero) { $0 + SIMD3<Double>(Double($1.normal.x), Double($1.normal.y), Double($1.normal.z)) }
            let axis = simd_length(sum) > 1e-9 ? simd_normalize(sum) : SIMD3<Double>(0, 1, 0)
            return (centre, axis)
        }
        return (part, eyes.map { (centre: $0.0, axis: $0.1) })
    }
}

private extension SIMD4 where Scalar == Double {
    var xyz: SIMD3<Double> { SIMD3(x, y, z) }
}
#endif
