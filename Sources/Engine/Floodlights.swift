import Foundation
import simd
import IslandCore

/// The island's floodlights (docs/models.md §lamps): the spot lights of every structure whose
/// Blender model has them, in world space, switched on by a photocell at dusk. The renderer
/// lights the surfaces near them (`lampLight` in TerrainShaders, ray-traced shadows against
/// the buildings), makes their glass glow and draws a halo round each.
public struct Floodlights: Sendable {
    public struct Lamp: Sendable, Equatable {
        /// World position (m) and the unit direction it points.
        public var position: SIMD3<Float>
        public var direction: SIMD3<Float>
        /// Cosines of the cone's half angles: full inside `cosInner`, dark past `cosOuter`.
        public var cosInner: Float
        public var cosOuter: Float
        public var type: LampType
        /// Luminous intensity on its axis at full output, renderer irradiance at 1 m.
        public var intensity: Float
    }

    /// At most this many lamps are lit (the shaders' fixed array).
    public static let maxLamps = 4
    /// A floodlight's luminous intensity on its axis at full output, as renderer irradiance at
    /// 1 m (sunlight is about 1.2); a structure's "lampIntensity" property sets its own. Far brighter than a real 250 W floodlight against the
    /// sun: the renderer's eye adapts to the night only 8× (SunPath's exposure cap), where a
    /// real one adapts thousands of times, so this is what reads as a lit apron.
    public static let intensity: Float = 40
    /// Radiance of a lit lamp's glass (and its halo's colour), renderer units.
    public static let glassRadiance: Float = 6
    /// How far (m) a lamp of `intensity` reaches before its light is faded out: 220 m for a
    /// floodlight, shorter as the square root of the intensity for dimmer lamps, so each fades
    /// at the same irradiance and a door light costs shadow rays only near its door.
    public static func range(intensity: Float) -> Float { 220 * (intensity / Self.intensity).squareRoot() }

    public let lamps: [Lamp]

    public init(structures: [Structure]) {
        lamps = Array(Self.lamps(structures).prefix(Self.maxLamps))
    }

    /// Every lamp among `structures`' models, in world space. A structure's "lamp" property
    /// names its type ("hps", "lps" or "incandescent"; high pressure otherwise), and its
    /// "lampIntensity" how bright (`intensity` otherwise).
    static func lamps(_ structures: [Structure]) -> [Lamp] {
        var out: [Lamp] = []
        for s in structures {
            guard let model = try? StructureModel(s), !model.lamps.isEmpty else { continue }
            // A building with an inside has its lamps' light baked (IndoorLight).
            if IndoorLight.wanted(model) { continue }
            let type = s.properties["lamp"].flatMap(LampType.init(property:)) ?? .sodium(.highPressure)
            let intensity = s.properties["lampIntensity"].flatMap(Float.init) ?? Self.intensity
            let a = s.axis
            for l in model.lamps {
                let p = s.world(u: l.position.x, v: l.position.y)
                // +u along the axis, +v to its right: (ay, −ax).
                let dx = l.direction.x * a.x + l.direction.y * a.y
                let dy = l.direction.x * a.y - l.direction.y * a.x
                let d = simd_normalize(SIMD3(dx, dy, l.direction.z))
                out.append(Lamp(position: SIMD3(Float(p.x), Float(p.y), Float(s.elevation + l.position.z)),
                                direction: SIMD3<Float>(d), cosInner: Float(cos(l.innerCone)),
                                cosOuter: Float(cos(l.outerCone)), type: type, intensity: intensity))
            }
        }
        return out
    }

    /// The first lamp's output (0–1) and colour (luminance 1) at `hour` on `day`, or nil
    /// while the photocell holds them off (or there are none).
    public func state(hour: Double, day: Int) -> (output: Double, colour: SIMD3<Double>)? {
        guard let type = lamps.first?.type, let minutes = Photocell.minutesOn(hour: hour, day: day) else { return nil }
        return type.state(minutesOn: minutes)
    }

    /// Every lamp's output and colour at `hour` on `day`, in `lamps`' order; empty while the
    /// photocell holds them off. `override` replaces the sodium lamps' type (`--lamps`).
    public func light(hour: Double, day: Int, override: SodiumLamp?) -> [(output: Double, colour: SIMD3<Double>)] {
        guard !lamps.isEmpty, let minutes = Photocell.minutesOn(hour: hour, day: day) else { return [] }
        return lamps.map { lamp in
            var type = lamp.type
            if case .sodium = type, let override { type = .sodium(override) }
            return type.state(minutesOn: minutes)
        }
    }

    /// How monochrome the lamps' light is where they light a surface (LampType.monochrome):
    /// the strongest sodium lamp's. Their light is summed per pixel, so a door bulb near a
    /// low-pressure floodlight is greyed with it.
    public func monochrome(override: SodiumLamp?) -> Double {
        lamps.map { lamp -> Double in
            if case .sodium = lamp.type, let override { return override.monochrome }
            return lamp.type.monochrome
        }.max() ?? 0
    }
}
