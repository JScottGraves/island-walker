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
        /// A bulb inside a building (IndoorLight bakes only its bounced light): lit straight
        /// only while among the lamps nearest the eye (`nearest`), and drawn without a halo.
        public var indoor: Bool = false
        /// How far (m) its shadow rays stop short of it: clear of a floodlight's own head and
        /// arm; a few centimetres for a bulb, whose shade must still cast its shadow.
        public var clearance: Float { indoor ? 0.05 : 0.8 }
        /// Its building (`interiors`) and its position in that building's frame (u, v, up),
        /// for a bulb.
        public var interior: Int? = nil
        public var local: SIMD3<Float> = .zero
        /// How far (m) its light reaches before it is faded out: a floodlight's from its
        /// intensity (`range`), a bulb's `bulbReach`.
        public var reach: Float { indoor ? Floodlights.bulbReach : Floodlights.range(intensity: intensity) }
    }

    /// A building with an inside, whose bulbs are lamps: where its floors are (its frame) and
    /// its lines of sight.
    public struct Interior: Sendable {
        public var structure: Structure
        public var lo: SIMD3<Double>, hi: SIMD3<Double>
        public var sight: BuildingSight?
        /// A point (world) in the building's frame (u, v, up).
        public func local(_ p: SIMD3<Double>) -> SIMD3<Double> {
            let l = structure.local(x: p.x, y: p.y)
            return SIMD3(l.u, l.v, p.z - structure.elevation)
        }
        /// Whether a point (world) is inside it: over one of its floors, under its roof.
        public func contains(_ p: SIMD3<Double>) -> Bool {
            let q = local(p)
            return all(q .>= lo) && all(q .<= hi)
        }
    }

    /// A bulb's reach (m): its light (a quarter of a floodlight's at 1 m, falling with the
    /// square of the distance) is a few thousandths of it past here, under the bounced light.
    public static let bulbReach: Float = 8

    /// At most this many lamps are lit at once (the shaders' fixed array): `nearest`.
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
    public let interiors: [Interior]

    public init(structures: [Structure]) {
        (lamps, interiors) = Self.build(structures)
    }

    /// The lamps lit straight this frame, at most `maxLamps`. Outdoors the floodlights and
    /// door lamps within reach keep their places and bulbs only fill what is left; inside a
    /// building its own bulbs come first. Within each, those giving the most light near `eye`
    /// (intensity over distance squared, within reach); lamps already in `previous` count half
    /// as much again, so two about as near don't swap back and forth. `sees` drops bulbs whose
    /// light the eye can't see (`seesLight`).
    public func nearest(_ eye: SIMD3<Double>, previous: [Int] = [], sees: (Int) -> Bool = { _ in true }) -> [Int] {
        let inside = interiors.indices.first { interiors[$0].contains(eye) }
        let scored = lamps.indices.compactMap { k -> (Int, Int, Double)? in
            let lamp = lamps[k]
            let d = simd_distance(SIMD3<Double>(lamp.position), eye)
            guard d < Double(lamp.reach), !lamp.indoor || sees(k) else { return nil }
            var score = Double(lamp.intensity) / Swift.max(d * d, 1)
            if previous.contains(k) { score *= 1.5 }
            let first = inside == nil ? !lamp.indoor : lamp.interior == inside
            return (k, first ? 0 : 1, score)
        }
        let picked = scored.sorted { ($0.1, -$0.2) < ($1.1, -$1.2) }.prefix(Self.maxLamps).map(\.0)
        return picked.sorted { (lamps[$0].indoor ? 1 : 0, $0) < (lamps[$1].indoor ? 1 : 0, $1) }
    }

    /// Whether the eye could see bulb k's light: a clear line through its building from the
    /// eye to the bulb or to a point a metre round it (beside it, under it), so a bulb just
    /// round a door frame, lighting a wall in view, still counts. Other lamps always.
    public func seesLight(_ k: Int, from eye: SIMD3<Double>) -> Bool {
        let lamp = lamps[k]
        guard lamp.indoor, let i = lamp.interior, let sight = interiors[i].sight else { return true }
        let e = SIMD3<Float>(interiors[i].local(eye))
        let b = lamp.local
        let round: [SIMD3<Float>] = [.zero, SIMD3(1, 0, -0.3), SIMD3(-1, 0, -0.3), SIMD3(0, 1, -0.3),
                                     SIMD3(0, -1, -0.3), SIMD3(0, 0, -1.2)]
        return round.contains { o in
            let p = b + o
            // A point round the bulb it can't itself light (through a wall) doesn't count.
            return (o == .zero || sight.clear(b, p, margin: 0)) && sight.clear(e, p, margin: o == .zero ? 0.1 : 0)
        }
    }

    /// Every lamp among `structures`' models, in world space. A structure's "lamp" property
    /// names its type ("hps", "lps" or "incandescent"; high pressure otherwise), and its
    /// "lampIntensity" how bright (`intensity` otherwise).
    static func lamps(_ structures: [Structure]) -> [Lamp] { build(structures).0 }

    /// The lamps, and the buildings with insides their bulbs are in.
    static func build(_ structures: [Structure]) -> ([Lamp], [Interior]) {
        var out: [Lamp] = []
        var interiors: [Interior] = []
        for s in structures {
            guard let model = try? StructureModel(s), !model.lamps.isEmpty else { continue }
            // A building with an inside: its bulbs (IndoorLight bakes their bounced light).
            let indoor = IndoorLight.wanted(model)
            let type = s.properties["lamp"].flatMap(LampType.init(property:)) ?? (indoor ? .incandescent : .sodium(.highPressure))
            let intensity = s.properties["lampIntensity"].flatMap(Float.init) ?? (indoor ? IndoorLights.bulbIntensity : Self.intensity)
            let a = s.axis
            var interior: Int? = nil
            if indoor {
                // Its floors' footprints, from the lowest floor's underside to 3 m over the top one.
                let floors = model.boxes.filter { $0.kind == .floor }
                let lo = floors.map(\.lo).reduce(SIMD3(repeating: Double.infinity)) { pointwiseMin($0, $1) }
                let hi = floors.map(\.hi).reduce(SIMD3(repeating: -Double.infinity)) { pointwiseMax($0, $1) }
                interior = interiors.count
                interiors.append(Interior(structure: s, lo: lo, hi: hi + SIMD3(0, 0, 3),
                                          sight: BuildingSight(mesh: model.meshWithoutDoors)))
            }
            for l in model.lamps {
                let p = s.world(u: l.position.x, v: l.position.y)
                // +u along the axis, +v to its right: (ay, −ax).
                let dx = l.direction.x * a.x + l.direction.y * a.y
                let dy = l.direction.x * a.y - l.direction.y * a.x
                let d = simd_normalize(SIMD3(dx, dy, l.direction.z))
                out.append(Lamp(position: SIMD3(Float(p.x), Float(p.y), Float(s.elevation + l.position.z)),
                                direction: SIMD3<Float>(d), cosInner: Float(cos(l.innerCone)),
                                cosOuter: Float(cos(l.outerCone)), type: type, intensity: intensity, indoor: indoor,
                                interior: interior, local: SIMD3<Float>(l.position)))
            }
        }
        return (out, interiors)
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
    public func monochrome(override: SodiumLamp?, of picked: [Int]? = nil) -> Double {
        (picked?.map { lamps[$0] } ?? lamps).map { lamp -> Double in
            if case .sodium = lamp.type, let override { return override.monochrome }
            return lamp.type.monochrome
        }.max() ?? 0
    }
}

/// The few slots lamps are lit straight in (Floodlights.maxLamps), each lamp's light faded in
/// and out over `fade` seconds as the choice (Floodlights.nearest) changes, rather than
/// switched. A lamp leaving keeps its slot while it fades; one wanting in waits for a free slot.
public struct LampSlots: Sendable {
    public static let fade = 0.7
    /// The lamps in the slots and how far each is faded up (0–1).
    var slots: [(lamp: Int, weight: Float)] = []

    public init() {}

    /// The frame's lamps and their weights, given the lamps wanted lit, `dt` seconds after the
    /// last frame; `snap` lights the wanted lamps at once (no history: a snapshot, a jump).
    public mutating func update(desired: [Int], dt: Double, snap: Bool) -> [(lamp: Int, weight: Float)] {
        if snap {
            slots = desired.prefix(Floodlights.maxLamps).map { ($0, 1) }
            return slots
        }
        let step = Float(Swift.max(dt, 0) / Self.fade)
        slots = slots.compactMap { s in
            let w = desired.contains(s.lamp) ? Swift.min(s.weight + step, 1) : s.weight - step
            return w > 0 ? (s.lamp, w) : nil
        }
        for k in desired where slots.count < Floodlights.maxLamps && !slots.contains(where: { $0.lamp == k }) {
            slots.append((k, Swift.min(step, 1)))
        }
        return slots
    }
}
