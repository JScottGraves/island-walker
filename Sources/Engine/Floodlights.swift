import Foundation
import simd
import IslandCore

/// The island's floodlights (docs/models.md §lamps): the spot lights of every structure whose
/// Blender model has them, in world space, switched on by a photocell at dusk. The renderer
/// lights the surfaces near them, every lamp in view at once: a light grid lists each screen
/// tile's lamps, shadow rays from one pixel of each 2×2 block (to the strongest lamp there and
/// one other picked in proportion to its light) give the share that gets through, denoised over space and time
/// (FloodlightShaders: lampTiles, lampSample, lampDenoise), and the shading sums the tile's
/// lamps times that share (`lampsSeen`/`lampsOn` in TerrainShaders). It also makes their glass
/// glow and draws a halo round each.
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
        /// A bulb inside a building (IndoorLight bakes only its bounced light), its light kept
        /// to where it can reach (`LampVolumes`), with a smaller halo.
        public var indoor: Bool = false
        /// One of the walker's eyes (Headlamps): a beam with no halo and no light behind it.
        public var headlamp: Bool = false
        /// How far (m) its shadow rays stop short of it: clear of a floodlight's own head and
        /// arm; a few centimetres for a bulb, whose shade must still cast its shadow; clear of
        /// the lens's rim for a headlamp, so the walker's arms and legs still cast theirs.
        public var clearance: Float { headlamp ? Floodlights.headlampClearance : indoor ? 0.05 : 0.8 }
        /// Its building (`interiors`) and its position in that building's frame (u, v, up),
        /// for a bulb.
        public var interior: Int? = nil
        public var local: SIMD3<Float> = .zero
        /// How far (m) its light reaches before it is faded out: a floodlight's from its
        /// intensity (`range`), a bulb's `bulbReach`.
        public var reach: Float {
            headlamp ? Floodlights.headlampReach : indoor ? Floodlights.bulbReach : Floodlights.range(intensity: intensity)
        }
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

    /// A lamp as the GPU's lamp buffer holds it (TerrainShaders: LampData).
    public struct GPULamp {
        public var position: SIMD4<Float>   // world position (m), cos inner cone
        public var direction: SIMD4<Float>  // aim, cos outer cone
        public var colour: SIMD4<Float>     // colour at its output (rgb), intensity
        public var extra: SIMD4<Float>      // shadow rays' clearance (m), reach (m), 1 for a building's bulb
                                            // + 2 if it moved this frame + 4 for a headlamp, 1 + its
                                            // LampVolumes grid × 32 + bit (0 without;
                                            // -1 if it has shadow maps, FloodlightShadows)

        public init(_ lamp: Lamp, colour: SIMD3<Float>, volume: (grid: Int, bit: Int)? = nil, moving: Bool = false,
                    mapped: Bool = false) {
            position = SIMD4(lamp.position, lamp.cosInner)
            direction = SIMD4(lamp.direction, lamp.cosOuter)
            self.colour = SIMD4(colour, lamp.intensity)
            extra = SIMD4(lamp.clearance, lamp.reach, (lamp.indoor ? 1 : 0) + (moving ? 2 : 0) + (lamp.headlamp ? 4 : 0),
                          mapped ? -1 : volume.map { Float(1 + $0.grid * 32 + $0.bit) } ?? 0)
        }
    }

    /// The most lamps handed to the GPU in a frame (`visible`), the nearest: a multiple of 32.
    public static let maxVisibleLamps = 256
    /// The light grid (lampTiles): a tile's side in pixels (its 8 × 8 threads take a pixel of
    /// every 2 × 2), and the most lamps it lists (one less than a power of two: the shaders mask
    /// the count out of its first word). The shaders take these three from here.
    static let tilePixels = 16
    static let tileLamps = 15
    /// The tiles across and down a picture, and the bytes their lists take.
    static func tiles(width: Int, height: Int) -> (across: Int, down: Int, bytes: Int) {
        let across = (width + tilePixels - 1) / tilePixels, down = (height + tilePixels - 1) / tilePixels
        return (across, down, across * down * (tileLamps + 1) * MemoryLayout<UInt32>.stride)
    }

    /// The lamps whose light can reach something in view, nearest `eye` first, at most
    /// `maxVisibleLamps`: those whose reach (a sphere round each) isn't wholly outside one of the
    /// view's planes. `viewProjection` is camera-relative (Metal clip space, z 0…1).
    public static func visible(_ lamps: [Lamp], viewProjection m: simd_float4x4, eye: SIMD3<Double>) -> [Int] {
        // The planes from the matrix's rows (Gribb & Hartmann): left, right, bottom, top, near.
        let r0 = SIMD4(m.columns.0.x, m.columns.1.x, m.columns.2.x, m.columns.3.x)
        let r1 = SIMD4(m.columns.0.y, m.columns.1.y, m.columns.2.y, m.columns.3.y)
        let r2 = SIMD4(m.columns.0.z, m.columns.1.z, m.columns.2.z, m.columns.3.z)
        let r3 = SIMD4(m.columns.0.w, m.columns.1.w, m.columns.2.w, m.columns.3.w)
        let planes = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2].map { p -> SIMD4<Float> in
            p / simd_length(SIMD3(p.x, p.y, p.z))
        }
        let kept = lamps.indices.compactMap { k -> (Int, Double)? in
            let c = SIMD3<Float>(SIMD3<Double>(lamps[k].position) - eye)
            let r = lamps[k].reach
            for p in planes where simd_dot(SIMD3(p.x, p.y, p.z), c) + p.w < -r { return nil }
            return (k, Double(simd_length(c)))
        }
        return kept.sorted { ($0.1, $0.0) < ($1.1, $1.0) }.prefix(maxVisibleLamps).map(\.0)
    }

    /// How far (m) short of a headlamp (Headlamps) its shadow rays stop: clear of the lens
    /// barrel's rim and the brow round it.
    public static let headlampClearance: Float = 0.12
    /// A headlamp's reach (m): past it what little light is left goes unseen against the
    /// night, and its shadow rays and denoising cost nothing there.
    public static let headlampReach: Float = 35

    /// A bulb's reach (m): its light (a quarter of a floodlight's at 1 m, falling with the
    /// square of the distance) is a few thousandths of it past here, under the bounced light.
    public static let bulbReach: Float = 8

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
    /// Where each building bulb's light can reach.
    public let volumes: LampVolumes

    /// The lamps moved by `offsets` (m, by lamp index) from where their models put them: lamps
    /// can move (a swinging pendant, a carried lantern), and the lighting follows each frame.
    public func posed(_ offsets: [Int: SIMD3<Float>]) -> [Lamp] {
        guard !offsets.isEmpty else { return lamps }
        var out = lamps
        for (k, o) in offsets where out.indices.contains(k) {
            out[k].position += o
            // `local` is along its building's own axes: +u along its axis, +v to the right.
            guard let i = out[k].interior else { continue }
            let a = interiors[i].structure.axis, x = Double(o.x), y = Double(o.y)
            out[k].local += SIMD3(Float(x * a.x + y * a.y), Float(x * a.y - y * a.x), o.z)
        }
        return out
    }

    /// Lamp k as this frame's GPU lamp, `offset` from its place and `moving` if it moved since
    /// the last frame. Off its place its reach grid (made for that place) no longer holds, so
    /// it has none: its shadow rays go everywhere it reaches.
    public func frameLamp(_ k: Int, colour: SIMD3<Float>, offset: SIMD3<Float>, moving: Bool, mapped: Bool = false) -> GPULamp {
        var lamp = lamps[k]
        lamp.position += offset
        return GPULamp(lamp, colour: colour, volume: offset == .zero ? volumes.slot(k) : nil, moving: moving,
                       mapped: mapped)
    }

    /// The test swing (ISLAND_SWING_LAMP=k): a pendulum 0.3 m to either side, 2 s a swing,
    /// lifting a little at each end as on a cord.
    public static func swing(clock: Double) -> SIMD3<Float> {
        let a = 0.3 * sin(clock * Double.pi)
        return SIMD3(Float(a), 0, Float(0.6 - (0.36 - a * a).squareRoot()))
    }

    public init(structures: [Structure]) {
        (lamps, interiors) = Self.build(structures)
        volumes = LampVolumes(lamps: lamps, interiors: interiors)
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
            // ISLAND_BULB_COPIES=n: each bulb n times, a little apart, sharing its light (to time
            // many lamps against few; the look stays about the same).
            let copies = indoor ? Swift.max(1, ProcessInfo.processInfo.environment["ISLAND_BULB_COPIES"].flatMap(Int.init) ?? 1) : 1
            let spread = (0..<copies).map { k -> SIMD3<Double> in
                k == 0 ? .zero : SIMD3(0.2 * cos(Double(k) * 2.4), 0.2 * sin(Double(k) * 2.4), 0)
            }
            for base in model.lamps {
              for offset in spread {
                var l = base
                l.position += offset
                let intensity = intensity / Float(copies)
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

/// Where each building bulb's light can reach: per building with an inside, a grid of
/// `cell`-metre cells over its floors and a bulb's reach round them, with a bit per bulb (up to
/// 32 a building) set in every cell the bulb sees some point of (its centre or a corner, through
/// the building with its doors open: BuildingSight), and in the cells next to those. Outside a
/// set cell the bulb is certainly hidden, so the GPU skips its rays there (lampTiles, lampSample).
public struct LampVolumes: Sendable {
    public static let cell: Float = 1
    public struct Grid: Sendable {
        public var structure: Structure
        /// The grid's low corner (building frame: u, v, up) and its cells along each axis.
        public var lo: SIMD3<Float>
        public var dims: SIMD3<Int32>
        /// Where its cells start in `words`.
        public var offset: Int
    }
    public private(set) var grids: [Grid] = []
    public private(set) var words: [UInt32] = []
    /// Each bulb's grid and bit, by lamp index.
    private var slots: [Int: (grid: Int, bit: Int)] = [:]

    public init() {}

    public init(lamps: [Floodlights.Lamp], interiors: [Floodlights.Interior]) {
        for (i, interior) in interiors.enumerated() {
            guard let sight = interior.sight else { continue }
            let bulbs = lamps.indices.filter { lamps[$0].interior == i }.prefix(32)
            guard !bulbs.isEmpty else { continue }
            let reach = Floodlights.bulbReach
            let lo = SIMD3<Float>(interior.lo) - reach
            let hi = SIMD3<Float>(interior.hi) + reach
            let dims = SIMD3<Int32>(((hi - lo) / Self.cell).rounded(.up))
            let count = Int(dims.x * dims.y * dims.z)
            func index(_ c: SIMD3<Int32>) -> Int { Int((c.z * dims.y + c.y) * dims.x + c.x) }
            // Each bulb's seen cells, one z slice at a time on every core.
            var seen = [UInt32](repeating: 0, count: count)
            let slices = Int(dims.z)
            var bySlice = [[UInt32]](repeating: [], count: slices)
            let lock = NSLock()
            DispatchQueue.concurrentPerform(iterations: slices) { z in
                var slice = [UInt32](repeating: 0, count: Int(dims.x * dims.y))
                for (bit, k) in bulbs.enumerated() {
                    let b = lamps[k].local
                    for y in 0..<dims.y {
                        for x in 0..<dims.x {
                            let centre = lo + (SIMD3<Float>(Float(x), Float(y), Float(z)) + 0.5) * Self.cell
                            // Only cells its reach meets.
                            let nearest = simd_clamp(b, centre - 0.5 * Self.cell, centre + 0.5 * Self.cell)
                            guard simd_distance(nearest, b) < reach else { continue }
                            var points = [centre]
                            for c in 0..<8 {
                                points.append(centre + 0.5 * Self.cell * SIMD3<Float>(c & 1 == 0 ? -1 : 1, c & 2 == 0 ? -1 : 1, c & 4 == 0 ? -1 : 1))
                            }
                            let visible = points.contains { p in
                                let d = p - b
                                let l = simd_length(d)
                                // From just off the bulb, clear of its own glass.
                                return l < 0.1 || sight.clear(b + d / l * 0.06, p, margin: 0.02)
                            }
                            if visible { slice[Int(y * dims.x + x)] |= 1 << UInt32(bit) }
                        }
                    }
                }
                lock.lock(); bySlice[z] = slice; lock.unlock()
            }
            for z in 0..<slices { for (j, w) in bySlice[z].enumerated() { seen[z * Int(dims.x * dims.y) + j] = w } }
            // And the cells next to them.
            var grown = seen
            for z in 0..<dims.z { for y in 0..<dims.y { for x in 0..<dims.x {
                let w = seen[index(SIMD3(x, y, z))]
                guard w != 0 else { continue }
                for dz in -1...1 { for dy in -1...1 { for dx in -1...1 {
                    let c = SIMD3<Int32>(x + Int32(dx), y + Int32(dy), z + Int32(dz))
                    guard all(c .>= 0) && all(c .< dims) else { continue }
                    grown[index(c)] |= w
                } } }
            } } }
            for (bit, k) in bulbs.enumerated() { slots[k] = (grids.count, bit) }
            grids.append(Grid(structure: interior.structure, lo: lo, dims: dims, offset: words.count))
            words += grown
        }
    }

    /// Lamp k's grid and bit, if it is a building's bulb.
    public func slot(_ k: Int) -> (grid: Int, bit: Int)? { slots[k] }

    /// Whether lamp k's light may reach a point (world): always for a lamp without a grid.
    public func reaches(_ k: Int, _ p: SIMD3<Double>) -> Bool {
        guard let (g, bit) = slots[k] else { return true }
        let grid = grids[g]
        let l = grid.structure.local(x: p.x, y: p.y)
        let q = (SIMD3<Float>(Float(l.u), Float(l.v), Float(p.z - grid.structure.elevation)) - grid.lo) / Self.cell
        let c = SIMD3<Int32>(q.rounded(.down))
        guard all(q .>= 0) && all(c .< grid.dims) else { return false }
        return words[grid.offset + Int((c.z * grid.dims.y + c.y) * grid.dims.x + c.x)] & (1 << UInt32(bit)) != 0
    }

    /// The grids for the GPU (TerrainShaders: LampVolume), four float4 each: the structure's
    /// world x, y, elevation and the cell size; its axis and the grid's low corner u, v; the
    /// corner's height and the cells along u, v, up; where its cells start.
    public var headers: [SIMD4<Float>] {
        grids.flatMap { g -> [SIMD4<Float>] in
            let a = g.structure.axis
            return [SIMD4(Float(g.structure.x), Float(g.structure.y), Float(g.structure.elevation), Self.cell),
                    SIMD4(Float(a.x), Float(a.y), g.lo.x, g.lo.y),
                    SIMD4(g.lo.z, Float(g.dims.x), Float(g.dims.y), Float(g.dims.z)),
                    SIMD4(Float(g.offset), 0, 0, 0)]
        }
    }
}
