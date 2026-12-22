import Foundation
import simd
import Flora
import IslandCore

/// The scattered trees' trunks near a point, on the CPU, for the walker to bump into. The
/// trees are placed on the GPU each frame from a world-space hash grid (FloraShaders:
/// floraCellPosition, floraPick, floraCandidate) and never stored, so this makes the same
/// pick from the same hash, community maps and tables: a trunk stands exactly where its tree
/// is drawn (TreeTrunkTests runs the GPU's pick against this one).
///
/// Only the canopy and shrub layers' plants with a trunk block (`Plant.trunkRadius`):
/// ʻōhiʻa, koa, loulu and hāpuʻu. The ground's own say (no trees in the sea or on walls
/// steeper than the plant takes) uses `ground`, the walker's ground.
public struct TreeTrunks: Sendable {
    public struct Trunk: Sendable, Equatable {
        public var x: Double
        public var y: Double
        public var radius: Double
        public var plant: Plant
        public var height: Double
    }

    let width: Int
    let height: Int
    /// The three biome textures' texels, as FloraRenderer.biomeTextures fills them (12
    /// channels: the communities' weights, then the site factor in the last).
    let texels: [SIMD4<Float>]
    let structures: StructureLookup
    let seed: UInt32
    let domain: Float
    let seaLevel: Float
    let tables: [SIMD4<Float>]

    public init(maps: FloraMaps, structures: StructureLookup, seed: UInt32, domain: Double, seaLevel: Float) {
        let w = maps.weights.first?.width ?? 1, h = maps.weights.first?.height ?? 1
        width = w
        height = h
        var texels = [SIMD4<Float>](repeating: .zero, count: 3 * w * h)
        for k in 0..<3 {
            for c in 0..<4 {
                let channel = 4 * k + c
                if channel < maps.weights.count {
                    let g = maps.weights[channel]
                    guard g.width == w, g.height == h else { continue }
                    for i in 0..<(w * h) { texels[k * w * h + i][c] = g.values[i] }
                } else if channel == 11 {
                    let site = maps.site.flatMap { $0.width == w && $0.height == h ? $0 : nil }
                    for i in 0..<(w * h) { texels[k * w * h + i][c] = site?.values[i] ?? 0.5 }
                }
            }
        }
        self.texels = texels
        self.structures = structures
        self.seed = seed
        self.domain = Float(domain)
        self.seaLevel = seaLevel
        tables = FloraRenderer.scatterTables()
    }

    // ---- The GPU's arithmetic, in Float ----

    static func hash(_ cell: SIMD2<Int32>, _ layer: UInt32, _ seed: UInt32) -> UInt32 {
        var h = UInt32(bitPattern: cell.x) &* 0x8da6_b343 ^ UInt32(bitPattern: cell.y) &* 0xd816_3841
            ^ (layer &+ seed &* 0x9e37_79b9) &* 0xcb1a_b31f
        h ^= h >> 16; h = h &* 0x7feb_352d
        h ^= h >> 15; h = h &* 0x846c_a68b
        h ^= h >> 16
        return h
    }

    static func random(_ h: UInt32, _ k: UInt32) -> Float {
        var x = h ^ (k &* 0x9e37_79b9)
        x ^= x >> 16; x = x &* 0x7feb_352d
        x ^= x >> 15; x = x &* 0x846c_a68b
        x ^= x >> 16
        return Float(x >> 8) * (1.0 / 16_777_216.0)
    }

    /// Texture k sampled bilinearly at uv, clamped to the edge, its weights in 1/256ths as
    /// the GPU's filtering takes them.
    func sample(_ k: Int, _ uv: SIMD2<Float>) -> SIMD4<Float> {
        let x = uv.x * Float(width) - 0.5, y = uv.y * Float(height) - 0.5
        let fx = x.rounded(.down), fy = y.rounded(.down)
        let ax = ((x - fx) * 256).rounded() / 256, ay = ((y - fy) * 256).rounded() / 256
        let i0 = Swift.min(Swift.max(Int(fx), 0), width - 1), i1 = Swift.min(Swift.max(Int(fx) + 1, 0), width - 1)
        let j0 = Swift.min(Swift.max(Int(fy), 0), height - 1), j1 = Swift.min(Swift.max(Int(fy) + 1, 0), height - 1)
        let base = k * width * height
        func t(_ i: Int, _ j: Int) -> SIMD4<Float> { texels[base + j * width + i] }
        let top = t(i0, j0) * (1 - ax) + t(i1, j0) * ax
        let bottom = t(i0, j1) * (1 - ax) + t(i1, j1) * ax
        return top * (1 - ay) + bottom * ay
    }

    static func pickCommunity(_ w0: SIMD4<Float>, _ w1: SIMD4<Float>, _ w2: SIMD4<Float>, _ r: Float) -> Int {
        let w: [Float] = [w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2.x, w2.y, w2.z]
        var sum: Float = 0
        for v in w { sum += Swift.max(v, 0) }
        if sum < 1e-3 { return -1 }
        var target = r * sum
        for (i, v) in w.enumerated() {
            target -= Swift.max(v, 0)
            if target < 0 { return i }
        }
        return 10
    }

    /// Where the cell's plant would stand and its hash (floraCellPosition).
    public func position(canopy: Bool, cell: SIMD2<Int32>) -> (xy: SIMD2<Float>, hash: UInt32) {
        let size = Float(canopy ? Communities.canopyCell : Communities.shrubCell)
        let h = Self.hash(cell, canopy ? 0 : 1, seed % 65536)
        let xy = (SIMD2(Float(cell.x), Float(cell.y)) + SIMD2(Self.random(h, 0), Self.random(h, 1))) * size
        return (xy, h)
    }

    /// The cell's plant and its height before the ground's say (floraPick), or nil.
    public func pick(canopy: Bool, xy: SIMD2<Float>, hash h: UInt32) -> (plant: Plant, height: Float)? {
        let size = Float(canopy ? Communities.canopyCell : Communities.shrubCell)
        let clearance = structures.clearance(x: xy.x, y: xy.y)
        if clearance < 0.5 { return nil }
        let uv = xy / domain
        let w0 = sample(0, uv), w1 = sample(1, uv), w2 = sample(2, uv)
        let community = Self.pickCommunity(w0, w1, w2, Self.random(h, 2))
        if community < 0 { return nil }
        let table = Communities.table.count
        let density = canopy ? tables[community].x : tables[community].y
        if Self.random(h, 3) >= density * size * size * 1e-4 { return nil }
        let vectors = FloraRenderer.shareVectors
        let shares = table + (canopy ? 0 : vectors * table) + community * vectors
        let r = Self.random(h, 4)
        guard let index = (0..<Plant.allCases.count).first(where: { r < tables[shares + $0 / 4][$0 % 4] }),
              let plant = Plant(rawValue: index) else { return nil }
        let info = tables[FloraRenderer.plantTableStart + index]
        let site = w2.w
        let t = 0.2 + 0.8 * site
        let height = (info.x + (info.y - info.x) * t) * (0.75 + 0.4 * Self.random(h, 5))
        if clearance < 0.3 * height { return nil }
        return (plant, height)
    }

    /// The trunks within `radius` of (x, y). `ground` gives the height, the slope (rise per
    /// metre), the bare rock and the crest band (RockCover) where a tree would stand: none in the
    /// sea, on ground steeper than it takes, or where the rock or the band clears it
    /// (floraGroundTakes).
    public func trunks(x: Double, y: Double, radius: Double,
                       ground: (Double, Double) -> (height: Double, slope: Double, rock: Double, band: Double)) -> [Trunk] {
        var out: [Trunk] = []
        for canopy in [true, false] {
            let size = canopy ? Communities.canopyCell : Communities.shrubCell
            let reach = radius + size
            let i0 = Int32(((x - reach) / size).rounded(.down)), i1 = Int32(((x + reach) / size).rounded(.up))
            let j0 = Int32(((y - reach) / size).rounded(.down)), j1 = Int32(((y + reach) / size).rounded(.up))
            for j in j0...j1 {
                for i in i0...i1 {
                    let (xy, h) = position(canopy: canopy, cell: SIMD2(i, j))
                    let px = Double(xy.x), py = Double(xy.y)
                    guard hypot(px - x, py - y) <= radius else { continue }
                    guard let (plant, height) = pick(canopy: canopy, xy: xy, hash: h),
                          let trunk = plant.trunkRadius else { continue }
                    let g = ground(px, py)
                    let steepest = Double(tables[FloraRenderer.plantTableStart + plant.rawValue].w)
                    if g.height < Double(seaLevel) + 0.5 || g.slope > steepest { continue }
                    if RockCover.clears(rock: g.rock, band: g.band, r: Double(Self.random(h, 12)), canopy: canopy) { continue }
                    out.append(Trunk(x: px, y: py, radius: trunk * Double(height) / plant.referenceHeight, plant: plant,
                                     height: Double(height)))
                }
            }
        }
        return out
    }
}
