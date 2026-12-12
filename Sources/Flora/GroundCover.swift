import IslandCore
import Foundation

/// Native grasses and sedges drawn as blades near the walker (docs/flora.md §12): which
/// grows in each plant community, how densely and in what shape. Pure data, shared by the
/// renderer (GroundCoverRenderer, its shaders through `metalTable`) and the tests.
public enum GroundCover {
    public enum Species: Int, CaseIterable, Sendable {
        /// ʻAkiʻaki (Sporobolus virginicus): short wiry grey-green runs on sand and rock by the sea.
        case akiaki
        /// Kawelu (Eragrostis variabilis): tall arching bunches, sparse in dry lowlands.
        case kawelu
        /// Makaloa (Cyperus laevigatus): upright round stems in brackish marsh.
        case makaloa
        /// ʻUki (Machaerina angustifolia): stiff sword-leaved sedge tussocks in mesic and wet
        /// forest and on the summits.
        case uki

        public var shape: Shape {
            switch self {
            case .akiaki:
                return Shape(height: 0.15...0.35, width: 0.022, bend: 0.35, maxSlope: 0.6, clump: 0.8, bunch: 0,
                             shadeTolerance: 0.2, round: false,
                             tip: RGB.srgb(132, 146, 108), root: RGB.srgb(96, 98, 70))
            case .kawelu:
                return Shape(height: 0.45...0.95, width: 0.016, bend: 0.85, maxSlope: 1.0, clump: 1.8, bunch: 0.15,
                             shadeTolerance: 0.3, round: false,
                             tip: RGB.srgb(168, 158, 104), root: RGB.srgb(118, 108, 64))
            case .makaloa:
                return Shape(height: 0.4...1.4, width: 0.012, bend: 0.12, maxSlope: 0.3, clump: 0.7, bunch: 0,
                             shadeTolerance: 0.4, round: true,
                             tip: RGB.srgb(86, 108, 56), root: RGB.srgb(66, 74, 44))
            case .uki:
                return Shape(height: 0.4...1.1, width: 0.05, bend: 0.45, maxSlope: 1.43, clump: 1.3, bunch: 0.25,
                             shadeTolerance: 0.8, round: false,
                             tip: RGB.srgb(78, 108, 48), root: RGB.srgb(58, 70, 36))
            }
        }
    }

    /// A species' blades, each standing for a few leaves of a tuft. `height` metres; `width`
    /// metres at the root; `bend` how far the
    /// tip arches over (0 upright, 1 lying over); `maxSlope` the steepest ground (tan) it
    /// grows on; `clump` the spacing (m) of the Voronoi clumps that share a lean and height;
    /// `bunch` > 0 keeps only blades within that fraction of the spacing from a clump's
    /// centre (tussocks); `shadeTolerance` how much density survives under a full canopy;
    /// `round` stems face the camera rather than a fixed way. Colours are linear albedo.
    public struct Shape: Sendable {
        public var height: ClosedRange<Double>
        public var width: Double
        public var bend: Double
        public var maxSlope: Double
        public var clump: Double
        public var bunch: Double
        public var shadeTolerance: Double
        public var round: Bool
        public var tip: RGB
        public var root: RGB
    }

    /// What one plant community grows: its species, blades per m² where it grows (inside the
    /// tussocks for bunch species), how patchy (0 everywhere … 1 nowhere), and the share of
    /// the ground the cover hides as seen from afar (for the ground texture's tint).
    public struct Community: Sendable {
        public var channel: String
        public var species: Species
        public var density: Double
        public var patchiness: Double
        public var cover: Double
        /// Blade height as a factor of the species' (the strip's lawn is cut short, rank grass
        /// taller; coverGenerate).
        public var height: Double = 1
    }

    /// In the bundle's biome channel order (Look.communities).
    public static let communities: [Community] = [
        Community(channel: "biome-strand", species: .akiaki, density: 56, patchiness: 0.3, cover: 0.7),
        Community(channel: "biome-rocky-shore", species: .akiaki, density: 18, patchiness: 0.45, cover: 0.35),
        Community(channel: "biome-marsh", species: .makaloa, density: 24, patchiness: 0.35, cover: 0.7),
        // Dry lowlands are mostly bare red soil between kawelu bunches.
        Community(channel: "biome-dry-forest", species: .kawelu, density: 60, patchiness: 0.5, cover: 0.2),
        Community(channel: "biome-mesic-forest", species: .uki, density: 50, patchiness: 0.35, cover: 0.35),
        Community(channel: "biome-wet-forest", species: .uki, density: 50, patchiness: 0.3, cover: 0.35),
        Community(channel: "biome-riparian", species: .uki, density: 40, patchiness: 0.3, cover: 0.3),
        Community(channel: "biome-cloud-shrubland", species: .uki, density: 45, patchiness: 0.3, cover: 0.4),
        Community(channel: "biome-bog", species: .uki, density: 35, patchiness: 0.25, cover: 0.4),
        Community(channel: "biome-cliff", species: .uki, density: 0, patchiness: 1, cover: 0),
        Community(channel: "biome-montane", species: .uki, density: 30, patchiness: 0.4, cover: 0.3),
    ]

    /// The community whose cover the crest band grows (RockCover.crestBand): the cloud
    /// shrubland's ʻuki tussocks, as on the windswept summits.
    public static let crestCommunity = communities.firstIndex { $0.channel == "biome-cloud-shrubland" }!

    /// The cover past the blades (terrainFragment's coverFarLayer): how much of the ground
    /// the grasses hide, worked out from the blades' own size and density so the layer carries
    /// on what they show where they end. Seen from above a community hides its `cover`; seen
    /// at a slant the line of sight runs through more grass. Its chance of reaching the ground
    /// is exp(-(τ + λ tan θ)), θ from straight down: τ = -ln(1 - cover) (the top view), λ the
    /// blades' side-on area per m² of ground (density × the share of candidates a bunch keeps
    /// × a blade's side-on area, bunches counting for less since their blades hide each other).
    public enum Far {
        /// Leaves a blade draws where the blades thin (LOD1: two leaves, widened by 1.35).
        public static let leavesSeen = 2.7
        /// Bunched blades hide one another: their side-on area counts for this much.
        public static let bunchClumping = 0.6

        /// Side-on area of one blade (its tuft of leaves), m², seen from a random side.
        public static func frontalArea(_ s: Species, heightFactor: Double = 1) -> Double {
            let shape = s.shape
            let height = 0.5 * (shape.height.lowerBound + shape.height.upperBound) * heightFactor
            // Tapered to the tip (coverVertex); a bent blade stands lower.
            let taper = shape.round ? 0.7 : 1 / 1.8
            let standing = 1 - 0.225 * shape.bend
            // A flat leaf turned any way shows 2/π of its width; a round stem all of it.
            let facing = shape.round ? 1 : 2 / Double.pi
            return leavesSeen * shape.width * taper * height * standing * facing
        }

        /// The share of a community's candidates that grow for a bunch species: those within
        /// bunch × (0.7…1.3) clump spacings of a clump's centre (coverGenerate); 1 for runners.
        public static func bladeShare(_ s: Species) -> Double {
            let b = s.shape.bunch
            guard b > 0 else { return 1 }
            // E[(0.7 + 0.6u)²] over u in 0…1.
            return Double.pi * b * b * (0.49 + 0.42 + 0.12)
        }

        /// λ per blade per m² of the community's density.
        public static func perBlade(_ s: Species, heightFactor: Double = 1) -> Double {
            frontalArea(s, heightFactor: heightFactor) * bladeShare(s) * (s.shape.bunch > 0 ? bunchClumping : 1)
        }

        /// The share of the ground a community covers in patches (coverPatch), on average.
        public static func patchMean(_ patchiness: Double) -> Double {
            let lo = patchiness - 0.12, hi = patchiness + 0.12
            var sum = 0.0
            for n in patchNoise {
                let t = min(max((n - lo) / (hi - lo), 0), 1)
                sum += t * t * (3 - 2 * t)
            }
            return sum / Double(patchNoise.count)
        }

        /// The share of the ground hidden seen at cosZenith from straight down, inside grown
        /// patches if `patch` is 1, on average over them if nil.
        public static func coverage(_ c: Community, cosZenith: Double, patch: Double? = nil) -> Double {
            let grown = patch ?? patchMean(c.patchiness)
            let tau = -log(1 - min(c.cover, 0.999)) * grown
            let lambda = c.density * perBlade(c.species, heightFactor: c.height) * grown
            let cz = max(cosZenith, 0.004)
            let tangent = (1 - cz * cz).squareRoot() / cz
            return 1 - exp(-(tau + lambda * tangent))
        }

        /// The airstrip's grass (coverGenerate): a mown lawn of short ʻakiʻaki, and left alone,
        /// rank grass: kawelu bunches (55 %) among ʻakiʻaki runs, both a little taller than the wild's.
        public static let lawn = Community(channel: "lawn", species: .akiaki, density: 52, patchiness: 0, cover: 0.95, height: 0.65)
        public static let rankBunchShare = 0.55
        public static let rankBunches = Community(channel: "rank-kawelu", species: .kawelu, density: 58, patchiness: 0.22, cover: 0.8, height: 1.27)
        public static let rankRuns = Community(channel: "rank-akiaki", species: .akiaki, density: 58, patchiness: 0.22, cover: 0.8, height: 1.27)

        /// coverPatch's noise (GroundCoverShaders, reproduced bit for bit) on a 256² grid 1.37 m apart.
        static let patchNoise: [Double] = {
            func hash(_ x: Double, _ y: Double) -> Double {
                var h = UInt32(bitPattern: Int32(x)) &* 0x8da6b343 ^ UInt32(bitPattern: Int32(y)) &* 0xd8163841
                h ^= h >> 15; h = h &* 0x2c1b3c6d; h ^= h >> 12; h = h &* 0x297a2d39; h ^= h >> 15
                return Double(h & 0xffff) / 65535
            }
            func noise(_ x: Double, _ y: Double) -> Double {
                let ix = x.rounded(.down), iy = y.rounded(.down)
                var fx = x - ix, fy = y - iy
                fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy)
                let a = hash(ix, iy) + (hash(ix + 1, iy) - hash(ix, iy)) * fx
                let b = hash(ix, iy + 1) + (hash(ix + 1, iy + 1) - hash(ix, iy + 1)) * fx
                return a + (b - a) * fy
            }
            var out: [Double] = []
            out.reserveCapacity(256 * 256)
            for j in 0..<256 {
                for i in 0..<256 {
                    let x = 1000 + Double(i) * 1.37, y = 2000 + Double(j) * 1.37
                    out.append(0.6 * noise(x / 7 + 3.1, y / 7 + 3.1) + 0.4 * noise(x / 2.3 + 17.9, y / 2.3 + 17.9))
                }
            }
            return out
        }()
    }

    /// The blades' stand-ins from where they thin out to a few hundred metres (docs/flora.md
    /// §12): clusters, each a `size` m patch of tufts drawn as three crossed upright cards and
    /// one lying flat, textured from an atlas baked at load from the blades themselves (one
    /// patch per kind, grown as coverGenerate grows the blades). Generated per `tileSize` m
    /// tile on a `tileGrid`² jittered grid, one cluster per cell at most.
    public enum Clusters {
        public enum Kind: Int, CaseIterable, Sendable {
            case akiaki, kawelu, makaloa, uki
            /// A structure's mown grass strip, and the same left alone (rank grass).
            case lawn, rank

            /// The species a kind's blades mostly are.
            public var species: Species {
                switch self {
                case .akiaki, .lawn: return .akiaki
                case .kawelu, .rank: return .kawelu
                case .makaloa: return .makaloa
                case .uki: return .uki
                }
            }
        }

        public static let size = 2.0
        public static let tileSize = 32.0
        public static let tileGrid = 16
        public static var tileCandidates: Int { tileGrid * tileGrid }

        /// One blade of a baked patch (metres, around the patch's centre on level ground).
        public struct Blade: Sendable {
            public var x, y: Double
            public var height: Double
            public var width: Double
            public var bend: Double
            /// The way its tip leans (radians from +x).
            public var facing: Double
            public var species: Species
            public var mown: Bool
            /// 0…1, for its tint and whether it's a dry leaf (coverVertex).
            public var random: Double
        }

        /// The community each wild kind's patch is grown as.
        static func community(_ kind: Kind) -> Community {
            let channel: String
            switch kind {
            case .akiaki: channel = "biome-strand"
            case .kawelu: channel = "biome-dry-forest"
            case .makaloa: channel = "biome-marsh"
            default: channel = "biome-mesic-forest"
            }
            return communities.first { $0.channel == channel }!
        }

        /// The patch's blades, as coverGenerate and coverCull would make them at full density:
        /// one candidate per 1/8 m cell, kept by density; bunch species only near their clumps'
        /// centres; clumps sharing a lean and a height.
        public static func patch(_ kind: Kind) -> [Blade] {
            var rng = SplitMix(seed: 0x9e37_79b9_7f4a_7c15 &* UInt64(kind.rawValue + 1))
            func random() -> Double { rng.next() }
            // Clump sites on each spacing's grid, from a hash of the cell (stable per kind).
            func hash(_ i: Int, _ j: Int, _ salt: UInt64) -> Double {
                var h = SplitMix(seed: UInt64(bitPattern: Int64(i &* 73_856_093 ^ j &* 19_349_663)) ^ salt &* 0x5851_f42d_4c95_7f2d)
                return h.next()
            }
            let step = 1.0 / 8.0
            let cells = Int((size / step).rounded())
            var blades: [Blade] = []
            for j in 0..<cells {
                for i in 0..<cells {
                    let x = (Double(i) + random()) * step - size / 2, y = (Double(j) + random()) * step - size / 2
                    var species = kind.species
                    var density = 0.0
                    let mown = kind == .lawn
                    let rank = kind == .rank
                    if mown { density = Far.lawn.density }
                    else if rank {
                        density = Far.rankBunches.density
                        species = random() < Far.rankBunchShare ? .kawelu : .akiaki
                    } else { density = community(kind).density }
                    let shape = species.shape
                    // Clumps: the nearest of the spacing's jittered sites.
                    let spacing = shape.clump
                    let qx = x / spacing + 50, qy = y / spacing + 50
                    var best = 1e9, centre = (0.0, 0.0), cell = (0, 0)
                    for dj in -1...1 {
                        for di in -1...1 {
                            let ci = Int(qx.rounded(.down)) + di, cj = Int(qy.rounded(.down)) + dj
                            let ox = Double(ci) + hash(ci, cj, 1), oy = Double(cj) + hash(ci, cj, 2)
                            let d = ((qx - ox) * (qx - ox) + (qy - oy) * (qy - oy)).squareRoot()
                            if d < best { best = d; centre = ((ox - 50) * spacing, (oy - 50) * spacing); cell = (ci, cj) }
                        }
                    }
                    if shape.bunch > 0 {
                        let r = shape.bunch * spacing * (0.7 + 0.6 * hash(cell.0, cell.1, 3))
                        if best * spacing > r { continue }
                    }
                    if random() >= density * step * step { continue }
                    let lean = hash(cell.0, cell.1, 4) * 2 * Double.pi
                    let out = (x - centre.0, y - centre.1)
                    var facing = (out.0 * out.0 + out.1 * out.1) > 1e-6 ? atan2(out.1, out.0) : lean
                    // Halfway to the clump's lean, spread a little.
                    facing = atan2(0.65 * sin(facing) + 0.35 * sin(lean), 0.65 * cos(facing) + 0.35 * cos(lean))
                    facing += (random() - 0.5) * 1.6
                    let clumpHeight = 0.75 + 0.5 * hash(cell.0, cell.1, 5)
                    let centreFactor = shape.bunch > 0 ? 1 - 0.35 * min(max(best / shape.bunch, 0), 1) : 1
                    let f: Double
                    let bend: Double
                    if mown {
                        f = 0.55 + 0.2 * random()
                        bend = shape.bend * (0.4 + 0.3 * random())
                    } else {
                        let rankHeight = rank ? 1.15 + 0.25 * random() : 1
                        f = rankHeight * clumpHeight * centreFactor * (0.7 + 0.6 * random())
                        bend = shape.bend * ((rank ? 1.1 : 0.7) + 0.6 * random())
                    }
                    let h = shape.height.lowerBound + (shape.height.upperBound - shape.height.lowerBound) * min(max(f - 0.5, 0), 1)
                    blades.append(Blade(x: x, y: y, height: h * f, width: shape.width * (0.7 + 0.6 * random()),
                                        bend: bend, facing: facing, species: species, mown: mown, random: random()))
                }
            }
            return blades
        }

        /// The third of the patch's blades nearest its middle plane (each upright card's): a
        /// third of the blades rather than of the depth, so a patch of a few big bunches
        /// (kawelu) still shows some on every card.
        public static func slab(_ kind: Kind) -> [Blade] {
            let all = patch(kind)
            return Array(all.sorted { abs($0.y) < abs($1.y) }.prefix((all.count + 2) / 3))
        }

        /// The height an upright card stands to (m): its tallest blade's.
        public static func cardHeight(_ kind: Kind) -> Double {
            (patch(kind).map(\.height).max() ?? 0.3) * 1.02
        }
    }

    /// A small deterministic generator (the clusters' baked patches).
    struct SplitMix {
        var state: UInt64
        init(seed: UInt64) { state = seed }
        mutating func next() -> Double {
            state &+= 0x9e37_79b9_7f4a_7c15
            var z = state
            z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
            z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
            z ^= z >> 31
            return Double(z >> 11) / Double(1 << 53)
        }
    }

    /// Tiles the cover is generated in (metres), and candidates per tile on a jittered grid
    /// (`tileGrid`² of them): one blade at most per candidate.
    public static let tileSize = 8.0
    public static let tileGrid = 64
    public static var tileCandidates: Int { tileGrid * tileGrid }
    /// Where tufts drop from LOD0 to LOD1 (m); LOD0 morphs into LOD1's shape from half of it.
    public static let lod0Distance = 12.0

    /// The app's and snapshots' flags: `--cover off`, `--cover-range M` (where blades end;
    /// full density to half of it), `--cover-density X` (scales every community's).
    public struct Settings: Sendable {
        public var enabled = true
        public var range: Float = 50
        public var density: Float = 1
        /// Blade clusters past the blades (`--cover-clusters off`), out to `clusterRange` m (`--cover-far M`).
        public var clusters = true
        public var clusterRange: Float = 300

        public init(enabled: Bool = true, range: Float = 50, density: Float = 1, clusters: Bool = true, clusterRange: Float = 300) {
            self.enabled = enabled
            self.range = range
            self.density = density
            self.clusters = clusters
            self.clusterRange = clusterRange
        }

        public init(arguments: [String]) {
            func value(_ name: String) -> String? {
                guard let i = arguments.firstIndex(of: name), i + 1 < arguments.count else { return nil }
                return arguments[i + 1]
            }
            enabled = value("--cover") != "off"
            range = value("--cover-range").flatMap(Float.init) ?? 50
            density = value("--cover-density").flatMap(Float.init) ?? 1
            clusters = value("--cover-clusters") != "off"
            clusterRange = value("--cover-far").flatMap(Float.init) ?? 300
        }
    }

    /// The tables as Metal constants (GroundCoverShaders).
    public static var metalTable: String {
        func f(_ v: Double) -> String { String(format: "%.5f", v) }
        func rgb(_ c: RGB) -> String { "float3(\(f(c.r)), \(f(c.g)), \(f(c.b)))" }
        let shapes = Species.allCases.map(\.shape)
        let a = shapes.map { "float4(\(f($0.height.lowerBound)), \(f($0.height.upperBound)), \(f($0.width)), \(f($0.bend)))" }
        let b = shapes.map { "float4(\(f($0.maxSlope)), \(f($0.clump)), \(f($0.bunch)), \(f($0.shadeTolerance)))" }
        let round = shapes.map { $0.round ? "1" : "0" }
        let tips = shapes.map { rgb($0.tip) }, roots = shapes.map { rgb($0.root) }
        let c = communities.map { "float4(\($0.species.rawValue), \(f($0.density)), \(f($0.patchiness)), \(f($0.cover)))" }
        let n = Species.allCases.count
        let perBlade = Species.allCases.map { f(Far.perBlade($0)) }
        let farHeight = shapes.map { f(0.5 * ($0.height.lowerBound + $0.height.upperBound)) }
        let patchMeans = communities.map { f(Far.patchMean($0.patchiness)) }
        let taus = communities.map { f(-log(1 - min($0.cover, 0.999))) }
        // A strip's grass: λ per unit of density and height (bunch share already in), τ, patch mean, height factor.
        func strip(_ c: Community) -> String {
            "float4(\(f(c.density * Far.perBlade(c.species, heightFactor: c.height))), \(f(-log(1 - c.cover))), \(f(Far.patchMean(c.patchiness))), \(f(c.height)))"
        }
        return """
        constant int kCoverSpecies = \(n);
        constant float4 kCoverShapeA[\(n)] = { \(a.joined(separator: ", ")) };   // height min, max (m), width (m), bend
        constant float4 kCoverShapeB[\(n)] = { \(b.joined(separator: ", ")) };   // max slope, clump spacing (m), bunch, shade tolerance
        constant int kCoverRound[\(n)] = { \(round.joined(separator: ", ")) };
        constant float3 kCoverTip[\(n)] = { \(tips.joined(separator: ", ")) };
        constant float3 kCoverRoot[\(n)] = { \(roots.joined(separator: ", ")) };
        constant float4 kCoverCommunity[\(communities.count)] = { \(c.joined(separator: ", ")) };  // species, blades/m², patchiness, cover
        constant int kCoverCrestIndex = \(crestCommunity);  // the crest band's community (crestCommunity)
        constant float4 kCoverCrestCommunity = \(c[crestCommunity]);
        constant float kCoverTile = \(f(tileSize));
        constant int kCoverGrid = \(tileGrid);
        constant float kCoverFarPerBlade[\(n)] = { \(perBlade.joined(separator: ", ")) };  // far layer: λ per blade/m² (GroundCover.Far)
        constant float kCoverFarHeight[\(n)] = { \(farHeight.joined(separator: ", ")) };   // mean blade height (m)
        constant float kCoverFarTau[\(communities.count)] = { \(taus.joined(separator: ", ")) };   // -ln(1 - cover)
        constant float kCoverPatchMean[\(communities.count)] = { \(patchMeans.joined(separator: ", ")) };
        constant float4 kCoverFarLawn = \(strip(Far.lawn));   // λ, τ, patch mean, height factor
        constant float4 kCoverFarRank[2] = { \(strip(Far.rankBunches)), \(strip(Far.rankRuns)) };
        constant float kCoverFarRankBunchShare = \(f(Far.rankBunchShare));

        """
    }
}
