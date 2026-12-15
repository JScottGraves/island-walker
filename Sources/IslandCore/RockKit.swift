import Foundation
import simd

/// The basalt kit (research/pali-rock.md, option F): rock a heightfield can't make, modelled in
/// Blender (models/basalt_kit.py): overhanging flow ledges, dike fins, pinnacles, columns,
/// jointed outcrops and a boulder, each with a coarse copy for far off and colliders.
///
/// A piece's frame is Blender's: x along the ridge or the face, its front looking down the
/// fall line (−y), z up from the ground line it stands on; its base goes about 3 m below
/// that, sunk into the ground (so it stands on a slope or astride a crest without floating).
public struct RockKit: Sendable {
    public var pieces: [RockPiece]

    /// Models/basalt-kit.glb, read once.
    public static func load() throws -> RockKit {
        try RockKit(model: StructureModel.named("basalt-kit"))
    }

    public init(pieces: [RockPiece]) { self.pieces = pieces }

    /// The pieces of a model laid out as models/basalt_kit.py lays them: a node per piece (NAME)
    /// and one per coarse copy (NAME-lod1), colliders COL_NAME.k.
    public init(model: StructureModel) throws {
        let m = model.mesh
        // The model's (u, v, up) frame is left-handed: v is Blender's −y.
        func local(_ p: SIMD3<Float>, _ pivot: SIMD3<Double>) -> SIMD3<Float> {
            SIMD3(p.x - Float(pivot.x), -(p.y - Float(pivot.y)), p.z - Float(pivot.z))
        }
        func vertices(_ part: StructureModel.Part) -> [RockPiece.Vertex] {
            m.vertices[part.vertices].map { v in
                RockPiece.Vertex(position: local(v.position, part.pivot), normal: SIMD3(v.normal.x, -v.normal.y, v.normal.z))
            }
        }
        let byName = Dictionary(model.parts.map { ($0.name, $0) }, uniquingKeysWith: { a, _ in a })
        var pieces: [RockPiece] = []
        for part in model.parts where !part.name.hasSuffix("-lod1") && !part.name.hasPrefix("COL_") {
            guard let coarse = byName[part.name + "-lod1"] else { throw StructureModel.LoadError.malformed("\(part.name) has no lod1") }
            let lod0 = vertices(part)
            var lo = SIMD3<Double>(repeating: .infinity), hi = -lo
            var flo = SIMD2<Double>(repeating: .infinity), fhi = -flo
            for v in lod0 {
                let p = SIMD3<Double>(v.position)
                lo = simd_min(lo, p)
                hi = simd_max(hi, p)
                if abs(p.z) < 0.35 {
                    flo = simd_min(flo, SIMD2(p.x, p.y))
                    fhi = simd_max(fhi, SIMD2(p.x, p.y))
                }
            }
            let colliders = model.boxes.filter { $0.name.hasPrefix("COL_\(part.name).") }.map { c in
                StructureModel.Collider(lo: SIMD3(c.lo.x - part.pivot.x, -(c.hi.y - part.pivot.y), c.lo.z - part.pivot.z),
                                        hi: SIMD3(c.hi.x - part.pivot.x, -(c.lo.y - part.pivot.y), c.hi.z - part.pivot.z),
                                        name: c.name)
            }
            let kind = RockPiece.Kind(name: part.name)
            pieces.append(RockPiece(name: part.name, lod0: lod0, lod1: vertices(coarse), lo: lo, hi: hi,
                                    footprint: RockPiece.Footprint(lo: flo, hi: fhi), colliders: colliders,
                                    weight: kind.weight, maxSlope: kind.maxSlope))
        }
        guard !pieces.isEmpty else { throw StructureModel.LoadError.malformed("no rock pieces") }
        self.pieces = pieces.sorted { $0.name < $1.name }
    }
}

public struct RockPiece: Sendable {
    public struct Vertex: Sendable, Equatable {
        public var position: SIMD3<Float>
        public var normal: SIMD3<Float>
    }

    public struct Footprint: Sendable, Equatable {
        public var lo: SIMD2<Double>
        public var hi: SIMD2<Double>
    }

    /// What sort of piece a name is, for how often it's chosen and how steep a slope it takes.
    enum Kind {
        case ledge, fin, pinnacle, columns, outcrop, boulder

        init(name: String) {
            if name.hasPrefix("ledge") { self = .ledge }
            else if name.hasPrefix("fin") { self = .fin }
            else if name.hasPrefix("pinnacle") { self = .pinnacle }
            else if name.hasPrefix("columns") { self = .columns }
            else if name.hasPrefix("boulder") { self = .boulder }
            else { self = .outcrop }
        }

        var weight: Double {
            switch self {
            case .ledge: return 1.0
            case .fin: return 0.6
            case .pinnacle: return 0.3
            case .columns: return 0.5
            case .outcrop: return 1.0
            case .boulder: return 0.8
            }
        }

        /// Rise over run: ledges, columns and outcrops jut from cliffs (most bare rock is
        /// cliff), fins, pinnacles and boulders stand on gentler crests and benches.
        var maxSlope: Double {
            switch self {
            case .ledge: return 3.5
            case .columns, .outcrop: return 3.0
            case .fin: return 1.0
            case .pinnacle: return 0.7
            case .boulder: return 0.9
            }
        }
    }

    public var name: String
    /// Three vertices a triangle, up close and far off.
    public var lod0: [Vertex]
    public var lod1: [Vertex]
    /// Its whole extent, base included.
    public var lo: SIMD3<Double>
    public var hi: SIMD3<Double>
    /// Where it meets its ground line (z = 0).
    public var footprint: Footprint
    /// Boxes in its frame, each as tall as the rock over it.
    public var colliders: [StructureModel.Collider]
    public var weight: Double
    public var maxSlope: Double
}

/// A piece where it stands: its ground line's origin, its x turned `yaw` from world +x
/// (counter-clockwise), scaled.
public struct RockInstance: Sendable, Equatable {
    public var piece: Int
    public var position: SIMD3<Double>
    public var yaw: Double
    public var scale: Double

    /// A direction in the piece's frame, in the world's.
    public func direction(_ d: SIMD3<Double>) -> SIMD3<Double> {
        let c = cos(yaw), s = sin(yaw)
        return SIMD3(c * d.x - s * d.y, s * d.x + c * d.y, d.z)
    }

    /// A point in the piece's frame, in the world.
    public func world(_ p: SIMD3<Double>) -> SIMD3<Double> { position + direction(p * scale) }

    /// Its colliders in the world, for the walker.
    public func colliders(_ kit: RockKit) -> [RockCollider] {
        kit.pieces[piece].colliders.map { c in
            let mid = world(SIMD3((c.lo.x + c.hi.x) / 2, (c.lo.y + c.hi.y) / 2, 0))
            return RockCollider(centre: SIMD2(mid.x, mid.y), axis: SIMD2(cos(yaw), sin(yaw)),
                                half: SIMD2(c.hi.x - c.lo.x, c.hi.y - c.lo.y) * (scale / 2),
                                bottom: position.z + c.bottom * scale, top: position.z + c.top * scale)
        }
    }
}

/// An upright box turned about z (Walker's ColliderBox): centre, unit axis, half extents along
/// and across it, bottom and top.
public struct RockCollider: Sendable, Equatable {
    public var centre: SIMD2<Double>
    public var axis: SIMD2<Double>
    public var half: SIMD2<Double>
    public var bottom: Double
    public var top: Double
}

/// Where the kit's pieces stand: at most one a cell of `cellSize` metres, chosen by a hash of
/// the cell, where the ground is bare rock (RockCover) — a modest share of the cells there,
/// none where it is green. Each faces down the fall line (on near-flat ground any way). On
/// level ground its ground line stands a little under the ground; where the ground rises across
/// it (a cliff) it's raised until its sunk base only just stays under the lowest ground round
/// its footprint (its front), so it juts from the face as a ledge or buttress, its back in it.
/// It's dropped where the face rises so steeply that its top would jut out less than `jut`.
public enum RockScatter {
    public struct Sample: Sendable {
        public var height: Double
        public var gradient: SIMD2<Double>
        /// RockCover.cover: bare rock's share.
        public var cover: Double

        public init(height: Double, gradient: SIMD2<Double>, cover: Double) {
            self.height = height
            self.gradient = gradient
            self.cover = cover
        }
    }

    public typealias Ground = (Double, Double) -> Sample

    public static let cellSize = 24.0
    /// The most cells that hold a piece, on bare rock.
    public static let density = 0.42
    /// How far under the highest ground round its footprint a piece's ground line stands on
    /// level ground (× scale).
    public static let sink = 0.2
    /// The least a piece's top juts out of the ground behind its front (× scale).
    public static let jut = 0.8
    /// How far its base stays under the lowest ground round its footprint (× scale): the
    /// detailed surface drawn stands up to about this far off the 10 m one it's placed on.
    public static let buried = 0.8

    /// The share of cells holding a piece on ground of rock cover `cover`.
    public static func chance(cover: Double) -> Double { density * RockCover.smoothstep(0.45, 0.85, cover) }

    /// A piece's scale: larger on cliffs, where a small one would hardly stand out of the face.
    public static func scale(slope: Double, _ r: Double) -> Double {
        let cliff = RockCover.smoothstep(0.8, 1.8, slope)
        return (0.75 + 0.5 * r) * (1 + 0.6 * cliff)
    }

    public static func place(cell: SIMD2<Int32>, seed: UInt64, kit: RockKit, ground: Ground) -> RockInstance? {
        var rng = SplitMix64(seed: Hash.mix(seed ^ Hash.mix(UInt64(UInt32(bitPattern: cell.x)) << 32 | UInt64(UInt32(bitPattern: cell.y)))))
        let x = (Double(cell.x) + rng.uniform(0.15, 0.85)) * cellSize
        let y = (Double(cell.y) + rng.uniform(0.15, 0.85)) * cellSize
        let pick = rng.unit(), choose = rng.unit(), size = rng.unit(), turn = rng.unit()
        let s = ground(x, y)
        guard pick < chance(cover: s.cover) else { return nil }
        let slope = simd_length(s.gradient)
        let fits = kit.pieces.indices.filter { kit.pieces[$0].maxSlope >= slope }
        guard !fits.isEmpty else { return nil }
        let total = fits.reduce(0) { $0 + kit.pieces[$1].weight }
        var left = choose * total, piece = fits[fits.count - 1]
        for k in fits {
            left -= kit.pieces[k].weight
            if left < 0 { piece = k; break }
        }
        let p = kit.pieces[piece]
        // Front (−y) down the fall line, give or take 8°.
        let yaw: Double
        if slope > 0.12 {
            let d = -s.gradient / slope
            yaw = atan2(d.x, -d.y) + (turn - 0.5) * 0.28
        } else {
            yaw = turn * 2 * .pi
        }
        var r = RockInstance(piece: piece, position: SIMD3(x, y, 0), yaw: yaw, scale: scale(slope: slope, size))
        // The ground over the footprint (a 5×5 grid on it, edges included).
        var lowest = Double.infinity, highest = -Double.infinity
        for a in 0...4 {
            for b in 0...4 {
                let local = SIMD3(p.footprint.lo.x + Double(a) / 4 * (p.footprint.hi.x - p.footprint.lo.x),
                                  p.footprint.lo.y + Double(b) / 4 * (p.footprint.hi.y - p.footprint.lo.y), 0)
                let w = r.world(local)
                let h = a == 2 && b == 2 && simd_length(SIMD2(w.x - x, w.y - y)) < 1e-9 ? s.height : ground(w.x, w.y).height
                lowest = min(lowest, h)
                highest = max(highest, h)
            }
        }
        r.position.z = min(highest - sink * r.scale, lowest - (p.lo.z + buried) * r.scale)
        let behind = r.world(SIMD3(0, p.footprint.lo.y + jut, 0))
        guard ground(behind.x, behind.y).height < r.position.z + p.hi.z * r.scale else { return nil }
        return r
    }
}

/// The pieces standing within `radius` of a centre (the camera), cell by cell: the same rocks
/// in a cell however the field moved there. Rebuilt once the centre has moved half a cell.
public struct RockField: Sendable {
    public let kit: RockKit
    public let seed: UInt64
    public let radius: Double
    /// Sorted by piece, so each piece's instances are drawn together.
    public private(set) var instances: [RockInstance] = []
    private var centre: SIMD2<Double>?
    private var cells: [SIMD2<Int32>: RockInstance?] = [:]

    public init(kit: RockKit, seed: UInt64, radius: Double) {
        self.kit = kit
        self.seed = seed
        self.radius = radius
    }

    /// Moves the field's centre; true when its rocks changed.
    public mutating func update(centre c: SIMD2<Double>, ground: RockScatter.Ground) -> Bool {
        if let centre, simd_distance(centre, c) < RockScatter.cellSize / 2 { return false }
        centre = c
        let size = RockScatter.cellSize
        let lo = SIMD2<Int32>(Int32(floor((c.x - radius) / size)), Int32(floor((c.y - radius) / size)))
        let hi = SIMD2<Int32>(Int32(floor((c.x + radius) / size)), Int32(floor((c.y + radius) / size)))
        var kept: [SIMD2<Int32>: RockInstance?] = [:]
        var list: [(SIMD2<Int32>, RockInstance)] = []
        for j in lo.y...hi.y {
            for i in lo.x...hi.x {
                let mid = (SIMD2(Double(i), Double(j)) + 0.5) * size
                guard simd_distance(mid, c) < radius + size else { continue }
                let cell = SIMD2(i, j)
                let r = cells[cell] ?? RockScatter.place(cell: cell, seed: seed, kit: kit, ground: ground)
                kept[cell] = .some(r)
                if let r, simd_distance(SIMD2(r.position.x, r.position.y), c) < radius { list.append((cell, r)) }
            }
        }
        cells = kept
        list.sort { a, b in
            a.1.piece != b.1.piece ? a.1.piece < b.1.piece : (a.0.y != b.0.y ? a.0.y < b.0.y : a.0.x < b.0.x)
        }
        let next = list.map(\.1)
        defer { instances = next }
        return next != instances
    }

    /// The colliders of the rocks standing within `radius` of (x, y).
    public func colliders(x: Double, y: Double, radius r: Double) -> [RockCollider] {
        let p = SIMD2(x, y)
        return instances.filter { simd_distance(SIMD2($0.position.x, $0.position.y), p) < r + 12 * $0.scale }
            .flatMap { $0.colliders(kit) }
            .filter { simd_distance($0.centre, p) < r + simd_length($0.half) }
    }
}
