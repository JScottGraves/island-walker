import Foundation
import IslandCore

/// One field station's research hut per island, out in the wet forest: a kit building
/// (models/research_hut.py) on a small yard levelled out of the slope, in a clearing kept to
/// grass, its door looking down the slope.
///
/// "Wet forest" here counts mesic forest at half weight (`lushness`), so an island too dry for
/// any wet forest (seed 42) puts it in its mesic forest.
///
/// Search: every coarse cell in the island's wettest forest (its wet forest weight at least
/// `minWetForest`, or on a drier island at least `wettestShare` of its highest, which must
/// still reach `leastWetForest`), well up from the sea, tried at small shifts on the fine grid: the yard levelled at its ground's mean
/// height, refused where that cuts or fills more than `maxCut` anywhere or where the ground
/// round it is steeper than `maxSlope` (a cliff's lip, a gully's side). Scored by the earth
/// moved, then the denser the wet forest the better. An island with no wet forest gets none.
///
/// Its zones: the yard (bare earth, graded level) round the hut's footprint, then the clearing.
public struct ResearchHut: StructureKind {
    public struct Params: Sendable {
        /// The model (Models/NAME.glb), also the kind written on it.
        public var model = "research-hut"
        /// The hut's half extents along and across (m); nil reads them from the model's colliders.
        public var footprint: (halfLength: Double, halfWidth: Double)?
        /// Bare, levelled earth this far round the footprint (the fine grid is ~10 m: a narrower
        /// graded zone may hold no cell centre), then grass this much further.
        public var yard = 3.0
        public var clearing = 5.0
        /// The wet forest's weight here at least this, or on a drier island (seed 42's forest is
        /// nowhere mostly wet) at least this share of its highest anywhere, but never under `leastWetForest`.
        public var minWetForest = 0.5
        public var wettestShare = 0.7
        public var leastWetForest = 0.1
        /// How much a cell of mesic forest counts as wet forest (an island too dry for any).
        public var mesicShare = 0.5
        /// Its middle this high above the sea at least (m), and this far from it (m).
        public var minAboveSea = 60.0
        public var minSeaDistance = 400.0
        /// Most ground cut or filled anywhere under the yard (m).
        public var maxCut = 1.5
        /// Steepest ground round it, over ±`slopeReach` m: well under the grading's 1:3 banks
        /// (Grading.run), which on ground nearly that steep run out for hundreds of metres (and
        /// the runtime keeps a structure's banks to grass: a meadow in the forest).
        public var maxSlope = 0.12
        public var slopeReach = 20.0
        /// Keep this far from other structures (m).
        public var clearance = 300.0
        public init() {}
    }

    public var params = Params()
    public var name: String { params.model }
    public var priority: Int { 20 }

    public init(params: Params = Params()) { self.params = params }

    struct Site {
        var x: Double, y: Double, heading: Double
        var elevation: Double
        var score: Double
    }

    /// The footprint: the params' or the model's colliders' reach.
    func footprint() -> (halfLength: Double, halfWidth: Double)? {
        if let f = params.footprint { return f }
        guard let m = try? StructureModel.named(params.model), let (lo, hi) = Airstrip.reach(of: m) else { return nil }
        return (Swift.max(-lo.x, hi.x), Swift.max(-lo.y, hi.y))
    }

    public func place(in ctx: SiteContext) -> [Structure] {
        guard let f = footprint() else {
            print("structures: no \(name): no model \(params.model)")
            return []
        }
        guard let site = search(ctx, footprint: f) else {
            print("structures: no wet forest clearing for a \(name)")
            return []
        }
        let p = params
        let zones = [
            StructureZone(name: "hut yard", halfLength: f.halfLength + p.yard, halfWidth: f.halfWidth + p.yard,
                          surface: .earth, plants: .none, graded: true),
            StructureZone(name: "hut clearing", halfLength: f.halfLength + p.yard + p.clearing,
                          halfWidth: f.halfWidth + p.yard + p.clearing, surface: .natural, plants: .grassOnly, graded: false),
        ]
        return [Structure(id: name, kind: name, x: site.x, y: site.y, heading: site.heading,
                          elevation: site.elevation, slope: 0, zones: zones,
                          properties: ["model": p.model, "condition": "abandoned", "banks": "local",
                                       "score": String(format: "%.3f", site.score),
                                       "lushness": String(format: "%.2f", lushness(ctx, site.x, site.y)),
                                       "mesic": String(format: "%.2f", ctx.community(.mesicForest, site.x, site.y)),
                                       "dry": String(format: "%.2f", ctx.community(.dryForest, site.x, site.y))])]
    }

    /// How much like a thick wet forest (x, y) is: its wet forest weight plus `mesicShare` of
    /// its mesic, times how thick the runtime grows trees there (FloraMaps.site in the Engine:
    /// thinned on dry ground and exposed crests).
    func lushness(_ ctx: SiteContext, _ x: Double, _ y: Double) -> Double {
        let forest = Double(ctx.community(.wetForest, x, y)) + params.mesicShare * Double(ctx.community(.mesicForest, x, y))
        var site = 1.0
        if let mai = ctx.mai {
            site = Swift.min(1, Swift.max(0, (Double(ctx.at(mai, x, y)) + 500) / 3500))
            if let e = ctx.exposure { site *= 1 - 0.6 * Double(ctx.at(e, x, y)) }
        }
        return forest * site
    }

    /// The wet forest weight a site needs on this island (0: none wet enough anywhere).
    func wetForestNeeded(_ ctx: SiteContext) -> Double {
        let p = params
        let sea = Double(ctx.seaLevel)
        let cell = ctx.coarse.cellSize
        var highest = 0.0
        for j in 0..<ctx.coarse.height {
            for i in 0..<ctx.coarse.width where Double(ctx.coarse[i, j]) >= sea + p.minAboveSea {
                highest = Swift.max(highest, lushness(ctx, (Double(i) + 0.5) * cell, (Double(j) + 0.5) * cell))
            }
        }
        let need = Swift.min(p.minWetForest, p.wettestShare * highest)
        return need >= p.leastWetForest ? need : 0
    }

    func search(_ ctx: SiteContext, footprint f: (halfLength: Double, halfWidth: Double)) -> Site? {
        let p = params
        let sea = Double(ctx.seaLevel)
        let cell = ctx.coarse.cellSize
        let radius = hypot(f.halfLength + p.yard + p.clearing, f.halfWidth + p.yard + p.clearing)
        let wettest = wetForestNeeded(ctx)
        guard wettest > 0 else { return nil }
        var picks: [(x: Double, y: Double)] = []
        for j in 1..<(ctx.coarse.height - 1) {
            for i in 1..<(ctx.coarse.width - 1) {
                let x = (Double(i) + 0.5) * cell, y = (Double(j) + 0.5) * cell
                if lushness(ctx, x, y) < wettest { continue }
                if Double(ctx.coarse[i, j]) < sea + p.minAboveSea { continue }
                if Double(ctx.seaDistance[i, j]) < p.minSeaDistance { continue }
                picks.append((x, y))
            }
        }
        let offsets = stride(from: -cell / 2, through: cell / 2, by: Swift.max(ctx.fine.cellSize, cell / 4)).map { $0 }
        let lock = NSLock()
        var best: Site?
        Parallel.forRanges(picks.count) { range in
            var local: Site?
            for k in range {
                for dy in offsets {
                    for dx in offsets {
                        let x = picks[k].x + dx, y = picks[k].y + dy
                        guard ctx.isClear(x: x, y: y, radius: radius, margin: p.clearance),
                              let s = evaluate(ctx, x: x, y: y, footprint: f, minWet: wettest) else { continue }
                        // Ties broken by position, so the pick doesn't hang on thread order.
                        if let l = local, (s.score, s.x, s.y) >= (l.score, l.x, l.y) { continue }
                        local = s
                    }
                }
            }
            if let local {
                lock.lock()
                if best.map({ (local.score, local.x, local.y) < ($0.score, $0.x, $0.y) }) ?? true { best = local }
                lock.unlock()
            }
        }
        return best
    }

    /// The hut centred at (x, y), its door down the slope, or nil where it breaks a rule.
    func evaluate(_ ctx: SiteContext, x: Double, y: Double, footprint f: (halfLength: Double, halfWidth: Double),
                  minWet: Double) -> Site? {
        let p = params
        let sea = Double(ctx.seaLevel)
        let wet = lushness(ctx, x, y)
        guard wet >= minWet else { return nil }
        // The slope round it, and which way is down.
        let r = p.slopeReach
        let gx = Double(ctx.at(ctx.fine, x + r, y) - ctx.at(ctx.fine, x - r, y)) / (2 * r)
        let gy = Double(ctx.at(ctx.fine, x, y + r) - ctx.at(ctx.fine, x, y - r)) / (2 * r)
        guard hypot(gx, gy) <= p.maxSlope else { return nil }
        // The door (+v, compass heading + 90°) down the slope; along the contour where it's flat.
        let down = hypot(gx, gy) > 1e-6 ? atan2(-gx, -gy) * 180 / .pi : 180
        var heading = (down - 90).truncatingRemainder(dividingBy: 360)
        if heading < 0 { heading += 360 }
        let probe = Structure(id: "", kind: name, x: x, y: y, heading: heading, elevation: 0, slope: 0, zones: [])
        let hl = f.halfLength + p.yard, hw = f.halfWidth + p.yard
        let step = Swift.max(ctx.fine.cellSize / 2, 2.0)
        var hs: [Double] = []
        for u in stride(from: -hl, through: hl + 1e-6, by: step) {
            for v in stride(from: -hw, through: hw + 1e-6, by: step) {
                let w = probe.world(u: u, v: v)
                if w.x < 0 || w.y < 0 || w.x > ctx.domain || w.y > ctx.domain { return nil }
                hs.append(Double(ctx.at(ctx.fine, w.x, w.y)))
            }
        }
        let elevation = hs.reduce(0, +) / Double(hs.count)
        guard elevation > sea + p.minAboveSea else { return nil }
        var cut = 0.0, worst = 0.0
        for h in hs {
            cut += abs(h - elevation)
            worst = Swift.max(worst, abs(h - elevation))
        }
        guard worst <= p.maxCut else { return nil }
        let score = cut / Double(hs.count) + 0.3 * worst - 0.5 * Swift.min(wet, 1)
        return Site(x: x, y: y, heading: heading, elevation: elevation, score: score)
    }
}
