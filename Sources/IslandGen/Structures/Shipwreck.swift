import Foundation
import IslandCore

/// One wrecked coaster per island, driven high up a sandy beach by some long-ago storm: its bow
/// pointing up the beach, turned a little off straight, its keel sunk in the sand.
///
/// Search: every coarse cell near the shore whose ground sits in the dry sand band
/// (`elevation` above the sea), scored on the fine grid at small shifts: sand (the strand
/// community) first, then an open, windward shore (wrecks pile up where the trade swell comes
/// ashore), then the least sand to move under the hull, then near the middle of the band. The
/// bow points up the beach (away from the sea) and turns off that by `skew` degrees, to either
/// side (seeded per site). An island with no such beach gets no wreck.
///
/// Its zones: the hull's footprint graded level across and along the beach's own fall (the
/// sand inside its hold is this ground: the model has no floor there), then a bare margin round
/// it so nothing grows against or through its plating.
public struct Shipwreck: StructureKind {
    public struct Params: Sendable {
        /// The model (Models/NAME.glb: models/shipwreck.py).
        public var model = "shipwreck"
        /// The hull's footprint at the sand, half extents (m), bow along +u.
        public var hullHalfLength = 17.5
        public var hullHalfWidth = 4.6
        /// The sand graded this far round the hull too (the fine grid is ~10 m: a zone as narrow
        /// as the hull may hold no cell centre), and bare this much further out.
        public var sandApron = 3.0
        public var margin = 4.0
        /// The sand under its middle this high above the sea (m): above the swash, still beach.
        public var elevation: ClosedRange<Double> = 0.9...2.2
        public var idealElevation = 1.4
        /// Every point of the footprint at least this far above the sea (no sea inside the hull).
        public var minAboveSea = 0.5
        /// Its middle at most this far from the sea (m).
        public var maxSeaDistance = 260.0
        /// Steepest fall of the beach along the hull that the grade follows (beyond it, cut).
        public var maxGrade = 0.03
        /// Most sand moved anywhere under the hull (m).
        public var maxCut = 0.8
        /// Degrees the bow turns off straight up the beach.
        public var skew: ClosedRange<Double> = 18...38
        /// Keep this far from other structures (m).
        public var clearance = 400.0
        public init() {}
    }

    public var params = Params()
    public var name: String { "shipwreck" }
    public var priority: Int { 10 }

    public init(params: Params = Params()) { self.params = params }

    struct Site {
        var x: Double, y: Double, heading: Double
        var elevation: Double, slope: Double
        var score: Double
    }

    public func place(in ctx: SiteContext) -> [Structure] {
        guard let site = search(ctx) else {
            print("structures: no beach for a shipwreck")
            return []
        }
        let p = params
        let zones = [
            StructureZone(name: "hold sand", halfLength: p.hullHalfLength + p.sandApron,
                          halfWidth: p.hullHalfWidth + p.sandApron,
                          surface: .natural, plants: .none, graded: true),
            StructureZone(name: "wreck margin", halfLength: p.hullHalfLength + p.sandApron + p.margin,
                          halfWidth: p.hullHalfWidth + p.sandApron + p.margin, surface: .natural, plants: .none, graded: false),
        ]
        return [Structure(id: name, kind: name, x: site.x, y: site.y, heading: site.heading,
                          elevation: site.elevation, slope: site.slope, zones: zones,
                          properties: ["model": p.model, "condition": "wrecked",
                                       "score": String(format: "%.3f", site.score)])]
    }

    var radius: Double {
        let p = params
        return hypot(p.hullHalfLength + p.sandApron + p.margin, p.hullHalfWidth + p.sandApron + p.margin)
    }

    func search(_ ctx: SiteContext) -> Site? {
        let p = params
        let sea = Double(ctx.seaLevel)
        let cell = ctx.coarse.cellSize
        var picks: [(x: Double, y: Double, inland: (Double, Double), i: Int, j: Int)] = []
        for j in 1..<(ctx.coarse.height - 1) {
            for i in 1..<(ctx.coarse.width - 1) {
                let x = (Double(i) + 0.5) * cell, y = (Double(j) + 0.5) * cell
                if Double(ctx.seaDistance[i, j]) > p.maxSeaDistance + cell { continue }
                let h = Double(ctx.coarse[i, j])
                if h < sea || h > sea + 20 { continue }
                // Inland: up the distance to the sea.
                let gx = Double(ctx.seaDistance[i + 1, j] - ctx.seaDistance[i - 1, j])
                let gy = Double(ctx.seaDistance[i, j + 1] - ctx.seaDistance[i, j - 1])
                let g = hypot(gx, gy)
                guard g > 0 else { continue }
                picks.append((x, y, (gx / g, gy / g), i, j))
            }
        }
        // Upwind: where the trade wind and its swell come from.
        let upwind = (-cos(ctx.windDirection), -sin(ctx.windDirection))
        let offsets = stride(from: -cell / 2, through: cell / 2, by: Swift.max(ctx.fine.cellSize, cell / 6)).map { $0 }
        let lock = NSLock()
        var best: Site?
        Parallel.forRanges(picks.count) { range in
            var local: Site?
            for k in range {
                let c = picks[k]
                let turn = p.skew.lowerBound + (p.skew.upperBound - p.skew.lowerBound)
                    * (0.5 + 0.5 * Hash.lattice(c.i, c.j, seed: ctx.seed ^ 0x5348_4950))
                let side: Double = Hash.lattice(c.j, c.i, seed: ctx.seed ^ 0x5752_4543) < 0 ? -1 : 1
                for dy in offsets {
                    for dx in offsets {
                        let x = c.x + dx, y = c.y + dy
                        guard ctx.isClear(x: x, y: y, radius: radius, margin: p.clearance) else { continue }
                        // The fine ground's fall here, for the bow's way up the beach.
                        let f = Swift.max(ctx.fine.cellSize, 5) * 2
                        var ux = Double(ctx.at(ctx.fine, x + f, y) - ctx.at(ctx.fine, x - f, y))
                        var uy = Double(ctx.at(ctx.fine, x, y + f) - ctx.at(ctx.fine, x, y - f))
                        let ug = hypot(ux, uy)
                        if ug < 1e-6 || ux * c.inland.0 + uy * c.inland.1 < 0 { (ux, uy) = c.inland } else { ux /= ug; uy /= ug }
                        let heading = atan2(ux, uy) * 180 / .pi + side * turn
                        guard var s = evaluate(ctx, x: x, y: y, heading: heading) else { continue }
                        let strand = Double(ctx.community(.strand, x, y))
                        let windward = -(c.inland.0 * upwind.0 + c.inland.1 * upwind.1)
                        s.score += -3 * Swift.min(strand, 1) - 0.6 * windward
                        if s.score < (local?.score ?? .infinity) { local = s }
                    }
                }
            }
            if let local {
                lock.lock()
                if local.score < (best?.score ?? .infinity) { best = local }
                lock.unlock()
            }
        }
        guard var site = best else { return nil }
        site.heading = site.heading.truncatingRemainder(dividingBy: 360)
        if site.heading < 0 { site.heading += 360 }
        return site
    }

    /// A hull centred at (x, y) with its bow at compass `heading`, or nil when it breaks a rule.
    /// The score so far: sand to move, and distance from the ideal height.
    func evaluate(_ ctx: SiteContext, x: Double, y: Double, heading: Double) -> Site? {
        let p = params
        let sea = Double(ctx.seaLevel)
        let probe = Structure(id: "", kind: name, x: x, y: y, heading: heading, elevation: 0, slope: 0, zones: [])
        let hl = p.hullHalfLength + p.sandApron, hw = p.hullHalfWidth + p.sandApron
        let step = Swift.max(ctx.fine.cellSize, 2.5)
        var us: [Double] = [], hs: [Double] = []
        for u in stride(from: -hl, through: hl + 1e-6, by: step) {
            for v in stride(from: -hw, through: hw + 1e-6, by: Swift.max(step, hw / 2)) {
                let w = probe.world(u: u, v: v)
                if w.x < 0 || w.y < 0 || w.x > ctx.domain || w.y > ctx.domain { return nil }
                let z = Double(ctx.at(ctx.fine, w.x, w.y))
                if z < sea + p.minAboveSea { return nil }
                us.append(u)
                hs.append(z)
            }
        }
        if Double(ctx.at(ctx.seaDistance, x, y)) > p.maxSeaDistance { return nil }
        let n = Double(us.count)
        let mu = us.reduce(0, +) / n, mh = hs.reduce(0, +) / n
        var suu = 0.0, suh = 0.0
        for k in us.indices {
            suu += (us[k] - mu) * (us[k] - mu)
            suh += (us[k] - mu) * (hs[k] - mh)
        }
        let slope = Swift.min(Swift.max(suu > 0 ? suh / suu : 0, -p.maxGrade), p.maxGrade)
        let elevation = mh - slope * mu
        guard p.elevation.contains(elevation - sea) else { return nil }
        var cut = 0.0, worst = 0.0
        for k in us.indices {
            let d = abs(hs[k] - (elevation + slope * us[k]))
            cut += d
            worst = Swift.max(worst, d)
        }
        guard worst <= p.maxCut else { return nil }
        let score = cut / n + 0.3 * abs(elevation - sea - p.idealElevation)
        return Site(x: x, y: y, heading: heading, elevation: elevation, slope: slope, score: score)
    }
}
