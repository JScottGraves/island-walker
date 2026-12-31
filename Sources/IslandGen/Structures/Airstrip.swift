import Foundation
import IslandCore

/// Exactly one paved airstrip per island: a runway roughly along the trade wind, on low,
/// gentle ground that needs the least earthwork, with clear approaches past both ends.
///
/// Search: every `spacing` metres and `headingStep` degrees, scored on the coarse grid;
/// the best `refineCount` distinct sites are then shifted and turned a little and scored
/// on the fine grid. When no site passes the hard rules the rules relax rung by rung
/// (`ladder`), so every island with land gets its airstrip.
///
/// Beside the runway it lays a concrete apron just past the grass strip, joined to the
/// runway by a short taxiway across the strip, on whichever side and at whichever point
/// along the runway needs the least earthwork. Both follow the runway's grade line, so
/// grading them leaves the runway and its strip as they were. They are structures of their
/// own (kinds "apron" and "taxiway", every zone a box around its own centre).
public struct Airstrip: StructureKind {
    public struct Params: Sendable {
        /// A small island field's runway (Hāna, on Maui, is about 1,100 m).
        public var runwayWidth = 23.0
        /// Graded grass strip: this wide, and this far past each runway end.
        public var stripWidth = 75.0
        public var stripOverrun = 60.0
        /// Steepest grade line along the runway (rise per metre).
        public var maxGrade = 0.015
        /// The whole strip at least this far above the sea, metres.
        public var minAboveSea = 3.0
        /// Streams draining more than this (m²) may not cross the strip.
        public var maxStreamArea = 5e6
        /// Obstacle surface past each end: rising 1 in 20 out to 3 km.
        public var approachSlope = 0.05
        public var approachLength = 3000.0
        public var spacing = 150.0
        public var headingStep = 5.0
        public var refineCount = 50
        /// Runway length (m) and deepest allowed cut or fill (m), tried in order.
        public var ladder: [(length: Double, maxCut: Double)] = [(1100, 8), (1000, 8), (900, 12), (800, 16)]
        /// Concrete apron beside the strip: this long along the runway and this deep away from it.
        public var apronLength = 150.0
        public var apronDepth = 90.0
        /// Taxiway from the runway's edge to the apron.
        public var taxiwayWidth = 15.0
        /// Deepest cut or fill the apron may need; past it there is no apron.
        public var apronMaxCut = 10.0
        /// A block hangar with a barrel roof at the back of the apron, its door facing the
        /// runway: its span across the door, its depth, and how far it stands in from the
        /// apron's back edge and from its end.
        public var hangarSpan = 28.0
        public var hangarDepth = 36.0
        public var hangarSetback = 8.0
        public var hangarEndMargin = 18.0
        /// The hangar's model (Models/NAME.glb: Meshy's block hangar, models/hangar.py), drawn
        /// in place of the one built in code; its shape is Hangar.modelShape. nil for the
        /// procedural hangar (Hangar.mesh()).
        public var hangarModel: String? = "hangar"
        /// The fuel farm (a Blender model, Models/NAME.glb): in the apron's corner beside the
        /// hangar, between it and the apron's end, this far from its wall, the back of its dike
        /// in line with the hangar's back wall and its dispenser facing the runway. nil for none.
        public var fuelTankModel: String? = "avgas-tank"
        public var fuelTankGap = 4.0
        /// The apron floodlight (a Blender model with spot lights): a pole at the apron's end
        /// beside the fuel farm, this far in from the end and this far out from the apron's
        /// middle line towards the hangar's side, its lamps facing between the hangar's door
        /// and the tank. `floodlightLamp` is its lamps' type (SodiumLamp: "hps" or "lps").
        public var floodlightModel: String? = "floodlight-pole"
        public var floodlightLamp = "hps"
        public var floodlightInset = 3.0
        public var floodlightAcross = -12.0
        /// The pilot shack (a Blender model with a door lamp): beside the hangar on its other
        /// side from the fuel farm, this far from its wall, its front this far back from the
        /// hangar's door line and its door facing the runway. `pilotShackLamp` is its door
        /// lamp's type (LampType) and `pilotShackLampIntensity` how bright (Floodlights).
        public var pilotShackModel: String? = "pilot-shack"
        public var pilotShackGap = 6.0
        public var pilotShackSetback = 2.5
        public var pilotShackLamp = "incandescent"
        public var pilotShackLampIntensity = 2.0
        /// Wheel chocks and a tow bar (a Blender model, flat on the floor, no colliders) left
        /// on the apron where a plane last stood outside the hangar: this far out from the
        /// door and this far along it from the door's middle (towards the apron's −u end, into
        /// the floodlight's beam). nil for none.
        public var chocksModel: String? = "chocks-towbar"
        public var chocksOut = 7.0
        public var chocksAlong = -4.5
        /// A wheeled fire extinguisher cart (a Meshy model drawn from its own textures, with a
        /// collider) parked by the floodlight pole: this far out in front of the pole (under
        /// its lamps, towards the apron), this far to the side of its line, and turned this
        /// many degrees off the pole's heading. On the apron's concrete, no pad. nil for none.
        public var extinguisherCartModel: String? = "extinguisher-cart"
        public var extinguisherCartOut = 2.6
        public var extinguisherCartAside = 0.9
        public var extinguisherCartTurn = 24.0
        /// A cargo yard for the walker to climb (Meshy models with exact box colliders): a 20 ft
        /// shipping container with, off its end, a stack of two crates, a single crate and a
        /// pile of pallets in a row (each a step or a climb up from the next), another crate
        /// beside it and pallets at its other end. It stands on the open half of the apron
        /// (away from the hangar), this far along it from the middle and this far back from its
        /// middle line (towards the hangar's side). nil models for none.
        public var cargoContainerModel: String? = "shipping-container"
        public var cargoCrateModel: String? = "cargo-crate"
        public var cargoPalletModel: String? = "pallet-stack"
        public var cargoAlong = 38.0
        public var cargoBack = 6.0
        /// The derelict control tower (a Blender model of floors, stairs and walls the walker
        /// goes into: models/control_tower.py): in the apron's back corner at its +u end (the
        /// hangar is at the −u end), this far in from the apron's end and back edge to its
        /// catwalk, its door facing the runway. nil for none.
        public var controlTowerModel: String? = "control-tower"
        public var controlTowerInset = 12.0
        /// The barracks (put together from the building kit's parts: models/barracks.py):
        /// beside the control tower on its −u side, this far clear of the tower's catwalk, its
        /// back in line with the tower's, its doors facing the runway. nil for none.
        public var barracksModel: String? = "barracks"
        public var barracksGap = 4.0
        public init() {}
    }

    public var params = Params()
    public var name: String { "airstrip" }
    public var priority: Int { 0 }

    public init(params: Params = Params()) { self.params = params }

    /// A scored site.
    public struct Site: Sendable {
        public var x: Double, y: Double, heading: Double
        public var score: Double
        public var elevation: Double, slope: Double
        public var meanCut: Double, maxCut: Double
        public var crosswind: Double
    }

    struct Rules {
        var length: Double
        var maxCut: Double
        var minAboveSea: Double
        var maxStreamArea: Double
    }

    public func place(in context: SiteContext) -> [Structure] {
        var rungs = params.ladder.map { Rules(length: $0.length, maxCut: $0.maxCut, minAboveSea: params.minAboveSea,
                                              maxStreamArea: params.maxStreamArea) }
        // Last resort: anywhere on land.
        rungs.append(Rules(length: 600, maxCut: 1000, minAboveSea: 0.5, maxStreamArea: .infinity))
        for rules in rungs {
            if let site = search(context, rules: rules) {
                let runway = structure(site, length: rules.length)
                return [runway] + apron(beside: runway, context)
            }
        }
        print("structures: no land for an airstrip")
        return []
    }

    func structure(_ site: Site, length: Double) -> Structure {
        let p = params
        var heading = site.heading.truncatingRemainder(dividingBy: 360)
        if heading < 0 { heading += 360 }
        func designator(_ h: Double) -> Int {
            let n = Int((h / 10).rounded()) % 36
            return n == 0 ? 36 : n
        }
        let a = designator(heading), b = designator(heading + 180)
        let low = Swift.min(a, b), high = Swift.max(a, b)
        let zones = [
            StructureZone(name: "runway", halfLength: length / 2, halfWidth: p.runwayWidth / 2,
                          surface: .paved, plants: .none, graded: true),
            StructureZone(name: "strip", halfLength: length / 2 + p.stripOverrun, halfWidth: p.stripWidth / 2,
                          surface: .mownGrass, plants: .grassOnly, graded: true),
        ]
        return Structure(id: "airstrip", kind: name, x: site.x, y: site.y, heading: heading,
                         elevation: site.elevation, slope: site.slope, zones: zones,
                         properties: [
                            "designators": String(format: "%02d/%02d", low, high),
                            // Long out of use: cracked paving, worn paint, the strip gone to seed.
                            "condition": "abandoned",
                            "length": String(format: "%.0f", length),
                            "width": String(format: "%.0f", p.runwayWidth),
                            "meanCut": String(format: "%.2f", site.meanCut),
                            "maxCut": String(format: "%.2f", site.maxCut),
                            "crosswind": String(format: "%.0f", site.crosswind),
                            "score": String(format: "%.3f", site.score),
                         ])
    }

    /// The apron and its taxiway beside `runway`: the side and the point along it (the middle
    /// or a quarter of the way from either end) whose apron needs the least earthwork on the
    /// fine heights. None when every choice runs into the sea or past `apronMaxCut`.
    func apron(beside runway: Structure, _ ctx: SiteContext) -> [Structure] {
        let p = params
        let runwayHalfWidth = runway.zones.first { $0.surface == .paved }?.halfWidth ?? p.runwayWidth / 2
        let stripHalfWidth = runway.gradedHalfWidth
        let length = runway.zones.first { $0.surface == .paved }.map { 2 * $0.halfLength } ?? 1000
        let sea = Double(ctx.seaLevel)
        var best: (cost: Double, u: Double, side: Double)?
        for side in [-1.0, 1.0] {
            for along in [0.0, -0.25, 0.25] {
                let u0 = along * length
                let v0 = side * (stripHalfWidth + p.apronDepth / 2)
                var sum = 0.0, worst = 0.0, n = 0.0
                var wet = false
                var a = -p.apronLength / 2
                while a <= p.apronLength / 2 + 1e-6 {
                    var b = -p.apronDepth / 2
                    while b <= p.apronDepth / 2 + 1e-6 {
                        let (x, y) = runway.world(u: u0 + a, v: v0 + b)
                        if x < 0 || y < 0 || x > ctx.domain || y > ctx.domain { wet = true; break }
                        let h = Double(ctx.at(ctx.fine, x, y))
                        if h < sea + 0.5 { wet = true; break }
                        let d = abs(h - runway.gradeHeight(u: u0 + a))
                        sum += d; worst = Swift.max(worst, d); n += 1
                        b += 10
                    }
                    if wet { break }
                    a += 10
                }
                if wet || worst > p.apronMaxCut || n == 0 { continue }
                let cost = sum / n + 0.3 * worst
                if best == nil || cost < best!.cost { best = (cost, u0, side) }
            }
        }
        guard let pick = best else {
            print("structures: no room for an apron beside the runway")
            return []
        }
        let condition = runway.properties["condition"] ?? "abandoned"
        func piece(_ kind: String, u: Double, v: Double, halfLength: Double, halfWidth: Double,
                   edges: String?) -> Structure {
            let (x, y) = runway.world(u: u, v: v)
            var properties = ["condition": condition]
            if let edges { properties["edges"] = edges }
            return Structure(id: kind, kind: kind, x: x, y: y, heading: runway.heading,
                             elevation: runway.gradeHeight(u: u), slope: runway.slope,
                             zones: [StructureZone(name: kind, halfLength: halfLength, halfWidth: halfWidth,
                                                   surface: .concrete, plants: .none, graded: true)],
                             properties: properties)
        }
        // The taxiway runs from 2 m inside the runway's edge to 2 m inside the apron, so its
        // ends meet paving (they don't crumble: only its sides do).
        let inner = runwayHalfWidth - 2, outer = stripHalfWidth + 2
        let taxiway = piece("taxiway", u: pick.u, v: pick.side * (inner + outer) / 2,
                            halfLength: p.taxiwayWidth / 2, halfWidth: (outer - inner) / 2, edges: "sides")
        let apron = piece("apron", u: pick.u, v: pick.side * (stripHalfWidth + p.apronDepth / 2),
                          halfLength: p.apronLength / 2, halfWidth: p.apronDepth / 2, edges: nil)
        let shed = hangar(on: apron, runway: runway, side: pick.side, u: pick.u)
        let tank = fuelTank(on: apron, runway: runway, side: pick.side, u: pick.u)
        let pole = floodlight(on: apron, runway: runway, side: pick.side, u: pick.u, hangar: shed.first, tank: tank.first)
        return [taxiway, apron] + shed + tank + pole
            + pilotShack(on: apron, runway: runway, side: pick.side, u: pick.u)
            + chocks(on: apron, runway: runway, u: pick.u, hangar: shed.first)
            + extinguisherCart(on: apron, runway: runway, u: pick.u, pole: pole.first)
            + cargoYard(on: apron, runway: runway, side: pick.side, u: pick.u)
            + controlTower(on: apron, runway: runway, side: pick.side, u: pick.u)
            + barracks(on: apron, runway: runway, side: pick.side, u: pick.u)
    }

    /// The reach of a model round its origin: the farthest its colliders go along x or y.
    static func reach(of model: StructureModel) -> (lo: SIMD2<Double>, hi: SIMD2<Double>)? {
        guard var lo = model.colliders.first?.lo, var hi = model.colliders.first?.hi else { return nil }
        for c in model.colliders { lo = pointwiseMin(lo, c.lo); hi = pointwiseMax(hi, c.hi) }
        return (lo, hi)
    }

    /// The barracks (`Params.barracksModel`) beside the control tower along the apron's back
    /// edge: on the tower's −u side, `barracksGap` clear of its catwalk, its back in line with
    /// the tower's, its front (+v in the model) and doors facing the runway. Where there's no
    /// tower, in the corner the tower would have. Its pad is a concrete zone round its colliders.
    func barracks(on apron: Structure, runway: Structure, side: Double, u apronU: Double) -> [Structure] {
        let p = params
        guard let name = p.barracksModel, let slab = apron.zones.first else { return [] }
        let model: StructureModel
        do { model = try StructureModel.named(name) } catch {
            print("structures: no barracks: \(error)")
            return []
        }
        guard let (lo, hi) = Self.reach(of: model) else { return [] }
        // The tower's catwalk: its corner's line along the apron's back.
        var towerReach = 0.0
        if let tower = p.controlTowerModel, let m = try? StructureModel.named(tower), let r = Self.reach(of: m) {
            towerReach = Swift.max(-r.lo.x, r.hi.x, -r.lo.y, r.hi.y)
        }
        let towerAlong = slab.halfLength - p.controlTowerInset - towerReach
        let halfLength = Swift.max(-lo.x, hi.x)
        let along = towerReach > 0 ? towerAlong - towerReach - p.barracksGap - halfLength
                                   : slab.halfLength - p.controlTowerInset - halfLength
        // Its back (−v in the model) on the line of the tower's.
        let across = side * (slab.halfWidth - p.controlTowerInset + lo.y)
        let halfWidth = Swift.max(-lo.y, hi.y)
        guard abs(along) + halfLength < slab.halfLength - 2, abs(across) + halfWidth < slab.halfWidth - 2 else {
            print("structures: no room for the barracks on the apron")
            return []
        }
        let flip = side > 0
        let (x, y) = apron.world(u: along, v: across)
        return [Structure(id: "barracks", kind: "barracks", x: x, y: y,
                          heading: (runway.heading + (flip ? 180 : 0)).truncatingRemainder(dividingBy: 360),
                          elevation: runway.gradeHeight(u: apronU + along), slope: flip ? -runway.slope : runway.slope,
                          zones: [StructureZone(name: "barracks pad", halfLength: halfLength + 0.6, halfWidth: halfWidth + 0.6,
                                                surface: .concrete, plants: .none, graded: true)],
                          properties: ["condition": apron.properties["condition"] ?? "abandoned", "model": name])]
    }

    /// The control tower (`Params.controlTowerModel`) in the apron's back corner at its +u end,
    /// its front door and the cab's console facing the runway across the apron. Its pad is a
    /// concrete zone round its walls (the catwalk overhangs it). None if it wouldn't fit.
    func controlTower(on apron: Structure, runway: Structure, side: Double, u apronU: Double) -> [Structure] {
        let p = params
        guard let name = p.controlTowerModel, let slab = apron.zones.first else { return [] }
        let model: StructureModel
        do { model = try StructureModel.named(name) } catch {
            print("structures: no control tower: \(error)")
            return []
        }
        guard !model.colliders.isEmpty else { return [] }
        // Its whole reach (the catwalk), and its walls' (the ground floor's FLOOR_ boxes).
        var lo = model.colliders[0].lo, hi = model.colliders[0].hi
        for c in model.colliders { lo = pointwiseMin(lo, c.lo); hi = pointwiseMax(hi, c.hi) }
        let reach = Swift.max(-lo.x, hi.x, -lo.y, hi.y)
        let ground = model.boxes.filter { $0.kind == .floor && $0.bottom < 0 }
        let walls = ground.map { Swift.max(-$0.lo.x, $0.hi.x, -$0.lo.y, $0.hi.y) }.max() ?? reach
        let pad = walls + 0.85
        let along = slab.halfLength - p.controlTowerInset - reach
        let across = side * (slab.halfWidth - p.controlTowerInset - reach)
        guard along > reach, abs(across) > reach else {
            print("structures: no room for the control tower on the apron")
            return []
        }
        // Its front (+v in the model) faces the runway (−side across the apron): turned round on a +v apron.
        let flip = side > 0
        let (x, y) = apron.world(u: along, v: across)
        return [Structure(id: "control-tower", kind: "control-tower", x: x, y: y,
                          heading: (runway.heading + (flip ? 180 : 0)).truncatingRemainder(dividingBy: 360),
                          elevation: runway.gradeHeight(u: apronU + along), slope: 0,
                          zones: [StructureZone(name: "control tower pad", halfLength: pad, halfWidth: pad,
                                                surface: .concrete, plants: .none, graded: true)],
                          properties: ["condition": apron.properties["condition"] ?? "abandoned", "model": name])]
    }

    /// The cargo yard (`Params.cargo…`): where each piece stands in the yard's frame (along
    /// the apron, out towards its back), its turn (degrees) and which model (container, crate
    /// or pallets: `Params`); a crate on a crate
    /// stands on the lower one's top. Sizes are the models' (models/cargo_props.py).
    static let cargoLayout: [(id: String, model: String, along: Double, back: Double, turn: Double, on: String?)] = [
        ("cargo-container", "container", 0, 0, 0, nil),
        // Off the container's +u end, touching: two crates stacked (2.4 m: a step onto the
        // container's 2.59 m roof), one crate (1.2 m: a climb onto the stack) and the pallets
        // (0.85 m: a hop, then a step onto the crate).
        ("cargo-crate-stack-1", "crate", 3.81, 0.25, 0, nil),
        ("cargo-crate-stack-2", "crate", 3.81, 0.25, 3, "cargo-crate-stack-1"),
        ("cargo-crate-step", "crate", 5.34, 0.25, 0, nil),
        ("cargo-pallets-step", "pallets", 6.72, 0.1, 0, nil),
        // Beside its long side, a crate pushed up against it, a little skew; pallets off its
        // other end (1.74 m up to its roof: a climb).
        ("cargo-crate-side", "crate", -1.3, -1.95, 6, nil),
        ("cargo-pallets-end", "pallets", -3.75, -0.5, -8, nil),
    ]
    static let cargoHeights: [String: Double] = ["cargo-crate": 1.2, "pallet-stack": 0.85, "shipping-container": 2.591]

    /// The cargo yard on the apron's open half (+u, away from the hangar at its −u end):
    /// level pieces on the apron's grade line, on its concrete (no zones), each a structure
    /// of kind "cargo" with its model and its place in the layout ("piece": the planner
    /// numbers ids by kind). None that would stand off the slab.
    func cargoYard(on apron: Structure, runway: Structure, side: Double, u apronU: Double) -> [Structure] {
        let p = params
        guard let slab = apron.zones.first else { return [] }
        var out: [Structure] = []
        var tops: [String: Double] = [:]
        let condition = apron.properties["condition"] ?? "abandoned"
        for piece in Self.cargoLayout {
            let named = piece.model == "container" ? p.cargoContainerModel : piece.model == "crate" ? p.cargoCrateModel : p.cargoPalletModel
            guard let model = named else { continue }
            let along = p.cargoAlong + piece.along, across = side * (p.cargoBack + piece.back)
            guard abs(along) < slab.halfLength - 5, abs(across) < slab.halfWidth - 5 else { continue }
            let base: Double
            if let below = piece.on {
                guard let top = tops[below] else { continue }
                base = top
            } else {
                base = runway.gradeHeight(u: apronU + along)
            }
            let (x, y) = apron.world(u: along, v: across)
            let heading = (runway.heading + piece.turn + 360).truncatingRemainder(dividingBy: 360)
            tops[piece.id] = base + (Self.cargoHeights[model] ?? 1)
            out.append(Structure(id: piece.id, kind: "cargo", x: x, y: y, heading: heading,
                                 elevation: base, slope: 0, zones: [],
                                 properties: ["condition": condition, "model": model, "piece": piece.id]))
        }
        return out
    }

    /// The fire extinguisher cart (`Params.extinguisherCartModel`) parked by the floodlight
    /// pole, in front of it under its lamps, so it shows at night. It stands level on the
    /// apron's grade line, on the apron's own concrete: no zone of its own. None without the
    /// pole, or if that spot is off the slab.
    func extinguisherCart(on apron: Structure, runway: Structure, u apronU: Double, pole: Structure?) -> [Structure] {
        let p = params
        guard let name = p.extinguisherCartModel, let pole, let slab = apron.zones.first else { return [] }
        let (x, y) = pole.world(u: p.extinguisherCartAside, v: p.extinguisherCartOut)
        let a = apron.local(x: x, y: y)
        guard abs(a.u) < slab.halfLength - 1.5, abs(a.v) < slab.halfWidth - 1.5 else { return [] }
        let heading = (pole.heading + p.extinguisherCartTurn + 360).truncatingRemainder(dividingBy: 360)
        return [Structure(id: "extinguisher-cart", kind: "extinguisher-cart", x: x, y: y, heading: heading,
                          elevation: runway.gradeHeight(u: apronU + a.u), slope: 0, zones: [],
                          properties: ["condition": apron.properties["condition"] ?? "abandoned", "model": name])]
    }

    /// The chocks and tow bar out in front of the hangar's door (`Params.chocksModel`), on
    /// the apron's grade line. They lie on the apron's own concrete: no zone of their own.
    func chocks(on apron: Structure, runway: Structure, u apronU: Double, hangar: Structure?) -> [Structure] {
        let p = params
        guard let name = p.chocksModel, let hangar, let shed = Hangar(hangar), let slab = apron.zones.first
        else { return [] }
        let (x, y) = hangar.world(u: p.chocksAlong, v: shed.doorSide * (shed.depth / 2 + p.chocksOut))
        let a = apron.local(x: x, y: y)
        guard abs(a.u) < slab.halfLength - 3, abs(a.v) < slab.halfWidth - 3 else { return [] }
        return [Structure(id: "chocks", kind: "chocks", x: x, y: y, heading: runway.heading,
                          elevation: runway.gradeHeight(u: apronU + a.u), slope: runway.slope, zones: [],
                          properties: ["condition": apron.properties["condition"] ?? "abandoned", "model": name])]
    }

    /// The pilot shack (`Params.pilotShackModel`) beside the hangar's +u wall, away from the fuel
    /// farm and the floodlight at the −u end, its front a little back from the hangar's door
    /// line so the door and its lamp face the runway across the apron. None without a hangar
    /// or room. Its pad is a concrete zone round the model's colliders.
    func pilotShack(on apron: Structure, runway: Structure, side: Double, u apronU: Double) -> [Structure] {
        let p = params
        guard let name = p.pilotShackModel, let slab = apron.zones.first,
              slab.halfLength > p.hangarSpan / 2 + 2, slab.halfWidth > p.hangarDepth / 2 + 2 else { return [] }
        let model: StructureModel
        do { model = try StructureModel.named(name) } catch {
            print("structures: no pilot shack: \(error)")
            return []
        }
        guard !model.colliders.isEmpty else { return [] }
        var lo = model.colliders[0].lo, hi = model.colliders[0].hi
        for c in model.colliders { lo = pointwiseMin(lo, c.lo); hi = pointwiseMax(hi, c.hi) }
        let halfLength = Swift.max(-lo.x, hi.x) + 0.6, halfWidth = Swift.max(-lo.y, hi.y) + 0.6
        // Its front (+v in the model) faces the runway (−side across the apron): turned round on a +v apron.
        let flip = side > 0
        let hangarEnd = -slab.halfLength + p.hangarEndMargin + p.hangarSpan
        let along = hangarEnd + p.pilotShackGap + Swift.max(-lo.x, hi.x)
        // The hangar's door line, and the shack's front this far behind it.
        let doorLine = slab.halfWidth - p.hangarSetback - p.hangarDepth
        let across = side * (doorLine + p.pilotShackSetback + hi.y)
        guard abs(along) + halfLength < slab.halfLength - 2, abs(across) + halfWidth < slab.halfWidth - 2 else {
            print("structures: no room for the pilot shack on the apron")
            return []
        }
        let (x, y) = apron.world(u: along, v: across)
        return [Structure(id: "pilot-shack", kind: "pilot-shack", x: x, y: y,
                          heading: (runway.heading + (flip ? 180 : 0)).truncatingRemainder(dividingBy: 360),
                          elevation: runway.gradeHeight(u: apronU + along), slope: flip ? -runway.slope : runway.slope,
                          zones: [StructureZone(name: "pilot shack pad", halfLength: halfLength, halfWidth: halfWidth,
                                                surface: .concrete, plants: .none, graded: true)],
                          properties: ["condition": apron.properties["condition"] ?? "abandoned", "upkeep": "1",
                                       "model": name, "lamp": p.pilotShackLamp,
                                       "lampIntensity": String(format: "%.2f", p.pilotShackLampIntensity)])]
    }

    /// The floodlight pole at the apron's −u end (`Params.floodlightModel`), turned so its
    /// lamps face the point between the hangar's door and the fuel tank (or whichever of them
    /// there is, or the apron's middle). Its footing's pad is a small concrete zone.
    func floodlight(on apron: Structure, runway: Structure, side: Double, u apronU: Double,
                    hangar: Structure?, tank: Structure?) -> [Structure] {
        let p = params
        guard let name = p.floodlightModel, let slab = apron.zones.first,
              slab.halfLength > p.floodlightInset + 2, slab.halfWidth > p.floodlightAcross + 2 else { return [] }
        let along = -slab.halfLength + p.floodlightInset
        let across = side * p.floodlightAcross
        let (x, y) = apron.world(u: along, v: across)
        var targets: [(x: Double, y: Double)] = []
        if let hangar, let shed = Hangar(hangar) { targets.append(hangar.world(u: 0, v: shed.doorSide * shed.depth / 2)) }
        if let tank { targets.append((tank.x, tank.y)) }
        if targets.isEmpty { targets.append((apron.x, apron.y)) }
        let ax = targets.map(\.x).reduce(0, +) / Double(targets.count)
        let ay = targets.map(\.y).reduce(0, +) / Double(targets.count)
        // The model's front (+v) is 90° clockwise of its heading.
        var heading = atan2(ax - x, ay - y) * 180 / Double.pi - 90
        heading = (heading + 720).truncatingRemainder(dividingBy: 360)
        let footing = 0.6
        return [Structure(id: "floodlight", kind: "floodlight", x: x, y: y, heading: heading,
                          elevation: runway.gradeHeight(u: apronU + along), slope: 0,
                          zones: [StructureZone(name: "floodlight footing", halfLength: footing, halfWidth: footing,
                                                surface: .concrete, plants: .none, graded: true)],
                          properties: ["condition": apron.properties["condition"] ?? "abandoned", "upkeep": "1",
                                       "model": name, "lamp": p.floodlightLamp])]
    }

    /// The fuel tank beside the hangar (`Params.fuelTankModel`), or none when there's no
    /// hangar or no room. Its pad is a concrete zone round the model's colliders on the
    /// apron's grade line.
    func fuelTank(on apron: Structure, runway: Structure, side: Double, u apronU: Double) -> [Structure] {
        let p = params
        guard let name = p.fuelTankModel, let slab = apron.zones.first else { return [] }
        let model: StructureModel
        do { model = try StructureModel.named(name) } catch {
            print("structures: no fuel tank: \(error)")
            return []
        }
        guard !model.colliders.isEmpty else { return [] }
        // The model's footprint round its origin (u along, v towards its front).
        var lo = model.colliders[0].lo, hi = model.colliders[0].hi
        for c in model.colliders { lo = pointwiseMin(lo, c.lo); hi = pointwiseMax(hi, c.hi) }
        let halfLength = Swift.max(-lo.x, hi.x) + 0.5, halfWidth = Swift.max(-lo.y, hi.y) + 0.5
        // Its front faces the runway (towards −side across the apron): turned round on a +v apron.
        let flip = side > 0
        let along = -slab.halfLength + p.hangarEndMargin - p.fuelTankGap - Swift.max(-lo.x, hi.x)
        // The dike's back (−v in the model) in line with the hangar's back wall.
        let across = side * (slab.halfWidth - p.hangarSetback + lo.y)
        guard abs(along) + halfLength < slab.halfLength - 2, abs(across) + halfWidth < slab.halfWidth - 2 else {
            print("structures: no room for the fuel tank on the apron")
            return []
        }
        let (x, y) = apron.world(u: along, v: across)
        return [Structure(id: "fuel-tank", kind: "fuel-tank", x: x, y: y,
                          heading: (runway.heading + (flip ? 180 : 0)).truncatingRemainder(dividingBy: 360),
                          elevation: runway.gradeHeight(u: apronU + along), slope: flip ? -runway.slope : runway.slope,
                          zones: [StructureZone(name: "fuel farm pad", halfLength: halfLength, halfWidth: halfWidth,
                                                surface: .concrete, plants: .none, graded: true)],
                          // Its pad's edges kept clean: no grass creeping in round the dike.
                          properties: ["condition": apron.properties["condition"] ?? "abandoned", "upkeep": "1",
                                       "model": name])]
    }

    /// The hangar at the back of the apron, towards its −u end (clear of the taxiway, which
    /// meets the apron's middle), its door facing the runway across the apron. Its floor is
    /// the apron's concrete on the same grade line, kept a little better under the roof.
    func hangar(on apron: Structure, runway: Structure, side: Double, u apronU: Double) -> [Structure] {
        let p = params
        guard let slab = apron.zones.first, slab.halfLength > p.hangarSpan / 2 + 2,
              slab.halfWidth > p.hangarDepth / 2 + 2 else { return [] }
        let along = -slab.halfLength + p.hangarEndMargin + p.hangarSpan / 2
        let across = side * (slab.halfWidth - p.hangarSetback - p.hangarDepth / 2)
        let u = apronU + along
        let (x, y) = apron.world(u: along, v: across)
        // The door faces the runway: towards −v on a +v apron.
        let door = -side
        var shape = (eaves: 4.8, rise: 6.0, doorWidth: p.hangarSpan - 2.4, doorHeight: 5.0)
        var model: [String: String] = [:]
        if let name = p.hangarModel {
            shape = Hangar.modelShape
            model["model"] = name
        }
        return [Structure(id: "hangar", kind: "hangar", x: x, y: y, heading: runway.heading,
                          elevation: runway.gradeHeight(u: u), slope: runway.slope,
                          zones: [StructureZone(name: "hangar floor", halfLength: p.hangarSpan / 2,
                                                halfWidth: p.hangarDepth / 2, surface: .concrete, plants: .none,
                                                graded: true)],
                          properties: [
                            "condition": apron.properties["condition"] ?? "abandoned",
                            // Out of the weather: few weeds in the joints and little lichen.
                            "upkeep": "0.8",
                            "span": String(format: "%.1f", p.hangarSpan),
                            "depth": String(format: "%.1f", p.hangarDepth),
                            "eaves": String(format: "%.2f", shape.eaves),
                            "rise": String(format: "%.2f", shape.rise),
                            "door": String(format: "%.0f", door),
                            "doorWidth": String(format: "%.2f", shape.doorWidth),
                            "doorHeight": String(format: "%.2f", shape.doorHeight),
                          ].merging(model) { a, _ in a })]
    }

    /// The best site under `rules`, or nil when none passes them.
    func search(_ ctx: SiteContext, rules: Rules) -> Site? {
        let p = params
        let domain = ctx.domain
        let steps = Int(domain / p.spacing)
        let headings = stride(from: 0.0, to: 180.0, by: p.headingStep).map { $0 }
        let hl = rules.length / 2 + p.stripOverrun, hw = p.stripWidth / 2
        let sea = Double(ctx.seaLevel)
        let lock = NSLock()
        var found: [Site] = []
        Parallel.forRanges(steps) { rows in
            var local: [Site] = []
            for j in rows {
                let y = (Double(j) + 0.5) * p.spacing
                for i in 0..<steps {
                    let x = (Double(i) + 0.5) * p.spacing
                    let h = Double(ctx.at(ctx.coarse, x, y))
                    if h < sea + rules.minAboveSea || h > sea + 600 { continue }
                    if Double(ctx.at(ctx.seaDistance, x, y)) < hw { continue }
                    if !ctx.isClear(x: x, y: y, radius: (hl * hl + hw * hw).squareRoot()) { continue }
                    for heading in headings {
                        if let s = evaluate(ctx, x: x, y: y, heading: heading, rules: rules, fine: false) { local.append(s) }
                    }
                }
            }
            lock.lock(); found += local; lock.unlock()
        }
        guard !found.isEmpty else { return nil }
        found.sort { $0.score < $1.score }
        // The best few distinct sites (apart in place or heading).
        var picks: [Site] = []
        for s in found {
            let distinct = picks.allSatisfy { q in
                let d = ((s.x - q.x) * (s.x - q.x) + (s.y - q.y) * (s.y - q.y)).squareRoot()
                let turn = abs(s.heading - q.heading).truncatingRemainder(dividingBy: 180)
                return d > 600 || Swift.min(turn, 180 - turn) > 15
            }
            if distinct { picks.append(s) }
            if picks.count >= p.refineCount { break }
        }
        // Refine on the fine grid: small shifts and turns around each pick.
        let offsets = [-60.0, -30, 0, 30, 60]
        let turns = [-4.0, -2, 0, 2, 4]
        var best: Site?
        Parallel.forRanges(picks.count, chunks: picks.count) { range in
            var localBest: Site?
            for k in range {
                let s = picks[k]
                for dy in offsets {
                    for dx in offsets {
                        for dh in turns {
                            guard ctx.isClear(x: s.x + dx, y: s.y + dy, radius: (hl * hl + hw * hw).squareRoot()) else { continue }
                            if let r = evaluate(ctx, x: s.x + dx, y: s.y + dy, heading: s.heading + dh, rules: rules, fine: true),
                               r.score < (localBest?.score ?? .infinity) {
                                localBest = r
                            }
                        }
                    }
                }
            }
            if let localBest {
                lock.lock()
                if localBest.score < (best?.score ?? .infinity) { best = localBest }
                lock.unlock()
            }
        }
        return best
    }

    /// Scores a runway centred at (x, y) along compass `heading`, or nil when it breaks a hard rule.
    func evaluate(_ ctx: SiteContext, x: Double, y: Double, heading: Double, rules: Rules, fine: Bool) -> Site? {
        let p = params
        let grid = fine ? ctx.fine : ctx.coarse
        let sea = Double(ctx.seaLevel)
        let hl = rules.length / 2 + p.stripOverrun, hw = p.stripWidth / 2
        let h = heading * Double.pi / 180
        let ax = sin(h), ay = cos(h)        // along
        let cx = ay, cy = -ax               // across (right of along)
        @inline(__always) func pos(_ u: Double, _ v: Double) -> (Double, Double) { (x + u * ax + v * cx, y + u * ay + v * cy) }

        // Heights over the strip, and the grade line fitted to them.
        let along = fine ? Swift.max(grid.cellSize, 10) : Swift.max(grid.cellSize, 75)
        let nu = Int((2 * hl / along).rounded()) + 1
        let across: [Double] = fine ? stride(from: -hw, through: hw, by: Swift.max(grid.cellSize, 10)).map { $0 } : [-hw, 0, hw]
        var us: [Double] = [], hs: [Double] = []
        us.reserveCapacity(nu * across.count)
        hs.reserveCapacity(nu * across.count)
        var minCoast = Double.infinity
        for a in 0..<nu {
            let u = -hl + 2 * hl * Double(a) / Double(nu - 1)
            for v in across {
                let (px, py) = pos(u, v)
                if px < 0 || py < 0 || px > ctx.domain || py > ctx.domain { return nil }
                let z = Double(ctx.at(grid, px, py))
                if z < sea + rules.minAboveSea { return nil }
                us.append(u)
                hs.append(z)
                if v == across[0] || v == across[across.count - 1] {
                    minCoast = Swift.min(minCoast, Double(ctx.at(ctx.seaDistance, px, py)))
                }
            }
        }
        let n = Double(us.count)
        let meanU = us.reduce(0, +) / n, meanH = hs.reduce(0, +) / n
        var suu = 0.0, suh = 0.0
        for k in 0..<us.count {
            suu += (us[k] - meanU) * (us[k] - meanU)
            suh += (us[k] - meanU) * (hs[k] - meanH)
        }
        let slope = Swift.min(Swift.max(suu > 0 ? suh / suu : 0, -p.maxGrade), p.maxGrade)
        var elevation = meanH - slope * meanU
        // Both ends of the grade line above the sea rule.
        let lowEnd = elevation - abs(slope) * hl
        if lowEnd < sea + rules.minAboveSea { elevation += sea + rules.minAboveSea - lowEnd }
        var sumCut = 0.0, maxCut = 0.0
        for k in 0..<us.count {
            let d = abs(hs[k] - (elevation + slope * us[k]))
            sumCut += d
            maxCut = Swift.max(maxCut, d)
        }
        if maxCut > rules.maxCut { return nil }
        let meanCut = sumCut / n

        // Streams crossing the strip.
        var stream = 0.0
        if let drainage = ctx.drainage {
            var maxArea = 0.0
            for a in 0..<9 {
                let (px, py) = pos(-hl + 2 * hl * Double(a) / 8, 0)
                maxArea = Swift.max(maxArea, Double(ctx.at(drainage, px, py)))
            }
            if maxArea > rules.maxStreamArea { return nil }
            if maxArea > 5e5 { stream = Swift.min(1, log10(maxArea / 5e5)) }
        }

        // Crosswind: angle between the runway and the trade wind's line.
        let runwayMath = 90 - heading
        let windMath = ctx.windDirection * 180 / Double.pi
        var delta = abs(runwayMath - windMath).truncatingRemainder(dividingBy: 180)
        delta = Swift.min(delta, 180 - delta)
        let cross = Swift.min(1, Swift.max(0, (delta - 15) / 45))

        // Approaches: ground above a 1:20 climb surface out to 3 km past each end.
        var penetration = 0.0
        let approachStep = fine ? 100.0 : 150.0
        for end in [-1.0, 1.0] {
            let threshold = end * rules.length / 2
            let z0 = elevation + slope * Swift.min(Swift.max(threshold, -hl), hl)
            var worst = 0.0
            var t = p.stripOverrun
            while t <= p.approachLength {
                let surface = z0 + p.approachSlope * t
                let spread = Swift.min(hw + 0.15 * t, 300)
                for v in [-spread, 0, spread] {
                    let (px, py) = pos(threshold + end * t, v)
                    if px < 0 || py < 0 || px > ctx.domain || py > ctx.domain { continue }
                    worst = Swift.max(worst, Double(ctx.at(ctx.coarse, px, py)) - surface)
                }
                t += approachStep
            }
            penetration += worst
        }

        // Weather, ground and coast, sampled along the centreline.
        var cloud = 0.0, wet = 0.0
        for a in 0..<5 {
            let (px, py) = pos(-hl + 2 * hl * Double(a) / 4, 0)
            if let clouds = ctx.clouds { cloud += Double(ctx.at(clouds, px, py)) / 5 }
            let w = ctx.community(.wetForest, px, py) + ctx.community(.bog, px, py) + ctx.community(.riparian, px, py)
                + ctx.community(.marsh, px, py) + ctx.community(.cloudShrubland, px, py) + ctx.community(.cliff, px, py)
            wet += Double(w) / 5
        }
        let centreCoast = Double(ctx.at(ctx.seaDistance, x, y))
        var coast = 0.0
        if minCoast < 250 { coast += (250 - minCoast) / 250 }
        if centreCoast > 3000 { coast += Swift.min(1, (centreCoast - 3000) / 4000) }
        let altitude = Swift.max(0, elevation - sea - 150) / 300

        let earthwork = meanCut / 1.5 + 0.3 * maxCut / Swift.max(rules.maxCut, 1)
        let score = earthwork + 0.8 * cross + 0.8 * Swift.min(penetration / 60, 3) + 0.5 * cloud + 0.4 * wet
            + 0.4 * coast + 0.4 * altitude + 0.4 * stream
        return Site(x: x, y: y, heading: heading, score: score, elevation: elevation, slope: slope,
                    meanCut: meanCut, maxCut: maxCut, crosswind: delta)
    }
}
