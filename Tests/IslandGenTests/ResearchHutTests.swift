import XCTest
@testable import IslandCore
@testable import IslandGen

/// The research hut: one kit building out in the wet forest, on a small levelled yard in a
/// clearing, its door looking down the slope.
final class ResearchHutTests: XCTestCase {
    /// A 12 km round island (StructureTests' shape): a broad cone with a gentle shoulder
    /// terrace at r ≈ 2600 m on every side.
    func island(size: Int, domain: Double = 12_000) -> Grid {
        var g = Grid(width: size, height: size, cellSize: domain / Double(size))
        let c = domain / 2
        for j in 0..<size {
            for i in 0..<size {
                let x = (Double(i) + 0.5) * g.cellSize, y = (Double(j) + 0.5) * g.cellSize
                let r = ((x - c) * (x - c) + (y - c) * (y - c)).squareRoot()
                var h = 900 * exp(-pow(r / 1800, 2)) + 40 * (1 - r / 4200)
                if r > 4800 { h = -2 - 0.05 * (r - 4800) }
                g[i, j] = Float(h)
            }
        }
        return g
    }

    /// Wet forest on the west half only (or nowhere), at `weight`.
    func context(wetWest: Bool = true, weight: Float = 0.9, community: Vegetation.Community = .wetForest) -> SiteContext {
        let coarse = island(size: 160)
        let fine = island(size: 1200)
        var communities = Vegetation.Community.allCases.map { _ in Grid(width: 160, height: 160, cellSize: 75) }
        if wetWest {
            for j in 0..<160 {
                for i in 0..<80 { communities[community.rawValue][i, j] = weight }
            }
        }
        return SiteContext(fine: fine, coarse: coarse, seaLevel: 0, drainage: nil, clouds: nil, communities: communities,
                           windDirection: 5 * Double.pi / 4, seed: 3)
    }

    var params: ResearchHut.Params {
        var p = ResearchHut.Params()
        p.footprint = (halfLength: 3.6, halfWidth: 3.6)    // (no model needed)
        return p
    }

    func plan(_ ctx: SiteContext) -> (structures: [Structure], height: Grid) {
        SitePlanner.plan(ctx, kinds: [ResearchHut(params: params)], log: { _ in })
    }

    func testExactlyOneHutAndDeterministic() throws {
        let a = plan(context()), b = plan(context())
        XCTAssertEqual(a.structures.count, 1)
        XCTAssertEqual(a.structures, b.structures)
        let s = try XCTUnwrap(a.structures.first)
        XCTAssertEqual(s.id, "research-hut-1")
        XCTAssertEqual(s.kind, "research-hut")
        XCTAssertEqual(s.properties["model"], "research-hut")
    }

    /// In the wet forest, and well up from the sea.
    func testStandsInTheWetForest() throws {
        let ctx = context()
        let s = try XCTUnwrap(plan(ctx).structures.first)
        XCTAssertLessThan(s.x, 6000, "not on the wet (west) side")
        XCTAssertGreaterThanOrEqual(ResearchHut(params: params).lushness(ctx, s.x, s.y), params.minWetForest)
        XCTAssertGreaterThan(s.elevation, Double(ctx.seaLevel) + params.minAboveSea - 1e-6)
    }

    /// Its yard is graded dead level (a hut's floor is flat), bare earth; a grassy clearing
    /// round it; the cut it took is within bounds.
    func testYardLevelAndClearing() throws {
        let ctx = context()
        let (structures, graded) = plan(ctx)
        let s = try XCTUnwrap(structures.first)
        XCTAssertEqual(s.slope, 0)
        let map = StructureMap(structures)
        let mid = map.sample(x: s.x, y: s.y)
        XCTAssertEqual(mid.plants, .none)
        XCTAssertEqual(mid.surface, .earth)
        let p = params
        let edge = s.world(u: 0, v: p.footprint!.halfWidth + p.yard + 2)
        XCTAssertEqual(map.sample(x: edge.x, y: edge.y).plants, .grassOnly)
        var checked = 0
        for j in 0..<graded.height {
            for i in 0..<graded.width {
                let x = (Double(i) + 0.5) * graded.cellSize, y = (Double(j) + 0.5) * graded.cellSize
                guard let grade = map.sample(x: x, y: y).gradeHeight else { continue }
                XCTAssertEqual(Double(graded[i, j]), grade, accuracy: 1e-3)
                XCTAssertLessThanOrEqual(abs(Double(ctx.at(ctx.fine, x, y)) - grade), p.maxCut + 0.5)
                checked += 1
            }
        }
        XCTAssertGreaterThan(checked, 0)
        // Its banks (kept to grass by the runtime) stay a clearing, not a meadow: on ground
        // nearly as steep as the 1:3 bank, a level yard's bank runs out for hundreds of metres.
        XCTAssertLessThanOrEqual(s.embankment, 40)
    }

    /// The door (+v, the model's front at Blender's -Y) looks down the slope: outward on the cone.
    func testDoorLooksDownhill() throws {
        let ctx = context()
        let s = try XCTUnwrap(plan(ctx).structures.first)
        let out = s.world(u: 0, v: 30), back = s.world(u: 0, v: -30)
        XCTAssertLessThan(ctx.at(ctx.fine, out.x, out.y), ctx.at(ctx.fine, back.x, back.y))
    }

    /// A drier island whose forest is nowhere wet enough to be wet forest's own (seed 42's): the
    /// hut still goes in its wettest forest.
    func testDrierIslandUsesItsWettestForest() throws {
        let s = try XCTUnwrap(plan(context(weight: 0.25)).structures.first)
        XCTAssertLessThan(s.x, 6000)
    }

    /// No wet forest at all (seed 42 has none): the mesic forest stands in for it.
    func testNoWetForestUsesTheMesic() throws {
        let s = try XCTUnwrap(plan(context(weight: 1, community: .mesicForest)).structures.first)
        XCTAssertLessThan(s.x, 6000)
    }

    /// Where the forest's trees grow thick: the runtime thins them where the ground is dry
    /// (moisture availability, `mai`), so a forest community alone can be an open meadow.
    func testPrefersMoistGround() throws {
        var ctx = context(wetWest: false)
        for j in 0..<160 {
            for i in 0..<160 { ctx.communities[Vegetation.Community.mesicForest.rawValue][i, j] = 1 }
        }
        var mai = Grid(width: 160, height: 160, cellSize: 75)
        for j in 0..<160 {
            for i in 0..<160 { mai[i, j] = i < 80 ? 300 : 2500 }
        }
        ctx.mai = mai
        let s = try XCTUnwrap(plan(ctx).structures.first)
        XCTAssertGreaterThan(s.x, 6000, "on the dry (west) side")
    }

    /// Not on ground too steep for a level yard's 1:3 banks to meet it soon (a 1:4 hillside).
    func testNotOnSteepHillsides() {
        func plane(_ n: Int) -> Grid {
            var g = Grid(width: n, height: n, cellSize: 12_000 / Double(n))
            for j in 0..<n { for i in 0..<n { g[i, j] = Float(100 + 0.25 * (Double(i) + 0.5) * g.cellSize) } }
            return g
        }
        var ctx = context()
        ctx.fine = plane(1200)
        ctx.coarse = plane(160)
        XCTAssertTrue(plan(ctx).structures.isEmpty)
    }

    /// A small yard's banks reach only as far as its own cut needs: a steep hill 60 m off
    /// pokes through the 1:3 cone round the yard but isn't part of its bank (it was graded
    /// down, and the runtime kept everything within 185 m of the hut to grass).
    func testBanksStayNearTheYard() {
        var g = Grid(width: 200, height: 200, cellSize: 10)
        for j in 0..<200 {
            for i in 0..<200 {
                let x = (Double(i) + 0.5) * 10
                g[i, j] = Float(100 + 0.05 * x + (x > 1060 ? (x - 1060) * 0.8 : 0))   // a cliff 60 m east
            }
        }
        var s = Structure(id: "h", kind: "research-hut", x: 1000, y: 1000, heading: 0, elevation: 150, slope: 0,
                          zones: [StructureZone(name: "yard", halfLength: 6.5, halfWidth: 6.5, surface: .earth, plants: .none,
                                                graded: true)],
                          properties: ["banks": "local"])
        let before = g
        Grading.apply(&s, to: &g, seaLevel: 0)
        XCTAssertLessThanOrEqual(s.embankment, 40)
        for j in 0..<200 {
            for i in 115..<200 { XCTAssertEqual(g[i, j], before[i, j], "the cliff at \(i), \(j) was graded") }
        }
    }

    /// Its banks are gentle and short: the forest grows on them (a big structure's banks are kept to grass).
    func testForestGrowsOnItsBanks() throws {
        let (structures, _) = plan(context())
        let s = try XCTUnwrap(structures.first)
        XCTAssertGreaterThan(s.embankment, 15)
        let map = StructureMap(structures)
        let p = params
        let bank = s.world(u: 0, v: p.footprint!.halfWidth + p.yard + p.clearing + 4)
        XCTAssertEqual(map.sample(x: bank.x, y: bank.y).plants, .untouched)
    }

    /// No wet forest, no hut.
    func testNoWetForestNoHut() {
        XCTAssertTrue(plan(context(wetWest: false)).structures.isEmpty)
    }

    /// Clear of the airstrip, the wreck and everything else.
    func testKeepsClearOfOthers() throws {
        var a = Airstrip.Params()
        a.spacing = 300
        a.refineCount = 8
        let structures = SitePlanner.plan(context(), kinds: [Airstrip(params: a), Shipwreck(), ResearchHut(params: params)],
                                          log: { _ in }).structures
        let hut = try XCTUnwrap(structures.first { $0.kind == "research-hut" })
        for s in structures where s.kind != "research-hut" {
            let d = hypot(hut.x - s.x, hut.y - s.y)
            XCTAssertGreaterThan(d, hut.radius + s.radius, "\(s.id) overlaps the hut")
        }
    }
}
