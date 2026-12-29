import XCTest
@testable import IslandCore
@testable import IslandGen

/// The shipwreck: one rusted coaster driven up a beach, placed by the site planner like the airstrip.
final class ShipwreckTests: XCTestCase {
    /// A 12 km round island like StructureTests', its coastal apron flattening into a 1.2%
    /// beach for the last few hundred metres before the sea (as islandgen's refinement does).
    func island(size: Int, domain: Double = 12_000) -> Grid {
        var g = Grid(width: size, height: size, cellSize: domain / Double(size))
        let c = domain / 2
        for j in 0..<size {
            for i in 0..<size {
                let x = (Double(i) + 0.5) * g.cellSize, y = (Double(j) + 0.5) * g.cellSize
                let r = ((x - c) * (x - c) + (y - c) * (y - c)).squareRoot()
                var h = 900 * exp(-pow(r / 1800, 2)) + 40 * (1 - r / 4200)
                // The beach: 1.2% from the shore at r = 4800 up to r = 4300.
                if r > 4200 { h = 0.012 * (4800 - r) }
                if r > 4800 { h = -2 - 0.05 * (r - 4800) }
                g[i, j] = Float(h)
            }
        }
        return g
    }

    func context(strandSide: Bool = false) -> SiteContext {
        let coarse = island(size: 160)
        let fine = island(size: 1200)
        var communities: [Grid] = []
        if strandSide {
            // Sand only on the island's west side.
            communities = Vegetation.Community.allCases.map { _ in Grid(width: 160, height: 160, cellSize: 75) }
            for j in 0..<160 {
                for i in 0..<80 { communities[Vegetation.Community.strand.rawValue][i, j] = 1 }
            }
        }
        return SiteContext(fine: fine, coarse: coarse, seaLevel: 0, drainage: nil, clouds: nil, communities: communities,
                           windDirection: 5 * Double.pi / 4, seed: 7)
    }

    func plan(_ ctx: SiteContext) -> [Structure] {
        SitePlanner.plan(ctx, kinds: [Shipwreck()], log: { _ in }).structures
    }

    func testExactlyOneWreckAndDeterministic() throws {
        let a = SitePlanner.plan(context(), kinds: [Shipwreck()], log: { _ in })
        let b = SitePlanner.plan(context(), kinds: [Shipwreck()], log: { _ in })
        XCTAssertEqual(a.structures.filter { $0.kind == "shipwreck" }.count, 1)
        XCTAssertEqual(a.structures, b.structures)
        XCTAssertEqual(a.height.values, b.height.values)
        let s = try XCTUnwrap(a.structures.first)
        XCTAssertEqual(s.id, "shipwreck-1")
        XCTAssertEqual(s.properties["model"], "shipwreck")
    }

    /// High on the beach: its hull's whole footprint dry, but low enough to be sand.
    func testHighOnTheBeachAndDry() throws {
        let ctx = context()
        let s = try XCTUnwrap(plan(ctx).first)
        let p = Shipwreck.Params()
        XCTAssertGreaterThanOrEqual(s.elevation, p.elevation.lowerBound - 1e-6)
        XCTAssertLessThanOrEqual(s.elevation, p.elevation.upperBound + 1e-6)
        for u in stride(from: -p.hullHalfLength, through: p.hullHalfLength, by: 2) {
            for v in [-p.hullHalfWidth, 0, p.hullHalfWidth] {
                let w = s.world(u: u, v: v)
                XCTAssertGreaterThan(Double(ctx.at(ctx.fine, w.x, w.y)), p.minAboveSea - 0.05, "wet at u \(u) v \(v)")
            }
        }
        XCTAssertLessThan(Double(ctx.at(ctx.seaDistance, s.x, s.y)), p.maxSeaDistance + 80)
    }

    /// Driven up the beach: the bow (+u) points up the slope, turned off it by the skew.
    func testBowPointsUpTheBeach() throws {
        let ctx = context()
        let s = try XCTUnwrap(plan(ctx).first)
        let p = Shipwreck.Params()
        let bow = s.world(u: 12, v: 0), stern = s.world(u: -12, v: 0)
        XCTAssertGreaterThan(ctx.at(ctx.fine, bow.x, bow.y), ctx.at(ctx.fine, stern.x, stern.y))
        // Uphill on the round island is towards its centre.
        let toCentre = atan2(6000 - s.x, 6000 - s.y) * 180 / .pi
        var off = abs(s.heading - toCentre).truncatingRemainder(dividingBy: 360)
        off = Swift.min(off, 360 - off)
        XCTAssertGreaterThanOrEqual(off, p.skew.lowerBound - 3)
        XCTAssertLessThanOrEqual(off, p.skew.upperBound + 3)
    }

    /// The sand in its hold is the graded ground: level across, on the grade line, and nothing grows in it.
    func testHoldSandIsGradedAndBare() throws {
        let ctx = context()
        let (structures, graded) = SitePlanner.plan(ctx, kinds: [Shipwreck()], log: { _ in })
        let s = try XCTUnwrap(structures.first)
        let map = StructureMap(structures)
        var checked = 0
        for j in 0..<graded.height {
            for i in 0..<graded.width {
                let x = (Double(i) + 0.5) * graded.cellSize, y = (Double(j) + 0.5) * graded.cellSize
                guard let grade = map.sample(x: x, y: y).gradeHeight else { continue }
                XCTAssertEqual(Double(graded[i, j]), grade, accuracy: 1e-3)
                checked += 1
            }
        }
        XCTAssertGreaterThan(checked, 3)
        XCTAssertEqual(map.sample(x: s.x, y: s.y).plants, .none)
        let p = Shipwreck.Params()
        let beside = s.world(u: 0, v: p.hullHalfWidth + 1)
        XCTAssertEqual(map.sample(x: beside.x, y: beside.y).plants, .none, "plants against the hull")
        XCTAssertLessThanOrEqual(abs(s.slope), p.maxGrade + 1e-9)
    }

    /// Sand wins: given strand weights only on the west side, the wreck lies there.
    func testPrefersSandyShore() throws {
        let s = try XCTUnwrap(plan(context(strandSide: true)).first)
        XCTAssertLessThan(s.x, 6000)
    }

    /// Clear of the airstrip and everything on it.
    func testKeepsClearOfTheAirstrip() throws {
        var a = Airstrip.Params()
        a.spacing = 300
        a.refineCount = 8
        let structures = SitePlanner.plan(context(), kinds: [Airstrip(params: a), Shipwreck()], log: { _ in }).structures
        let wreck = try XCTUnwrap(structures.first { $0.kind == "shipwreck" })
        for s in structures where s.kind != "shipwreck" {
            let d = ((wreck.x - s.x) * (wreck.x - s.x) + (wreck.y - s.y) * (wreck.y - s.y)).squareRoot()
            XCTAssertGreaterThan(d, wreck.radius + s.radius, "\(s.id) overlaps the wreck")
        }
    }

    /// An island with no beach (cliffs straight into the sea) gets no wreck rather than one in the water.
    func testNoBeachNoWreck() {
        var g = Grid(width: 160, height: 160, cellSize: 75)
        for j in 0..<160 {
            for i in 0..<160 {
                let r = hypot((Double(i) + 0.5) * 75 - 6000, (Double(j) + 0.5) * 75 - 6000)
                g[i, j] = Float(r < 4000 ? 200 : -50)
            }
        }
        let ctx = SiteContext(fine: g, coarse: g, seaLevel: 0, drainage: nil, clouds: nil, communities: [],
                              windDirection: 5 * Double.pi / 4, seed: 1)
        XCTAssertTrue(plan(ctx).isEmpty)
    }
}
