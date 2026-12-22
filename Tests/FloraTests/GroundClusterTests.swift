import XCTest
import IslandCore
@testable import Flora

/// The mid-range blade clusters (GroundCover.Clusters): each a 2 m patch of tufts, grown as
/// coverGenerate grows the blades, baked into the card atlas the clusters draw.
final class GroundClusterTests: XCTestCase {
    typealias Clusters = GroundCover.Clusters

    func mean(_ v: [Double]) -> Double { v.reduce(0, +) / Double(max(v.count, 1)) }

    /// Runners fill the patch at their community's density; bunches leave most of it bare.
    func testPatchesGrowAtTheBladesDensity() {
        let area = Clusters.size * Clusters.size
        let akiaki = Clusters.patch(.akiaki)
        XCTAssertEqual(Double(akiaki.count) / area, 56, accuracy: 56 * 0.15)
        let lawn = Clusters.patch(.lawn)
        XCTAssertEqual(Double(lawn.count) / area, 52, accuracy: 52 * 0.15)
        let kawelu = Clusters.patch(.kawelu)
        XCTAssertGreaterThan(kawelu.count, 0)
        XCTAssertLessThan(kawelu.count, akiaki.count / 4)
        for kind in Clusters.Kind.allCases {
            for b in Clusters.patch(kind) {
                XCTAssertLessThanOrEqual(abs(b.x), Clusters.size / 2, "\(kind)")
                XCTAssertLessThanOrEqual(abs(b.y), Clusters.size / 2, "\(kind)")
                XCTAssertGreaterThan(b.height, 0)
                XCTAssertLessThanOrEqual(b.height, Clusters.cardHeight(kind), "\(kind) blade taller than its card")
            }
        }
    }

    /// A lawn is cut short; rank grass is kawelu bunches among ʻakiʻaki, taller than the wild's.
    func testLawnAndRankGrass() {
        let lawn = Clusters.patch(.lawn)
        XCTAssertTrue(lawn.allSatisfy { $0.mown && $0.species == .akiaki })
        XCTAssertLessThan(lawn.map(\.height).max()!, 0.3)
        let rank = Clusters.patch(.rank)
        XCTAssertTrue(rank.contains { $0.species == .kawelu })
        XCTAssertTrue(rank.contains { $0.species == .akiaki })
        XCTAssertFalse(rank.contains { $0.mown })
        let wild = mean(Clusters.patch(.akiaki).map(\.height))
        let rankRuns = mean(rank.filter { $0.species == .akiaki }.map(\.height))
        XCTAssertGreaterThan(rankRuns, wild)
    }

    /// Each of a cluster's three crossed cards shows the third of its blades nearest its
    /// middle, so together they show its blades about once, even for a few big bunches
    /// (kawelu's patch holds about a dozen) that a fixed-depth slab could miss altogether.
    func testSideCardsShowAThirdOfThePatch() {
        for kind in Clusters.Kind.allCases {
            let all = Clusters.patch(kind), slab = Clusters.slab(kind)
            XCTAssertFalse(slab.isEmpty, "\(kind)")
            XCTAssertEqual(slab.count, (all.count + 2) / 3, "\(kind)")
            // Nothing left out lies nearer the middle than what it shows.
            let edge = slab.map { abs($0.y) }.max() ?? 0
            XCTAssertEqual(all.filter { abs($0.y) < edge }.count <= slab.count, true, "\(kind)")
            XCTAssertGreaterThanOrEqual(all.filter { abs($0.y) <= edge }.count, slab.count, "\(kind)")
        }
    }

    /// Kinds are the four species, the strip's lawn and its rank grass.
    func testKindsAndSettings() {
        XCTAssertEqual(Clusters.Kind.allCases.count, 6)
        XCTAssertEqual(Clusters.Kind.lawn.rawValue, 4)
        XCTAssertEqual(Clusters.Kind.rank.rawValue, 5)
        for s in GroundCover.Species.allCases { XCTAssertEqual(Clusters.Kind(rawValue: s.rawValue)?.species, s) }
        let d = GroundCover.Settings(arguments: ["app"])
        XCTAssertTrue(d.clusters)
        XCTAssertEqual(d.clusterRange, 300)
        let off = GroundCover.Settings(arguments: ["app", "--cover-clusters", "off"])
        XCTAssertFalse(off.clusters)
        let far = GroundCover.Settings(arguments: ["app", "--cover-far", "200"])
        XCTAssertEqual(far.clusterRange, 200)
    }
}
