import XCTest
import IslandCore
@testable import Flora

/// The cover's far layer (GroundCover.Far; terrainFragment's coverFarLayer): how much of the
/// ground the grasses hide at a distance, from the blades' own size and density, so it
/// continues the blades where they end and carries on to the horizon.
final class GroundCoverFarTests: XCTestCase {
    typealias Far = GroundCover.Far

    func community(_ channel: String) -> GroundCover.Community {
        GroundCover.communities.first { $0.channel == channel }!
    }

    /// The cosine of the view's angle from straight down, standing at eye height `eye` and
    /// looking at flat ground `distance` metres away.
    func cosZenith(distance: Double, eye: Double = 1.7) -> Double {
        eye / (distance * distance + eye * eye).squareRoot()
    }

    /// A patch is grown wherever the patch noise beats the community's patchiness: none
    /// patchy grows everywhere, fully patchy nowhere, and in between less the patchier.
    func testPatchMeansFallWithPatchiness() {
        XCTAssertGreaterThan(Far.patchMean(0), 0.97)
        XCTAssertLessThan(Far.patchMean(1), 0.03)
        XCTAssertEqual(Far.patchMean(0.5), 0.5, accuracy: 0.08)
        var last = 1.1
        for p in stride(from: 0.0, through: 1.0, by: 0.1) {
            let m = Far.patchMean(p)
            XCTAssertLessThan(m, last, "patchiness \(p)")
            last = m
        }
    }

    /// Tall blades hide more of the ground side-on than short ones; bunches leave most
    /// candidates out, so a blade of a bunch species counts for less.
    func testTallerSpeciesHideMoreSideOn() {
        XCTAssertGreaterThan(Far.frontalArea(.kawelu), Far.frontalArea(.akiaki))
        XCTAssertGreaterThan(Far.frontalArea(.makaloa), Far.frontalArea(.akiaki))
        XCTAssertGreaterThan(Far.frontalArea(.akiaki, heightFactor: 1.3), Far.frontalArea(.akiaki))
        XCTAssertEqual(Far.bladeShare(.akiaki), 1)
        XCTAssertLessThan(Far.bladeShare(.kawelu), 0.15)
        XCTAssertLessThan(Far.perBlade(.kawelu), Far.frontalArea(.kawelu))
    }

    /// Seen from above the layer hides what the community's cover says; towards the horizon
    /// the line of sight runs through more grass, so it hides more.
    func testGrazingViewsHideMoreSoil() {
        for c in GroundCover.communities where c.density > 0 {
            let above = Far.coverage(c, cosZenith: 1, patch: 1)
            XCTAssertEqual(above, c.cover, accuracy: 1e-9, c.channel)
            var last = above
            for d in [5.0, 20, 50, 150, 400] {
                let seen = Far.coverage(c, cosZenith: cosZenith(distance: d), patch: 1)
                if last < 0.999 { XCTAssertGreaterThan(seen, last, "\(c.channel) at \(d) m") }
                last = seen
            }
        }
    }

    /// Dry lowlands: red soil between the kawelu bunches near by, as the blades show it, but
    /// a meadow of grass a few hundred metres off, as a savanna reads from eye height.
    func testDryLowlandsShowSoilNearAndGrassFar() {
        let dry = community("biome-dry-forest")
        XCTAssertLessThan(Far.coverage(dry, cosZenith: cosZenith(distance: 30)), 0.5)
        XCTAssertGreaterThan(Far.coverage(dry, cosZenith: cosZenith(distance: 300)), 0.85)
    }

    /// Dense short grass (strand ʻakiʻaki, the strip's lawn and rank grass) is solid a few tens
    /// of metres off.
    func testDenseGrassIsSolidPastTheBlades() {
        XCTAssertGreaterThan(Far.coverage(community("biome-strand"), cosZenith: cosZenith(distance: 25)), 0.9)
        for c in [Far.lawn, Far.rankRuns] {
            XCTAssertGreaterThan(Far.coverage(c, cosZenith: cosZenith(distance: 25)), 0.9, c.channel)
        }
        XCTAssertGreaterThan(Far.coverage(Far.rankBunches, cosZenith: cosZenith(distance: 25)), 0.8)
        // Rank grass is two species, as coverGenerate picks them.
        XCTAssertEqual(Far.rankBunches.species, .kawelu)
        XCTAssertEqual(Far.rankRuns.species, .akiaki)
        XCTAssertEqual(Far.rankBunchShare, 0.55, accuracy: 1e-9)
    }

    /// The shader's tables carry the layer.
    func testMetalTableCarriesTheFarLayer() {
        let table = GroundCover.metalTable
        for name in ["kCoverFarPerBlade", "kCoverPatchMean", "kCoverFarLawn", "kCoverFarRank", "kCoverFarHeight"] {
            XCTAssertTrue(table.contains(name), name)
        }
    }
}
