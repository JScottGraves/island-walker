import XCTest
@testable import IslandCore

/// Where bare rock and the crest band's low cover show (RockCover, research/pali-rock.md A).
final class RockCoverTests: XCTestCase {
    func testPropensityRisesWithDrynessHardnessAndExposure() {
        let wet = RockCover.propensity(mai: 2500, exposure: 0, hardness: 0.9)
        let dry = RockCover.propensity(mai: -800, exposure: 0, hardness: 0.9)
        let hard = RockCover.propensity(mai: 2500, exposure: 0, hardness: 1.25)
        let exposed = RockCover.propensity(mai: 2500, exposure: 1, hardness: 0.9)
        XCTAssertGreaterThan(dry, wet + 0.3)
        XCTAssertGreaterThan(hard, wet + 0.2)
        XCTAssertGreaterThan(exposed, wet + 0.2)
        // An imported DEM has no hardness: rain and exposure alone.
        XCTAssertEqual(RockCover.propensity(mai: 2500, exposure: 0, hardness: nil), wet, accuracy: 1e-9)
        for mai in stride(from: -2000.0, through: 4000, by: 500) {
            for e in [0.0, 0.5, 1, 2] {
                let p = RockCover.propensity(mai: mai, exposure: e, hardness: 1.3)
                XCTAssert((0...1).contains(p))
            }
        }
    }

    func testRockOnKnifeEdgesAndSheerFacesOnly() {
        for p in [0.2, 0.5, 0.9] {
            XCTAssertEqual(RockCover.cover(propensity: p, slope: 0.1, crest: 0), 0, "gentle ground stays covered")
            XCTAssertGreaterThan(RockCover.cover(propensity: p, slope: 0.1, crest: 1.2), 0.6, "a knife-edge is bare")
            XCTAssertGreaterThan(RockCover.cover(propensity: p, slope: 2.5, crest: 0), 0.25, "a sheer face shows rock")
        }
        // Wet windward walls stay mostly green; dry ones are barer.
        XCTAssertLessThan(RockCover.cover(propensity: 0.25, slope: 1.6, crest: 0), 0.2)
        XCTAssertGreaterThan(RockCover.cover(propensity: 0.9, slope: 1.6, crest: 0),
                             2 * RockCover.cover(propensity: 0.25, slope: 1.6, crest: 0))
        // Dry ridges show rock on their steeper flanks too.
        XCTAssertGreaterThan(RockCover.cover(propensity: 0.9, slope: 0.9, crest: 0), 0.2)
        XCTAssertEqual(RockCover.cover(propensity: 0.3, slope: 0.9, crest: 0), 0)
    }

    func testPlantsGiveWayToRockButKeepItsCracks() {
        func kept(_ rock: Double, cracks: Double) -> Double {
            let n = 10000
            return Double((0..<n).filter { !RockCover.clears(rock: rock, r: (Double($0) + 0.5) / Double(n), cracks: cracks) }.count) / Double(n)
        }
        XCTAssertEqual(kept(0, cracks: 0.1), 1)
        XCTAssertEqual(kept(1, cracks: 0.35), 0)
        XCTAssertEqual(kept(0.5, cracks: RockCover.canopyCracks), RockCover.canopyCracks, accuracy: 0.01)
        XCTAssertEqual(kept(0.5, cracks: RockCover.shrubCracks), RockCover.shrubCracks, accuracy: 0.01)
        // More rock, fewer plants.
        var last = 1.0
        for r in stride(from: 0.0, through: 1, by: 0.05) {
            let k = kept(r, cracks: 0.3)
            XCTAssertLessThanOrEqual(k, last + 1e-9)
            last = k
        }
    }

    func testKnifeFindsCrestsWhicheverWayTheyRun() {
        let r = RockCover.crestRadius
        // A straight knife-edge of flank slope 0.8 at angle a through the origin.
        for a in stride(from: 0.0, to: Double.pi, by: Double.pi / 7) {
            let across = (x: -sin(a), y: cos(a))
            let edge: (Double, Double) -> Double = { x, y in 500 - 0.8 * abs(x * across.x + y * across.y) }
            let k = RockCover.knife(x: 0, y: 0, radius: r, height: edge)
            XCTAssertEqual(k, 0.8, accuracy: 1e-6, "on the edge at \(a)")
            let off = RockCover.knife(x: 0.5 * r * across.x, y: 0.5 * r * across.y, radius: r, height: edge)
            XCTAssertLessThan(off, 1e-6, "off the edge at \(a)")
        }
        // Planes and hollows have none; a peak more.
        XCTAssertEqual(RockCover.knife(x: 10, y: 20, radius: r) { x, y in 0.9 * x - 0.4 * y }, 0, accuracy: 1e-9)
        XCTAssertEqual(RockCover.knife(x: 0, y: 0, radius: r) { x, y in 0.001 * (x * x + y * y) }, 0)
        XCTAssertEqual(RockCover.knife(x: 0, y: 0, radius: r) { x, y in -0.8 * (x * x + y * y).squareRoot() },
                       0.8 * 2.0.squareRoot(), accuracy: 1e-9)
    }

    func testCrestBandIsWiderThanTheRockAndTakesTheTrees() {
        // A crest falling more gently than a bare knife-edge, or a windswept ridgetop.
        XCTAssertEqual(RockCover.crestBand(crest: 0, exposure: 0), 0)
        XCTAssertEqual(RockCover.crestBand(crest: 0.6, exposure: 0), 1)
        XCTAssertEqual(RockCover.crestBand(crest: 0, exposure: 0.6), 1)
        XCTAssertLessThan(RockCover.cover(propensity: 0.5, slope: 0.3, crest: 0.55), 0.1,
                          "a crest that clears the trees is not yet bare")
        // Canopy trees give way to the band; shrubs stay unless the rock clears them.
        let n = 1000
        let trees = (0..<n).filter { !RockCover.clears(rock: 0, band: 1, r: (Double($0) + 0.5) / Double(n), canopy: true) }.count
        let shrubs = (0..<n).filter { !RockCover.clears(rock: 0, band: 1, r: (Double($0) + 0.5) / Double(n), canopy: false) }.count
        XCTAssertEqual(trees, 0)
        XCTAssertEqual(shrubs, n)
        let half = (0..<n).filter { !RockCover.clears(rock: 0, band: 0.5, r: (Double($0) + 0.5) / Double(n), canopy: true) }.count
        XCTAssertEqual(Double(half) / Double(n), 0.5, accuracy: 0.01)
    }

    /// Grass and sedge give way only where the ground shows mostly rock: on a crest whose
    /// ground texture is still mostly green the blades stay, as the far grass beyond them does
    /// (the same share thins both), so no bare ring opens round the walker.
    func testGrassStaysUntilTheGroundIsMostlyRock() {
        XCTAssertEqual(RockCover.grassCleared(rock: 0), 0)
        XCTAssertEqual(RockCover.grassCleared(rock: 0.4), 0, "mostly green ground keeps all its grass")
        XCTAssertLessThan(RockCover.grassCleared(rock: 0.6), 0.25)
        XCTAssertEqual(RockCover.grassCleared(rock: 1), 1, "bare rock has none")
        var last = 0.0
        for r in stride(from: 0.0, through: 1, by: 0.05) {
            let c = RockCover.grassCleared(rock: r)
            XCTAssertGreaterThanOrEqual(c, last)
            last = c
            // Never more than the shrubs give way.
            let n = 2000
            let shrubsCleared = Double((0..<n).filter { RockCover.clears(rock: r, r: (Double($0) + 0.5) / Double(n), cracks: RockCover.shrubCracks) }.count) / Double(n)
            XCTAssertLessThanOrEqual(c, shrubsCleared + 0.01, "at rock \(r)")
        }
    }
}
