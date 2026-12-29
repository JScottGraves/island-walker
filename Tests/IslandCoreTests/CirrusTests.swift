import XCTest
@testable import IslandCore

/// The sunlight the high cirrus sheet is lit by (Cirrus.sunlight and its table).
final class CirrusTests: XCTestCase {
    func testMiddaySunlightAloftIsAtLeastTheGroundsAndWhite() {
        let mu = sin(60 * Double.pi / 180)
        let aloft = Cirrus.sunlight(sinElevation: mu)
        let ground = SunPath.light(direction: (0, cos(60 * Double.pi / 180), mu)).sun
        // Less air above 10 km: a little brighter than at the ground, not wildly so.
        XCTAssertGreaterThanOrEqual(aloft.g, ground.g)
        XCTAssertLessThan(aloft.g, ground.g * 1.3)
        XCTAssertEqual(aloft.b / aloft.r, 1, accuracy: 0.15)
    }

    func testCirrusStaysLitAfterSunsetAtTheGround() {
        // Two degrees below the ground's horizon the ground is dark, the cirrus is not.
        let mu = sin(-2 * Double.pi / 180)
        XCTAssertEqual(SunPath.light(direction: (cos(-2 * Double.pi / 180), 0, mu)).sun.g, 0)
        let aloft = Cirrus.sunlight(sinElevation: mu)
        XCTAssertGreaterThan(aloft.r, 0)
        // ...and the light that reaches it has crossed a lot of air: red, not white.
        XCTAssertGreaterThan(aloft.r, 3 * aloft.b)
    }

    func testEarthShadowEndsTheGlow() {
        // The horizon dips ~3.2° at 10 km: past ~3.5° the Earth hides the sun.
        XCTAssertEqual(Cirrus.sunlight(sinElevation: sin(-3.6 * Double.pi / 180)).r, 0)
    }

    func testLowSunIsRedderThanHighSun() {
        let low = Cirrus.sunlight(sinElevation: sin(2 * Double.pi / 180))
        let high = Cirrus.sunlight(sinElevation: sin(40 * Double.pi / 180))
        XCTAssertLessThan(low.b / low.r, 0.7 * high.b / high.r)
    }

    func testTableMatchesTheFunctionAtItsTexels() {
        let table = Cirrus.sunTable()
        XCTAssertEqual(table.count, Cirrus.sunTableSize)
        for k in [0, 7, 40, 127] {
            let c = (Double(k) + 0.5) / Double(Cirrus.sunTableSize)
            // Invert the square-root spacing.
            let mu = Cirrus.sunTableLow + c * c * (1 - Cirrus.sunTableLow)
            XCTAssertEqual(Cirrus.sunTableCoordinate(sinElevation: mu), c, accuracy: 1e-9)
            XCTAssertEqual(table[k].g, Cirrus.sunlight(sinElevation: mu).g, accuracy: 1e-9)
        }
        XCTAssertEqual(Cirrus.sunTableCoordinate(sinElevation: -1), 0)
        XCTAssertEqual(Cirrus.sunTableCoordinate(sinElevation: 1), 1)
    }
}
