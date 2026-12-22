import XCTest
@testable import IslandCore

/// The apron floodlight's lamps: switched by a photocell at dusk and dawn, sodium light
/// that warms up over minutes after switching on.
final class FloodlightTests: XCTestCase {
    func luminance(_ c: SIMD3<Double>) -> Double { 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z }

    func testPhotocellIsOffByDayAndOnAtNight() {
        XCTAssertNil(Photocell.minutesOn(hour: 12, day: 288))
        XCTAssertNil(Photocell.minutesOn(hour: 17, day: 288))
        XCTAssertNil(Photocell.minutesOn(hour: 7.5, day: 288))
        let late = try! XCTUnwrap(Photocell.minutesOn(hour: 23, day: 288))
        XCTAssertGreaterThan(late, 4 * 60)
        // Still on before dawn, counting from last evening.
        let early = try! XCTUnwrap(Photocell.minutesOn(hour: 4, day: 288))
        XCTAssertGreaterThan(early, late)
    }

    /// It switches on as the sun sinks 2° below the horizon, and off as it rises past that.
    func testPhotocellSwitchesAtTheThreshold() throws {
        let on = try XCTUnwrap(Photocell.switchOnHour(day: 288))
        XCTAssertGreaterThan(on, 17.5)
        XCTAssertLessThan(on, 18.5)
        XCTAssertEqual(SunPath.direction(hour: on, day: 288).z, sin(Photocell.elevation), accuracy: 1e-6)
        XCTAssertNil(Photocell.minutesOn(hour: on - 0.01, day: 288))
        XCTAssertEqual(try XCTUnwrap(Photocell.minutesOn(hour: on + 0.5 / 60, day: 288)), 0.5, accuracy: 1e-3)
        let off = try XCTUnwrap(Photocell.switchOffHour(day: 288))
        XCTAssertGreaterThan(off, 5.5)
        XCTAssertLessThan(off, 6.5)
        XCTAssertNotNil(Photocell.minutesOn(hour: off - 0.01, day: 288))
        XCTAssertNil(Photocell.minutesOn(hour: off + 0.01, day: 288))
    }

    func testSodiumColours() {
        for lamp in SodiumLamp.allCases {
            XCTAssertEqual(luminance(lamp.colour), 1, accuracy: 0.01, "\(lamp)")
            XCTAssertGreaterThanOrEqual(lamp.colour.z, 0)
        }
        let hps = SodiumLamp.highPressure.colour, lps = SodiumLamp.lowPressure.colour
        // Both orange; low pressure's single line deeper and with no blue at all.
        XCTAssertGreaterThan(hps.x, hps.y)
        XCTAssertGreaterThan(hps.y, hps.z)
        XCTAssertLessThan(lps.y / lps.x, hps.y / hps.x)
        XCTAssertEqual(lps.z, 0)
    }

    /// Low pressure starts as a dim red neon glow and takes about ten minutes to reach full
    /// orange output; high pressure is full in about five.
    func testWarmUp() {
        let lps = SodiumLamp.lowPressure
        let start = lps.state(minutesOn: 0.5)
        XCTAssertLessThan(start.output, 0.05)
        XCTAssertGreaterThan(start.output, 0)
        XCTAssertLessThan(start.colour.y / start.colour.x, 0.1, "neon red")
        let half = lps.state(minutesOn: 5)
        XCTAssertGreaterThan(half.output, start.output)
        XCTAssertLessThan(half.output, 0.9)
        let full = lps.state(minutesOn: 15)
        XCTAssertEqual(full.output, 1, accuracy: 1e-9)
        XCTAssertEqual(full.colour, lps.colour)

        let hps = SodiumLamp.highPressure
        XCTAssertLessThan(hps.state(minutesOn: 0.2).output, 0.15)
        XCTAssertEqual(hps.state(minutesOn: 6).output, 1, accuracy: 1e-9)
        XCTAssertEqual(hps.state(minutesOn: 6).colour, hps.colour)
        // Output never falls as it warms.
        for lamp in SodiumLamp.allCases {
            var last = 0.0
            for k in 0...300 {
                let o = lamp.state(minutesOn: Double(k) * 0.1).output
                XCTAssertGreaterThanOrEqual(o, last - 1e-12)
                last = o
            }
        }
    }

    func testLampTypesByName() {
        XCTAssertEqual(SodiumLamp(rawValue: "hps"), .highPressure)
        XCTAssertEqual(SodiumLamp(rawValue: "lps"), .lowPressure)
    }

    /// A structure's "lamp" property: sodium by its code, or a plain incandescent bulb.
    func testLampTypesFromProperties() {
        XCTAssertEqual(LampType(property: "hps"), .sodium(.highPressure))
        XCTAssertEqual(LampType(property: "lps"), .sodium(.lowPressure))
        XCTAssertEqual(LampType(property: "incandescent"), .incandescent)
        XCTAssertNil(LampType(property: "xenon"))
        XCTAssertEqual(LampType.sodium(.lowPressure).monochrome, 1)
        XCTAssertEqual(LampType.incandescent.monochrome, 0)
    }

    /// The door's bulb: warm white near 2,700 K (red over green over blue, nothing like
    /// sodium's orange), full the moment it's switched on.
    func testIncandescentBulb() {
        let c = LampType.incandescent.colour
        XCTAssertEqual(luminance(c), 1, accuracy: 1e-9)
        XCTAssertGreaterThan(c.x, c.y)
        XCTAssertGreaterThan(c.y, c.z)
        // Linear light: 2,700 K is about (1, 0.42, 0.10), where sodium has next to no blue.
        XCTAssertEqual(c.y / c.x, 0.42, accuracy: 0.03)
        XCTAssertEqual(c.z / c.x, 0.10, accuracy: 0.02)
        XCTAssertGreaterThan(c.z / c.x, SodiumLamp.highPressure.colour.z / SodiumLamp.highPressure.colour.x + 0.05)
        let on = LampType.incandescent.state(minutesOn: 0.01)
        XCTAssertEqual(on.output, 1, accuracy: 1e-9)
        XCTAssertEqual(on.colour, c)
        // Sodium through the same door: the sodium lamp's own warm-up.
        XCTAssertEqual(LampType.sodium(.highPressure).state(minutesOn: 0.2).output,
                       SodiumLamp.highPressure.state(minutesOn: 0.2).output)
    }
}
