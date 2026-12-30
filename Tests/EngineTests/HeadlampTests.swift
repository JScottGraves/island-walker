import XCTest
import simd
@testable import Engine
import IslandCore

/// The walker's eyes are its headlamps (Headlamps): a spot lamp in each camera lens, aimed
/// where the head looks and moving with it, lit from dusk to dawn in a white LED's light, and
/// handed to the GPU as lamps of their own kind (no halo, no backward spill, always fresh
/// shadows when the head moves).
final class HeadlampTests: XCTestCase {
    func testTwoEyesEitherSideOfTheMuzzleAtHeadHeight() throws {
        let eyes = Headlamps.eyes
        XCTAssertEqual(eyes.count, 2, "one lamp per lens")
        let (l, r) = (eyes[0], eyes[1])
        XCTAssertLessThan(l.centre.x, -0.02, "left eye on the left")
        XCTAssertGreaterThan(r.centre.x, 0.02, "right eye on the right")
        XCTAssertEqual(l.centre.x, -r.centre.x, accuracy: 0.02, "mirrored")
        XCTAssertEqual(l.centre.z, r.centre.z, accuracy: 0.02)
        for e in eyes {
            XCTAssertGreaterThan(e.centre.z, 0.8, "at head height (m)")
            XCTAssertLessThan(e.centre.z, 1.6)
            XCTAssertGreaterThan(e.centre.y, 0.2, "the head is ahead of the feet")
            XCTAssertGreaterThan(e.axis.y, 0.85, "the lenses look forward")
            XCTAssertEqual(simd_length(e.axis), 1, accuracy: 1e-6)
        }
    }

    func testLampsSitInTheLensesAndAimAlongTheHead() throws {
        let pose = WalkerBodyPose(position: SIMD3(100, 200, 5), heading: .pi / 2)   // facing east
        let lamps = Headlamps.lamps(pose: pose)
        XCTAssertEqual(lamps.count, 2)
        for (lamp, eye) in zip(lamps, Headlamps.eyes) {
            let w = pose.world(Headlamps.headPart!) * SIMD4(eye.centre, 1)
            let world = SIMD3<Float>(Float(w.x), Float(w.y), Float(w.z))
            XCTAssertLessThan(simd_distance(lamp.position, world), 0.05, "just in front of its lens")
            XCTAssertGreaterThan(lamp.direction.x, 0.9, "aimed east, where the head faces")
            XCTAssertLessThan(lamp.direction.z, 0, "a little down, onto the ground ahead")
            XCTAssertGreaterThan(lamp.direction.z, -0.4)
            XCTAssertTrue(lamp.headlamp)
            XCTAssertFalse(lamp.indoor)
            XCTAssertEqual(lamp.type, .led)
            XCTAssertGreaterThan(lamp.cosInner, lamp.cosOuter)
            XCTAssertGreaterThan(lamp.reach, 30, "lights the path well ahead")
            XCTAssertLessThan(lamp.clearance, 0.2, "shadow rays stop just short of the lens")
        }
    }

    /// The sun's rays and the trees' shadow maps are skipped only once it gives no light at all.
    func testTheSunIsDownOnlyWhenItGivesNoLight() {
        for hour in stride(from: 0.0, to: 24, by: 0.25) {
            let light = SunPath.light(hour: hour)
            if TerrainRenderer.sunIsDown(light) {
                XCTAssertEqual(Swift.max(light.sun.r, light.sun.g, light.sun.b), 0, accuracy: 1e-6, "\(hour) h")
            }
        }
        XCTAssertTrue(TerrainRenderer.sunIsDown(SunPath.light(hour: 21)))
        XCTAssertFalse(TerrainRenderer.sunIsDown(SunPath.light(hour: 17.5)))
        XCTAssertFalse(TerrainRenderer.sunIsDown(SunPath.light(hour: 12)))
    }

    func testLampsFollowTheHeadPart() throws {
        let k = try XCTUnwrap(Headlamps.headPart)
        var parts = [simd_double4x4](repeating: matrix_identity_double4x4, count: WalkerBodyRenderer.partCount)
        // Turn the head 30° to the left about the vertical through its eyes' midpoint.
        let mid = (Headlamps.eyes[0].centre + Headlamps.eyes[1].centre) / 2
        let a = Double.pi / 6
        let turn = simd_double4x4(columns: (SIMD4(cos(a), sin(a), 0, 0), SIMD4(-sin(a), cos(a), 0, 0),
                                            SIMD4(0, 0, 1, 0), SIMD4(0, 0, 0, 1)))
        func shift(_ v: SIMD3<Double>) -> simd_double4x4 {
            var m = matrix_identity_double4x4; m.columns.3 = SIMD4(v, 1); return m
        }
        parts[k] = shift(mid) * turn * shift(-mid)
        let still = Headlamps.lamps(pose: WalkerBodyPose(position: .zero, heading: 0))
        let turned = Headlamps.lamps(pose: WalkerBodyPose(position: .zero, heading: 0, parts: parts))
        for (s, t) in zip(still, turned) {
            // Heading 0 faces north (+y); turned left the beams swing west (−x).
            XCTAssertLessThan(t.direction.x, s.direction.x - 0.3)
            let angle = acos(simd_dot(SIMD2(s.direction.x, s.direction.y), SIMD2(t.direction.x, t.direction.y))
                             / (simd_length(SIMD2(s.direction.x, s.direction.y)) * simd_length(SIMD2(t.direction.x, t.direction.y))))
            XCTAssertEqual(Double(angle), a, accuracy: 0.02)
        }
    }

    func testOnFromDuskToDawnOnly() {
        let day = SunPath.defaultDay
        XCTAssertNil(Headlamps.light(hour: 12, day: day, enabled: true), "off by day")
        XCTAssertNotNil(Headlamps.light(hour: 22, day: day, enabled: true), "on at night")
        XCTAssertNil(Headlamps.light(hour: 22, day: day, enabled: false), "switched off")
        let c = Headlamps.light(hour: 22, day: day, enabled: true)!
        XCTAssertEqual(0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z, 1, accuracy: 1e-3, "colour of luminance 1")
        let sodium = SodiumLamp.highPressure.colour
        XCTAssertGreaterThan(c.z / c.x, 0.3, "a white LED (linear, 4,000 K: about 1 : 0.64 : 0.37)")
        XCTAssertGreaterThan(c.z / c.x, 4 * sodium.z / sodium.x, "not sodium orange")
    }

    func testLEDIsAWhiteLampFullAtOnce() {
        XCTAssertEqual(LampType(property: "led"), .led)
        XCTAssertEqual(LampType.led.monochrome, 0)
        XCTAssertEqual(LampType.led.state(minutesOn: 0.01).output, 1)
        let c = LampType.led.colour, warm = LampType.incandescent.colour
        XCTAssertGreaterThan(c.z / c.x, warm.z / warm.x, "cooler than a tungsten bulb")
    }

    /// The GPU's flags: a headlamp is extra.z + 4 (no halo, its beam alone), + 2 when it moved.
    func testGPUFlagsMarkHeadlampsAndMotion() {
        let lamp = Headlamps.lamps(pose: WalkerBodyPose(position: .zero, heading: 0))[0]
        let still = Floodlights.GPULamp(lamp, colour: .one)
        XCTAssertEqual(still.extra.z, 4)
        let moving = Floodlights.GPULamp(lamp, colour: .one, moving: true)
        XCTAssertEqual(moving.extra.z, 6)
        XCTAssertEqual(still.extra.x, lamp.clearance)
        XCTAssertEqual(still.extra.y, lamp.reach)
    }

    /// The lenses glow in the LED's colour, written out in the walker's shade vertex shader.
    func testLensGlowColourIsTheLEDs() {
        let c = LampType.led.colour
        XCTAssertEqual(c.x, 1.414, accuracy: 0.002)
        XCTAssertEqual(c.y, 0.924, accuracy: 0.002)
        XCTAssertEqual(c.z, 0.533, accuracy: 0.002)
    }

    /// At night the renderer skips the sun's shadow rays (their texture is multiplied by no
    /// sunlight): that holds only if the sun gives none once 0.03 below the horizon.
    func testNoSunlightOnceTheSunIsDown() {
        for hour in stride(from: 0.0, to: 24, by: 0.25) {
            let light = SunPath.light(hour: hour)
            guard light.direction.z < -0.03 else { continue }
            XCTAssertEqual(max(light.sun.r, light.sun.g, light.sun.b), 0, accuracy: 1e-6, "sunlight at \(hour) h")
        }
    }
}
