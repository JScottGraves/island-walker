import XCTest
import simd
import IslandCore
@testable import Engine

/// The lamps of every structure whose model has spot lights, in world space for the renderer.
final class FloodlightPlacementTests: XCTestCase {
    func testLampsStandWhereTheirPoleStands() throws {
        // Heading 90°: +u is east and the model's front (+v) faces south.
        let pole = Structure(id: "floodlight-1", kind: "floodlight", x: 1000, y: 2000, heading: 90, elevation: 30,
                             slope: 0, zones: [], properties: ["model": "floodlight-pole", "lamp": "lps"])
        let model = try StructureModel.named("floodlight-pole")
        let lamps = Floodlights.lamps([pole])
        XCTAssertEqual(lamps.count, model.lamps.count)
        for (lamp, local) in zip(lamps, model.lamps) {
            XCTAssertEqual(lamp.type, .sodium(.lowPressure))
            XCTAssertEqual(lamp.intensity, Floodlights.intensity)
            XCTAssertEqual(Double(lamp.position.x), 1000 + local.position.x, accuracy: 1e-3)
            XCTAssertEqual(Double(lamp.position.y), 2000 - local.position.y, accuracy: 1e-3)
            XCTAssertEqual(Double(lamp.position.z), 30 + local.position.z, accuracy: 1e-3)
            XCTAssertEqual(Double(lamp.direction.x), local.direction.x, accuracy: 1e-5)
            XCTAssertEqual(Double(lamp.direction.y), -local.direction.y, accuracy: 1e-5)
            XCTAssertEqual(Double(lamp.direction.z), local.direction.z, accuracy: 1e-5)
            XCTAssertEqual(simd_length(lamp.direction), 1, accuracy: 1e-5)
            // Facing south, down at the ground.
            XCTAssertLessThan(lamp.direction.y, 0)
            XCTAssertLessThan(lamp.direction.z, 0)
        }
        // A model without lights has none; unknown lamp types are high pressure.
        let tank = Structure(id: "fuel-tank-1", kind: "fuel-tank", x: 0, y: 0, heading: 0, elevation: 0, slope: 0,
                             zones: [], properties: ["model": "avgas-tank"])
        XCTAssertTrue(Floodlights.lamps([tank]).isEmpty)
        var other = pole
        other.properties["lamp"] = "xenon"
        XCTAssertEqual(Floodlights.lamps([other]).first?.type, .sodium(.highPressure))
    }

    /// The lamps' light for the shaders: off by day (no cost), on at night with the lamp's
    /// colour, a red glow straight after switching on.
    func testUniformsFollowTheClock() throws {
        let pole = Structure(id: "floodlight-1", kind: "floodlight", x: 0, y: 0, heading: 0, elevation: 0,
                             slope: 0, zones: [], properties: ["model": "floodlight-pole", "lamp": "lps"])
        let lights = Floodlights(structures: [pole])
        XCTAssertEqual(lights.lamps.count, 2)
        XCTAssertNil(lights.state(hour: 12, day: 288))
        let night = try XCTUnwrap(lights.state(hour: 22, day: 288))
        XCTAssertEqual(night.output, 1, accuracy: 1e-9)
        let on = try XCTUnwrap(Photocell.switchOnHour(day: 288))
        let start = try XCTUnwrap(lights.state(hour: on + 0.5 / 60, day: 288))
        XCTAssertLessThan(start.output, 0.05)
        XCTAssertLessThan(start.colour.y / start.colour.x, 0.1)
        XCTAssertNil(Floodlights(structures: []).state(hour: 22, day: 288))
    }

    /// The shack's door lamp beside the floodlight: its own bulb and its own, much smaller
    /// intensity, and a reach cut to where its light still shows, so it costs rays only near it.
    func testDoorLampBesideTheFloodlight() throws {
        let pole = Structure(id: "floodlight-1", kind: "floodlight", x: 0, y: 0, heading: 0, elevation: 0,
                             slope: 0, zones: [], properties: ["model": "floodlight-pole", "lamp": "hps"])
        let shack = Structure(id: "pilot-shack-1", kind: "pilot-shack", x: 50, y: 20, heading: 0, elevation: 0,
                              slope: 0, zones: [], properties: ["model": "pilot-shack", "lamp": "incandescent",
                                                                "lampIntensity": "1.5"])
        let lights = Floodlights(structures: [pole, shack])
        XCTAssertEqual(lights.lamps.count, 3)
        let door = try XCTUnwrap(lights.lamps.last)
        XCTAssertEqual(door.type, .incandescent)
        XCTAssertEqual(door.intensity, 1.5)
        XCTAssertEqual(Floodlights.range(intensity: Floodlights.intensity), 220, accuracy: 1e-3)
        XCTAssertLessThan(Floodlights.range(intensity: 1.5), 50)
        XCTAssertGreaterThan(Floodlights.range(intensity: 1.5), 25)
        // Each lamp's light for the shaders in its own colour; overriding the lamps' type
        // (--lamps lps) changes only the sodium ones.
        let night = lights.light(hour: 22, day: 288, override: .lowPressure)
        XCTAssertEqual(night.count, 3)
        XCTAssertEqual(night[0].colour, SodiumLamp.lowPressure.colour)
        XCTAssertEqual(night[2].colour, LampType.incandescent.colour)
        XCTAssertEqual(night[2].output, 1)
        XCTAssertTrue(lights.light(hour: 12, day: 288, override: nil).isEmpty)
    }

    /// The tower's bulbs join the floodlight's lamps, but only the four giving the most light
    /// near the eye are lit straight each frame: inside the tower its bulbs, out on the apron
    /// the floodlight, and a lamp already lit keeps its place against one about as near.
    func testNearestLampsAreLit() throws {
        let pole = Structure(id: "floodlight-1", kind: "floodlight", x: 0, y: 0, heading: 0, elevation: 0,
                             slope: 0, zones: [], properties: ["model": "floodlight-pole", "lamp": "hps"])
        let tower = Structure(id: "control-tower-1", kind: "control-tower", x: 80, y: 0, heading: 0, elevation: 0,
                              slope: 0, zones: [], properties: ["model": "control-tower"])
        let lights = Floodlights(structures: [pole, tower])
        let bulbs = lights.lamps.indices.filter { lights.lamps[$0].indoor }
        XCTAssertEqual(bulbs.count, 7)
        for k in bulbs {
            XCTAssertEqual(lights.lamps[k].type, .incandescent)
            XCTAssertLessThan(lights.lamps[k].clearance, 0.1, "rays reach the shade over the bulb")
        }
        let inside = lights.nearest(SIMD3(80, 0, 1.5))
        XCTAssertEqual(inside.count, Floodlights.maxLamps)
        XCTAssertTrue(inside.allSatisfy { lights.lamps[$0].indoor })
        let apron = lights.nearest(SIMD3(0, 20, 1.5))
        XCTAssertFalse(apron.isEmpty)
        XCTAssertTrue(apron.allSatisfy { !lights.lamps[$0].indoor })
        XCTAssertEqual(lights.nearest(SIMD3(80, 0, 1.5), previous: inside), inside)
    }

    /// Out on the apron by the tower, the floodlight and the shack's door lamp keep their
    /// places however near the tower's bulbs are: the bulbs only fill what slots are left.
    /// Inside, the bulbs come first.
    func testOutdoorLampsKeepTheirPlacesByTheTower() throws {
        // Where they stand from the tower on the island (seed 42): the pole 136 m off, the shack 82 m.
        let pole = Structure(id: "floodlight-1", kind: "floodlight", x: -111, y: -78, heading: 0, elevation: 0,
                             slope: 0, zones: [], properties: ["model": "floodlight-pole", "lamp": "hps"])
        let shack = Structure(id: "pilot-shack-1", kind: "pilot-shack", x: -66, y: -48, heading: 0, elevation: 0,
                              slope: 0, zones: [], properties: ["model": "pilot-shack", "lamp": "incandescent",
                                                                "lampIntensity": "2.00"])
        let tower = Structure(id: "control-tower-1", kind: "control-tower", x: 0, y: 0, heading: 0, elevation: 0,
                              slope: 0, zones: [], properties: ["model": "control-tower"])
        let lights = Floodlights(structures: [pole, shack, tower])
        // The floodlight's two lamps reach the tower; the shack's door lamp (82 m off) doesn't.
        let floodlight = Set(lights.lamps.indices.filter { lights.lamps[$0].type == .sodium(.highPressure) })
        XCTAssertEqual(floodlight.count, 2)
        // 5 and 10 m out from the tower's walls, eye high, all round it.
        for (x, y) in [(9.0, 0.0), (14.0, 0.0), (0.0, 9.0), (-9.0, 0.0), (0.0, -9.0), (6.0, 7.0)] {
            let picked = lights.nearest(SIMD3(x, y, 1.6))
            XCTAssertTrue(floodlight.isSubset(of: Set(picked)), "at \(x), \(y): \(picked)")
            XCTAssertLessThanOrEqual(picked.count, Floodlights.maxLamps)
            XCTAssertEqual(lights.nearest(SIMD3(x, y, 1.6), previous: picked), picked)
        }
        // A bulb fills a slot left over, near enough.
        XCTAssertTrue(lights.nearest(SIMD3(6, 0, 1.6)).contains { lights.lamps[$0].indoor })
        // Inside on each floor: the bulbs first.
        for z in [1.6, 4.6, 7.6, 10.6] {
            let picked = lights.nearest(SIMD3(0.5, 0.5, z))
            XCTAssertTrue(picked.allSatisfy { lights.lamps[$0].indoor }, "at \(z) m: \(picked)")
        }
    }

    /// A bulb counts only while the eye could see its light: from the front office its own
    /// bulb does, the cab's (three floors up) and the second floor's don't; from the apron
    /// outside the office window, the office's does.
    func testBulbsOutOfSightAreDropped() throws {
        let tower = Structure(id: "control-tower-1", kind: "control-tower", x: 0, y: 0, heading: 0, elevation: 0,
                              slope: 0, zones: [], properties: ["model": "control-tower"])
        let lights = Floodlights(structures: [tower])
        func bulb(near u: Float, _ v: Float, _ z: Float) -> Int {
            lights.lamps.indices.min { simd_distance(lights.lamps[$0].local, SIMD3(u, v, z)) < simd_distance(lights.lamps[$1].local, SIMD3(u, v, z)) }!
        }
        let office = bulb(near: -1.4, 1.6, 2.6), cab = bulb(near: -1.2, -0.8, 11.5), east = bulb(near: -0.1, 0, 8.6)
        XCTAssertEqual(Set([office, cab, east]).count, 3)
        // In the office (tower frame u −1, v 2.5; heading 0 puts u along world y, v along x).
        let eye = SIMD3<Double>(2.5, -1.0, 1.6)
        XCTAssertTrue(lights.seesLight(office, from: eye))
        XCTAssertFalse(lights.seesLight(cab, from: eye))
        XCTAssertFalse(lights.seesLight(east, from: eye))
        let picked = lights.nearest(eye, sees: { lights.seesLight($0, from: eye) })
        XCTAssertTrue(picked.contains(office))
        XCTAssertFalse(picked.contains(cab))
    }
}
