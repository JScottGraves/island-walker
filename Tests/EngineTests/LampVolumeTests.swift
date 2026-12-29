import XCTest
import simd
@testable import Engine
import IslandCore

/// Where each building bulb's light can reach (LampVolumes): a coarse grid round its building
/// marking the cells it sees, a cell either side to spare, so the GPU skips the bulb's shadow
/// rays wherever it is certainly hidden (another floor, a closed room) and nowhere it isn't.
final class LampVolumeTests: XCTestCase {
    static let lights: Floodlights = {
        let tower = Structure(id: "control-tower-1", kind: "control-tower", x: 0, y: 0, heading: 0, elevation: 0,
                              slope: 0, zones: [], properties: ["model": "control-tower"])
        return Floodlights(structures: [tower])
    }()

    func bulb(near u: Float, _ v: Float, _ z: Float) -> Int {
        let l = Self.lights.lamps
        return l.indices.min { simd_distance(l[$0].local, SIMD3(u, v, z)) < simd_distance(l[$1].local, SIMD3(u, v, z)) }!
    }

    /// Heading 0 puts the tower's u along world y and v along x.
    func world(_ u: Double, _ v: Double, _ z: Double) -> SIMD3<Double> { SIMD3(v, u, z) }

    func testABulbReachesItsRoomAndOutOfItsWindowsButNotOtherFloors() {
        let volumes = Self.lights.volumes
        let office = bulb(near: -1.4, 1.6, 2.4), cab = bulb(near: -1.2, -0.8, 11.2)
        XCTAssertTrue(volumes.reaches(office, world(-1.0, 2.5, 0.5)), "the office floor")
        XCTAssertTrue(volumes.reaches(office, world(-1.0, 2.5, 2.9)), "the office ceiling")
        XCTAssertFalse(volumes.reaches(office, world(-1.0, -0.8, 10.0)), "the cab, three floors up")
        XCTAssertFalse(volumes.reaches(cab, world(-1.0, 2.5, 0.5)), "the office, from the cab")
        XCTAssertTrue(volumes.reaches(cab, world(-1.0, -0.8, 9.5)), "the cab's floor")
        XCTAssertFalse(volumes.reaches(office, world(-1.0, 2.5, 40)), "beyond its reach")
    }

    func testLampsWithoutABuildingReachEverywhere() {
        let pole = Structure(id: "floodlight-1", kind: "floodlight", x: 50, y: 0, heading: 0, elevation: 0,
                             slope: 0, zones: [], properties: ["model": "floodlight-pole", "lamp": "hps"])
        let lights = Floodlights(structures: [pole])
        XCTAssertFalse(lights.lamps.isEmpty)
        XCTAssertTrue(lights.volumes.reaches(0, SIMD3(0, 0, 0)))
        XCTAssertNil(lights.volumes.slot(0))
    }

    /// The GPU's copy: a header per grid and the cells' bits.
    func testTheGPUCopyMatches() {
        let volumes = Self.lights.volumes
        XCTAssertEqual(volumes.headers.count, 4)
        let g = volumes.grids[0]
        XCTAssertEqual(volumes.words.count, g.offset + Int(g.dims.x * g.dims.y * g.dims.z))
    }
}
