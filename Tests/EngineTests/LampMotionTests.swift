import XCTest
import simd
@testable import Engine
import IslandCore

/// Lamps can move: a frame's lamps are posed away from where their models put them, a lamp
/// off its place drops the reach grid made for that place, and the GPU is told which lamps
/// moved this frame so the shadow denoiser doesn't trail behind them.
final class LampMotionTests: XCTestCase {
    static let lights: Floodlights = {
        let tower = Structure(id: "control-tower-1", kind: "control-tower", x: 0, y: 0, heading: 0, elevation: 0,
                              slope: 0, zones: [], properties: ["model": "control-tower"])
        return Floodlights(structures: [tower])
    }()

    func testPosedLampsMoveByTheirOffsetsOnly() {
        let lamps = Self.lights.lamps
        let posed = Self.lights.posed([2: SIMD3(0.3, 0, -0.1)])
        XCTAssertEqual(posed.count, lamps.count)
        XCTAssertEqual(posed[2].position, lamps[2].position + SIMD3(0.3, 0, -0.1))
        // Heading 0 puts the tower's u along world y and v along x.
        XCTAssertEqual(simd_distance(posed[2].local, lamps[2].local + SIMD3(0, 0.3, -0.1)), 0, accuracy: 1e-6,
                       "its place in its building too, along the building's own axes")
        for k in lamps.indices where k != 2 { XCTAssertEqual(posed[k], lamps[k]) }
        XCTAssertEqual(Self.lights.posed([:]), lamps)
    }

    func testAMovingLampIsFlaggedAndAMovedOneHasNoReachGrid() {
        let lights = Self.lights
        let k = lights.lamps.indices.first { lights.volumes.slot($0) != nil }!
        let still = lights.frameLamp(k, colour: .one, offset: .zero, moving: false)
        XCTAssertGreaterThan(still.extra.w, 0.5, "at its place: its reach grid")
        XCTAssertEqual(still.extra.z, 1, "a building's bulb, not moving")
        let moved = lights.frameLamp(k, colour: .one, offset: SIMD3(0.2, 0, 0), moving: true)
        XCTAssertEqual(moved.extra.w, 0, "off its place: no reach grid")
        XCTAssertEqual(moved.extra.z, 3, "a building's bulb, moving")
        XCTAssertEqual(SIMD3(moved.position.x, moved.position.y, moved.position.z),
                       lights.lamps[k].position + SIMD3(0.2, 0, 0))
    }

    /// The test swing (ISLAND_SWING_LAMP): a pendulum a few tens of centimetres wide, a
    /// couple of seconds a beat.
    func testSwingStaysSmallAndMoves() {
        let a = Floodlights.swing(clock: 0), b = Floodlights.swing(clock: 0.5)
        XCTAssertNotEqual(a, b)
        for t in stride(from: 0.0, to: 4, by: 0.1) {
            XCTAssertLessThanOrEqual(simd_length(Floodlights.swing(clock: t)), 0.35)
        }
    }
}
