import XCTest
import simd
@testable import Engine
import IslandCore

/// The lamps handed to the GPU each night frame (Floodlights.visible): every lamp whose light
/// can reach something in view, nearest first, and none whose reach lies wholly off screen.
final class LampCullingTests: XCTestCase {
    func viewProjection(_ forward: SIMD3<Float>) -> simd_float4x4 {
        Matrix.perspective(fovY: 60 * .pi / 180, aspect: 16.0 / 9, near: 0.3, far: 150_000) * Matrix.lookDirection(forward)
    }

    func lamp(_ x: Float, _ y: Float, _ z: Float, indoor: Bool) -> Floodlights.Lamp {
        Floodlights.Lamp(position: SIMD3(x, y, z), direction: SIMD3(0, 0, -1), cosInner: 0.9, cosOuter: 0.5,
                         type: .incandescent, intensity: indoor ? IndoorLights.bulbIntensity : Floodlights.intensity,
                         indoor: indoor)
    }

    func testLampsWhoseReachIsInViewAreKept() {
        // Looking along +x from the origin. Bulbs reach 8 m, floodlights 220.
        let lamps = [
            lamp(50, 0, 0, indoor: true),     // ahead
            lamp(-50, 0, 0, indoor: true),    // behind
            lamp(-5, 0, 0, indoor: true),     // behind, but its light reaches the camera's view
            lamp(-150, 0, 10, indoor: false), // behind, a floodlight lighting ground ahead
            lamp(20, 40, 0, indoor: true),    // off to the left, outside the view by more than its reach
            lamp(0, 0, 400, indoor: false),   // overhead, out of view by more than its reach
        ]
        let picked = Floodlights.visible(lamps, viewProjection: viewProjection(SIMD3(1, 0, 0)), eye: .zero)
        XCTAssertEqual(Set(picked), [0, 2, 3])
    }

    func testNearestFirstAndCapped() {
        let lamps = (0..<300).reversed().map { k in lamp(Float(10 + k), 0, 0, indoor: true) }
        let picked = Floodlights.visible(lamps, viewProjection: viewProjection(SIMD3(1, 0, 0)), eye: .zero)
        XCTAssertEqual(picked.count, Floodlights.maxVisibleLamps)
        XCTAssertEqual(picked.map { lamps[$0].position.x }, (0..<Floodlights.maxVisibleLamps).map { Float(10 + $0) })
    }
}
