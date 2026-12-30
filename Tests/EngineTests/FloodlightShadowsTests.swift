#if canImport(MetalKit)
import XCTest
import simd
@testable import Engine

/// The floodlight's shadow maps (FloodlightShadows): what shares them, where they look and when
/// they are drawn. What they shade is in LampPassTests.
final class FloodlightShadowsTests: XCTestCase {
    func lamp(_ p: SIMD3<Float>, intensity: Float = 40, indoor: Bool = false) -> Floodlights.Lamp {
        Floodlights.Lamp(position: p, direction: SIMD3(0, 0, -1), cosInner: 0.9, cosOuter: 0.5, type: .sodium(.highPressure),
                         intensity: intensity, indoor: indoor)
    }

    func testOnlyTheFloodlightsHeadsShareTheMaps() {
        let lamps = [lamp(SIMD3(0, 0, 3), intensity: 2), lamp(SIMD3(1, 0, 3), indoor: true), lamp(SIMD3(50, 0, 9)),
                     lamp(SIMD3(50.6, 0, 9)), lamp(SIMD3(90, 0, 9))]
        XCTAssertEqual(FloodlightShadows.heads(lamps.enumerated().map { ($0.offset, $0.element) }).map(\.index), [2, 3])
    }

    /// Every way the light goes but steeply up is well inside the map picked by its longest axis.
    func testTheFacesCoverTheSurroundings() {
        let views = FloodlightShadows.views([lamp(SIMD3(100, 200, 9)), lamp(SIMD3(100.6, 200, 9))])
        XCTAssertEqual(views.count, FloodlightShadows.faceCount)
        for a in stride(from: 0.0, to: 2 * .pi, by: 0.1) {
            for e in stride(from: -Double.pi / 2, through: 0.6, by: 0.1) {
                let d = SIMD3(cos(e) * cos(a), cos(e) * sin(a), sin(e))
                let k = views.indices.max { simd_dot(views[$0].axis, d) < simd_dot(views[$1].axis, d) }!
                let c = views[k].matrix(eye: .zero) * SIMD4(SIMD3<Float>(views[k].origin + 50 * d), 1)
                XCTAssertLessThan(max(abs(c.x), abs(c.y)) / c.w, 0.95)
                XCTAssertTrue(c.z > 0 && c.z < c.w)
            }
        }
    }

    /// One map a frame at first, none while nothing changes, each again once the ground does but
    /// not at every change; all of them at once for a still picture.
    func testMapsAreDrawnOnlyWhenTheGroundChanges() {
        var s = FloodlightShadows.Schedule()
        XCTAssertEqual((1...5).flatMap { s.next(stamp: 7, frame: $0, all: false) }, [0, 1, 2, 3, 4])
        XCTAssertEqual(s.next(stamp: 7, frame: 500, all: false), [])
        XCTAssertEqual(s.next(stamp: 8, frame: 20, all: false), [])
        XCTAssertEqual((100...105).flatMap { s.next(stamp: 8, frame: $0, all: false) }, [0, 1, 2, 3, 4])
        XCTAssertEqual(s.next(stamp: 9, frame: 106, all: true), [0, 1, 2, 3, 4])
    }

    /// The grass's shadows are whole near the pole and gone, not cut off, far from it.
    func testGrassShadowsFadeWithDistance() {
        XCTAssertEqual([10, 50, 60, 70, 200].map(FloodlightShadows.grassStrength), [1, 1, 0.5, 0, 0])
    }

    /// The sheet of ground lies under the real ground everywhere, but not far under a hill.
    func testTheGroundSheetLiesUnderTheGround() {
        func height(_ x: Double, _ y: Double) -> Double { 30 + 12 * exp(-((x - 100) * (x - 100) + y * y) / 900) }
        let origin = SIMD3<Double>(20, 10, 39), g = FloodlightShadows.Ground(round: origin, reach: 220, height: height)
        for p in g.points {
            let under = height(origin.x + Double(p.x), origin.y + Double(p.y)) - (origin.z + Double(p.z))
            XCTAssertGreaterThan(under, 0.39)
            XCTAssertLessThan(under, 1.7)
        }
        XCTAssertGreaterThan(g.points.map { simd_length(SIMD2($0.x, $0.y)) }.max()!, 220)
        XCTAssertEqual(Int(g.indices.max()!), g.points.count - 1)
    }
}
#endif
