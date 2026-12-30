import XCTest
import simd
import IslandCore
@testable import Engine

/// Only the buildings and rooms in sight are drawn (BuildingCulling).
final class BuildingCullingTests: XCTestCase {
    static func tower(x: Double = 1000, y: Double = 2000, heading: Double = 30) -> Structure {
        Structure(id: "tower", kind: "control-tower", x: x, y: y, heading: heading, elevation: 50, slope: 0, zones: [],
                  properties: ["model": "control-tower"])
    }

    static func tank(x: Double, y: Double) -> Structure {
        Structure(id: "tank", kind: "fuel-tank", x: x, y: y, heading: 0, elevation: 50, slope: 0, zones: [],
                  properties: ["model": "avgas-tank"])
    }

    /// The tower and a tank, without the tower's indoor light (most of a minute in a debug build).
    static let both: BuildingRenderer.Mesh? = {
        setenv("ISLAND_INDOOR", "off", 1)
        defer { unsetenv("ISLAND_INDOOR") }
        return BuildingRenderer.mesh([tower(), tank(x: 1100, y: 2000)])
    }()

    static let size = SIMD2<Double>(2560, 1440)

    /// The renderer's view: camera-relative world → clip, 60° high, reverse depth of no matter.
    static func view(_ eye: SIMD3<Double>, at: SIMD3<Double>) -> simd_float4x4 {
        let f = SIMD3<Float>(simd_normalize(at - eye))
        let s = simd_normalize(simd_cross(f, SIMD3(0, 0, 1))), up = simd_cross(s, f)
        let y = 1 / tan(Float.pi / 6), x = y * 9 / 16
        return simd_float4x4(rows: [SIMD4(s * x, 0), SIMD4(up * y, 0), SIMD4(f, -0.3), SIMD4(f, 0)])
    }

    static func see(_ c: BuildingCulling, _ eye: SIMD3<Double>, _ at: SIMD3<Double>) -> BuildingCulling.Visible {
        c.visible(from: eye, viewProjection: view(eye, at: at), size: size)
    }

    func testGroupsHoldEveryTriangleOnce() throws {
        let mesh = try XCTUnwrap(Self.both)
        let groups = mesh.culling.buildings.flatMap(\.groups)
        let opaque = groups.map(\.opaque).filter { !$0.isEmpty }.sorted { $0.lowerBound < $1.lowerBound }
        let masked = groups.map(\.masked).filter { !$0.isEmpty }.sorted { $0.lowerBound < $1.lowerBound }
        var next = 0
        for r in opaque + masked {
            XCTAssertEqual(r.lowerBound, next)
            XCTAssertEqual(r.count % 3, 0)
            next = r.upperBound
        }
        XCTAssertEqual(next, mesh.indices.count)
        XCTAssertEqual(opaque.last?.upperBound, mesh.maskedFrom)
        XCTAssertGreaterThan(mesh.culling.buildings[0].groups.count, 3, "the tower's rooms")
        XCTAssertEqual(mesh.culling.buildings[1].groups.map(\.cells), [RoomPlan.outside])
        XCTAssertEqual(mesh.culling.everything.triangles * 3, mesh.indices.count)
        XCTAssertLessThanOrEqual(mesh.culling.everything.opaque.count, 1, "neighbouring ranges are one draw")
    }

    func testBuildingsOutOfViewOrTooSmallAreLeftOut() throws {
        let tank = Self.tank(x: 1000, y: 2000)
        let c = try XCTUnwrap(BuildingRenderer.mesh([tank])).culling
        let eye = SIMD3(1000.0, 1900, 52)
        XCTAssertEqual(Self.see(c, eye, SIMD3(1000, 2000, 52)), c.everything)
        XCTAssertEqual(Self.see(c, eye, SIMD3(1000, 1800, 52)).triangles, 0, "behind")
        XCTAssertEqual(Self.see(c, eye, SIMD3(1200, 1900, 52)).triangles, 0, "to one side")
        XCTAssertGreaterThan(Self.see(c, SIMD3(1000, -2000, 52), SIMD3(1000, 2000, 52)).triangles, 0, "4 km off, 3 pixels")
        XCTAssertEqual(Self.see(c, SIMD3(1000, -18000, 52), SIMD3(1000, 2000, 52)).triangles, 0, "20 km off")
    }

    /// From every room of the tower: it leaves some of itself out, and buildings outdoors only
    /// show through its openings.
    func testIndoorsDrawsOnlyWhatShows() throws {
        let tower = Self.tower()
        let both = try XCTUnwrap(Self.both).culling
        let alone = BuildingCulling(buildings: [both.buildings[0]])
        let all = alone.everything.triangles
        let plan = try XCTUnwrap(both.buildings[0].plan)
        var fewer = 0, views = 0, blind = 0
        for room in plan.rooms {
            let box = room.boxes[0]
            let p = SIMD3((box.lo.x + box.hi.x) / 2, (box.lo.y + box.hi.y) / 2, min(box.lo.z + 1.6, box.hi.z - 0.1))
            let w = tower.world(u: p.x, v: p.y)
            let eye = SIMD3(w.x, w.y, tower.elevation + p.z)
            for k in 0..<8 {
                let a = Double(k) * .pi / 4
                let to = SIMD3(cos(a), sin(a), 0)
                // A tank 60 m off, straight ahead.
                var c = both
                c.buildings[1].structure = Self.tank(x: eye.x + 60 * to.x, y: eye.y + 60 * to.y)
                let seen = Self.see(c, eye, eye + to)
                let own = Self.see(alone, eye, eye + to)
                views += 1
                if own.triangles < all * 3 / 4 { fewer += 1 }
                if seen.outdoors == nil {
                    blind += 1
                    XCTAssertEqual(seen.triangles, own.triangles, "\(room.name) \(k): a tank behind walls")
                }
            }
        }
        XCTAssertGreaterThan(fewer, views / 2)
        XCTAssertGreaterThan(blind, 0)
    }

    func testCropFillsThePictureWithItsPart() {
        let eye = SIMD3(0.0, 0, 0), m = Self.view(eye, at: SIMD3(1, 2, 0.1))
        XCTAssertEqual(BuildingCulling.crop(m, to: .full), m)
        let rect = RoomPlan.Rect(SIMD2(-0.2, 0.1), SIMD2(0.4, 0.5))
        let c = BuildingCulling.crop(m, to: rect)
        let p = SIMD4<Float>(10, 21, 3, 1)
        let a = m * p, b = c * p
        XCTAssertEqual(b.w, a.w, accuracy: 1e-4)
        XCTAssertEqual(b.z, a.z, accuracy: 1e-4)
        XCTAssertEqual(b.x / b.w, (a.x / a.w - 0.1) / 0.3, accuracy: 1e-4)
        XCTAssertEqual(b.y / b.w, (a.y / a.w - 0.3) / 0.2, accuracy: 1e-4)
        XCTAssertTrue(BuildingCulling.crop(m, to: nil).columns.0.x.isFinite)
    }
}
