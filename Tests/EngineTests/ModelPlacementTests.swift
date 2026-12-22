import XCTest
import simd
import IslandCore
@testable import Engine

/// Structures that name a Blender model are drawn with the buildings, in place.
final class ModelPlacementTests: XCTestCase {
    func testModelIsDrawnWhereItsStructureStands() throws {
        // Heading 90°: +u is east, so the model's front (+v) faces south.
        let tank = Structure(id: "fuel-tank-1", kind: "fuel-tank", x: 1000, y: 2000, heading: 90, elevation: 30,
                             slope: 0, zones: [], properties: ["model": "avgas-tank"])
        let model = try StructureModel.named("avgas-tank")
        let mesh = try XCTUnwrap(BuildingRenderer.mesh([tank]))
        XCTAssertEqual(mesh.indices.count, model.mesh.indices.count)
        let xs = mesh.vertices.map(\.position.x), ys = mesh.vertices.map(\.position.y), zs = mesh.vertices.map(\.position.z)
        // The dike runs 9.2 m east-west; the dispenser stands out south of it.
        XCTAssertEqual(xs.min()!, 995.4, accuracy: 0.05)
        XCTAssertEqual(xs.max()!, 1004.6, accuracy: 0.05)
        XCTAssertEqual(ys.max()!, 2002.6, accuracy: 0.05)
        XCTAssertLessThan(ys.min()!, 1996)
        XCTAssertEqual(zs.min()!, 29.6, accuracy: 0.02)
        XCTAssertGreaterThan(zs.max()!, 34.0)
        XCTAssertLessThan(zs.max()!, 34.7)
        // Meshy's tank and dispenser are textured; the outlet pipe galvanised, its valve red paint.
        let codes = Set(mesh.vertices.map { Int($0.position.w) })
        XCTAssertEqual(codes, Set([BuildingMaterial.textured, .galvanised, .paint].map(\.rawValue)))
        let red = mesh.vertices.filter { Int($0.position.w) == BuildingMaterial.paint.rawValue }
            .map { BuildingRenderer.unpackColour($0.normal.w) }
            .filter { $0.x > 0.4 && $0.z < 0.1 }
        XCTAssertFalse(red.isEmpty, "the outlet's red valve")
        for v in mesh.vertices { XCTAssertEqual(simd_length(SIMD3(v.normal.x, v.normal.y, v.normal.z)), 1, accuracy: 1e-3) }
    }

    func testColourPacksExactly() {
        let c = SIMD3<Float>(0.05, 0.2, 0.52)
        let back = BuildingRenderer.unpackColour(BuildingRenderer.packColour(c))
        XCTAssertEqual(back.x, c.x, accuracy: 1 / 255)
        XCTAssertEqual(back.y, c.y, accuracy: 1 / 255)
        XCTAssertEqual(back.z, c.z, accuracy: 1 / 255)
    }
}
