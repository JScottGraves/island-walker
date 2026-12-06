import XCTest
import simd
@testable import IslandCore

/// Models made in Blender (docs/models.md): .glb files read into a building mesh in a
/// structure's frame, their materials from their names, their colliders as walker walls.
final class StructureModelTests: XCTestCase {
    /// A .glb holding one triangle under a translated node, in material `material` (colour
    /// `colour`), and a unit-box collider node named COL_box at (`collider`) in glTF's frame.
    func glb(material: String, colour: [Double], translation: [Double], collider: [Double]) -> Data {
        // Triangle (glTF frame: y up): three positions, normals all +y, indices 0 1 2.
        var bin = Data()
        func floats(_ v: [Float]) { v.forEach { var f = $0; bin.append(Data(bytes: &f, count: 4)) } }
        floats([0, 0, 0, 1, 0, 0, 0, 0, -1])                    // positions (36 B)
        floats([0, 1, 0, 0, 1, 0, 0, 1, 0])                     // normals (36 B)
        for i: UInt16 in [0, 1, 2] { var x = i; bin.append(Data(bytes: &x, count: 2)) }   // indices (6 B)
        bin.append(contentsOf: [0, 0])                          // pad to 80
        // Collider: a box from (-1,0,-1) to (1,1,1) (positions only, 8 corners, 12 triangles).
        let boxStart = bin.count
        var corners: [Float] = []
        for x: Float in [-1, 1] { for y: Float in [0, 1] { for z: Float in [-1, 1] { corners += [x, y, z] } } }
        floats(corners)                                         // 96 B
        let boxIndices: [UInt16] = [0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1,
                                    2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3]
        let boxIndexStart = bin.count
        for i in boxIndices { var x = i; bin.append(Data(bytes: &x, count: 2)) }
        while bin.count % 4 != 0 { bin.append(0) }
        let json: [String: Any] = [
            "asset": ["version": "2.0"],
            "scene": 0,
            "scenes": [["nodes": [0, 1]]],
            "nodes": [["name": "plate", "mesh": 0, "translation": translation],
                      ["name": "COL_box", "mesh": 1, "translation": collider]],
            "meshes": [["primitives": [["attributes": ["POSITION": 0, "NORMAL": 1], "indices": 2, "material": 0]]],
                       ["primitives": [["attributes": ["POSITION": 3], "indices": 4, "material": 0]]]],
            "materials": [["name": material, "pbrMetallicRoughness": ["baseColorFactor": colour]]],
            "buffers": [["byteLength": bin.count]],
            "bufferViews": [["buffer": 0, "byteOffset": 0, "byteLength": 36],
                            ["buffer": 0, "byteOffset": 36, "byteLength": 36],
                            ["buffer": 0, "byteOffset": 72, "byteLength": 6],
                            ["buffer": 0, "byteOffset": boxStart, "byteLength": 96],
                            ["buffer": 0, "byteOffset": boxIndexStart, "byteLength": boxIndices.count * 2]],
            "accessors": [["bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"],
                          ["bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"],
                          ["bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"],
                          ["bufferView": 3, "componentType": 5126, "count": 8, "type": "VEC3"],
                          ["bufferView": 4, "componentType": 5123, "count": boxIndices.count, "type": "SCALAR"]],
        ]
        var text = try! JSONSerialization.data(withJSONObject: json)
        while text.count % 4 != 0 { text.append(0x20) }
        var out = Data()
        func word(_ w: UInt32) { var x = w; out.append(Data(bytes: &x, count: 4)) }
        word(0x4654_6C67); word(2); word(UInt32(12 + 8 + text.count + 8 + bin.count))
        word(UInt32(text.count)); word(0x4E4F_534A); out.append(text)
        word(UInt32(bin.count)); word(0x004E_4942); out.append(bin)
        return out
    }

    /// glTF's frame (x, y up, z) is Blender's (x, z, −y): +X along the structure's axis, Blender's
    /// −Y (the model's front) towards +v, up up.
    func testReadsATriangleIntoTheStructuresFrame() throws {
        let model = try StructureModel(glb: glb(material: "paint_red.001", colour: [0.6, 0.05, 0.04, 1],
                                                translation: [2, 0.5, 3], collider: [10, 0, 0]))
        XCTAssertEqual(model.mesh.triangleCount, 1)
        let p = model.mesh.vertices.map(\.position)
        XCTAssertEqual(Set(p.map { [$0.x, $0.y, $0.z] }), [[2, 3, 0.5], [3, 3, 0.5], [2, 2, 0.5]])
        for v in model.mesh.vertices {
            XCTAssertEqual(v.normal, SIMD3(0, 0, 1))
            XCTAssertEqual(v.material, .paint)
            XCTAssertEqual(v.colour.x, 0.6, accuracy: 1e-6)
            XCTAssertEqual(v.colour.y, 0.05, accuracy: 1e-6)
            // A flat floor: the pattern lies along u and v, in metres.
            XCTAssertEqual(v.uv, SIMD2(v.position.x, v.position.y))
        }
        // Still wound counter-clockwise seen from where its normal points, in a right-handed
        // frame (u, −v, z) like the world's (east, north, up) after the structure's turn.
        let flip = SIMD3<Float>(1, -1, 1)
        let a = p[Int(model.mesh.indices[0])] * flip, b = p[Int(model.mesh.indices[1])] * flip,
            c = p[Int(model.mesh.indices[2])] * flip
        XCTAssertGreaterThan(simd_dot(simd_cross(b - a, c - a), SIMD3(0, 0, 1)), 0)
    }

    func testCollidersAreWallsNotTriangles() throws {
        let model = try StructureModel(glb: glb(material: "concrete", colour: [1, 1, 1, 1], translation: [0, 0, 0],
                                                collider: [10, 0, -4]))
        XCTAssertEqual(model.mesh.triangleCount, 1)
        XCTAssertEqual(model.colliders.count, 1)
        let box = model.colliders[0]
        // x 9…11 → u; z −5…−3 → v.
        XCTAssertEqual(box.lo, SIMD2(9, -5))
        XCTAssertEqual(box.hi, SIMD2(11, -3))
        let walls = model.walls()
        XCTAssertEqual(walls.count, 4)
        XCTAssertLessThan(walls.map { $0.distance(u: 9, v: -4) }.min()!, 1e-9)
        XCTAssertGreaterThan(walls.map { $0.distance(u: 10, v: -4) }.min()!, 0.9)
    }

    func testMaterialsFromTheirNames() {
        XCTAssertEqual(StructureModel.material(named: "concrete"), .concrete)
        XCTAssertEqual(StructureModel.material(named: "steel.002"), .steel)
        XCTAssertEqual(StructureModel.material(named: "galvanised"), .galvanised)
        XCTAssertEqual(StructureModel.material(named: "rubber_hose"), .rubber)
        XCTAssertEqual(StructureModel.material(named: "block"), .block)
        XCTAssertEqual(StructureModel.material(named: "Paint_Blue"), .paint)
        // Anything else is paint in its own colour.
        XCTAssertEqual(StructureModel.material(named: "Material"), .paint)
    }

    func testRejectsWhatIsNotAGLB() {
        XCTAssertThrowsError(try StructureModel(glb: Data("not a model".utf8)))
    }

    /// The airfield's fuel tank, as built by models/avgas_tank.py.
    func testAvgasTankModel() throws {
        let model = try StructureModel.named("avgas-tank")
        XCTAssertGreaterThan(model.mesh.triangleCount, 2000)
        XCTAssertLessThan(model.mesh.triangleCount, 20000)
        let materials = Set(model.mesh.vertices.map(\.material))
        XCTAssertEqual(materials, [.paint, .concrete, .steel, .galvanised, .rubber])
        let p = model.mesh.vertices.map(\.position)
        let lo = p.reduce(SIMD3<Float>(repeating: .infinity)) { pointwiseMin($0, $1) }
        let hi = p.reduce(SIMD3<Float>(repeating: -.infinity)) { pointwiseMax($0, $1) }
        // A 9.2 × 5.2 m dike, the dispenser in front of it (+v), the vent cap about 4.2 m up,
        // footings 0.4 m down.
        XCTAssertEqual(lo.x, -4.6, accuracy: 0.05)
        XCTAssertEqual(hi.x, 4.6, accuracy: 0.05)
        XCTAssertEqual(lo.y, -2.6, accuracy: 0.05)
        XCTAssertGreaterThan(hi.y, 4.0)
        XCTAssertLessThan(hi.y, 5.0)
        XCTAssertEqual(hi.z, 4.2, accuracy: 0.1)
        XCTAssertEqual(lo.z, -0.4, accuracy: 0.01)
        for v in model.mesh.vertices { XCTAssertEqual(simd_length(v.normal), 1, accuracy: 1e-3) }
        // The dike and the dispenser fend the walker off.
        XCTAssertEqual(model.colliders.count, 2)
        XCTAssertEqual(model.walls().count, 8)
        // Loaded once.
        XCTAssertEqual(try StructureModel.named("avgas-tank").mesh.triangleCount, model.mesh.triangleCount)
        XCTAssertThrowsError(try StructureModel.named("no-such-model"))
    }

    func testStructuresNameTheirModel() throws {
        let tank = Structure(id: "fuel-tank-1", kind: "fuel-tank", x: 0, y: 0, heading: 0, elevation: 0, slope: 0,
                             zones: [], properties: ["model": "avgas-tank"])
        XCTAssertNotNil(try StructureModel(tank))
        let runway = Structure(id: "airstrip-1", kind: "airstrip", x: 0, y: 0, heading: 0, elevation: 0, slope: 0,
                               zones: [])
        XCTAssertNil(try StructureModel(runway))
    }
}
