import XCTest
import simd
@testable import IslandCore

/// Textured glTF models (docs/models.md §Textures): the loader keeps the images, reads the
/// PBR material's factors and maps, and gives each vertex its texture coordinates and its
/// texture set, while models without textures load as before.
final class ModelTextureTests: XCTestCase {
    func texturedGLB() -> Data { TexturedGLB.make() }
    typealias Bin = TexturedGLB.Bin
    static let pngBytes = TexturedGLB.pngBytes
    static let jpegBytes = TexturedGLB.jpegBytes
    static func pack(json: [String: Any], bin: Data) -> Data { TexturedGLB.pack(json: json, bin: bin) }

    func testKeepsTheImagesAsEncoded() throws {
        let model = try StructureModel(glb: texturedGLB())
        XCTAssertEqual(model.images.count, 2)
        XCTAssertEqual(model.images[0].data, Data(Self.pngBytes))
        XCTAssertEqual(model.images[0].mimeType, "image/png")
        XCTAssertEqual(model.images[1].data, Data(Self.jpegBytes))
        XCTAssertEqual(model.images[1].mimeType, "image/jpeg")
    }

    func testReadsThePBRMaterial() throws {
        let model = try StructureModel(glb: texturedGLB())
        // Material_0 and pbr_steel are texture sets; the paint ones aren't.
        XCTAssertEqual(model.textureSets.map(\.name), ["Material_0", "pbr_steel"])
        let s = model.textureSets[0]
        XCTAssertEqual(s.baseColorFactor, SIMD4(0.5, 0.25, 1, 1))
        XCTAssertEqual(s.baseColor, 0)
        XCTAssertEqual(s.metallicFactor, 0.75)
        XCTAssertEqual(s.roughnessFactor, 0.5)
        XCTAssertEqual(s.metallicRoughness, 1)
        XCTAssertEqual(s.normal, 1)
        XCTAssertEqual(s.normalScale, 0.8, accuracy: 1e-6)
        XCTAssertEqual(s.occlusion, 0)
        XCTAssertEqual(s.occlusionStrength, 0.6, accuracy: 1e-6)
        XCTAssertEqual(s.emissive, 1)
        // The emissive factor times its strength.
        XCTAssertEqual(s.emissiveFactor, SIMD3(4, 2, 1))
        XCTAssertEqual(try XCTUnwrap(s.alphaCutoff), 0.3, accuracy: 1e-6)
        XCTAssertTrue(s.doubleSided)
        let steel = model.textureSets[1]
        XCTAssertNil(steel.baseColor)
        XCTAssertNil(steel.normal)
        XCTAssertNil(steel.alphaCutoff, "opaque")
        XCTAssertEqual(steel.metallicFactor, 1)
        XCTAssertEqual(steel.roughnessFactor, 0.35, accuracy: 1e-6)
    }

    /// A material's glTF extras say how deep its relief goes (the metal-rough map's red is
    /// its height): parallax only where a model says so.
    func testReliefDepthFromTheMaterialsExtras() throws {
        let model = try StructureModel(glb: texturedGLB())
        XCTAssertEqual(try XCTUnwrap(model.textureSets[0].reliefDepth), 0.025, accuracy: 1e-6)
        XCTAssertNil(model.textureSets[1].reliefDepth, "no metal-rough map to hold the height")
    }

    /// Of the textured models, only the hangar's sheets carry relief.
    func testOnlyTheHangarCarriesRelief() throws {
        for name in ["robot-macaque", "extinguisher-cart", "avgas-tank"] {
            let model = try StructureModel.named(name)
            XCTAssertFalse(model.textureSets.isEmpty, name)
            XCTAssertTrue(model.textureSets.allSatisfy { $0.reliefDepth == nil }, name)
        }
    }

    func testVerticesNameTheirTextureSetAndCarryTheirUVs() throws {
        let model = try StructureModel(glb: texturedGLB())
        XCTAssertEqual(model.mesh.triangleCount, 4)
        let tris = stride(from: 0, to: model.mesh.vertices.count, by: 3).map { Array(model.mesh.vertices[$0..<($0 + 3)]) }
        // Material_0: textured, set 0; UVs (0,0) (1,0) (0,1) through the transform
        // (scale (2, 4), then offset (0.5, 0.25)).
        XCTAssertTrue(tris[0].allSatisfy { $0.material == .textured && $0.textureSet == 0 })
        XCTAssertEqual(Set(tris[0].map { [$0.texcoord.x, $0.texcoord.y] }), [[0.5, 0.25], [2.5, 0.25], [0.5, 4.25]])
        // paint_red: its engine word wins over its texture.
        XCTAssertTrue(tris[1].allSatisfy { $0.material == .paint && $0.textureSet == -1 })
        XCTAssertEqual(tris[1][0].colour.x, 0.6, accuracy: 1e-6)
        // pbr_steel: a set of its own.
        XCTAssertTrue(tris[2].allSatisfy { $0.material == .textured && $0.textureSet == 1 })
        // Material.001: paint, as it always was.
        XCTAssertTrue(tris[3].allSatisfy { $0.material == .paint && $0.textureSet == -1 })
        XCTAssertEqual(tris[3][0].colour.z, 0.6, accuracy: 1e-6)
    }

    func testNormalizedIntegerTexcoords() throws {
        let model = try StructureModel(glb: texturedGLB())
        // The u16 UVs (Material.001's) come through scaled to 0…1, though paint doesn't use them.
        let uvs = Set(model.mesh.vertices[9..<12].map { [$0.texcoord.x, ($0.texcoord.y * 1000).rounded() / 1000] })
        XCTAssertEqual(uvs, [[0, 0], [1, 0], [0, 0.5]])
    }

    /// An image in a file beside the model, named by a relative URI.
    func testImagesBesideTheModel() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("model-textures-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(Self.pngBytes).write(to: dir.appendingPathComponent("base colour.png"))
        var bin = Bin()
        let pos = bin.view { $0.floats([0, 0, 0, 1, 0, 0, 0, 0, -1]) }
        let uv = bin.view { $0.floats([0, 0, 1, 0, 0, 1]) }
        let json: [String: Any] = [
            "asset": ["version": "2.0"], "scenes": [["nodes": [0]]],
            "nodes": [["mesh": 0]],
            "meshes": [["primitives": [["attributes": ["POSITION": 0, "TEXCOORD_0": 1], "material": 0]]]],
            "images": [["uri": "base%20colour.png"]],
            "textures": [["source": 0]],
            "materials": [["name": "skin", "pbrMetallicRoughness": ["baseColorTexture": ["index": 0]]]],
            "buffers": [["byteLength": bin.data.count]],
            "bufferViews": [pos, uv],
            "accessors": [["bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"],
                          ["bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"]],
        ]
        let url = dir.appendingPathComponent("thing.glb")
        try Self.pack(json: json, bin: bin.data).write(to: url)
        let model = try StructureModel(contentsOf: url)
        XCTAssertEqual(model.images.first?.data, Data(Self.pngBytes))
        XCTAssertEqual(model.images.first?.mimeType, "image/png", "from the file's extension")
        XCTAssertTrue(model.mesh.vertices.allSatisfy { $0.material == .textured && $0.textureSet == 0 })
    }

    /// Models without textures load exactly as they did: no images, no sets, every vertex -1.
    func testFlatColourModelsAreUnchanged() throws {
        for name in ["pilot-shack", "floodlight-pole", "chocks-towbar"] {
            let model = try StructureModel.named(name)
            XCTAssertTrue(model.images.isEmpty, name)
            XCTAssertTrue(model.textureSets.isEmpty, name)
            XCTAssertTrue(model.mesh.vertices.allSatisfy { $0.textureSet == -1 && $0.material != .textured }, name)
        }
    }

    func testEngineWordsAndTextures() {
        // The engine's words, as before.
        XCTAssertEqual(StructureModel.engineMaterial(named: "paint_white"), .paint)
        XCTAssertEqual(StructureModel.engineMaterial(named: "lamp_orange"), .lamp)
        XCTAssertEqual(StructureModel.engineMaterial(named: "Concrete.002"), .concrete)
        // No engine word: up to the textures (and pbr names).
        XCTAssertNil(StructureModel.engineMaterial(named: "Material_0"))
        XCTAssertNil(StructureModel.engineMaterial(named: "pbr_brass"))
        XCTAssertEqual(StructureModel.material(named: "pbr_brass", textured: false), .textured)
        XCTAssertEqual(StructureModel.material(named: "Material_0", textured: true), .textured)
        XCTAssertEqual(StructureModel.material(named: "Material_0", textured: false), .paint)
        XCTAssertEqual(StructureModel.material(named: "steel_frame", textured: true), .steel)
    }
}
