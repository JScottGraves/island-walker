import Foundation

/// A small textured .glb for the loader's and the engine's tests (shared by IslandCoreTests and,
/// through a link, EngineTests).
enum TexturedGLB {
    /// Little-endian builder for a .glb's binary chunk.
    struct Bin {
        var data = Data()
        mutating func floats(_ v: [Float]) { for f in v { var x = f; data.append(Data(bytes: &x, count: 4)) } }
        mutating func u16(_ v: [UInt16]) { for i in v { var x = i; data.append(Data(bytes: &x, count: 2)) } }
        mutating func bytes(_ v: [UInt8]) { data.append(contentsOf: v) }
        mutating func align() { while data.count % 4 != 0 { data.append(0) } }
        /// Appends `body` and returns its bufferView entry.
        mutating func view(_ body: (inout Bin) -> Void, stride: Int? = nil) -> [String: Any] {
            align()
            let start = data.count
            body(&self)
            var v: [String: Any] = ["buffer": 0, "byteOffset": start, "byteLength": data.count - start]
            if let stride { v["byteStride"] = stride }
            return v
        }
    }

    static func pack(json: [String: Any], bin: Data) -> Data {
        var text = try! JSONSerialization.data(withJSONObject: json)
        while text.count % 4 != 0 { text.append(0x20) }
        var bin = bin
        while bin.count % 4 != 0 { bin.append(0) }
        var out = Data()
        func word(_ w: UInt32) { var x = w; out.append(Data(bytes: &x, count: 4)) }
        word(0x4654_6C67); word(2); word(UInt32(12 + 8 + text.count + 8 + bin.count))
        word(UInt32(text.count)); word(0x4E4F_534A); out.append(text)
        word(UInt32(bin.count)); word(0x004E_4942); out.append(bin)
        return out
    }

    /// Stand-ins for encoded images: the loader keeps the bytes as they are (the engine decodes them).
    static let pngBytes: [UInt8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3, 4]
    static let jpegBytes: [UInt8] = [0xFF, 0xD8, 0xFF, 0xE0, 9, 8, 7]

    /// Four primitives, one triangle each, on one node:
    ///  0. "Material_0": every map (base colour from a bufferView PNG, normal from a data: URI,
    ///     metal-rough, occlusion, emissive with KHR_materials_emissive_strength), MASK, double
    ///     sided, float UVs with KHR_texture_transform on the base colour.
    ///  1. "paint_red": a base colour texture, but an engine word: stays paint.
    ///  2. "pbr_steel": no texture, named pbr: a textured material of factors alone.
    ///  3. "Material.001": no texture, no engine word: paint, as before. UVs as normalized u16.
    static func make() -> Data {
        var bin = Bin()
        var views: [[String: Any]] = []
        var accessors: [[String: Any]] = []
        func accessor(_ view: [String: Any], type: String, component: Int, count: Int, normalized: Bool = false) -> Int {
            views.append(view)
            var a: [String: Any] = ["bufferView": views.count - 1, "componentType": component, "count": count, "type": type]
            if normalized { a["normalized"] = true }
            accessors.append(a)
            return accessors.count - 1
        }
        let pos = accessor(bin.view { $0.floats([0, 0, 0, 1, 0, 0, 0, 0, -1]) }, type: "VEC3", component: 5126, count: 3)
        let nrm = accessor(bin.view { $0.floats([0, 1, 0, 0, 1, 0, 0, 1, 0]) }, type: "VEC3", component: 5126, count: 3)
        let uvF = accessor(bin.view { $0.floats([0, 0, 1, 0, 0, 1]) }, type: "VEC2", component: 5126, count: 3)
        let uvS = accessor(bin.view { $0.u16([0, 0, 65535, 0, 0, 32768]) }, type: "VEC2", component: 5123, count: 3,
                           normalized: true)
        let idx = accessor(bin.view { $0.u16([0, 1, 2]) }, type: "SCALAR", component: 5123, count: 3)
        bin.align()
        let imageStart = bin.data.count
        bin.bytes(pngBytes)
        views.append(["buffer": 0, "byteOffset": imageStart, "byteLength": pngBytes.count])
        let imageView = views.count - 1
        let dataURI = "data:image/jpeg;base64," + Data(jpegBytes).base64EncodedString()
        func prim(_ material: Int, uv: Int) -> [String: Any] {
            ["attributes": ["POSITION": pos, "NORMAL": nrm, "TEXCOORD_0": uv], "indices": idx, "material": material]
        }
        let json: [String: Any] = [
            "asset": ["version": "2.0"],
            "scene": 0,
            "scenes": [["nodes": [0]]],
            "nodes": [["name": "thing", "mesh": 0]],
            "meshes": [["primitives": [prim(0, uv: uvF), prim(1, uv: uvF), prim(2, uv: uvF), prim(3, uv: uvS)]]],
            "images": [["bufferView": imageView, "mimeType": "image/png"], ["uri": dataURI]],
            "samplers": [["magFilter": 9729, "minFilter": 9987]],
            "textures": [["source": 0, "sampler": 0], ["source": 1]],
            "materials": [
                ["name": "Material_0",
                 "pbrMetallicRoughness": [
                    "baseColorFactor": [0.5, 0.25, 1, 1],
                    "baseColorTexture": ["index": 0, "extensions": ["KHR_texture_transform": [
                        "offset": [0.5, 0.25], "scale": [2, 4]]]],
                    "metallicFactor": 0.75, "roughnessFactor": 0.5,
                    "metallicRoughnessTexture": ["index": 1]],
                 "normalTexture": ["index": 1, "scale": 0.8],
                 "occlusionTexture": ["index": 0, "strength": 0.6],
                 "emissiveTexture": ["index": 1],
                 "emissiveFactor": [1, 0.5, 0.25],
                 "extensions": ["KHR_materials_emissive_strength": ["emissiveStrength": 4]],
                 "alphaMode": "MASK", "alphaCutoff": 0.3, "doubleSided": true,
                 "extras": ["reliefDepth": 0.025, "note": "relief in the metal-rough map's red"]],
                ["name": "paint_red", "pbrMetallicRoughness": ["baseColorFactor": [0.6, 0.05, 0.04, 1],
                                                              "baseColorTexture": ["index": 0]]],
                ["name": "pbr_steel", "pbrMetallicRoughness": ["baseColorFactor": [0.3, 0.3, 0.3, 1],
                                                              "metallicFactor": 1, "roughnessFactor": 0.35],
                 "extras": ["reliefDepth": 0.02]],
                ["name": "Material.001", "pbrMetallicRoughness": ["baseColorFactor": [0.2, 0.4, 0.6, 1]]],
            ],
            "buffers": [["byteLength": bin.data.count]],
            "bufferViews": views,
            "accessors": accessors,
        ]
        return pack(json: json, bin: bin.data)
    }
}
