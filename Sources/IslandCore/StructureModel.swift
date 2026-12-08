import Foundation
import simd

/// Models made in Blender (docs/models.md): a structure whose properties name a "model" is
/// drawn from Models/NAME.glb instead of being built in code like the hangar.
///
/// The .glb is read into a BuildingMesh in the structure's frame, so the renderer draws it,
/// shades it and traces sun rays against it like any other building:
///  * glTF's frame (x, y up, z) is Blender's (x, z, −y), and Blender's +X runs along the
///    structure's axis, its −Y (the model's front) towards +v: u = x, v = z, up = y.
///  * Each material's name says what the surface is (`material(named:)`); paint takes the
///    material's base colour.
///  * Nodes named COL_... are colliders: never drawn, their footprint fends the walker off.
///  * The patterns (block courses, rust streaks) are laid in metres by box projection, per
///    triangle, so models need no UVs.
///  * Spot lights (KHR_lights_punctual) are lamps (`lamps`), lit at night by Floodlights.
///  * Nodes named SUN_... (and everything under them) turn about their own origin, so their
///    front faces the equator whichever way the structure is turned: solar panels.
public struct StructureModel: Sendable {
    public var mesh: BuildingMesh
    /// The colliders: boxes in the structure's (u, v, up) frame. The walker stands on a low
    /// one and is walled off by a tall one; each is at least as tall as the drawn parts inside
    /// its footprint (a tank in its dike's box), so a box drawn short round something tall
    /// still fends the walker off it.
    public var boxes: [Collider]
    /// The colliders' footprints in the structure's (u, v) frame.
    public var colliders: [(lo: SIMD2<Double>, hi: SIMD2<Double>)] {
        boxes.map { (SIMD2($0.lo.x, $0.lo.y), SIMD2($0.hi.x, $0.hi.y)) }
    }

    public struct Collider: Sendable, Equatable {
        public var lo: SIMD3<Double>
        public var hi: SIMD3<Double>
        public var bottom: Double { lo.z }
        public var top: Double { hi.z }
    }
    /// The model's spot lights, in the structure's frame.
    public var lamps: [Lamp] = []
    /// Vertices under SUN_ nodes, and where each such node's origin stands (u, v).
    var sunParts: [(vertices: Range<Int>, pivot: SIMD2<Double>)] = []
    /// Every drawn node with a mesh, in the order read: its vertices, its origin (the joint a
    /// part of an articulated model turns about, like the walker's limbs) and the node it hangs
    /// from, by name.
    public var parts: [Part] = []

    /// A drawn node: `vertices` index `mesh.vertices` (one per triangle corner, so they are
    /// its triangles too), `pivot` is its origin in the structure's frame.
    public struct Part: Sendable, Equatable {
        public var name: String
        public var vertices: Range<Int>
        public var pivot: SIMD3<Double>
        public var parent: String?
    }

    /// A spot light: where it is and where it points (unit length) in the structure's frame
    /// (u, v, up), and its cone's half angles (radians): full inside `innerCone`, dark past
    /// `outerCone`.
    public struct Lamp: Sendable, Equatable {
        public var name: String
        public var position: SIMD3<Double>
        public var direction: SIMD3<Double>
        public var innerCone: Double
        public var outerCone: Double
    }

    public enum LoadError: Error, CustomStringConvertible {
        case notGLB
        case malformed(String)
        case missing(String)

        public var description: String {
            switch self {
            case .notGLB: return "not a binary glTF (.glb) file"
            case .malformed(let what): return "malformed glTF: \(what)"
            case .missing(let name): return "no model named \(name) in Models/"
            }
        }
    }

    /// The engine material a Blender material's name stands for: its first word (before an
    /// underscore or a dot), or paint when it names none.
    public static func material(named name: String) -> BuildingMaterial {
        let word = name.lowercased().split(whereSeparator: { $0 == "_" || $0 == "." || $0 == " " }).first.map(String.init)
        switch word {
        case "concrete": return .concrete
        case "block": return .block
        case "steel": return .steel
        case "galvanised", "galvanized": return .galvanised
        case "rubber": return .rubber
        case "solar": return .solar
        case "lamp": return .lamp
        default: return .paint
        }
    }

    // ---- Loading by name, once each ----

    private static let cache = ModelCache()

    /// Models/NAME.glb from IslandCore's resources, read once.
    public static func named(_ name: String) throws -> StructureModel {
        try cache.model(name) {
            guard let url = Bundle.module.url(forResource: name, withExtension: "glb", subdirectory: "Models")
                ?? Bundle.module.url(forResource: name, withExtension: "glb") else { throw LoadError.missing(name) }
            return try StructureModel(glb: Data(contentsOf: url))
        }
    }

    /// Another file modelled in Blender beside the models: Models/NAME.EXT from IslandCore's
    /// resources (the robot macaque's clips, robot-macaque-clips.json).
    public static func resource(_ name: String, withExtension ext: String) -> URL? {
        Bundle.module.url(forResource: name, withExtension: ext, subdirectory: "Models")
            ?? Bundle.module.url(forResource: name, withExtension: ext)
    }

    /// The model a structure names in its "model" property, or nil when it names none, its
    /// SUN_ parts turned for the structure's heading.
    public init?(_ s: Structure) throws {
        guard let name = s.properties["model"] else { return nil }
        self = try StructureModel.named(name).turned(for: s)
    }

    /// This model with its SUN_ parts turned so their front (+v, Blender's −Y) faces the
    /// equator when it stands as `s`: south on a northern island.
    public func turned(for s: Structure) -> StructureModel {
        guard !sunParts.isEmpty else { return self }
        // The front's compass bearing is the heading + 90°; turn it clockwise onto 180° (or 0°).
        let target = SunPath.latitude >= 0 ? 180.0 : 0.0
        let theta = (target - s.heading - 90) * Double.pi / 180
        let c = cos(theta), sn = sin(theta)
        // (u, v) is +u at bearing 0 and +v at 90° clockwise, so a clockwise turn is the usual
        // rotation matrix in these coordinates.
        func turn(_ d: SIMD2<Double>) -> SIMD2<Double> { SIMD2(d.x * c - d.y * sn, d.x * sn + d.y * c) }
        var out = self
        for part in sunParts {
            for k in part.vertices {
                var v = out.mesh.vertices[k]
                let q = turn(SIMD2(Double(v.position.x), Double(v.position.y)) - part.pivot) + part.pivot
                v.position = SIMD3(Float(q.x), Float(q.y), v.position.z)
                let n = turn(SIMD2(Double(v.normal.x), Double(v.normal.y)))
                v.normal = SIMD3(Float(n.x), Float(n.y), v.normal.z)
                out.mesh.vertices[k] = v
            }
            // Patterns again, on the planes the turned triangles now face.
            for t in stride(from: part.vertices.lowerBound, to: part.vertices.upperBound, by: 3) {
                let p = (0..<3).map { SIMD3<Double>(out.mesh.vertices[t + $0].position) }
                let face = simd_cross(p[2] - p[0], p[1] - p[0])
                guard simd_length(face) > 1e-12 else { continue }
                for k in 0..<3 {
                    out.mesh.vertices[t + k].uv = SIMD2<Float>(Self.project(p[k], simd_normalize(face)))
                }
            }
        }
        return out
    }

    /// Wall lines round each collider's footprint, for the walker.
    public func walls() -> [BuildingWall] {
        colliders.flatMap { box -> [BuildingWall] in
            let a = box.lo, c = box.hi, b = SIMD2(c.x, a.y), d = SIMD2(a.x, c.y)
            return [(a, b), (b, c), (c, d), (d, a)].map { BuildingWall(a: $0.0, b: $0.1, halfThickness: 0.05) }
        }
    }

    // ---- Reading a .glb ----

    public init(glb data: Data) throws {
        let (json, bin) = try Self.chunks(data)
        let doc: GLTF
        do { doc = try JSONDecoder().decode(GLTF.self, from: json) } catch { throw LoadError.malformed("\(error)") }
        mesh = BuildingMesh()
        boxes = []

        func accessor(_ index: Int) throws -> (GLTF.Accessor, Data, Int) {
            guard let acc = doc.accessors?[safe: index], let viewIndex = acc.bufferView,
                  let view = doc.bufferViews?[safe: viewIndex], view.buffer == 0 else {
                throw LoadError.malformed("accessor \(index)")
            }
            let start = (view.byteOffset ?? 0) + (acc.byteOffset ?? 0)
            guard start >= 0, start <= bin.count else { throw LoadError.malformed("accessor \(index) out of range") }
            return (acc, bin, start + bin.startIndex)
        }
        func vec3s(_ index: Int) throws -> [SIMD3<Float>] {
            let (acc, bytes, start) = try accessor(index)
            guard acc.componentType == 5126, acc.type == "VEC3" else { throw LoadError.malformed("accessor \(index) isn't float VEC3") }
            let stride = doc.bufferViews?[acc.bufferView!].byteStride ?? 12
            guard start - bytes.startIndex + stride * (acc.count - 1) + 12 <= bytes.count else {
                throw LoadError.malformed("accessor \(index) out of range")
            }
            return (0..<acc.count).map { k in
                let o = start + k * stride
                return SIMD3(bytes.float(at: o), bytes.float(at: o + 4), bytes.float(at: o + 8))
            }
        }
        func indexList(_ index: Int?, vertexCount: Int) throws -> [Int] {
            guard let index else { return Array(0..<vertexCount) }
            let (acc, bytes, start) = try accessor(index)
            let size: Int
            switch acc.componentType {
            case 5121: size = 1
            case 5123: size = 2
            case 5125: size = 4
            default: throw LoadError.malformed("index type \(acc.componentType)")
            }
            guard start - bytes.startIndex + size * acc.count <= bytes.count else {
                throw LoadError.malformed("indices out of range")
            }
            return try (0..<acc.count).map { k in
                let o = start + k * size
                let i: Int
                switch size {
                case 1: i = Int(bytes[o])
                case 2: i = Int(bytes.uint16(at: o))
                default: i = Int(bytes.uint32(at: o))
                }
                guard i < vertexCount else { throw LoadError.malformed("index \(i) past \(vertexCount) vertices") }
                return i
            }
        }

        // Every node under the scene's roots, with its transform from the model's root and the
        // origin of the SUN_ node it's under (if any).
        var stack: [(Int, simd_double4x4, SIMD2<Double>?, String?)] = (doc.scenes?[safe: doc.scene ?? 0]?.nodes ?? [])
            .map { ($0, matrix_identity_double4x4, nil, nil) }
        var visited = Set<Int>()
        while let (n, parent, sunPivot, parentName) = stack.popLast() {
            guard let node = doc.nodes?[safe: n], visited.insert(n).inserted else { continue }
            let transform = parent * node.transform
            var pivot = sunPivot
            if pivot == nil, (node.name ?? "").hasPrefix("SUN_") {
                let o = Self.toStructure(SIMD3(transform.columns.3.x, transform.columns.3.y, transform.columns.3.z))
                pivot = SIMD2(o.x, o.y)
            }
            for c in node.children ?? [] { stack.append((c, transform, pivot, node.name)) }
            if let index = node.extensions?.KHR_lights_punctual?.light,
               let light = doc.extensions?.KHR_lights_punctual?.lights[safe: index], light.type == "spot" {
                let o = transform * SIMD4(0, 0, 0, 1)
                let d = simd_normalize(Self.upperLeft(transform) * SIMD3(0, 0, -1))
                lamps.append(Lamp(name: light.name ?? node.name ?? "lamp",
                                  position: Self.toStructure(SIMD3(o.x, o.y, o.z)), direction: Self.toStructure(d),
                                  innerCone: light.spot?.innerConeAngle ?? 0,
                                  outerCone: light.spot?.outerConeAngle ?? Double.pi / 4))
            }
            guard let meshIndex = node.mesh, let gmesh = doc.meshes?[safe: meshIndex] else { continue }
            let firstVertex = mesh.vertices.count
            let collider = (node.name ?? "").hasPrefix("COL_")
            defer {
                if let pivot, mesh.vertices.count > firstVertex { sunParts.append((firstVertex..<mesh.vertices.count, pivot)) }
                if !collider, mesh.vertices.count > firstVertex {
                    let o = transform * SIMD4(0, 0, 0, 1)
                    parts.append(Part(name: node.name ?? "part \(n)", vertices: firstVertex..<mesh.vertices.count,
                                      pivot: Self.toStructure(SIMD3(o.x, o.y, o.z)), parent: parentName))
                }
            }
            let normalMatrix = simd_transpose(simd_inverse(Self.upperLeft(transform)))
            var lo = SIMD3(Double.infinity, .infinity, .infinity), hi = -lo
            for prim in gmesh.primitives {
                guard (prim.mode ?? 4) == 4 else { continue }   // triangles only
                guard let pi = prim.attributes["POSITION"] else { throw LoadError.malformed("primitive without positions") }
                let positions = try vec3s(pi).map { p -> SIMD3<Double> in
                    let q = transform * SIMD4(Double(p.x), Double(p.y), Double(p.z), 1)
                    return Self.toStructure(SIMD3(q.x, q.y, q.z))
                }
                if collider {
                    for p in positions {
                        lo = pointwiseMin(lo, p)
                        hi = pointwiseMax(hi, p)
                    }
                    continue
                }
                let normals = try prim.attributes["NORMAL"].map { try vec3s($0) }.map { ns in
                    ns.map { n -> SIMD3<Double> in
                        Self.toStructure(simd_normalize(normalMatrix * SIMD3(Double(n.x), Double(n.y), Double(n.z))))
                    }
                }
                let indices = try indexList(prim.indices, vertexCount: positions.count)
                let mat = prim.material.flatMap { doc.materials?[safe: $0] }
                let material = Self.material(named: mat?.name ?? "")
                let base = mat?.pbrMetallicRoughness?.baseColorFactor ?? [1, 1, 1, 1]
                let colour = SIMD3(Float(base[safe: 0] ?? 1), Float(base[safe: 1] ?? 1), Float(base[safe: 2] ?? 1))
                for t in stride(from: 0, to: indices.count - 2, by: 3) {
                    let tri = [indices[t], indices[t + 1], indices[t + 2]]
                    let p = tri.map { positions[$0] }
                    // (u, v, up) is left-handed (+v is to the right of +u), so the cross
                    // product of a counter-clockwise triangle points away from its front.
                    let face = simd_cross(p[2] - p[0], p[1] - p[0])
                    guard simd_length(face) > 1e-12 else { continue }
                    let faceNormal = simd_normalize(face)
                    let first = UInt32(mesh.vertices.count)
                    for (k, i) in tri.enumerated() {
                        let n = normals?[i] ?? faceNormal
                        mesh.vertices.append(.init(position: SIMD3<Float>(p[k]), normal: SIMD3<Float>(simd_normalize(n)),
                                                   uv: SIMD2<Float>(Self.project(p[k], faceNormal)),
                                                   material: material, colour: colour))
                    }
                    mesh.indices += [first, first + 1, first + 2]
                }
            }
            if collider, lo.x <= hi.x { boxes.append(Collider(lo: lo, hi: hi)) }
        }
        // Each collider as tall as the drawn parts standing in its footprint.
        for k in boxes.indices {
            let b = boxes[k]
            for v in mesh.vertices {
                let p = SIMD3<Double>(v.position)
                if p.x > b.lo.x + 1e-6, p.x < b.hi.x - 1e-6, p.y > b.lo.y + 1e-6, p.y < b.hi.y - 1e-6, p.z > boxes[k].hi.z {
                    boxes[k].hi.z = p.z
                }
            }
        }
    }

    /// glTF (x, y up, z) → structure (u, v, up).
    static func toStructure(_ p: SIMD3<Double>) -> SIMD3<Double> { SIMD3(p.x, p.z, p.y) }

    /// A point's pattern coordinates (m) on the plane its triangle mostly faces: (u, v) on
    /// floors and roofs, (along the wall, up) on walls.
    static func project(_ p: SIMD3<Double>, _ n: SIMD3<Double>) -> SIMD2<Double> {
        let a = abs(n)
        if a.z >= a.x && a.z >= a.y { return SIMD2(p.x, p.y) }
        if a.x >= a.y { return SIMD2(p.y, p.z) }
        return SIMD2(p.x, p.z)
    }

    static func upperLeft(_ m: simd_double4x4) -> simd_double3x3 {
        simd_double3x3(SIMD3(m.columns.0.x, m.columns.0.y, m.columns.0.z),
                       SIMD3(m.columns.1.x, m.columns.1.y, m.columns.1.z),
                       SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z))
    }

    /// The JSON and binary chunks of a .glb.
    static func chunks(_ data: Data) throws -> (json: Data, bin: Data) {
        guard data.count >= 20, data.uint32(at: data.startIndex) == 0x4654_6C67,
              data.uint32(at: data.startIndex + 4) == 2 else { throw LoadError.notGLB }
        var offset = data.startIndex + 12
        var json: Data?, bin = Data()
        while offset + 8 <= data.endIndex {
            let length = Int(data.uint32(at: offset)), type = data.uint32(at: offset + 4)
            let body = offset + 8
            guard body + length <= data.endIndex else { throw LoadError.malformed("chunk past the end") }
            if type == 0x4E4F_534A { json = data.subdata(in: body..<(body + length)) }
            if type == 0x004E_4942 { bin = data.subdata(in: body..<(body + length)) }
            offset = body + length
        }
        guard let json else { throw LoadError.malformed("no JSON chunk") }
        return (json, bin)
    }
}

/// The parts of glTF 2.0 the loader reads.
struct GLTF: Decodable {
    struct Scene: Decodable { var nodes: [Int]? }
    struct Node: Decodable {
        var name: String?
        var mesh: Int?
        var children: [Int]?
        var matrix: [Double]?
        var extensions: NodeExtensions?
        var translation: [Double]?
        var rotation: [Double]?
        var scale: [Double]?

        var transform: simd_double4x4 {
            if let m = matrix, m.count == 16 {
                return simd_double4x4(SIMD4(m[0], m[1], m[2], m[3]), SIMD4(m[4], m[5], m[6], m[7]),
                                      SIMD4(m[8], m[9], m[10], m[11]), SIMD4(m[12], m[13], m[14], m[15]))
            }
            let t = translation ?? [0, 0, 0], r = rotation ?? [0, 0, 0, 1], s = scale ?? [1, 1, 1]
            let q = simd_quatd(ix: r[0], iy: r[1], iz: r[2], r: r[3])
            let rot = simd_double3x3(q)
            return simd_double4x4(SIMD4(rot.columns.0 * s[0], 0), SIMD4(rot.columns.1 * s[1], 0),
                                  SIMD4(rot.columns.2 * s[2], 0), SIMD4(t[0], t[1], t[2], 1))
        }
    }
    struct NodeExtensions: Decodable {
        struct LightRef: Decodable { var light: Int }
        var KHR_lights_punctual: LightRef?
    }
    struct Light: Decodable {
        struct Spot: Decodable { var innerConeAngle: Double?; var outerConeAngle: Double? }
        var type: String
        var name: String?
        var spot: Spot?
    }
    struct Extensions: Decodable {
        struct Lights: Decodable { var lights: [Light] }
        var KHR_lights_punctual: Lights?
    }
    struct Mesh: Decodable { var primitives: [Primitive] }
    struct Primitive: Decodable {
        var attributes: [String: Int]
        var indices: Int?
        var material: Int?
        var mode: Int?
    }
    struct Material: Decodable {
        struct PBR: Decodable { var baseColorFactor: [Double]? }
        var name: String?
        var pbrMetallicRoughness: PBR?
    }
    struct Accessor: Decodable {
        var bufferView: Int?
        var byteOffset: Int?
        var componentType: Int
        var count: Int
        var type: String
    }
    struct BufferView: Decodable {
        var buffer: Int
        var byteOffset: Int?
        var byteLength: Int
        var byteStride: Int?
    }
    var scene: Int?
    var extensions: Extensions?
    var scenes: [Scene]?
    var nodes: [Node]?
    var meshes: [Mesh]?
    var materials: [Material]?
    var accessors: [Accessor]?
    var bufferViews: [BufferView]?
}

/// Models read once each, shared between threads.
final class ModelCache: @unchecked Sendable {
    private var models: [String: StructureModel] = [:]
    private let lock = NSLock()

    func model(_ name: String, load: () throws -> StructureModel) throws -> StructureModel {
        lock.lock()
        defer { lock.unlock() }
        if let m = models[name] { return m }
        let m = try load()
        models[name] = m
        return m
    }
}

extension Array {
    subscript(safe i: Int) -> Element? { indices.contains(i) ? self[i] : nil }
}

extension Data {
    func uint32(at o: Int) -> UInt32 {
        UInt32(self[o]) | UInt32(self[o + 1]) << 8 | UInt32(self[o + 2]) << 16 | UInt32(self[o + 3]) << 24
    }
    func uint16(at o: Int) -> UInt16 { UInt16(self[o]) | UInt16(self[o + 1]) << 8 }
    func float(at o: Int) -> Float { Float(bitPattern: uint32(at: o)) }
}
