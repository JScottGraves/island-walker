import Foundation
import simd

/// Models made in Blender (docs/models.md): a structure whose properties name a "model" is
/// drawn from Models/NAME.glb instead of being built in code like the hangar.
///
/// The .glb is read into a BuildingMesh in the structure's frame, so the renderer draws it,
/// shades it and traces sun rays against it like any other building:
///  * glTF's frame (x, y up, z) is Blender's (x, z, −y), and Blender's +X runs along the
///    structure's axis, its −Y (the model's front) towards +v: u = x, v = z, up = y.
///  * Each material's name says what the surface is (`material(named:textured:)`); paint
///    takes the material's base colour. A material that names no engine material but has
///    textures (or is named pbr_...) is `textured`: drawn from its own glTF PBR maps and
///    factors (`textureSets`, `images`), like a Meshy export or any other glTF model.
///  * Nodes named COL_... are colliders: never drawn, their footprint fends the walker off.
///    Buildings to walk through name theirs by what they are instead (`Collider.Kind`):
///    FLOOR_... (a slab stood on, upper floors over lower ones), WALL_... (fends the walker
///    off at any height, never climbed) and RAMP_... (a sloped walk, a flight of stairs).
///    These keep the box they are modelled as; only COL_ boxes grow to what stands in them.
///  * A material named ..._untraced is drawn but its triangles aren't traced against (sun and
///    lamp shadows): an inside skin the outside already shades.
///  * The engine materials' patterns (block courses, rust streaks) are laid in metres by box
///    projection, per triangle, so they need no UVs; textured ones use the model's own.
///  * Spot lights (KHR_lights_punctual) are lamps (`lamps`), lit at night by Floodlights; so are
///    point lights named LAMP_... (bare bulbs). Other point lights (a modeller's fill) aren't.
///  * Nodes named SUN_... (and everything under them) turn about their own origin, so their
///    front faces the equator whichever way the structure is turned: solar panels.
///  * Nodes named DOOR_... are hinged doors (`doors`): one mesh each (leaf, handle and all),
///    its origin on the hinge line, modelled shut. Custom properties (glTF extras) "swing"
///    [from, to] give how far it turns each way (degrees, counter-clockwise seen from above
///    in Blender; ±90 if not given) and "open" where it stands when the island loads.
///  * Boxes named ROOM_... and PORTAL_... are a building's rooms and the openings between them
///    (`plan`, RoomPlan): never drawn, they say what can be seen from where.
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
        /// The highest of its top (a ramp's top end).
        public var top: Double { hi.z }
        public var kind: Kind = .solid
        /// A ramp's slope: rise per metre along u and along v (one of them zero: it climbs
        /// along one of the structure's axes). Zero for the rest.
        public var rise = SIMD2<Double>(0, 0)

        public init(lo: SIMD3<Double>, hi: SIMD3<Double>, kind: Kind = .solid, rise: SIMD2<Double> = .zero) {
            self.lo = lo
            self.hi = hi
            self.kind = kind
            self.rise = rise
        }

        /// What a collider is, from its node's name.
        public enum Kind: String, Sendable, Equatable {
            /// COL_: a prop's or a hut's box, as tall as what's drawn in it; stood on when low
            /// (a crate, a roof), climbed when it can be, a wall when tall.
            case solid
            /// FLOOR_: a slab stood on (a storey's floor, a landing); its underside clears
            /// the floor below.
            case floor
            /// WALL_: fends the walker off whatever its height, and is never climbed (a room's
            /// walls, a railing, a parapet).
            case wall
            /// RAMP_: a solid wedge whose top slopes up along one axis (`rise`): walked up
            /// like the ground (a flight of stairs is a ramp along its nosings).
            case ramp

            /// The kind a node's name gives, or nil when it isn't a collider.
            public init?(node name: String) {
                if name.hasPrefix("COL_") { self = .solid }
                else if name.hasPrefix("FLOOR_") { self = .floor }
                else if name.hasPrefix("WALL_") { self = .wall }
                else if name.hasPrefix("RAMP_") { self = .ramp }
                else { return nil }
            }
        }

        /// The top's height at (u, v) in the structure's frame: flat but for a ramp, which
        /// rises from its low end to `top` at its high end.
        public func surface(_ u: Double, _ v: Double) -> Double {
            guard rise != .zero else { return hi.z }
            let q = SIMD2(Swift.min(Swift.max(u, lo.x), hi.x), Swift.min(Swift.max(v, lo.y), hi.y))
            let high = SIMD2(rise.x > 0 ? hi.x : lo.x, rise.y > 0 ? hi.y : lo.y)
            return hi.z - (abs(rise.x) * abs(high.x - q.x) + abs(rise.y) * abs(high.y - q.y))
        }
    }
    /// The model's spot lights, in the structure's frame.
    public var lamps: [Lamp] = []
    /// The hinged doors (DOOR_ nodes), in the order read.
    public var doors: [Door] = []
    /// The building's rooms and openings (ROOM_ and PORTAL_ nodes); nil without rooms.
    public var plan: RoomPlan?
    /// Vertices under SUN_ nodes, and where each such node's origin stands (u, v).
    var sunParts: [(vertices: Range<Int>, pivot: SIMD2<Double>)] = []
    /// Every drawn node with a mesh, in the order read: its vertices, its origin (the joint a
    /// part of an articulated model turns about, like the walker's limbs) and the node it hangs
    /// from, by name.
    public var parts: [Part] = []
    /// Every node with nothing drawn or lit (an empty), the same way: a joint of an articulated
    /// model that carries no part of its own.
    public var joints: [Part] = []
    /// The images the model's textures use, as encoded in it (PNG, JPEG…): the engine decodes
    /// them (ModelTextures).
    public var images: [ModelImage] = []
    /// The `textured` materials' maps and factors; a vertex's `textureSet` indexes them.
    public var textureSets: [TextureSet] = []

    /// An image a texture reads: its encoded bytes and their MIME type (nil when the model
    /// doesn't say and the bytes don't tell).
    public struct ModelImage: Sendable, Equatable {
        public var data: Data
        public var mimeType: String?
        public init(data: Data, mimeType: String?) {
            self.data = data
            self.mimeType = mimeType
        }
    }

    /// A glTF metallic-roughness material: its factors and the images its maps come from
    /// (indices into `images`; nil without that map). Maps are read at the vertex's
    /// `texcoord` (the base colour's texture coordinates and transform stand for all of them).
    public struct TextureSet: Sendable, Equatable {
        public var name: String
        public var baseColorFactor = SIMD4<Float>(1, 1, 1, 1)
        public var baseColor: Int?
        public var metallicFactor: Float = 1
        public var roughnessFactor: Float = 1
        /// Roughness in green, metalness in blue (glTF's packing).
        public var metallicRoughness: Int?
        /// Tangent space, +Y up (OpenGL's convention, glTF's).
        public var normal: Int?
        public var normalScale: Float = 1
        /// Red.
        public var occlusion: Int?
        public var occlusionStrength: Float = 1
        public var emissive: Int?
        /// The emissive factor times KHR_materials_emissive_strength.
        public var emissiveFactor = SIMD3<Float>(0, 0, 0)
        /// MASK's cutoff (alpha below it isn't drawn); nil when opaque. BLEND is drawn opaque.
        public var alphaCutoff: Float?
        public var doubleSided = false
        /// How deep the relief goes (m), from the material's glTF extras (reliefDepth): its
        /// height is the metal-rough map's red (1 = outermost), drawn with parallax up close.
        /// nil: no relief (glTF leaves the red unused).
        public var reliefDepth: Float?

        public init(name: String) { self.name = name }

        /// Every image a map of this set reads.
        public var maps: [Int] { [baseColor, metallicRoughness, normal, occlusion, emissive].compactMap { $0 } }
    }

    /// A drawn node: `vertices` index `mesh.vertices` (one per triangle corner, so they are
    /// its triangles too), `pivot` is its origin in the structure's frame.
    public struct Part: Sendable, Equatable {
        public var name: String
        public var vertices: Range<Int>
        public var pivot: SIMD3<Double>
        public var parent: String?
    }

    /// A hinged door: its triangles (`vertices` index `mesh.vertices`, modelled shut), its hinge
    /// (a vertical line through (u, v)), how far it swings each way and where it stands at
    /// first (radians, counter-clockwise seen from above).
    public struct Door: Sendable, Equatable {
        public var name: String
        public var vertices: Range<Int>
        public var hinge: SIMD2<Double>
        public var swing: ClosedRange<Double>
        public var open: Double
    }

    /// Whether mesh vertex `i` belongs to a door (drawn and traced where it swings to, so
    /// left out of what stands still: the indoor light's bake).
    public func isDoor(vertex i: Int) -> Bool { doors.contains { $0.vertices.contains(i) } }

    /// Its inside, for a building with floors stood on (FLOOR_): over their footprints, from
    /// the lowest one's underside to 3 m over the top one (its frame); nil without floors.
    public var inside: (lo: SIMD3<Double>, hi: SIMD3<Double>)? {
        let floors = boxes.filter { $0.kind == .floor }
        guard !floors.isEmpty else { return nil }
        let lo = floors.map(\.lo).reduce(SIMD3(repeating: Double.infinity)) { pointwiseMin($0, $1) }
        let hi = floors.map(\.hi).reduce(SIMD3(repeating: -Double.infinity)) { pointwiseMax($0, $1) }
        return (lo, hi + SIMD3(0, 0, 3))
    }

    /// The lamps inside it (`inside`): its bulbs, lit with its rooms (IndoorLight). A lamp
    /// outside, like the light over the pilot shack's door, is one of the island's floodlights
    /// whether the building has an inside or not.
    public var bulbs: [Lamp] { lamps.filter(isBulb) }

    public func isBulb(_ lamp: Lamp) -> Bool {
        guard let (lo, hi) = inside else { return false }
        return all(lamp.position .>= lo) && all(lamp.position .<= hi)
    }

    /// The mesh without its doors (the bake sees the doorways open).
    public var meshWithoutDoors: BuildingMesh {
        guard !doors.isEmpty else { return mesh }
        var m = mesh
        m.indices = []
        for t in stride(from: 0, to: mesh.indices.count - 2, by: 3) where !isDoor(vertex: Int(mesh.indices[t])) {
            m.indices += mesh.indices[t..<(t + 3)]
        }
        return m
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
        engineMaterial(named: name) ?? .paint
    }

    /// What a material is drawn as: the engine material its name starts with, as always;
    /// without one, `textured` when it has textures or is named pbr_..., else paint in its
    /// base colour (as before textures were read).
    public static func material(named name: String, textured: Bool) -> BuildingMaterial {
        if let engine = engineMaterial(named: name) { return engine }
        return textured || firstWord(name) == "pbr" ? .textured : .paint
    }

    /// The engine material a name's first word stands for, or nil when it isn't one.
    public static func engineMaterial(named name: String) -> BuildingMaterial? {
        switch firstWord(name) {
        case "concrete": return .concrete
        case "block": return .block
        case "steel": return .steel
        case "galvanised", "galvanized": return .galvanised
        case "rubber": return .rubber
        case "paint": return .paint
        case "solar": return .solar
        case "lamp": return .lamp
        default: return nil
        }
    }

    /// Whether a material's triangles go into the rays' triangles: not when its name ends in
    /// `_untraced` (before Blender's `.001` numbering).
    public static func traced(named name: String) -> Bool {
        var n = name.lowercased()
        if let dot = n.lastIndex(of: "."), n[n.index(after: dot)...].allSatisfy(\.isNumber) { n = String(n[..<dot]) }
        return !n.hasSuffix("_untraced")
    }

    static func firstWord(_ name: String) -> String? {
        name.lowercased().split(whereSeparator: { $0 == "_" || $0 == "." || $0 == " " }).first.map(String.init)
    }

    // ---- Loading by name, once each ----

    private static let cache = ModelCache()

    /// Models/NAME.glb from IslandCore's resources, read once.
    public static func named(_ name: String) throws -> StructureModel {
        try cache.model(name) {
            guard let url = Bundle.module.url(forResource: name, withExtension: "glb", subdirectory: "Models")
                ?? Bundle.module.url(forResource: name, withExtension: "glb") else { throw LoadError.missing(name) }
            return try StructureModel(contentsOf: url)
        }
    }

    /// A model file: a .glb, or a .gltf with its buffers and images beside it (or in data:
    /// URIs). Images named by relative URIs are read from the file's folder.
    public init(contentsOf url: URL) throws {
        let data = try Data(contentsOf: url)
        let folder = url.deletingLastPathComponent()
        if url.pathExtension.lowercased() == "gltf" {
            try self.init(json: data, bin: nil, folder: folder)
        } else {
            try self.init(glb: data, folder: folder)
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

    /// A .glb's bytes; `folder`, where images and buffers named by relative URIs are.
    public init(glb data: Data, folder: URL? = nil) throws {
        let (json, bin) = try Self.chunks(data)
        try self.init(json: json, bin: bin, folder: folder)
    }

    /// glTF JSON; `bin` the .glb's binary chunk (buffer 0 when it has no URI).
    init(json: Data, bin: Data?, folder: URL?) throws {
        let doc: GLTF
        do { doc = try JSONDecoder().decode(GLTF.self, from: json) } catch { throw LoadError.malformed("\(error)") }
        mesh = BuildingMesh()
        boxes = []

        let buffers: [Data] = try (doc.buffers ?? []).enumerated().map { k, b in
            if let uri = b.uri { return try Self.resolve(uri, folder: folder).data }
            guard k == 0, let bin else { throw LoadError.malformed("buffer \(k) has no data") }
            return bin
        }
        /// A buffer view's bytes (re-based to start at 0).
        func viewBytes(_ index: Int) throws -> Data {
            guard let view = doc.bufferViews?[safe: index], let buffer = buffers[safe: view.buffer] else {
                throw LoadError.malformed("buffer view \(index)")
            }
            let start = view.byteOffset ?? 0
            guard start >= 0, view.byteLength >= 0, start + view.byteLength <= buffer.count else {
                throw LoadError.malformed("buffer view \(index) out of range")
            }
            return buffer.subdata(in: (buffer.startIndex + start)..<(buffer.startIndex + start + view.byteLength))
        }
        func accessor(_ index: Int) throws -> (GLTF.Accessor, Data, Int) {
            guard let acc = doc.accessors?[safe: index], let viewIndex = acc.bufferView,
                  let view = doc.bufferViews?[safe: viewIndex], let buffer = buffers[safe: view.buffer] else {
                throw LoadError.malformed("accessor \(index)")
            }
            let start = (view.byteOffset ?? 0) + (acc.byteOffset ?? 0)
            guard start >= 0, start <= buffer.count else { throw LoadError.malformed("accessor \(index) out of range") }
            return (acc, buffer, start + buffer.startIndex)
        }
        func vec2s(_ index: Int) throws -> [SIMD2<Float>] {
            let (acc, bytes, start) = try accessor(index)
            guard acc.type == "VEC2" else { throw LoadError.malformed("accessor \(index) isn't VEC2") }
            let size: Int
            switch acc.componentType {
            case 5126: size = 4
            case 5123: size = 2
            case 5121: size = 1
            default: throw LoadError.malformed("texture coordinates of type \(acc.componentType)")
            }
            let stride = doc.bufferViews?[acc.bufferView!].byteStride ?? 2 * size
            guard acc.count == 0 || start - bytes.startIndex + stride * (acc.count - 1) + 2 * size <= bytes.count else {
                throw LoadError.malformed("accessor \(index) out of range")
            }
            return (0..<acc.count).map { k in
                let o = start + k * stride
                switch size {
                case 4: return SIMD2(bytes.float(at: o), bytes.float(at: o + 4))
                case 2: return SIMD2(Float(bytes.uint16(at: o)), Float(bytes.uint16(at: o + 2))) / 65535
                default: return SIMD2(Float(bytes[o]), Float(bytes[o + 1])) / 255
                }
            }
        }

        // Images and texture sets. Each texture names an image (a buffer view or a URI).
        for (k, image) in (doc.images ?? []).enumerated() {
            if let view = image.bufferView {
                let data = try viewBytes(view)
                images.append(ModelImage(data: data, mimeType: image.mimeType ?? Self.sniff(data)))
            } else if let uri = image.uri {
                let (data, mime) = try Self.resolve(uri, folder: folder)
                images.append(ModelImage(data: data, mimeType: image.mimeType ?? mime ?? Self.sniff(data)))
            } else {
                throw LoadError.malformed("image \(k) has no data")
            }
        }
        func imageOf(_ info: GLTF.TextureInfo?) -> Int? {
            guard let info, let texture = doc.textures?[safe: info.index] else { return nil }
            let source = texture.source ?? texture.extensions?.imageSource
            return source.flatMap { images.indices.contains($0) ? $0 : nil }
        }
        // glTF material → texture set (nil for engine and paint materials), and the base
        // colour's texture coordinate set and transform, which every map is read through.
        var setOf: [Int: Int] = [:]
        var uvSource: [Int: (set: Int, transform: simd_float3x3)] = [:]
        let gltfMaterials = doc.materials ?? []
        for (k, m) in gltfMaterials.enumerated() {
            let pbr = m.pbrMetallicRoughness
            let infos = [pbr?.baseColorTexture, pbr?.metallicRoughnessTexture, m.normalTexture?.info,
                         m.occlusionTexture?.info, m.emissiveTexture]
            let textured = infos.contains { imageOf($0) != nil }
            guard Self.material(named: m.name ?? "", textured: textured) == .textured else { continue }
            var set = TextureSet(name: m.name ?? "material \(k)")
            if let f = pbr?.baseColorFactor, f.count == 4 {
                set.baseColorFactor = SIMD4(Float(f[0]), Float(f[1]), Float(f[2]), Float(f[3]))
            }
            set.baseColor = imageOf(pbr?.baseColorTexture)
            set.metallicFactor = Float(pbr?.metallicFactor ?? 1)
            set.roughnessFactor = Float(pbr?.roughnessFactor ?? 1)
            set.metallicRoughness = imageOf(pbr?.metallicRoughnessTexture)
            set.normal = imageOf(m.normalTexture?.info)
            set.normalScale = Float(m.normalTexture?.scale ?? 1)
            set.occlusion = imageOf(m.occlusionTexture?.info)
            set.occlusionStrength = Float(m.occlusionTexture?.strength ?? 1)
            set.emissive = imageOf(m.emissiveTexture)
            if let e = m.emissiveFactor, e.count == 3 {
                let strength = Float(m.extensions?.KHR_materials_emissive_strength?.emissiveStrength ?? 1)
                set.emissiveFactor = SIMD3(Float(e[0]), Float(e[1]), Float(e[2])) * strength
            }
            if m.alphaMode == "MASK" { set.alphaCutoff = Float(m.alphaCutoff ?? 0.5) }
            set.doubleSided = m.doubleSided ?? false
            if let d = m.extras?.reliefDepth, d > 0, set.metallicRoughness != nil { set.reliefDepth = Float(d) }
            let lead = infos.first { imageOf($0) != nil } ?? nil
            uvSource[k] = (lead?.texCoordSet ?? 0, lead?.uvTransform ?? matrix_identity_float3x3)
            setOf[k] = textureSets.count
            textureSets.append(set)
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
        var rooms: [(name: String, boxes: [RoomPlan.Box])] = [], portals: [(name: String, box: RoomPlan.Box)] = []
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
               let light = doc.extensions?.KHR_lights_punctual?.lights[safe: index],
               light.type == "spot" || (light.type == "point" && (light.name ?? node.name ?? "").hasPrefix("LAMP_")) {
                let o = transform * SIMD4(0, 0, 0, 1)
                let d = simd_normalize(Self.upperLeft(transform) * SIMD3(0, 0, -1))
                // A point light (a bare bulb): every way, as a cone open all round (pointing
                // down), fading only in the last few degrees straight up.
                let point = light.type == "point"
                lamps.append(Lamp(name: light.name ?? node.name ?? "lamp",
                                  position: Self.toStructure(SIMD3(o.x, o.y, o.z)),
                                  direction: point ? SIMD3(0, 0, -1) : Self.toStructure(d),
                                  innerCone: point ? 0.95 * Double.pi : light.spot?.innerConeAngle ?? 0,
                                  outerCone: point ? Double.pi : light.spot?.outerConeAngle ?? Double.pi / 4))
            }
            if node.mesh == nil, node.extensions?.KHR_lights_punctual == nil, let name = node.name {
                let o = transform * SIMD4(0, 0, 0, 1)
                joints.append(Part(name: name, vertices: mesh.vertices.count..<mesh.vertices.count,
                                   pivot: Self.toStructure(SIMD3(o.x, o.y, o.z)), parent: parentName))
            }
            guard let meshIndex = node.mesh, let gmesh = doc.meshes?[safe: meshIndex] else { continue }
            if let name = node.name, name.hasPrefix("ROOM_") || name.hasPrefix("PORTAL_") {
                var points: [SIMD3<Double>] = []
                for prim in gmesh.primitives {
                    guard let pi = prim.attributes["POSITION"] else { throw LoadError.malformed("primitive without positions") }
                    points += try vec3s(pi).map { p in
                        let q = transform * SIMD4(Double(p.x), Double(p.y), Double(p.z), 1)
                        return Self.toStructure(SIMD3(q.x, q.y, q.z))
                    }
                }
                let box = RoomPlan.Box(around: points)
                if name.hasPrefix("PORTAL_") {
                    portals.append((String(name.dropFirst(7)), box))
                } else {
                    // ROOM_hall, ROOM_hall.001…: one room.
                    let room = String(name.dropFirst(5).prefix { $0 != "." })
                    if let k = rooms.firstIndex(where: { $0.name == room }) { rooms[k].boxes.append(box) } else { rooms.append((room, [box])) }
                }
                continue
            }
            let firstVertex = mesh.vertices.count
            let colliderKind = Collider.Kind(node: node.name ?? "")
            let collider = colliderKind != nil
            var colliderPoints: [SIMD3<Double>] = []
            defer {
                if let pivot, mesh.vertices.count > firstVertex { sunParts.append((firstVertex..<mesh.vertices.count, pivot)) }
                if (node.name ?? "").hasPrefix("DOOR_"), mesh.vertices.count > firstVertex {
                    let o = Self.toStructure(SIMD3(transform.columns.3.x, transform.columns.3.y, transform.columns.3.z))
                    let swing = node.extras?.swing.flatMap { $0.count == 2 ? $0 : nil } ?? [-90, 90]
                    let degrees = Double.pi / 180
                    doors.append(Door(name: node.name!, vertices: firstVertex..<mesh.vertices.count, hinge: SIMD2(o.x, o.y),
                                      swing: Swift.min(swing[0], swing[1]) * degrees...Swift.max(swing[0], swing[1]) * degrees,
                                      open: (node.extras?.open ?? 0) * degrees))
                }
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
                    colliderPoints += positions
                    continue
                }
                let normals = try prim.attributes["NORMAL"].map { try vec3s($0) }.map { ns in
                    ns.map { n -> SIMD3<Double> in
                        Self.toStructure(simd_normalize(normalMatrix * SIMD3(Double(n.x), Double(n.y), Double(n.z))))
                    }
                }
                let indices = try indexList(prim.indices, vertexCount: positions.count)
                let mat = prim.material.flatMap { doc.materials?[safe: $0] }
                let textureSet = prim.material.flatMap { setOf[$0] } ?? -1
                let surfaceLayer = textureSet >= 0 ? nil : KitSurfaces.layer(named: mat?.name ?? "")
                let material: BuildingMaterial = textureSet >= 0 ? .textured
                    : surfaceLayer != nil ? .surface : Self.material(named: mat?.name ?? "")
                let traced = Self.traced(named: mat?.name ?? "")
                // Texture coordinates through the base colour's transform; those of a set the
                // primitive lacks are zero.
                let source = prim.material.flatMap { uvSource[$0] } ?? (0, matrix_identity_float3x3)
                let texcoords: [SIMD2<Float>]? = try prim.attributes["TEXCOORD_\(source.set)"]
                    .map { try vec2s($0) }
                    .map { uvs in uvs.map { uv in
                        let t = source.transform * SIMD3(uv, 1)
                        return SIMD2(t.x, t.y)
                    } }
                if let texcoords, texcoords.count < positions.count { throw LoadError.malformed("too few texture coordinates") }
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
                                                   material: material, colour: colour,
                                                   texcoord: texcoords?[i] ?? .zero, textureSet: textureSet,
                                                   traced: traced, surfaceLayer: surfaceLayer ?? -1))
                    }
                    mesh.indices += [first, first + 1, first + 2]
                }
            }
            if let colliderKind, lo.x <= hi.x {
                let rise = colliderKind == .ramp ? Self.rampRise(colliderPoints, lo: lo, hi: hi) : .zero
                boxes.append(Collider(lo: lo, hi: hi, kind: colliderKind, rise: rise))
            }
        }
        if !rooms.isEmpty || !portals.isEmpty { plan = RoomPlan(rooms: rooms, portals: portals) }
        // Each collider as tall as the drawn parts standing in its footprint (a tank in its
        // dike's box), but for parts inside another collider (a roof's own colliders over the
        // walls' one). One clear of the ground (a roof's) only by parts wholly within its
        // footprint: not by one reaching in over it from outside, like the pilot shack's
        // antenna radials over its eaves.
        let modelled = boxes
        func inside(_ p: SIMD3<Double>, _ b: Collider) -> Bool {
            p.x > b.lo.x + 1e-6 && p.x < b.hi.x - 1e-6 && p.y > b.lo.y + 1e-6 && p.y < b.hi.y - 1e-6
        }
        func within(_ p: SIMD3<Double>, _ b: Collider) -> Bool {
            p.x >= b.lo.x - 1e-6 && p.x <= b.hi.x + 1e-6 && p.y >= b.lo.y - 1e-6 && p.y <= b.hi.y + 1e-6
        }
        for k in boxes.indices where boxes[k].kind == .solid {
            for part in parts {
                let points = mesh.vertices[part.vertices].map { SIMD3<Double>($0.position) }
                guard modelled[k].lo.z < 0.5 || points.allSatisfy({ within($0, modelled[k]) }) else { continue }
                for p in points {
                    guard p.z > boxes[k].hi.z, inside(p, modelled[k]) else { continue }
                    let held = modelled.indices.contains { j in
                        j != k && inside(p, modelled[j]) && p.z >= modelled[j].lo.z - 1e-6 && p.z <= modelled[j].hi.z + 1e-6
                    }
                    if !held { boxes[k].hi.z = p.z }
                }
            }
        }
    }

    /// A ramp's slope from its mesh's corners: the top's height at each end of the box along u
    /// and along v; it rises along the axis whose ends differ most (rise per metre, signed).
    static func rampRise(_ points: [SIMD3<Double>], lo: SIMD3<Double>, hi: SIMD3<Double>) -> SIMD2<Double> {
        var rise = SIMD2<Double>(0, 0), steepest = 0.0
        for axis in 0..<2 {
            let length = hi[axis] - lo[axis]
            guard length > 1e-6 else { continue }
            let near = points.filter { abs($0[axis] - lo[axis]) < 0.01 }.map(\.z).max() ?? lo.z
            let far = points.filter { abs($0[axis] - hi[axis]) < 0.01 }.map(\.z).max() ?? lo.z
            if abs(far - near) > steepest + 1e-9 {
                steepest = abs(far - near)
                rise = .zero
                rise[axis] = (far - near) / length
            }
        }
        return rise
    }

    /// A URI's bytes and MIME type: a data: URI's own, or a file's relative to `folder`.
    static func resolve(_ uri: String, folder: URL?) throws -> (data: Data, mimeType: String?) {
        if uri.hasPrefix("data:") {
            guard let comma = uri.firstIndex(of: ",") else { throw LoadError.malformed("data URI") }
            let header = uri[uri.index(uri.startIndex, offsetBy: 5)..<comma]
            let body = String(uri[uri.index(after: comma)...])
            let mime = header.split(separator: ";").first.map(String.init).flatMap { $0.isEmpty ? nil : $0 }
            let data = header.hasSuffix(";base64") ? Data(base64Encoded: body) : body.removingPercentEncoding.map { Data($0.utf8) }
            guard let data else { throw LoadError.malformed("data URI") }
            return (data, mime)
        }
        guard let folder else { throw LoadError.malformed("\(uri): no folder to find it in") }
        let path = uri.removingPercentEncoding ?? uri
        let url = folder.appendingPathComponent(path)
        guard let data = try? Data(contentsOf: url) else { throw LoadError.malformed("can't read \(path)") }
        let mime: String?
        switch url.pathExtension.lowercased() {
        case "png": mime = "image/png"
        case "jpg", "jpeg": mime = "image/jpeg"
        case "webp": mime = "image/webp"
        case "ktx2": mime = "image/ktx2"
        default: mime = nil
        }
        return (data, mime)
    }

    /// An image's MIME type from its first bytes (PNG and JPEG).
    static func sniff(_ data: Data) -> String? {
        let b = [UInt8](data.prefix(4))
        if b.starts(with: [0x89, 0x50, 0x4E, 0x47]) { return "image/png" }
        if b.starts(with: [0xFF, 0xD8, 0xFF]) { return "image/jpeg" }
        return nil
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
        /// Blender's custom properties: a door's swing and where it stands open.
        struct Extras: Decodable { var swing: [Double]?; var open: Double? }
        var extras: Extras?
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
    struct TextureInfo: Decodable {
        struct Transform: Decodable {
            var offset: [Double]?
            var rotation: Double?
            var scale: [Double]?
            var texCoord: Int?
        }
        struct Extensions: Decodable { var KHR_texture_transform: Transform? }
        var index: Int
        var texCoord: Int?
        var extensions: Extensions?

        var texCoordSet: Int { extensions?.KHR_texture_transform?.texCoord ?? texCoord ?? 0 }
        /// KHR_texture_transform as a matrix on (u, v, 1): translation · rotation · scale.
        var uvTransform: simd_float3x3 {
            guard let t = extensions?.KHR_texture_transform else { return matrix_identity_float3x3 }
            let o = t.offset ?? [0, 0], s = t.scale ?? [1, 1], r = t.rotation ?? 0
            let c = Float(cos(r)), sn = Float(sin(r))
            let sx = Float(s[safe: 0] ?? 1), sy = Float(s[safe: 1] ?? 1)
            // Columns: u' = c·sx·u + s·sy·v + ox, v' = −s·sx·u + c·sy·v + oy.
            return simd_float3x3(SIMD3(c * sx, -sn * sx, 0), SIMD3(sn * sy, c * sy, 0),
                                 SIMD3(Float(o[safe: 0] ?? 0), Float(o[safe: 1] ?? 0), 1))
        }
    }
    /// normalTexture and occlusionTexture: a texture with its scale or strength.
    struct ScaledTexture: Decodable {
        var index: Int
        var texCoord: Int?
        var scale: Double?
        var strength: Double?
        var extensions: TextureInfo.Extensions?
        var info: TextureInfo { TextureInfo(index: index, texCoord: texCoord, extensions: extensions) }
    }
    struct Material: Decodable {
        struct PBR: Decodable {
            var baseColorFactor: [Double]?
            var baseColorTexture: TextureInfo?
            var metallicFactor: Double?
            var roughnessFactor: Double?
            var metallicRoughnessTexture: TextureInfo?
        }
        struct EmissiveStrength: Decodable { var emissiveStrength: Double? }
        struct Extensions: Decodable { var KHR_materials_emissive_strength: EmissiveStrength? }
        struct Extras: Decodable { var reliefDepth: Double? }
        var name: String?
        var extras: Extras?
        var pbrMetallicRoughness: PBR?
        var normalTexture: ScaledTexture?
        var occlusionTexture: ScaledTexture?
        var emissiveTexture: TextureInfo?
        var emissiveFactor: [Double]?
        var alphaMode: String?
        var alphaCutoff: Double?
        var doubleSided: Bool?
        var extensions: Extensions?
    }
    struct Image: Decodable {
        var uri: String?
        var mimeType: String?
        var bufferView: Int?
    }
    struct Texture: Decodable {
        struct Source: Decodable { var source: Int? }
        /// Images in other formats (KHR_texture_basisu, EXT_texture_webp…), when the plain
        /// source is missing.
        struct Extensions: Decodable {
            var KHR_texture_basisu: Source?
            var EXT_texture_webp: Source?
            var imageSource: Int? { EXT_texture_webp?.source ?? KHR_texture_basisu?.source }
        }
        var source: Int?
        var sampler: Int?
        var extensions: Extensions?
    }
    struct Buffer: Decodable {
        var uri: String?
        var byteLength: Int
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
    var buffers: [Buffer]?
    var images: [Image]?
    var textures: [Texture]?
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
