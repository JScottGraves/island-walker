import Foundation
import IslandCore
import simd

/// Plants modelled in Blender (models/strand_plants.py, docs/flora.md §14): each plant's
/// Assets/plants/ID.glb holds its variants and LODs as nodes named v<variant>_lod<lod>, stems
/// and leaf cards in materials named pbr_flora_<FloraMaterial.ID>. Read with the structures'
/// glTF reader and turned into plant meshes like the builders' (Builders.swift): foliage
/// normals bent towards the crown, AO from depth inside it, wind weights.
public enum PlantModel {
    public enum LoadError: Error, CustomStringConvertible {
        case missing(String), noPart(String), material(String)
        public var description: String {
            switch self {
            case .missing(let s): return "no plant model \(s).glb"
            case .noPart(let s): return "plant model has no \(s)"
            case .material(let s): return "plant model material \(s) isn't a FloraMaterial"
            }
        }
    }

    /// The plant's (stem, leaves) materials.
    public static func materials(_ plant: Plant) -> [FloraMaterial.ID] {
        switch plant {
        case .naio: return [.naioBark, .naioLeaves]
        case .mao: return [.maoStem, .maoLeaves]
        case .ilima: return [.ilimaStem, .ilimaLeaves]
        case .pohuehue: return [.pohuehueStem, .pohuehueLeaves]
        case .akulikuli: return [.akulikuliStem, .akulikuliLeaves]
        default: return []
        }
    }

    /// The material a Blender name stands for: pbr_flora_<ID> (with or without Blender's .001).
    static func material(named name: String) -> FloraMaterial.ID? {
        var n = name
        if let dot = n.lastIndex(of: "."), n[n.index(after: dot)...].allSatisfy(\.isNumber) { n = String(n[..<dot]) }
        guard n.hasPrefix("pbr_flora_") else { return nil }
        let id = n.dropFirst("pbr_flora_".count)
        return FloraMaterial.ID.allCases.first { "\($0)" == id }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var models: [Plant: StructureModel] = [:]

    static func model(_ plant: Plant) throws -> StructureModel {
        lock.lock()
        defer { lock.unlock() }
        if let m = models[plant] { return m }
        guard let url = Bundle.module.url(forResource: plant.id, withExtension: "glb", subdirectory: "Assets/plants")
            ?? Bundle.module.url(forResource: plant.id, withExtension: "glb") else { throw LoadError.missing(plant.id) }
        let m = try StructureModel(contentsOf: url)
        models[plant] = m
        return m
    }

    /// One variant at one LOD.
    public static func mesh(_ plant: Plant, variant: Int, lod: Int) throws -> PlantMesh {
        let model = try model(plant)
        let name = "v\(variant)_lod\(lod)"
        guard let part = model.parts.first(where: { $0.name == name || $0.name.hasPrefix(name + ".") }) else {
            throw LoadError.noPart(name)
        }
        var mesh = PlantMesh()
        mesh.vertices.reserveCapacity(part.vertices.count)
        for i in part.vertices {
            let v = model.mesh.vertices[i]
            let setName = model.textureSets.indices.contains(v.textureSet) ? model.textureSets[v.textureSet].name : ""
            guard let id = material(named: setName) else { throw LoadError.material(setName) }
            // The structures' frame is (u, v, up) with v = Blender's −y; plants keep Blender's.
            let n = simd_normalize(SIMD3(v.normal.x, -v.normal.y, v.normal.z))
            let card = FloraMaterial.table[id.rawValue].card
            mesh.vertices.append(FloraVertex(x: v.position.x, y: -v.position.y, z: v.position.z,
                                             nx: n.x, ny: n.y, nz: n.z, u: v.texcoord.x, v: v.texcoord.y,
                                             ao: 1, sway: -1, flutter: card ? 1 : 0, material: Float(id.rawValue)))
        }
        mesh.indices = (0..<UInt32(mesh.vertices.count)).map { $0 }
        finish(&mesh, plant: plant)
        return mesh
    }

    /// The builders' finishing touches on a read mesh: the crown is the ellipsoid in the
    /// mesh's bounds (centred low for a mat), leaf normals lean 0.6 of the way to it, then
    /// MeshBuilder.finish's AO and sway. A mat's sway is a third of a shrub's.
    static func finish(_ mesh: inout PlantMesh, plant: Plant) {
        let (lo, hi) = mesh.bounds
        let height = Swift.max(hi.z, 0.05)
        let radii = SIMD3(Swift.max(hi.x - lo.x, 0.1) / 2, Swift.max(hi.y - lo.y, 0.1) / 2,
                          plant.creeping ? height : height * 0.6)
        let centre = SIMD3((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, plant.creeping ? 0 : height * 0.4)
        var b = MeshBuilder(height: height, crown: Crown(centre: centre, radii: radii))
        for i in mesh.vertices.indices where mesh.vertices[i].flutter > 0 {
            var v = mesh.vertices[i]
            let towards = b.crown.normal(v.position)
            let flat = simd_dot(v.normal, towards) < 0 ? -v.normal : v.normal
            let n = simd_normalize(flat * 0.4 + towards * 0.6)
            v.nx = n.x; v.ny = n.y; v.nz = n.z
            mesh.vertices[i] = v
        }
        b.mesh = mesh
        b.finish(aoFloor: plant.creeping ? 0.55 : 0.4)
        if plant.creeping {
            for i in b.mesh.vertices.indices { b.mesh.vertices[i].sway *= 0.3 }
        }
        mesh = b.mesh
    }
}
