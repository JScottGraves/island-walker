#if canImport(MetalKit)
import Metal
import simd
import IslandCore

/// The buildings' indoor light (IndoorLights) on the GPU: every building's probes in one 3D
/// atlas, stacked along its depth, in two textures (the ±u, ±v faces of each cube; ±z),
/// and a table placing each in the world (IndoorVolumes in BuildingShaders). Bound for the
/// buildings and the walker's body, which shade with it (indoorLight).
final class IndoorLightVolumes {
    static let maxVolumes = 8
    static let bufferIndex = 17
    static let facesIndex = 29
    static let upDownIndex = 30

    /// IndoorVolume in MSL.
    struct Volume {
        var place: SIMD4<Float>     // the structure's centre x, y, floor height (world m), cell size (m)
        var axis: SIMD4<Float>      // its axis (+u) x, y; first slice in the atlas; spare
        var origin: SIMD4<Float>    // the grid's corner in the building's frame (m)
        var size: SIMD4<Float>      // cells along u, v, z
    }

    let faces: MTLTexture
    let upDown: MTLTexture
    let table: MTLBuffer

    init(device: MTLDevice, lights: IndoorLights) throws {
        let placed = Array(lights.placed.prefix(Self.maxVolumes))
        // The same baked probes for every structure from one model share their slices.
        var slices: [(light: IndoorLight, first: Int)] = []
        var volumes: [Volume] = []
        var depth = 0
        for p in placed {
            let first: Int
            if let k = slices.firstIndex(where: { $0.light.values.count == p.light.values.count && $0.light.origin == p.light.origin
                && $0.light.size == p.light.size && $0.light.values == p.light.values }) {
                first = slices[k].first
            } else {
                first = depth
                slices.append((p.light, depth))
                depth += Int(p.light.size.z)
            }
            volumes.append(Volume(place: SIMD4(Float(p.x), Float(p.y), Float(p.elevation), p.light.cell),
                                  axis: SIMD4(Float(p.axis.x), Float(p.axis.y), Float(first), 0),
                                  origin: SIMD4(p.light.origin, 0),
                                  size: SIMD4(Float(p.light.size.x), Float(p.light.size.y), Float(p.light.size.z), 0)))
        }
        let width = Swift.max(1, slices.map { Int($0.light.size.x) }.max() ?? 1)
        let height = Swift.max(1, slices.map { Int($0.light.size.y) }.max() ?? 1)
        depth = Swift.max(1, depth)
        let desc = MTLTextureDescriptor()
        desc.textureType = .type3D
        desc.pixelFormat = .rgba16Float
        desc.width = width
        desc.height = height
        desc.depth = depth
        desc.usage = .shaderRead
        desc.storageMode = .shared
        guard let faces = device.makeTexture(descriptor: desc), let upDown = device.makeTexture(descriptor: desc) else {
            throw RendererError.setup("indoor light textures")
        }
        faces.label = "indoor light ±u ±v"
        upDown.label = "indoor light ±z"
        var a = [SIMD4<Float16>](repeating: SIMD4(repeating: 1), count: width * height * depth)
        var b = a
        for (light, first) in slices {
            let sx = Int(light.size.x), sy = Int(light.size.y), sz = Int(light.size.z)
            for k in 0..<sz { for j in 0..<sy { for i in 0..<sx {
                let c = (i + sx * (j + sy * k)) * 6
                let t = i + width * (j + height * (first + k))
                let v = light.values
                a[t] = SIMD4(Float16(v[c]), Float16(v[c + 1]), Float16(v[c + 2]), Float16(v[c + 3]))
                b[t] = SIMD4(Float16(v[c + 4]), Float16(v[c + 5]), 0, 0)
            }}}
        }
        let region = MTLRegionMake3D(0, 0, 0, width, height, depth)
        faces.replace(region: region, mipmapLevel: 0, slice: 0, withBytes: a, bytesPerRow: width * 8,
                      bytesPerImage: width * height * 8)
        upDown.replace(region: region, mipmapLevel: 0, slice: 0, withBytes: b, bytesPerRow: width * 8,
                       bytesPerImage: width * height * 8)
        self.faces = faces
        self.upDown = upDown
        // The count, then the volumes.
        var bytes = [SIMD4<Float>](repeating: .zero, count: 1 + 4 * Self.maxVolumes)
        bytes[0] = SIMD4(Float(volumes.count), 0, 0, 0)
        for (k, v) in volumes.enumerated() {
            bytes[1 + 4 * k] = v.place
            bytes[2 + 4 * k] = v.axis
            bytes[3 + 4 * k] = v.origin
            bytes[4 + 4 * k] = v.size
        }
        guard let table = device.makeBuffer(bytes: bytes, length: bytes.count * 16, options: .storageModeShared) else {
            throw RendererError.setup("indoor light table")
        }
        table.label = "indoor light volumes"
        self.table = table
    }

    func bind(_ enc: MTLRenderCommandEncoder) {
        enc.setFragmentBuffer(table, offset: 0, index: Self.bufferIndex)
        enc.setFragmentTexture(faces, index: Self.facesIndex)
        enc.setFragmentTexture(upDown, index: Self.upDownIndex)
    }
}
#endif
