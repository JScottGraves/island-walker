#if canImport(MetalKit)
import Metal
import simd
import IslandCore

/// The buildings' indoor light (IndoorLights) on the GPU: every building's probes in one 3D
/// atlas, stacked along its depth, in two textures (the ±u, ±v faces of each cube, the
/// daylight's in the first third of the width, the lamps' in the second and how far each probe
/// sees in the last, IndoorLight.reach; the ±z faces, daylight's then lamps'), and a table placing each in the world with its lamps' light
/// this frame (IndoorVolumes in BuildingShaders). With ray tracing the GPU fills the atlas itself
/// and keeps it up with the doors and lamps (IndoorRelight). Bound for the buildings and the walker's
/// body, which shade with it (indoorLight).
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
        var size: SIMD4<Float>      // cells along u, v, z; the atlas's daylight width (texels)
        var lamp: SIMD4<Float>      // the lamps' colour × output × intensity (0 while off)
        var glow: SIMD4<Float>      // their glass's radiance (rgb), 1 while lit
    }

    let faces: MTLTexture
    let upDown: MTLTexture
    private var volumes: [Volume] = []
    /// Keeps the light up with the doors and lamps (nil: as baked).
    let relight: IndoorRelight?
    private let baked: IndoorLights
    /// The buildings' light as the CPU knows it.
    var lights: IndoorLights { relight?.lights ?? baked }

    /// Volumes the GPU lights itself.
    init(relight: IndoorRelight) {
        self.relight = relight
        baked = IndoorLights()
        faces = relight.faces
        upDown = relight.upDown
        volumes = zip(relight.lights.placed, relight.firstSlices).map { Self.volume($0, first: $1, width: relight.width) }
    }

    private static func volume(_ p: IndoorLights.Placed, first: Int, width: Int) -> Volume {
        Volume(place: SIMD4(Float(p.x), Float(p.y), Float(p.elevation), p.light.cell),
               axis: SIMD4(Float(p.axis.x), Float(p.axis.y), Float(first), 0),
               origin: SIMD4(p.light.origin, 0),
               size: SIMD4(Float(p.light.size.x), Float(p.light.size.y), Float(p.light.size.z), Float(width)),
               lamp: .zero, glow: .zero)
    }

    init(device: MTLDevice, lights: IndoorLights) throws {
        baked = lights
        relight = nil
        let placed = Array(lights.placed.prefix(Self.maxVolumes))
        // The same baked probes for every structure from one model share their slices.
        var slices: [(light: IndoorLight, first: Int)] = []
        var volumes: [Volume] = []
        var depth = 0
        for p in placed {
            let first: Int
            if let k = slices.firstIndex(where: { $0.light.values.count == p.light.values.count && $0.light.origin == p.light.origin
                && $0.light.size == p.light.size && $0.light.values == p.light.values
                && $0.light.lampBounceValues == p.light.lampBounceValues }) {
                first = slices[k].first
            } else {
                first = depth
                slices.append((p.light, depth))
                depth += Int(p.light.size.z)
            }
            volumes.append(Self.volume(p, first: first, width: 0))
        }
        let width = Swift.max(1, slices.map { Int($0.light.size.x) }.max() ?? 1)
        let height = Swift.max(1, slices.map { Int($0.light.size.y) }.max() ?? 1)
        depth = Swift.max(1, depth)
        let (faces, upDown) = try Self.textures(device: device, width: width, height: height, depth: depth)
        var a = [SIMD4<Float16>](repeating: SIMD4(repeating: 1), count: 3 * width * height * depth)
        var b = a
        for (light, first) in slices {
            let sx = Int(light.size.x), sy = Int(light.size.y), sz = Int(light.size.z)
            for k in 0..<sz { for j in 0..<sy { for i in 0..<sx {
                let c = (i + sx * (j + sy * k)) * 6
                let t = i + 3 * width * (j + height * (first + k))
                let v = light.values
                // Only the bounced light: the renderer lights straight from each bulb (Floodlights).
                let l = light.lampBounceValues.isEmpty ? [Float](repeating: 0, count: 6) : Array(light.lampBounceValues[c..<(c + 6)])
                a[t] = SIMD4(Float16(v[c]), Float16(v[c + 1]), Float16(v[c + 2]), Float16(v[c + 3]))
                a[t + width] = SIMD4(Float16(l[0]), Float16(l[1]), Float16(l[2]), Float16(l[3]))
                // Two reaches a channel, as whole numbers (exact in a half up to 2048), then 1 inside a
                // wall, 2 where the eight probes from here up all see each other (IndoorLight.clear).
                let r = light.reach.isEmpty ? 0x3fff_ffff : light.reach[c / 6]
                a[t + 2 * width] = SIMD4(Float16(r & 1023), Float16(r >> 10 & 1023), Float16(r >> 20 & 1023),
                                         r & IndoorLight.insideBit != 0 ? 1 : light.clear(i, j, k) ? 2 : 0)
                b[t] = SIMD4(Float16(v[c + 4]), Float16(v[c + 5]), Float16(l[4]), Float16(l[5]))
            }}}
        }
        let region = MTLRegionMake3D(0, 0, 0, 3 * width, height, depth)
        faces.replace(region: region, mipmapLevel: 0, slice: 0, withBytes: a, bytesPerRow: 3 * width * 8,
                      bytesPerImage: 3 * width * height * 8)
        upDown.replace(region: region, mipmapLevel: 0, slice: 0, withBytes: b, bytesPerRow: 3 * width * 8,
                       bytesPerImage: 3 * width * height * 8)
        for k in volumes.indices { volumes[k].size.w = Float(width) }
        self.faces = faces
        self.upDown = upDown
        self.volumes = volumes
    }

    /// The atlas for `width` × `height` × `depth` probes; `written` by the GPU (IndoorRelight).
    static func textures(device: MTLDevice, width: Int, height: Int, depth: Int, written: Bool = false) throws -> (MTLTexture, MTLTexture) {
        let desc = MTLTextureDescriptor()
        desc.textureType = .type3D
        desc.pixelFormat = .rgba16Float
        desc.width = 3 * width
        desc.height = height
        desc.depth = depth
        desc.usage = written ? [.shaderRead, .shaderWrite] : .shaderRead
        desc.storageMode = written ? .private : .shared
        guard let faces = device.makeTexture(descriptor: desc), let upDown = device.makeTexture(descriptor: desc) else {
            throw RendererError.setup("indoor light textures")
        }
        faces.label = "indoor light ±u ±v"
        upDown.label = "indoor light ±z"
        return (faces, upDown)
    }

    /// Binds them, with the lamps' light at `hour` on `day` (dark while the photocell holds
    /// them off, or `off`).
    func bind(_ enc: MTLRenderCommandEncoder, hour: Double, day: Int, off: Bool) {
        let lights = self.lights
        let light = lights.lampLight(hour: hour, day: day, off: off)
        var bytes = [SIMD4<Float>](repeating: .zero, count: 1 + 6 * Self.maxVolumes)
        bytes[0] = SIMD4(Float(volumes.count), 0, 0, 0)
        for (k, v) in volumes.enumerated() {
            let lamp = k < light.count ? light[k] : .zero
            let lit = lamp.max() > 0
            // The glass as bright as a floodlight's for every unit of a lamp's intensity there.
            let glow = lit ? lamp / Float(lights.placed[k].intensity) * Floodlights.glassRadiance : .zero
            for (n, f) in [v.place, v.axis, v.origin, v.size, SIMD4(lamp, 0), SIMD4(glow, lit ? 1 : 0)].enumerated() {
                bytes[1 + 6 * k + n] = f
            }
        }
        enc.setFragmentBytes(bytes, length: bytes.count * 16, index: Self.bufferIndex)
        enc.setFragmentTexture(faces, index: Self.facesIndex)
        enc.setFragmentTexture(upDown, index: Self.upDownIndex)
    }
}
#endif
