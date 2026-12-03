#if canImport(MetalKit)
import Foundation
import Metal
import simd

/// Contact shadows: screen-space ambient occlusion over a metre or two, for what the baked
/// sky visibility (40–78 m cells) can't see: under rocks, at the foot of trunks and walls,
/// between grass blades and the ground. Half resolution over the prepass's depth and normals,
/// upsampled into the traced sun texture's blue channel (AmbientOcclusionShaders).
final class AmbientOcclusion {
    /// Tuning; ISLAND_AO overrides it: "radius=2,thickness=0.5,strength=1.5,end=180,slices=1,steps=3".
    struct Settings: Equatable {
        /// How far away occluders count (m).
        var radius: Float = 2
        /// How thick what a pixel shows is taken to be behind its surface (m).
        var thickness: Float = 0.5
        /// Exponent on the open share of the sky (1 is what the search found; more is darker to taste): 0 turns the pass off.
        var strength: Float = 1.5
        /// Distance from the camera where it has faded out (m), from two thirds of it on.
        var end: Float = 180
        /// Directions searched per pixel (both ways along each) and depth samples each way.
        var slices: Float = 1
        var steps: Float = 3
        var enabled: Bool { strength > 0 }

        static func defaults(_ text: String = ProcessInfo.processInfo.environment["ISLAND_AO"] ?? "") -> Settings {
            var s = Settings()
            if text == "off" { s.strength = 0 }
            for pair in text.split(separator: ",") {
                let kv = pair.split(separator: "=")
                guard kv.count == 2, let v = Float(kv[1]) else { continue }
                switch kv[0] {
                case "radius": s.radius = v
                case "thickness": s.thickness = v
                case "strength": s.strength = v
                case "end": s.end = v
                case "slices": s.slices = v
                case "steps": s.steps = v
                default: break
                }
            }
            return s
        }
    }

    /// The (jittered) view the prepass was drawn with: a pixel's camera-relative position is
    /// its view depth times (corner + u × across + v × down), uv y down.
    struct View {
        var corner: SIMD3<Float>, across: SIMD3<Float>, down: SIMD3<Float>
        var near: Float, far: Float

        init(inverseViewProjection m: simd_float4x4, near: Float, far: Float, forward: SIMD3<Float>) {
            let f = simd_normalize(forward)
            func ray(_ x: Float, _ y: Float) -> SIMD3<Float> {
                let p = m * SIMD4(x, y, 0.5, 1), v = SIMD3(p.x, p.y, p.z) / p.w
                return v / simd_dot(v, f)
            }
            corner = ray(-1, 1)
            across = ray(1, 1) - corner
            down = ray(-1, -1) - corner
            self.near = near
            self.far = far
        }
    }

    /// AOParams in AmbientOcclusionShaders.
    struct Params {
        var corner: SIMD4<Float>    // w near
        var across: SIMD4<Float>    // w far
        var down: SIMD4<Float>      // w frame
        var size: SIMD4<Float>      // full size, pixels per metre at 1 m (half resolution)
        var search: SIMD4<Float>    // radius, thickness, strength, end
        var counts: SIMD4<Float>    // slices, steps
    }

    struct Targets {
        /// Half-resolution view depth with mips (a view of each), then occlusion and one over the depth.
        let depth: MTLTexture, depthMips: [MTLTexture]
        let raw: MTLTexture, smooth: MTLTexture
    }

    /// The surface texture's packed normal that marks the sea (TerrainShaders' kSeaSurface).
    static let seaSurface: UInt32 = 0x2_0000
    static let mipCount = 3

    let device: MTLDevice
    let depthPipeline, mipPipeline, searchPipeline, smoothPipeline, upsamplePipeline: MTLComputePipelineState

    init(device: MTLDevice, library: MTLLibrary) throws {
        self.device = device
        func kernel(_ name: String) throws -> MTLComputePipelineState {
            guard let f = library.makeFunction(name: name) else { throw RendererError.setup(name) }
            return try device.makeComputePipelineState(function: f)
        }
        depthPipeline = try kernel("aoDepth")
        mipPipeline = try kernel("aoDepthMip")
        searchPipeline = try kernel("aoSearch")
        smoothPipeline = try kernel("aoSmooth")
        upsamplePipeline = try kernel("aoUpsample")
    }

    func makeTargets(width: Int, height: Int) -> Targets? {
        let w = (width + 1) / 2, h = (height + 1) / 2
        func texture(_ format: MTLPixelFormat, mips: Int = 1) -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
            d.mipmapLevelCount = mips
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            return device.makeTexture(descriptor: d)
        }
        let mips = Swift.min(Self.mipCount, Int(log2(Double(Swift.max(w, h)))) + 1)
        guard let depth = texture(.r32Float, mips: mips), let raw = texture(.rg16Float),
              let smooth = texture(.rg16Float) else { return nil }
        let views = (0..<mips).compactMap {
            depth.makeTextureView(pixelFormat: .r32Float, textureType: .type2D, levels: $0..<($0 + 1), slices: 0..<1)
        }
        guard views.count == mips else { return nil }
        return Targets(depth: depth, depthMips: views, raw: raw, smooth: smooth)
    }

    /// After the sun rays: writes `sun`'s blue where something occludes
    /// (sunShadow leaves it 1).
    func encode(_ cmd: MTLCommandBuffer, settings s: Settings, view: View, frame: Int, depth: MTLTexture,
                surface: MTLTexture, sun: MTLTexture, targets t: Targets) {
        guard s.enabled, let enc = cmd.makeComputeCommandEncoder() else { return }
        enc.label = "ao"
        let width = Float(depth.width), height = Float(depth.height)
        var p = Params(corner: SIMD4(view.corner, view.near), across: SIMD4(view.across, view.far),
                       down: SIMD4(view.down, Float(frame % 64)),
                       size: SIMD4(width, height, 0.5 * height / simd_length(view.down), 0),
                       search: SIMD4(s.radius, s.thickness, s.strength, s.end), counts: SIMD4(s.slices, s.steps, 0, 0))
        enc.setBytes(&p, length: MemoryLayout<Params>.stride, index: 0)
        let group = MTLSize(width: 8, height: 8, depth: 1)
        func run(_ pipeline: MTLComputePipelineState, _ textures: [MTLTexture], over grid: MTLTexture) {
            enc.setComputePipelineState(pipeline)
            enc.setTextures(textures, range: 0..<textures.count)
            enc.dispatchThreads(MTLSize(width: grid.width, height: grid.height, depth: 1), threadsPerThreadgroup: group)
        }
        run(depthPipeline, [depth, t.depthMips[0]], over: t.depthMips[0])
        for k in 1..<t.depthMips.count { run(mipPipeline, [t.depthMips[k - 1], t.depthMips[k]], over: t.depthMips[k]) }
        run(searchPipeline, [t.depth, surface, t.raw], over: t.raw)
        run(smoothPipeline, [t.raw, t.smooth], over: t.smooth)
        run(upsamplePipeline, [t.smooth, depth, sun], over: sun)
        enc.endEncoding()
    }
}
#endif
