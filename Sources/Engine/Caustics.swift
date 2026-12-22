#if canImport(MetalKit)
import Foundation
import Metal
import simd
import IslandCore

/// Sunlight focused by the waves onto the sea floor (research/anywater.md, item 1; after Evan
/// Wallace's WebGL Water and Ultra Water's Caustics.js, MIT). A grid over one patch of the
/// shortest cascade (13.1 m, tiling) is refracted through its slopes onto three planes under the
/// mean sea (1.5, 4 and 10 m, one channel each). Every landed triangle adds the ratio of its area
/// before and after (its light per area), so a flat sea gives 1 everywhere and the waves only
/// gather the same sunlight into lines and leave darker cells between: the map multiplies the
/// floor's direct sun (oceanFloor). The landing of flat water is subtracted, so the map is read
/// at the point where the sun's ray entered the water (causticsAt). Triangles thinner than a
/// texel at the folds add by coverage (4× MSAA), not as broken dots.
final class Caustics {
    /// CausticParams in CausticShaders.
    struct Params {
        /// Towards the sun (xyz), patch side (m).
        var sun = SIMD4<Float>(0, 0, 1, 13.1)
        /// The plane's depth (m), the slope map's mip, grid cells across the patch, margin cells.
        var slice = SIMD4<Float>(1.5, 1, 128, 6)
        /// Which channel this plane adds to.
        var channel = SIMD4<Float>(1, 0, 0, 0)
    }

    /// The planes: depth (m), grid cells across the patch and cells beyond each edge (they must
    /// cover the furthest landing: a deep plane under steep slopes lands up to ~0.3 of its depth
    /// away). Deeper planes are focused by longer waves, so they take coarser slope mips.
    static let slices: [(depth: Float, cells: Int, margin: Int)] = [(1.5, 128, 6), (4, 64, 8), (10, 32, 10)]
    static let resolution = 512

    let texture: MTLTexture
    private let multisample: MTLTexture
    private let pipeline: MTLRenderPipelineState
    private var params = Params()
    /// Whether the map holds a pattern yet (it starts empty, which would read as no sun at all).
    private(set) var drawn = false

    init(device: MTLDevice, library: MTLLibrary) throws {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: Caustics.resolution,
                                                         height: Caustics.resolution, mipmapped: true)
        d.usage = [.shaderRead, .renderTarget]
        d.storageMode = .private
        let ms = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: Caustics.resolution,
                                                          height: Caustics.resolution, mipmapped: false)
        ms.textureType = .type2DMultisample
        ms.sampleCount = 4
        ms.usage = [.renderTarget]
        ms.storageMode = device.supportsFamily(.apple1) ? .memoryless : .private
        guard let t = device.makeTexture(descriptor: d), let m = device.makeTexture(descriptor: ms)
        else { throw RendererError.setup("caustics textures") }
        texture = t
        multisample = m
        let desc = MTLRenderPipelineDescriptor()
        desc.label = "caustics"
        desc.vertexFunction = library.makeFunction(name: "causticVertex")
        desc.fragmentFunction = library.makeFunction(name: "causticFragment")
        desc.rasterSampleCount = 4
        let c = desc.colorAttachments[0]!
        c.pixelFormat = .rgba16Float
        c.isBlendingEnabled = true
        c.rgbBlendOperation = .add
        c.alphaBlendOperation = .add
        c.sourceRGBBlendFactor = .one
        c.destinationRGBBlendFactor = .one
        c.sourceAlphaBlendFactor = .one
        c.destinationAlphaBlendFactor = .one
        pipeline = try device.makeRenderPipelineState(descriptor: desc)
    }

    /// Splats this frame's caustics from the shortest cascade's slope map (`derivatives`, slice
    /// 3) for the sun towards `sun`, then builds the mips (their mean is 1: far floor, no pattern).
    func update(_ cmd: MTLCommandBuffer, derivatives: MTLTexture, sun: SIMD3<Float>, patch: Float) {
        let pass = MTLRenderPassDescriptor()
        let a = pass.colorAttachments[0]!
        a.texture = multisample
        a.resolveTexture = texture
        a.loadAction = .clear
        a.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        a.storeAction = .multisampleResolve
        guard let enc = cmd.makeRenderCommandEncoder(descriptor: pass) else { return }
        enc.label = "caustics"
        enc.setRenderPipelineState(pipeline)
        enc.setVertexTexture(derivatives, index: 0)
        for (k, s) in Caustics.slices.enumerated() {
            let mip = log2(Float(OceanSpectrum.resolution) / Float(s.cells))
            params.sun = SIMD4(simd_normalize(sun), patch)
            params.slice = SIMD4(s.depth, mip, Float(s.cells), Float(s.margin))
            params.channel = SIMD4(k == 0 ? 1 : 0, k == 1 ? 1 : 0, k == 2 ? 1 : 0, 0)
            enc.setVertexBytes(&params, length: MemoryLayout<Params>.stride, index: 0)
            enc.setFragmentBytes(&params, length: MemoryLayout<Params>.stride, index: 0)
            let side = s.cells + 2 * s.margin
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: side * side * 6)
        }
        enc.endEncoding()
        guard let blit = cmd.makeBlitCommandEncoder() else { return }
        blit.label = "caustics mips"
        blit.generateMipmaps(for: texture)
        blit.endEncoding()
        drawn = true
    }
}
#endif
