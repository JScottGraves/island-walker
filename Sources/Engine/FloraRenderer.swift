#if canImport(MetalKit)
import Metal
import QuartzCore
import simd
import Flora
import IslandCore

/// What the tree scatter reads from the bundle: the plant-community weights (in
/// `Communities.table` order, all the same size, summing to 1 on land) and a 0…1 site
/// factor (wetter and more sheltered is taller).
public struct FloraMaps: Sendable {
    public var weights: [Grid]
    public var site: Grid?

    public init(weights: [Grid], site: Grid?) {
        self.weights = weights
        self.site = site
    }

    /// Site factor from the bake's moisture availability (mm/yr) and crest exposure (0…1).
    public static func site(mai: Grid?, exposure: Grid?) -> Grid? {
        guard let mai else { return nil }
        var g = mai
        for i in 0..<g.count {
            let wet = Swift.min(1, Swift.max(0, (Double(mai.values[i]) + 500) / 3500))
            var e = 0.0
            if let exposure, exposure.width == mai.width, exposure.height == mai.height { e = Double(exposure.values[i]) }
            g.values[i] = Float(wet * (1 - 0.6 * e))
        }
        return g
    }
}

/// The native trees (docs/flora.md §4–5): species meshes from the Flora library in one
/// vertex and index buffer, a GPU scatter that fills one instance range and one indirect
/// draw per (plant, variant, LOD) bucket each frame, and the tree passes: alpha-tested in
/// the depth prepass (writing the surface the sun rays trace from) and in the shading pass.
final class FloraRenderer {
    /// One tree, laid out as the Metal `FloraInstance` (48 bytes).
    struct Instance {
        var x: Float, y: Float, z: Float
        var scale: Float
        var cosYaw: Float, sinYaw: Float
        var leanX: Float, leanY: Float
        var fade: Float
        var tint: Float
        var phase: Float
        var height: Float
    }

    struct Mesh {
        var indexCount: UInt32
        var indexStart: UInt32
        var baseVertex: Int32
        var pad: UInt32 = 0
    }

    /// A tree placed by hand (floragen's specimen sheets) instead of by the scatter.
    struct Specimen {
        /// nil: the scale figure.
        var plant: Plant?
        var variant: Int
        var lod: Int
        var position: SIMD3<Float>
        var yaw: Float
        var height: Float
    }

    /// Buckets per variant: the mesh LODs, then the impostor.
    static let lodBuckets = Flora.lods + 1
    /// One bucket per (plant, variant, LOD), plus floragen's scale figure.
    static let plantBuckets = Plant.allCases.count * Flora.variants * lodBuckets
    /// The plants with baked impostors: all but the Blender-modelled shrubs and mats, which
    /// come last in Plant order and never draw past LOD1 (FloraShaders: kFloraImpostorPlants).
    static let impostorPlants = Plant.allCases.filter { !$0.modelled }.count
    static let buckets = plantBuckets + 1
    /// Instances per bucket.
    static let capacity = 4096
    /// Side of an impostor's baked view, texels.
    static let impostorSize = 128
    /// Views baked per variant over the upper hemisphere, on a hemi-octahedral grid of
    /// `impostorGrid` × `impostorGrid` directions (24 round the horizon, 15° apart, one
    /// straight down): the impostor blends the three nearest the direction it is seen from,
    /// in the plant's own frame, so it keeps the mesh's shape from the side and from above.
    static let impostorGrid = 7
    static let impostorViews = impostorGrid * impostorGrid
    /// How far an impostor's card leans back to upright when seen from above (1: upright).
    static let impostorTilt: Float = 0.7
    /// Share of a tree's height whose bark the views from steeply above leave out.
    static let impostorBarkCut: Float = 0.6

    /// LOD0 out to `lod0Distance`, LOD1 to `lod1Distance` (both pushed out for tall plants),
    /// then impostors to the layer's range. A plant crossing one fades between the two over
    /// `fadeTime` seconds (floraScatter's LOD state table).
    var lod0Distance: Float = 80
    var lod1Distance: Float = 250
    var fadeTime = 0.3
    /// Slots in the LOD state table (a power of two): every plant drawn in a frame takes one.
    static let lodStates = 1 << 17
    let lodKeys: MTLBuffer
    let lodValues: MTLBuffer
    /// Frames scattered so far, and when the last one was, for the fades' progress. Snapshots
    /// set `fixedFrameTime`, since they encode frames far faster than they are shown.
    var scatterFrame = 0
    /// Last frame's depth as a pyramid of farthest depths (half the render size at level 0),
    /// one view per level, and the camera it was drawn from (floraOccluded).
    var hzb: MTLTexture?
    var hzbLevels: [MTLTexture] = []
    let hzbFirst: MTLComputePipelineState
    let hzbDown: MTLComputePipelineState
    var hzbState: (viewProjection: simd_float4x4, eye: SIMD3<Double>, forward: SIMD3<Float>, scaleY: Float)?
    var lastScatter: Double?
    var fixedFrameTime: Double?
    var canopyRange: Float = 600
    var shrubRange: Float = 120
    /// Ground and tree pixels this close to the camera take shadows from the trees' shadow
    /// maps (fading out over the last 40 m); beyond it the canopy stand-in shades the ground.
    var shadowRange: Float = 220
    /// Far edges of the shadow cascades (the last is the shadow range), metres; as many as
    /// the shaders' kTreeCascades.
    var cascadeSplits: [Double] = [25, 80, 220]
    static let cascadeCount = 3
    /// Trees this much past the shadow range still cast into it: shadows fall at an angle.
    var casterMargin: Float = 80
    /// Side of each cascade's shadow map, texels (3.8, 12 and 33 cm texels): each draws
    /// into a corner of one array slice `shadowMapSize` across. Their cost is mostly the
    /// alpha-tested leaf cards' fill, which grows with the square of the side; 2048² maps
    /// cost 1.5–3 ms more at no visible gain in the close-ups.
    var cascadeSizes = [1024, 1024, 1024]
    static let shadowMapSize = 1024

    let device: MTLDevice
    /// The structure map: no tree, shrub or stand patch where only grass may grow.
    let structures: MTLBuffer
    let scatterPipeline: MTLComputePipelineState
    let argumentsPipeline: MTLComputePipelineState
    let prepassPipeline: MTLRenderPipelineState
    let shadePipeline: MTLRenderPipelineState
    /// Shading pass: depth equal to the prepass's, no writes.
    let shadeDepthState: MTLDepthStencilState
    let impostorPrepassPipeline: MTLRenderPipelineState
    let impostorShadePipeline: MTLRenderPipelineState
    /// Each variant's side view: albedo and coverage, and normal, AO and leaf flag.
    let impostorAlbedo: MTLTexture
    let impostorNormal: MTLTexture
    /// Per variant: half-width and z range of its LOD0 mesh (FloraImpostor).
    let impostorExtents: MTLBuffer
    /// Stand patches (floraPatches): one card per forested `patchCell` beyond the single
    /// trees, showing a patch of its community baked in the impostors' views. Per community:
    /// half-width, crown cover, height (m) in its level's `extents`.
    static let patchCell = 12.0
    /// Coarser levels farther out, each cell `patchMerge` × `patchMerge` of the level below's,
    /// baked from its cards (bakeMerged): ranges (m), instances per community, view size.
    /// Each level draws about as many cards as the one before.
    static let patchMerge = 4
    static let patchRanges: [Float] = [2500, 6000, 10000]
    static let patchCapacities = [32768, 32768, 8192]
    static let patchSizes = [impostorSize, impostorSize / 2, impostorSize / 2]
    /// A patch's card reaches this fraction of its height below the ground, so slopes show
    /// no daylight under it; its bounding sphere's centre is `patchCentre` × height up.
    static let patchFoot: Float = 0.15
    static let patchCentre: Float = 0.5 * (1 - patchFoot)
    struct PatchLevel {
        let cell: Float
        let range: Float
        let capacity: Int
        let albedo: MTLTexture
        let normal: MTLTexture
        let extents: MTLBuffer
        let counts: MTLBuffer
        let instances: MTLBuffer
        let arguments: MTLBuffer
    }
    let patchLevels: [PatchLevel]
    /// Where the last level ends and the canopy shading alone carries the forest.
    var patchRange: Float { patchLevels.last?.range ?? 0 }
    /// What the terrain shading continues the stand patches with past their range
    /// (TerrainShaders' FarStands): per community, the patch views' mean linear albedo and
    /// AO, and its crown cover and height.
    let farStands: [SIMD4<Float>]
    /// The coarsest level's stand as the canopy shading past it sees it, per community and
    /// baked view (patchViewStats): mean colour and the share of rays into the canopy layer
    /// that meet leaves; mean world normal (its length the spread: 1 all alike) and AO.
    let farViews: MTLBuffer
    let patchScatter: MTLComputePipelineState
    let patchArgumentsPipeline: MTLComputePipelineState
    let patchPrepassPipeline: MTLRenderPipelineState
    let patchShadePipeline: MTLRenderPipelineState
    let patchQuad: Mesh
    let vertices: MTLBuffer
    let indices: MTLBuffer
    let meshes: MTLBuffer
    let counts: MTLBuffer
    let instances: MTLBuffer
    let arguments: MTLBuffer
    let cards: MTLTexture
    let bark: MTLTexture
    /// Community weights packed four to a texture, the site factor in the last one's alpha.
    let biomes: [MTLTexture]
    let seed: UInt32
    let seaLevel: Float
    let domainSize: Float
    /// Fixed instances (specimen sheets): the scatter is skipped.
    var specimens: [Specimen]?
    /// Triangles per bucket, for the stats.
    let triangles: [Int]

    /// Tree shadows (with ray tracing and scattered trees): a depth map per cascade, drawn
    /// each frame from the trees that overlap it (floraCasters), one bucket per (cascade,
    /// plant, variant, LOD).
    struct Casters {
        let scatter: MTLComputePipelineState
        let arguments: MTLComputePipelineState
        let pipeline: MTLRenderPipelineState
        /// The far cascade's: impostors facing the sun.
        let impostorPipeline: MTLRenderPipelineState
        let depthState: MTLDepthStencilState
        let maps: MTLTexture
        let counts: MTLBuffer
        let instances: MTLBuffer
        let drawArguments: MTLBuffer
    }
    let casters: Casters?
    /// Caster buckets: one per (cascade, plant, variant, LOD).
    static let casterBuckets = cascadeCount * plantBuckets
    /// This frame's cascades as the shaders' TreeShadows (nil until drawn, or without them).
    var shadowParams: [SIMD4<Float>]?
    /// Each shadow map's cascade as last drawn, and the camera and sun it was drawn for.
    /// The near map is redrawn every frame, the other two on alternate frames (each
    /// looked up through its cascade re-based to the current camera), unless the camera
    /// has turned or jumped, or the sun moved, since.
    var drawnCascades: [(cascade: ShadowCascades.Cascade, eye: SIMD3<Double>, forward: SIMD3<Double>, sun: SIMD3<Double>)?] =
        Array(repeating: nil, count: cascadeCount)
    var shadowFrame = 0

    init(device: MTLDevice, library: MTLLibrary, constants: MTLFunctionConstantValues, colorFormat: MTLPixelFormat,
         depthFormat: MTLPixelFormat, rayTraced: Bool, treeShadows: Bool, maps: FloraMaps?, seed: UInt32,
         seaLevel: Float, domainSize: Float, structures: MTLBuffer) throws {
        self.device = device
        self.structures = structures
        self.seed = seed
        self.seaLevel = seaLevel
        self.domainSize = domainSize
        guard let first = library.makeFunction(name: "floraHzbFirst"), let down = library.makeFunction(name: "floraHzbDown")
        else { throw RendererError.setup("hzb kernels") }
        hzbFirst = try device.makeComputePipelineState(function: first)
        hzbDown = try device.makeComputePipelineState(function: down)
        guard let scatter = library.makeFunction(name: "floraScatter"),
              let args = library.makeFunction(name: "floraArguments") else { throw RendererError.setup("flora kernels") }
        scatterPipeline = try device.makeComputePipelineState(function: scatter)
        argumentsPipeline = try device.makeComputePipelineState(function: args)
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = library.makeFunction(name: "floraVertex")
        desc.depthAttachmentPixelFormat = depthFormat
        if rayTraced {
            desc.fragmentFunction = library.makeFunction(name: "floraSurface")
            desc.colorAttachments[0].pixelFormat = .rgba32Uint
        } else {
            desc.fragmentFunction = library.makeFunction(name: "floraDepth")
            desc.colorAttachments[0].pixelFormat = .invalid
        }
        prepassPipeline = try device.makeRenderPipelineState(descriptor: desc)
        desc.fragmentFunction = try library.makeFunction(name: "floraFragment", constantValues: constants)
        desc.colorAttachments[0].pixelFormat = colorFormat
        shadePipeline = try device.makeRenderPipelineState(descriptor: desc)
        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .equal
        depthDesc.isDepthWriteEnabled = false
        guard let ds = device.makeDepthStencilState(descriptor: depthDesc) else { throw RendererError.setup("flora depth state") }
        shadeDepthState = ds
        desc.vertexFunction = library.makeFunction(name: "floraImpostorVertex")
        desc.fragmentFunction = library.makeFunction(name: rayTraced ? "floraImpostorSurface" : "floraImpostorDepth")
        desc.colorAttachments[0].pixelFormat = rayTraced ? .rgba32Uint : .invalid
        impostorPrepassPipeline = try device.makeRenderPipelineState(descriptor: desc)
        desc.fragmentFunction = try library.makeFunction(name: "floraImpostorFragment", constantValues: constants)
        desc.colorAttachments[0].pixelFormat = colorFormat
        impostorShadePipeline = try device.makeRenderPipelineState(descriptor: desc)
        desc.vertexFunction = library.makeFunction(name: "floraPatchVertex")
        patchShadePipeline = try device.makeRenderPipelineState(descriptor: desc)
        desc.fragmentFunction = library.makeFunction(name: rayTraced ? "floraImpostorSurface" : "floraImpostorDepth")
        desc.colorAttachments[0].pixelFormat = rayTraced ? .rgba32Uint : .invalid
        patchPrepassPipeline = try device.makeRenderPipelineState(descriptor: desc)
        guard let ps = library.makeFunction(name: "floraPatches"), let pa = library.makeFunction(name: "floraPatchArguments")
        else { throw RendererError.setup("patch kernels") }
        patchScatter = try device.makeComputePipelineState(function: ps)
        patchArgumentsPipeline = try device.makeComputePipelineState(function: pa)

        // Every plant's meshes in one buffer pair, bucket order (plant, variant, LOD), each
        // variant's impostor quad after its meshes.
        var allVertices: [FloraVertex] = []
        var allIndices: [UInt32] = []
        var table: [Mesh] = []
        var tris: [Int] = []
        var extents: [SIMD4<Float>] = []
        var lod0: [Mesh] = []
        let quad: [FloraVertex] = [(0, 0), (1, 0), (1, 1), (0, 1)].map { c in
            FloraVertex(x: 0, y: 0, z: 0, nx: 0, ny: 0, nz: 1, u: c.0, v: c.1, ao: 1, sway: 0, flutter: 0, material: 0)
        }
        for variants in Flora.library() {
            for lods in variants {
                for (lod, mesh) in lods.enumerated() {
                    let m = Mesh(indexCount: UInt32(mesh.indices.count), indexStart: UInt32(allIndices.count),
                                 baseVertex: Int32(allVertices.count))
                    table.append(m)
                    if lod == 0 {
                        lod0.append(m)
                        // Half-width from any side: the largest distance off the axis.
                        var r: Float = 0.1, top: Float = 0.1
                        for v in mesh.vertices {
                            r = Swift.max(r, (v.x * v.x + v.y * v.y).squareRoot())
                            top = Swift.max(top, v.z)
                        }
                        // The bounding sphere about the middle of its height: every baked
                        // view, from the side or from above, spans its diameter.
                        var sphere: Float = 0.1
                        for v in mesh.vertices {
                            let dz = v.z - 0.5 * top
                            sphere = Swift.max(sphere, (v.x * v.x + v.y * v.y + dz * dz).squareRoot())
                        }
                        extents.append(SIMD4(r, 0, top, sphere * 1.02))
                    }
                    tris.append(mesh.triangleCount)
                    allVertices += mesh.vertices
                    allIndices += mesh.indices
                }
                table.append(Mesh(indexCount: 6, indexStart: UInt32(allIndices.count), baseVertex: Int32(allVertices.count)))
                tris.append(2)
                allVertices += quad
                allIndices += [0, 1, 2, 0, 2, 3]
            }
        }
        let figure = Flora.figure()
        table.append(Mesh(indexCount: UInt32(figure.indices.count), indexStart: UInt32(allIndices.count),
                          baseVertex: Int32(allVertices.count)))
        tris.append(figure.triangleCount)
        allVertices += figure.vertices
        allIndices += figure.indices
        triangles = tris
        guard let vb = device.makeBuffer(bytes: allVertices, length: allVertices.count * MemoryLayout<FloraVertex>.stride, options: .storageModeShared),
              let ib = device.makeBuffer(bytes: allIndices, length: allIndices.count * 4, options: .storageModeShared),
              let mb = device.makeBuffer(bytes: table, length: table.count * MemoryLayout<Mesh>.stride, options: .storageModeShared),
              let cb = device.makeBuffer(length: FloraRenderer.buckets * 4, options: .storageModeShared),
              let instanceBuffer = device.makeBuffer(length: FloraRenderer.buckets * FloraRenderer.capacity * MemoryLayout<Instance>.stride,
                                                     options: .storageModeShared),
              let ab = device.makeBuffer(length: FloraRenderer.buckets * 20, options: .storageModeShared)
        else { throw RendererError.setup("flora buffers") }
        vertices = vb; indices = ib; meshes = mb; counts = cb; instances = instanceBuffer; arguments = ab
        guard let keys = device.makeBuffer(length: FloraRenderer.lodStates * 4, options: .storageModeShared),
              let values = device.makeBuffer(length: FloraRenderer.lodStates * 4, options: .storageModeShared)
        else { throw RendererError.setup("flora LOD states") }
        memset(keys.contents(), 0, keys.length)
        memset(values.contents(), 0, values.length)
        lodKeys = keys; lodValues = values
        memset(ab.contents(), 0, ab.length)
        guard let eb = device.makeBuffer(bytes: extents, length: extents.count * 16, options: .storageModeShared)
        else { throw RendererError.setup("impostor extents") }
        impostorExtents = eb

        let textures = try FloraTextures.load()
        cards = try FloraRenderer.textureArray(device: device, images: textures.cards)
        bark = try FloraRenderer.textureArray(device: device, images: textures.bark)
        biomes = try FloraRenderer.biomeTextures(device: device, maps: maps)
        (impostorAlbedo, impostorNormal) = try FloraRenderer.bakeImpostors(
            device: device, library: library, vertices: vb, indices: ib,
            meshes: Array(lod0.prefix(FloraRenderer.impostorPlants * Flora.variants)), extents: extents, cards: cards, bark: bark)
        patchQuad = table[FloraRenderer.lodBuckets - 1]
        let patches = try FloraRenderer.bakePatches(device: device, library: library, vertices: vb, indices: ib, meshes: lod0,
                                                    extents: extents, cards: cards, bark: bark)
        let means = FloraRenderer.patchMeans(albedo: patches.albedo, normal: patches.normal)
        farStands = means + patches.extents.map { SIMD4($0.y, $0.z, 0, 0) }
        let cover = patches.extents.map(\.y)
        var baked = [patches]
        for level in 1..<FloraRenderer.patchRanges.count {
            baked.append(try FloraRenderer.bakeMerged(device: device, library: library, children: baked[level - 1],
                                                      childCell: Float(FloraRenderer.patchCell) * pow(Float(FloraRenderer.patchMerge), Float(level - 1)),
                                                      cover: level == 1 ? cover : nil, size: FloraRenderer.patchSizes[level]))
        }
        let coarsest = Float(FloraRenderer.patchCell) * pow(Float(FloraRenderer.patchMerge), Float(baked.count - 1))
        let views = FloraRenderer.patchViewStats(albedo: baked[baked.count - 1].albedo, normal: baked[baked.count - 1].normal,
                                                 extents: baked[baked.count - 1].extents, cell: coarsest)
        guard let fv = device.makeBuffer(bytes: views, length: views.count * 16, options: .storageModeShared)
        else { throw RendererError.setup("far views") }
        farViews = fv
        let groups = Communities.table.count
        patchLevels = try baked.enumerated().map { level, bake in
            let capacity = FloraRenderer.patchCapacities[level]
            // Past the first level a cell's card already shows its stand's gaps: none dropped.
            let extents = level == 0 ? bake.extents : bake.extents.map { SIMD4($0.x, 1, $0.z, $0.w) }
            guard let pe = device.makeBuffer(bytes: extents, length: extents.count * 16, options: .storageModeShared),
                  let pc = device.makeBuffer(length: groups * 4, options: .storageModeShared),
                  let pi = device.makeBuffer(length: groups * capacity * MemoryLayout<Instance>.stride, options: .storageModePrivate),
                  let pargs = device.makeBuffer(length: groups * 20, options: .storageModeShared)
            else { throw RendererError.setup("patch buffers") }
            memset(pargs.contents(), 0, pargs.length)
            return PatchLevel(cell: Float(FloraRenderer.patchCell) * pow(Float(FloraRenderer.patchMerge), Float(level)),
                              range: FloraRenderer.patchRanges[level], capacity: capacity, albedo: bake.albedo, normal: bake.normal,
                              extents: pe, counts: pc, instances: pi, arguments: pargs)
        }
        casters = treeShadows ? try FloraRenderer.makeCasters(device: device, library: library, depthFormat: depthFormat) : nil
    }

    static func makeCasters(device: MTLDevice, library: MTLLibrary, depthFormat: MTLPixelFormat) throws -> Casters {
        guard let scatter = library.makeFunction(name: "floraCasters"),
              let args = library.makeFunction(name: "floraCasterArguments") else { throw RendererError.setup("tree caster kernels") }
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = library.makeFunction(name: "floraVertex")
        desc.fragmentFunction = library.makeFunction(name: "floraCasterDepth")
        desc.depthAttachmentPixelFormat = .depth32Float
        let pipeline = try device.makeRenderPipelineState(descriptor: desc)
        desc.vertexFunction = library.makeFunction(name: "floraImpostorCasterVertex")
        desc.fragmentFunction = library.makeFunction(name: "floraImpostorCasterDepth")
        let impostorPipeline = try device.makeRenderPipelineState(descriptor: desc)
        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .less
        depthDesc.isDepthWriteEnabled = true
        let n = shadowMapSize
        let mapDesc = MTLTextureDescriptor()
        mapDesc.textureType = .type2DArray
        mapDesc.pixelFormat = .depth32Float
        mapDesc.width = n
        mapDesc.height = n
        mapDesc.arrayLength = cascadeCount
        mapDesc.usage = [.renderTarget, .shaderRead]
        mapDesc.storageMode = .private
        let buckets = casterBuckets
        guard let depthState = device.makeDepthStencilState(descriptor: depthDesc),
              let maps = device.makeTexture(descriptor: mapDesc),
              let counts = device.makeBuffer(length: buckets * 4, options: .storageModeShared),
              let instances = device.makeBuffer(length: buckets * capacity * MemoryLayout<Instance>.stride, options: .storageModePrivate),
              let drawArguments = device.makeBuffer(length: buckets * 20, options: .storageModeShared)
        else { throw RendererError.setup("tree shadow maps") }
        memset(drawArguments.contents(), 0, drawArguments.length)
        return Casters(scatter: try device.makeComputePipelineState(function: scatter),
                       arguments: try device.makeComputePipelineState(function: args),
                       pipeline: pipeline, impostorPipeline: impostorPipeline, depthState: depthState,
                       maps: maps, counts: counts, instances: instances, drawArguments: drawArguments)
    }

    /// Draws every variant's LOD0 mesh from `impostorViews` directions into the impostor
    /// arrays (layer: variant × views + view; view k = i + grid × j looks from the
    /// hemi-octahedral grid point (i, j), floraImpostorDirection, in the plant's frame), then
    /// gives them mip chains (coverage-preserving for the albedo's alpha).
    static func bakeImpostors(device: MTLDevice, library: MTLLibrary, vertices: MTLBuffer, indices: MTLBuffer,
                              meshes: [Mesh], extents: [SIMD4<Float>], cards: MTLTexture,
                              bark: MTLTexture) throws -> (MTLTexture, MTLTexture) {
        let views = impostorViews
        let (albedo, normal) = try viewArrays(device: device, layers: meshes.count * views, label: "impostor textures")
        let bake = try ViewBake(device: device, library: library, vertexFunction: "floraBakeVertex")
        guard let queue = device.makeCommandQueue(), let cmd = queue.makeCommandBuffer()
        else { throw RendererError.setup("impostor bake") }
        for (variant, mesh) in meshes.enumerated() {
            let enc = try bake.begin(cmd, albedo: albedo, normal: normal, first: variant * views)
            // Bounding sphere radius, its centre's height.
            var frame = SIMD4<Float>(extents[variant].w, 0.5 * extents[variant].z, 0, 0)
            enc.setVertexBuffer(vertices, offset: Int(mesh.baseVertex) * MemoryLayout<FloraVertex>.stride, index: 2)
            enc.setVertexBytes(&frame, length: 16, index: 4)
            enc.setFragmentTexture(cards, index: 6)
            enc.setFragmentTexture(bark, index: 7)
            enc.drawIndexedPrimitives(type: .triangle, indexCount: Int(mesh.indexCount), indexType: .uint32,
                                      indexBuffer: indices, indexBufferOffset: Int(mesh.indexStart) * 4, instanceCount: views)
            enc.endEncoding()
        }
        cmd.commit()
        cmd.waitUntilCompleted()
        finishMips(albedo: albedo, normal: normal, layers: meshes.count * views)
        return (albedo, normal)
    }

    /// The albedo and normal arrays baked views go in, mipmapped.
    static func viewArrays(device: MTLDevice, layers: Int, label: String, size: Int = impostorSize) throws -> (MTLTexture, MTLTexture) {
        let n = size
        func array(_ format: MTLPixelFormat) throws -> MTLTexture {
            let d = MTLTextureDescriptor()
            d.textureType = .type2DArray
            d.pixelFormat = format
            d.width = n
            d.height = n
            d.arrayLength = layers
            d.mipmapLevelCount = Int(log2(Double(n))) + 1
            d.usage = [.renderTarget, .shaderRead]
            d.storageMode = .shared
            guard let t = device.makeTexture(descriptor: d) else { throw RendererError.setup(label) }
            return t
        }
        return (try array(.rgba8Unorm_srgb), try array(.rgba8Unorm))
    }

    /// One layered pass per baked object: every instance of a draw goes to the layer
    /// (instance mod views) of the object's run of `impostorViews` layers.
    struct ViewBake {
        let pipeline: MTLRenderPipelineState
        let depthState: MTLDepthStencilState
        let depth: MTLTexture

        init(device: MTLDevice, library: MTLLibrary, vertexFunction: String, fragmentFunction: String = "floraBakeFragment",
             size: Int = impostorSize) throws {
            let n = size
            let depthDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: n, height: n, mipmapped: false)
            depthDesc.textureType = .type2DArray
            depthDesc.arrayLength = impostorViews
            depthDesc.usage = [.renderTarget]
            depthDesc.storageMode = .private
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = library.makeFunction(name: vertexFunction)
            desc.fragmentFunction = library.makeFunction(name: fragmentFunction)
            desc.colorAttachments[0].pixelFormat = .rgba8Unorm_srgb
            desc.colorAttachments[1].pixelFormat = .rgba8Unorm
            desc.depthAttachmentPixelFormat = .depth32Float
            desc.inputPrimitiveTopology = .triangle
            let depthStateDesc = MTLDepthStencilDescriptor()
            depthStateDesc.depthCompareFunction = .less
            depthStateDesc.isDepthWriteEnabled = true
            guard let d = device.makeTexture(descriptor: depthDesc),
                  let ds = device.makeDepthStencilState(descriptor: depthStateDesc)
            else { throw RendererError.setup("view bake") }
            depth = d
            depthState = ds
            pipeline = try device.makeRenderPipelineState(descriptor: desc)
        }

        func begin(_ cmd: MTLCommandBuffer, albedo: MTLTexture, normal: MTLTexture, first: Int) throws -> MTLRenderCommandEncoder {
            let views = impostorViews
            guard let a = albedo.makeTextureView(pixelFormat: albedo.pixelFormat, textureType: .type2DArray,
                                                 levels: 0..<1, slices: first..<(first + views)),
                  let nm = normal.makeTextureView(pixelFormat: normal.pixelFormat, textureType: .type2DArray,
                                                  levels: 0..<1, slices: first..<(first + views))
            else { throw RendererError.setup("view bake targets") }
            let pass = MTLRenderPassDescriptor()
            pass.renderTargetArrayLength = views
            pass.colorAttachments[0].texture = a
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
            pass.colorAttachments[0].storeAction = .store
            pass.colorAttachments[1].texture = nm
            pass.colorAttachments[1].loadAction = .clear
            pass.colorAttachments[1].clearColor = MTLClearColor(red: 0.5, green: 0.5, blue: 1, alpha: 0)
            pass.colorAttachments[1].storeAction = .store
            pass.depthAttachment.texture = depth
            pass.depthAttachment.loadAction = .clear
            pass.depthAttachment.clearDepth = 1
            pass.depthAttachment.storeAction = .dontCare
            guard let enc = cmd.makeRenderCommandEncoder(descriptor: pass) else { throw RendererError.setup("view bake pass") }
            enc.setRenderPipelineState(pipeline)
            enc.setDepthStencilState(depthState)
            enc.setCullMode(.none)
            return enc
        }
    }

    /// Bakes one 12 m patch (two to six trees) of each community's stand (Communities.table, at a middling site)
    /// from LOD0 trees in the impostors' `impostorViews` views (layer: community × views +
    /// view), with coverage-preserving mips, and returns each patch's half-width, cover,
    /// height and bounding-sphere radius.
    static func bakePatches(device: MTLDevice, library: MTLLibrary, vertices: MTLBuffer, indices: MTLBuffer,
                            meshes: [Mesh], extents: [SIMD4<Float>], cards: MTLTexture,
                            bark: MTLTexture) throws -> (albedo: MTLTexture, normal: MTLTexture, extents: [SIMD4<Float>]) {
        let views = impostorViews
        let half = Float(patchCell / 2)
        // Each community's trees, as instances around the patch centre.
        var trees: [[(instance: Instance, mesh: Int)]] = []
        var patchExtents: [SIMD4<Float>] = []
        for (k, entry) in Communities.table.enumerated() {
            var rng = SplitMix64(seed: UInt64(1000 + k))
            func random() -> Float { Float(Double.random(in: 0..<1, using: &rng)) }
            func pick(_ shares: [(plant: Plant, share: Double)]) -> Plant? {
                var r = Double(random())
                for s in shares { r -= s.share; if r < 0 { return s.plant } }
                return shares.last?.plant
            }
            var list: [(instance: Instance, mesh: Int)] = []
            var reach: Float = 0, top: Float = 0
            // The shrub layer only where it is the cover seen from afar: single shrubs end at
            // shrubRange, well before the patches start, and under a canopy they're hidden.
            let shrubs = entry.canopy == 0 || entry.channel == "biome-cliff" || entry.channel == "biome-cloud-shrubland"
            let layers = [(Communities.canopyCell, entry.canopy, entry.canopyShares)]
                + (shrubs ? [(Communities.shrubCell, entry.shrubs, entry.shrubShares)] : [])
            let cover = 1 - exp(-(entry.canopy * 25 + (shrubs ? entry.shrubs * 6 : 0)) * 1e-4)
            for (cell, density, shares) in layers {
                let c = Float(cell)
                let side = Int((2 * half / c).rounded(.up))
                for j in 0..<side {
                    for i in 0..<side {
                        let accept = random() < Float(density * cell * cell * 1e-4)
                        let x = -half + (Float(i) + random()) * c, y = -half + (Float(j) + random()) * c
                        guard accept, abs(x) < half, abs(y) < half, let plant = pick(shares) else { continue }
                        let variant = Int(random() * Float(Flora.variants)) % Flora.variants
                        let range = plant.heightRange
                        let height = Float(range.lowerBound + 0.6 * (range.upperBound - range.lowerBound)) * (0.75 + 0.4 * random())
                        let scale = height / Float(plant.referenceHeight)
                        let yaw = random() * 2 * .pi
                        let mesh = plant.rawValue * Flora.variants + variant
                        list.append((Instance(x: x, y: y, z: 0, scale: scale, cosYaw: cos(yaw), sinYaw: sin(yaw), leanX: 0, leanY: 0,
                                              fade: 0, tint: 0.85 + 0.3 * random(), phase: 0, height: height), mesh))
                        reach = Swift.max(reach, (x * x + y * y).squareRoot() + extents[mesh].x * scale)
                        top = Swift.max(top, extents[mesh].z * scale)
                    }
                }
            }
            trees.append(list)
            let height = list.isEmpty ? 0 : top * 1.02
            // The patch spans 0.15 × height below the ground (for slopes) to its height; its
            // bounding sphere sits about the middle of that.
            let span = 0.5 * (1 + patchFoot) * Swift.max(height, 1)
            patchExtents.append(SIMD4(reach, Float(cover), height, (reach * reach + span * span).squareRoot()))
        }
        let all = trees.flatMap { $0 }.map(\.instance)
        let (albedo, normal) = try viewArrays(device: device, layers: trees.count * views, label: "patch textures")
        let bake = try ViewBake(device: device, library: library, vertexFunction: "floraPatchBakeVertex")
        guard let instanceBuffer = device.makeBuffer(bytes: all.isEmpty ? [Instance(x: 0, y: 0, z: 0, scale: 1, cosYaw: 1, sinYaw: 0, leanX: 0, leanY: 0, fade: 0, tint: 1, phase: 0, height: 1)] : all,
                                                     length: Swift.max(all.count, 1) * MemoryLayout<Instance>.stride, options: .storageModeShared),
              let queue = device.makeCommandQueue(), let cmd = queue.makeCommandBuffer()
        else { throw RendererError.setup("patch bake") }
        var first = 0
        for (k, list) in trees.enumerated() {
            let enc = try bake.begin(cmd, albedo: albedo, normal: normal, first: k * views)
            var frame = SIMD4<Float>(patchExtents[k].w, patchCentre * Swift.max(patchExtents[k].z, 1), Float(views), 0)
            enc.setVertexBuffer(vertices, offset: 0, index: 2)
            enc.setVertexBuffer(instanceBuffer, offset: 0, index: 3)
            enc.setVertexBytes(&frame, length: 16, index: 4)
            enc.setFragmentTexture(cards, index: 6)
            enc.setFragmentTexture(bark, index: 7)
            // Instance (tree × views + view): each tree into every view's layer.
            for (t, tree) in list.enumerated() {
                let m = meshes[tree.mesh]
                enc.drawIndexedPrimitives(type: .triangle, indexCount: Int(m.indexCount), indexType: .uint32,
                                          indexBuffer: indices, indexBufferOffset: Int(m.indexStart) * 4, instanceCount: views,
                                          baseVertex: Int(m.baseVertex), baseInstance: (first + t) * views)
            }
            enc.endEncoding()
            first += list.count
        }
        cmd.commit()
        cmd.waitUntilCompleted()
        finishMips(albedo: albedo, normal: normal, layers: trees.count * views)
        return (albedo, normal, patchExtents)
    }

    /// A child card in a coarser patch's bake (FloraShaders' FloraPatchChild).
    struct PatchChild {
        var place: SIMD4<Float>     // x, y (m), scale, quarter turns
        var card: SIMD4<Float>      // centre height, sphere radius (m, at scale 1), tint, unused
    }

    /// Bakes each community's patch of the next level out, `patchMerge` × `patchMerge` cells
    /// of the level below, from its cards: placed, scaled, turned and tinted as floraPatches
    /// would scatter them, and dropped by the stand's crown cover where the level below drops
    /// them (`cover`; nil where it keeps every cell).
    static func bakeMerged(device: MTLDevice, library: MTLLibrary,
                           children: (albedo: MTLTexture, normal: MTLTexture, extents: [SIMD4<Float>]),
                           childCell: Float, cover: [Float]?, size: Int)
        throws -> (albedo: MTLTexture, normal: MTLTexture, extents: [SIMD4<Float>]) {
        let views = impostorViews, m = patchMerge
        var lists: [[PatchChild]] = []
        var extents: [SIMD4<Float>] = []
        for (k, e) in children.extents.enumerated() {
            var rng = SplitMix64(seed: UInt64(2000 + 100 * m + k) &+ UInt64(childCell))
            func random() -> Float { Float(Double.random(in: 0..<1, using: &rng)) }
            var list: [PatchChild] = []
            var reach: Float = 0, top: Float = 0
            for j in 0..<m {
                for i in 0..<m {
                    let keep = random() < 1.3 * (cover?[k] ?? 1)
                    let x = (Float(i) - Float(m - 1) / 2 + 0.9 * (random() - 0.5)) * childCell
                    let y = (Float(j) - Float(m - 1) / 2 + 0.9 * (random() - 0.5)) * childCell
                    let scale = 0.85 + 0.3 * random(), turn = Float(Int(random() * 4) % 4), tint = 0.9 + 0.2 * random()
                    guard keep, e.z > 0 else { continue }
                    list.append(PatchChild(place: SIMD4(x, y, scale, turn),
                                           card: SIMD4(patchCentre * Swift.max(e.z, 1), e.w, tint, 0)))
                    reach = Swift.max(reach, (x * x + y * y).squareRoot() + e.x * scale)
                    top = Swift.max(top, e.z * scale)
                }
            }
            lists.append(list)
            let height = list.isEmpty ? 0 : top
            let span = 0.5 * (1 + patchFoot) * Swift.max(height, 1)
            extents.append(SIMD4(reach, cover?[k] ?? e.y, height, (reach * reach + span * span).squareRoot()))
        }
        let all = lists.flatMap { $0 }
        let (albedo, normal) = try viewArrays(device: device, layers: lists.count * views, label: "merged patch textures", size: size)
        let bake = try ViewBake(device: device, library: library, vertexFunction: "floraPatchMergeVertex",
                                fragmentFunction: "floraPatchMergeFragment", size: size)
        guard let childBuffer = device.makeBuffer(bytes: all.isEmpty ? [PatchChild(place: .zero, card: .zero)] : all,
                                                  length: Swift.max(all.count, 1) * MemoryLayout<PatchChild>.stride,
                                                  options: .storageModeShared),
              let queue = device.makeCommandQueue(), let cmd = queue.makeCommandBuffer()
        else { throw RendererError.setup("merged patch bake") }
        var first = 0
        for (k, list) in lists.enumerated() {
            let enc = try bake.begin(cmd, albedo: albedo, normal: normal, first: k * views)
            var frame = SIMD4<Float>(extents[k].w, patchCentre * Swift.max(extents[k].z, 1), Float(views), 0)
            enc.setVertexBuffer(childBuffer, offset: first * MemoryLayout<PatchChild>.stride, index: 3)
            enc.setVertexBytes(&frame, length: 16, index: 4)
            // Each child reads its own community's views of the level below.
            guard let a = children.albedo.makeTextureView(pixelFormat: children.albedo.pixelFormat, textureType: .type2DArray,
                                                          levels: 0..<children.albedo.mipmapLevelCount, slices: k * views..<(k + 1) * views),
                  let n = children.normal.makeTextureView(pixelFormat: children.normal.pixelFormat, textureType: .type2DArray,
                                                          levels: 0..<children.normal.mipmapLevelCount, slices: k * views..<(k + 1) * views)
            else { throw RendererError.setup("merged patch sources") }
            enc.setFragmentTexture(a, index: 6)
            enc.setFragmentTexture(n, index: 7)
            if !list.isEmpty {
                enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6, instanceCount: list.count * views)
            }
            enc.endEncoding()
            first += list.count
        }
        cmd.commit()
        cmd.waitUntilCompleted()
        finishMips(albedo: albedo, normal: normal, layers: lists.count * views)
        return (albedo, normal, extents)
    }

    /// Baked view `k`'s direction (towards its viewer) and image right and up, as
    /// FloraShaders' floraImpostorDirection and floraImpostorBasis have them.
    static func impostorView(_ k: Int) -> (d: SIMD3<Float>, right: SIMD3<Float>, up: SIMD3<Float>) {
        let g = Float(impostorGrid - 1)
        let e = SIMD2(Float(k % impostorGrid), Float(k / impostorGrid)) / g * 2 - 1
        let t = 0.5 * SIMD2(e.x + e.y, e.x - e.y)
        let d = simd_normalize(SIMD3(t.x, t.y, Swift.max(1 - abs(t.x) - abs(t.y), 0)))
        var r = SIMD3<Float>(-d.y, d.x, 0)
        r = simd_length(r) > 1e-4 ? simd_normalize(r) : SIMD3(1, 0, 0)
        return (d, r, simd_cross(d, r))
    }

    /// Per community and view (layout community × views + view, two entries each): what a
    /// view's rays through a patch's canopy layer (its cell, `cell` m square, from the ground
    /// to its height) meet. First its mean linear colour and the share of those rays that
    /// hit leaves; then the leaves' mean world normal over flat ground (shorter the more
    /// they vary) and mean AO.
    static func patchViewStats(albedo: MTLTexture, normal: MTLTexture, extents: [SIMD4<Float>], cell: Float) -> [SIMD4<Float>] {
        let n = albedo.width, views = impostorViews
        let linear: [Float] = (0..<256).map {
            let v = Float($0) / 255
            return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4)
        }
        var out: [SIMD4<Float>] = []
        var a = [UInt8](repeating: 0, count: n * n * 4), b = a
        for (g, e) in extents.enumerated() {
            let radius = e.w, centre = patchCentre * Swift.max(e.z, 1), half = cell / 2, top = Swift.max(e.z, 1)
            for v in 0..<views {
                let layer = g * views + v
                albedo.getBytes(&a, bytesPerRow: n * 4, bytesPerImage: n * n * 4, from: MTLRegionMake2D(0, 0, n, n),
                                mipmapLevel: 0, slice: layer)
                normal.getBytes(&b, bytesPerRow: n * 4, bytesPerImage: n * n * 4, from: MTLRegionMake2D(0, 0, n, n),
                                mipmapLevel: 0, slice: layer)
                let (d, r, up) = impostorView(v)
                var colour = SIMD3<Float>(repeating: 0), world = SIMD3<Float>(repeating: 0)
                var ao: Float = 0, weight: Float = 0, rays: Float = 0
                for j in 0..<n {
                    for i in 0..<n {
                        let x = (Float(i) + 0.5) / Float(n) * 2 - 1, y = 1 - (Float(j) + 0.5) / Float(n) * 2
                        let o = radius * (x * r + y * up) + SIMD3(0, 0, centre)
                        // The ray o + s·d through the box [−half, half]² × [0, top]?
                        var near = -Float.infinity, far = Float.infinity
                        let lo = SIMD3(-half, -half, 0), hi = SIMD3(half, half, top)
                        for c in 0..<3 {
                            if abs(d[c]) < 1e-6 {
                                if o[c] < lo[c] || o[c] > hi[c] { near = 1; far = 0 }
                            } else {
                                let t0 = (lo[c] - o[c]) / d[c], t1 = (hi[c] - o[c]) / d[c]
                                near = Swift.max(near, Swift.min(t0, t1))
                                far = Swift.min(far, Swift.max(t0, t1))
                            }
                        }
                        guard near <= far else { continue }
                        rays += 1
                        let p = (j * n + i) * 4
                        let w = Float(a[p + 3]) / 255
                        guard w > 0 else { continue }
                        let ox = Float(b[p]) / 255 * 2 - 1, oy = Float(b[p + 1]) / 255 * 2 - 1
                        var m = SIMD3(ox, oy, 1 - abs(ox) - abs(oy))
                        if m.z < 0 {
                            m = SIMD3((1 - abs(oy)) * (ox >= 0 ? 1 : -1), (1 - abs(ox)) * (oy >= 0 ? 1 : -1), m.z)
                        }
                        m = simd_normalize(m)
                        colour += w * SIMD3(linear[Int(a[p])], linear[Int(a[p + 1])], linear[Int(a[p + 2])])
                        world += w * (m.x * r + m.y * up + m.z * d)
                        ao += w * Float(b[p + 2]) / 255
                        weight += w
                    }
                }
                if weight > 0 {
                    out.append(SIMD4(colour / weight, Swift.min(weight / Swift.max(rays, 1), 1)))
                    out.append(SIMD4(world / weight, ao / weight))
                } else {
                    out.append(SIMD4(0, 0, 0, 0))
                    out.append(SIMD4(0, 0, 1, 1))
                }
            }
        }
        return out
    }

    /// Per community (its run of `impostorViews` layers): the coverage-weighted mean linear
    /// albedo and AO of what its patch views show.
    static func patchMeans(albedo: MTLTexture, normal: MTLTexture) -> [SIMD4<Float>] {
        let n = albedo.width, views = impostorViews
        let groups = albedo.arrayLength / views
        let linear: [Float] = (0..<256).map {
            let v = Float($0) / 255
            return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4)
        }
        return (0..<groups).map { g in
            var sum = SIMD4<Float>(repeating: 0), weight: Float = 0
            var a = [UInt8](repeating: 0, count: n * n * 4), b = a
            for v in 0..<views {
                let layer = g * views + v
                albedo.getBytes(&a, bytesPerRow: n * 4, bytesPerImage: n * n * 4, from: MTLRegionMake2D(0, 0, n, n),
                                mipmapLevel: 0, slice: layer)
                normal.getBytes(&b, bytesPerRow: n * 4, bytesPerImage: n * n * 4, from: MTLRegionMake2D(0, 0, n, n),
                                mipmapLevel: 0, slice: layer)
                for p in 0..<(n * n) {
                    let w = Float(a[p * 4 + 3]) / 255
                    guard w > 0 else { continue }
                    sum += w * SIMD4(linear[Int(a[p * 4])], linear[Int(a[p * 4 + 1])], linear[Int(a[p * 4 + 2])],
                                     Float(b[p * 4 + 2]) / 255)
                    weight += w
                }
            }
            return weight > 0 ? sum / weight : SIMD4(0.05, 0.08, 0.03, 0.7)
        }
    }

    /// Mip chains for baked views (coverage-preserving for the albedo's alpha), on the CPU,
    /// every layer at once: each slice is read and written on its own.
    static func finishMips(albedo: MTLTexture, normal: MTLTexture, layers: Int) {
        let n = albedo.width
        let jobs = (0..<layers).flatMap { layer in [(layer, albedo, true), (layer, normal, false)] }
        DispatchQueue.concurrentPerform(iterations: jobs.count) { j in
            let (layer, texture, coverage) = jobs[j]
            var base = [UInt8](repeating: 0, count: n * n * 4)
            texture.getBytes(&base, bytesPerRow: n * 4, bytesPerImage: n * n * 4,
                             from: MTLRegionMake2D(0, 0, n, n), mipmapLevel: 0, slice: layer)
            let mips = FloraTextures.mipChain(base, size: n, preserveCoverage: coverage, linearData: !coverage)
            for (level, texels) in mips.enumerated() where level > 0 {
                let m = Swift.max(1, n >> level)
                texture.replace(region: MTLRegionMake2D(0, 0, m, m), mipmapLevel: level, slice: layer, withBytes: texels,
                                bytesPerRow: m * 4, bytesPerImage: m * m * 4)
            }
        }
    }

    static func textureArray(device: MTLDevice, images: [FloraTextures.Image],
                             format: MTLPixelFormat = .rgba8Unorm_srgb) throws -> MTLTexture {
        guard let size = images.first?.size else { throw RendererError.setup("flora textures") }
        let desc = MTLTextureDescriptor()
        desc.textureType = .type2DArray
        desc.pixelFormat = format
        desc.width = size
        desc.height = size
        desc.arrayLength = images.count
        desc.mipmapLevelCount = images[0].mips.count
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        guard let t = device.makeTexture(descriptor: desc) else { throw RendererError.setup("flora texture array") }
        for (slice, image) in images.enumerated() {
            guard image.size == size else { throw RendererError.setup("flora textures differ in size") }
            for (level, texels) in image.mips.enumerated() {
                let n = Swift.max(1, size >> level)
                t.replace(region: MTLRegionMake2D(0, 0, n, n), mipmapLevel: level, slice: slice, withBytes: texels,
                          bytesPerRow: n * 4, bytesPerImage: n * n * 4)
            }
        }
        return t
    }

    static func biomeTextures(device: MTLDevice, maps: FloraMaps?) throws -> [MTLTexture] {
        let w = maps?.weights.first?.width ?? 1, h = maps?.weights.first?.height ?? 1
        return try (0..<3).map { k in
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: w, height: h, mipmapped: false)
            d.usage = [.shaderRead]
            d.storageMode = .shared
            guard let t = device.makeTexture(descriptor: d) else { throw RendererError.setup("biome textures") }
            var texels = [Float](repeating: 0, count: w * h * 4)
            if let maps {
                for c in 0..<4 {
                    let channel = 4 * k + c
                    if channel < maps.weights.count {
                        let g = maps.weights[channel]
                        guard g.width == w, g.height == h else { continue }
                        for i in 0..<(w * h) { texels[4 * i + c] = g.values[i] }
                    } else if channel == 11 {
                        // Site factor: from the bake where it has one, middling elsewhere.
                        let site = maps.site.flatMap { $0.width == w && $0.height == h ? $0 : nil }
                        for i in 0..<(w * h) { texels[4 * i + c] = site?.values[i] ?? 0.5 }
                    }
                }
            }
            texels.withUnsafeBytes { raw in
                t.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: raw.baseAddress!, bytesPerRow: w * 16)
            }
            return t
        }
    }

    /// The scatter's settings for this frame (FloraParams in the shader).
    func params(eye: SIMD3<Double>, viewProjection m: simd_float4x4) -> [SIMD4<Float>] {
        func row(_ i: Int) -> SIMD4<Float> { SIMD4(m.columns.0[i], m.columns.1[i], m.columns.2[i], m.columns.3[i]) }
        let r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3)
        var out: [SIMD4<Float>] = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2].map { p in
            let l = simd_length(SIMD3(p.x, p.y, p.z))
            return l > 0 ? p / l : p
        }
        let canopyCell = Float(Communities.canopyCell), shrubCell = Float(Communities.shrubCell)
        out.append(SIMD4(canopyCell, shrubCell, canopyRange, shrubRange))
        out.append(SIMD4(lod0Distance, 0, seaLevel, domainSize))
        out.append(SIMD4(lod1Distance, fadeStep, Float(scatterFrame % 65535 + 1), 0))
        // A little past the ranges, where plants leaving them fade out (kLodHysteresis).
        let canopyCells = Int((2.2 * canopyRange / canopyCell).rounded(.up)) + 2
        let shrubCells = Int((2.2 * shrubRange / shrubCell).rounded(.up)) + 2
        func origin(_ cell: Float, _ cells: Int) -> SIMD2<Float> {
            SIMD2((Float(eye.x) / cell).rounded(.down) - Float(cells / 2), (Float(eye.y) / cell).rounded(.down) - Float(cells / 2))
        }
        let oc = origin(canopyCell, canopyCells), os = origin(shrubCell, shrubCells)
        out.append(SIMD4(oc.x, oc.y, os.x, os.y))
        out.append(SIMD4(Float(canopyCells), Float(shrubCells), Float(FloraRenderer.capacity), Float(seed % 65536)))
        return out + FloraRenderer.scatterTables()
    }

    /// Where `params` has FloraParams.counts.
    static let countsParam = 10

    /// float4s of cumulative shares per community and layer (FloraParams.canopyShare): room
    /// for 4 × this many plants, the last slot kept for the always-pick sentinel.
    static let shareVectors = 4
    /// Where the plant sizes start in `scatterTables` (after the densities and both layers'
    /// shares).
    static var plantTableStart: Int { Communities.table.count * (1 + 2 * shareVectors) }

    /// FloraParams' tables after `counts` (community, canopyShare, shrubShare, plant): the
    /// densities, cumulative shares and plant sizes the scatter picks with. TreeTrunks picks
    /// from the same numbers on the CPU.
    static func scatterTables() -> [SIMD4<Float>] {
        var out: [SIMD4<Float>] = []
        for e in Communities.table { out.append(SIMD4(Float(e.canopy), Float(e.shrubs), 0, 0)) }
        func cumulative(_ shares: [(plant: Plant, share: Double)]) -> [SIMD4<Float>] {
            let n = 4 * shareVectors
            var c = [Float](repeating: 0, count: n)
            for plant in Plant.allCases {
                c[plant.rawValue] = Float(shares.first { $0.plant == plant }?.share ?? 0)
            }
            var sum: Float = 0
            for i in 0..<n {
                sum += c[i]
                c[i] = sum
            }
            // A layer with no stems never picks; one with stems always does.
            if sum > 0 { c[n - 1] = 2 }
            return (0..<shareVectors).map { SIMD4(c[4 * $0], c[4 * $0 + 1], c[4 * $0 + 2], c[4 * $0 + 3]) }
        }
        for e in Communities.table { out += cumulative(e.canopyShares) }
        for e in Communities.table { out += cumulative(e.shrubShares) }
        for plant in Plant.allCases {
            // Canopy trees on slopes to ~40°, shrubs and ferns to ~55°: pali walls are the far
            // canopy shading's (paliWall), with no trees standing off them.
            let steepest: Float = plant == .ohia || plant == .koa || plant == .loulu ? 0.84 : 1.43
            out.append(SIMD4(Float(plant.heightRange.lowerBound), Float(plant.heightRange.upperBound),
                             Float(plant.referenceHeight), steepest))
        }
        return out
    }

    /// LOD fade progress this frame, in 4095ths of a fade.
    var fadeStep: Float = 0

    /// Builds this frame's instances: clears the bucket counts, scatters both layers and
    /// writes the indirect draw arguments. Specimen sheets write theirs once instead.
    /// Last frame's pyramid as the shaders' FloraHzb, unless the camera has moved 2 m or
    /// turned 3° since (then all zero: nothing is occluded). Shared with the ground cover.
    func hzbInfo(eye: SIMD3<Double>, forward: SIMD3<Float>) -> [SIMD4<Float>] {
        var info = [SIMD4<Float>](repeating: .zero, count: 6)
        if let h = hzbState, let hzb, simd_distance(h.eye, eye) < 2,
           simd_dot(simd_normalize(h.forward), simd_normalize(forward)) > 0.9986 {
            info[0] = h.viewProjection.columns.0
            info[1] = h.viewProjection.columns.1
            info[2] = h.viewProjection.columns.2
            info[3] = h.viewProjection.columns.3
            info[4] = SIMD4(Float(h.eye.x), Float(h.eye.y), Float(h.eye.z), 1)
            info[5] = SIMD4(Float(hzb.width), Float(hzb.height), Float(hzb.mipmapLevelCount), h.scaleY)
        }
        return info
    }

    /// Builds the pyramid from this frame's depth prepass, for next frame's scatter.
    func buildHzb(_ cmd: MTLCommandBuffer, depth: MTLTexture, viewProjection: simd_float4x4, eye: SIMD3<Double>,
                  forward: SIMD3<Float>) {
        guard specimens == nil else { return }
        let w = Swift.max(1, (depth.width + 1) / 2), h = Swift.max(1, (depth.height + 1) / 2)
        if hzb?.width != w || hzb?.height != h {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: w, height: h, mipmapped: true)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            hzb = device.makeTexture(descriptor: d)
            hzbLevels = hzb.map { t in
                (0..<t.mipmapLevelCount).compactMap { t.makeTextureView(pixelFormat: .r32Float, textureType: .type2D,
                                                                         levels: $0..<($0 + 1), slices: 0..<1) }
            } ?? []
            hzbState = nil
        }
        guard let hzb, hzbLevels.count == hzb.mipmapLevelCount, let enc = cmd.makeComputeCommandEncoder() else { return }
        enc.label = "tree occlusion pyramid"
        let group = MTLSize(width: 8, height: 8, depth: 1)
        enc.setComputePipelineState(hzbFirst)
        enc.setTexture(depth, index: 0)
        enc.setTexture(hzbLevels[0], index: 1)
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: group)
        enc.setComputePipelineState(hzbDown)
        for level in 1..<hzbLevels.count {
            enc.setTexture(hzbLevels[level - 1], index: 0)
            enc.setTexture(hzbLevels[level], index: 1)
            let t = hzbLevels[level]
            enc.dispatchThreads(MTLSize(width: t.width, height: t.height, depth: 1), threadsPerThreadgroup: group)
        }
        enc.endEncoding()
        // The lens's y scale (TerrainRenderer's 60° field of view), for sizing plants on screen.
        hzbState = (viewProjection, eye, forward, Float(1 / tan(Double.pi / 6)))
    }

    func scatter(_ cmd: MTLCommandBuffer, uniforms: inout TerrainRenderer.Uniforms, eye: SIMD3<Double>,
                 forward: SIMD3<Float>, viewProjection: simd_float4x4, terrainParams: TerrainRenderer.TerrainParams, detail: TerrainDetail,
                 pages: MTLBuffer, tiles: MTLTexture) {
        if specimens != nil { return }
        let now = CACurrentMediaTime()
        let dt = fixedFrameTime ?? lastScatter.map { Swift.min(Swift.max(now - $0, 0), 0.1) } ?? 0
        lastScatter = now
        scatterFrame += 1
        fadeStep = Float((dt / fadeTime * 4095).rounded(.up))
        guard let blit = cmd.makeBlitCommandEncoder() else { return }
        blit.label = "flora clear"
        blit.fill(buffer: counts, range: 0..<counts.length, value: 0)
        for p in patchLevels { blit.fill(buffer: p.counts, range: 0..<p.counts.length, value: 0) }
        blit.endEncoding()
        guard let enc = cmd.makeComputeCommandEncoder() else { return }
        enc.label = "flora scatter"
        var p = params(eye: eye, viewProjection: viewProjection)
        var t = terrainParams
        var d = detail.params
        enc.setComputePipelineState(scatterPipeline)
        enc.setBytes(&uniforms, length: MemoryLayout<TerrainRenderer.Uniforms>.stride, index: 0)
        enc.setBytes(&p, length: p.count * 16, index: 1)
        enc.setBytes(&t, length: MemoryLayout<TerrainRenderer.TerrainParams>.stride, index: 2)
        enc.setBytes(&d, length: MemoryLayout<TerrainDetail.Params>.stride, index: 3)
        enc.setBuffer(pages, offset: 0, index: 4)
        enc.setBuffer(counts, offset: 0, index: 5)
        enc.setBuffer(instances, offset: 0, index: 6)
        enc.setBuffer(lodKeys, offset: 0, index: 10)
        enc.setBuffer(lodValues, offset: 0, index: 11)
        enc.setBuffer(structures, offset: 0, index: StructureLookup.bufferIndex)
        var info = hzbInfo(eye: eye, forward: forward)
        enc.setBytes(&info, length: info.count * 16, index: 12)
        enc.setTexture(hzb ?? biomes[0], index: 5)
        enc.setTexture(tiles, index: 0)
        enc.setTexture(detail.texture, index: 1)
        enc.setTextures(biomes, range: 2..<5)
        enc.setTexture(detail.rockMap, index: 7)
        let group = MTLSize(width: 8, height: 8, depth: 1)
        for layer in 0..<2 {
            var l = UInt32(layer)
            enc.setBytes(&l, length: 4, index: 7)
            let side = Int(layer == 0 ? p[10].x : p[10].y)
            enc.dispatchThreads(MTLSize(width: side, height: side, depth: 1), threadsPerThreadgroup: group)
        }
        enc.setComputePipelineState(argumentsPipeline)
        enc.setBuffer(meshes, offset: 0, index: 8)
        enc.setBuffer(arguments, offset: 0, index: 9)
        enc.dispatchThreads(MTLSize(width: FloraRenderer.buckets, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        // Stand patches from the single trees' end, level by level, out to `patchRange`.
        var quad = patchQuad
        for (level, p) in patchLevels.enumerated() {
            let cells = Int((2.2 * p.range / p.cell).rounded(.up)) + 2
            let po = SIMD2((Float(eye.x) / p.cell).rounded(.down) - Float(cells / 2),
                           (Float(eye.y) / p.cell).rounded(.down) - Float(cells / 2))
            var pp: [SIMD4<Float>] = [SIMD4(po.x, po.y, Float(cells), 0),
                                      SIMD4(level == 0 ? canopyRange : patchLevels[level - 1].range, p.range, Float(p.capacity), p.cell),
                                      SIMD4(Float(level), level == 0 ? 1 : 0, level == patchLevels.count - 1 ? 1 : 0, 0)]
            enc.setComputePipelineState(patchScatter)
            enc.setBuffer(p.counts, offset: 0, index: 5)
            enc.setBuffer(p.instances, offset: 0, index: 6)
            enc.setBytes(&pp, length: pp.count * 16, index: 7)
            enc.setBuffer(p.extents, offset: 0, index: 8)
            enc.dispatchThreads(MTLSize(width: cells, height: cells, depth: 1), threadsPerThreadgroup: group)
            enc.setComputePipelineState(patchArgumentsPipeline)
            enc.setBytes(&quad, length: MemoryLayout<Mesh>.stride, index: 8)
            enc.setBuffer(p.arguments, offset: 0, index: 9)
            enc.dispatchThreads(MTLSize(width: Communities.table.count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 1, depth: 1))
        }
        enc.endEncoding()
    }

    /// Fits this frame's cascades to the view, scatters the trees that overlap each, and
    /// draws them into its shadow map (same vertex code and alpha test as the prepass).
    func renderShadows(_ cmd: MTLCommandBuffer, uniforms: inout TerrainRenderer.Uniforms, eye: SIMD3<Double>,
                       forward: SIMD3<Float>, sun: SIMD3<Double>, aspect: Double,
                       terrainParams: TerrainRenderer.TerrainParams, detail: TerrainDetail, pages: MTLBuffer, tiles: MTLTexture) {
        guard let casters, specimens == nil else { return }
        let look = ShadowCascades.normalized(SIMD3(Double(forward.x), Double(forward.y), Double(forward.z)))
        let fresh = ShadowCascades.fit(eye: eye, forward: look, sun: sun, splits: cascadeSplits, tanHalfFovY: tan(Double.pi / 6),
                                       aspect: aspect, resolutions: cascadeSizes, casterReach: casterReach(sun: sun))
        shadowFrame += 1
        var redraw = [Bool](repeating: true, count: fresh.count)
        var cascades = fresh
        for c in 1..<fresh.count {
            guard let drawn = drawnCascades[c] else { continue }
            let still = simd_distance(drawn.eye, eye) < 2 && ShadowCascades.dot(drawn.forward, look) > 0.9986
                && ShadowCascades.dot(drawn.sun, sun) > 0.999_999 * simd_length(drawn.sun) * simd_length(sun)
            if still && shadowFrame % 2 != c % 2 {
                redraw[c] = false
                cascades[c] = drawn.cascade.rebased(from: drawn.eye, to: eye)
            }
        }
        for c in 0..<fresh.count where redraw[c] { drawnCascades[c] = (fresh[c], eye, look, sun) }
        var shadow: [SIMD4<Float>] = []
        for c in cascades {
            let rows = c.clipRows.map { r in SIMD4(Float(r.x), Float(r.y), Float(r.z), Float(r.w)) }
            shadow += rows
            shadow.append(SIMD4(Float(c.texel), Float(c.depthRange), Float(c.split), Float(c.radius)))
        }
        let n = Float(FloraRenderer.shadowMapSize)
        shadow.append(SIMD4(shadowRange, Float(cascadeSizes[0]) / n, Float(cascadeSizes[1]) / n, Float(cascadeSizes[2]) / n))
        shadowParams = shadow

        guard let blit = cmd.makeBlitCommandEncoder() else { return }
        blit.label = "tree casters clear"
        blit.fill(buffer: casters.counts, range: 0..<casters.counts.length, value: 0)
        blit.endEncoding()
        guard let enc = cmd.makeComputeCommandEncoder() else { return }
        enc.label = "tree casters"
        var p = params(eye: eye, viewProjection: matrix_identity_float4x4)
        var t = terrainParams
        var d = detail.params
        let reach = shadowRange + casterMargin
        let shrubReach = Swift.min(shrubRange, reach)
        let canopyCell = Float(Communities.canopyCell), shrubCell = Float(Communities.shrubCell)
        let canopyCells = Int((2 * reach / canopyCell).rounded(.up)) + 2
        let shrubCells = Int((2 * shrubReach / shrubCell).rounded(.up)) + 2
        func origin(_ cell: Float, _ cells: Int) -> SIMD2<Float> {
            SIMD2((Float(eye.x) / cell).rounded(.down) - Float(cells / 2), (Float(eye.y) / cell).rounded(.down) - Float(cells / 2))
        }
        let oc = origin(canopyCell, canopyCells), os = origin(shrubCell, shrubCells)
        var sp: [SIMD4<Float>] = [SIMD4(oc.x, oc.y, os.x, os.y),
                                  SIMD4(Float(canopyCells), Float(shrubCells), reach, shrubReach),
                                  SIMD4(redraw.map { $0 ? Float(1) : 0 } + [0])]
        enc.setComputePipelineState(casters.scatter)
        enc.setBytes(&uniforms, length: MemoryLayout<TerrainRenderer.Uniforms>.stride, index: 0)
        enc.setBytes(&p, length: p.count * 16, index: 1)
        enc.setBytes(&t, length: MemoryLayout<TerrainRenderer.TerrainParams>.stride, index: 2)
        enc.setBytes(&d, length: MemoryLayout<TerrainDetail.Params>.stride, index: 3)
        enc.setBuffer(pages, offset: 0, index: 4)
        enc.setBuffer(casters.counts, offset: 0, index: 5)
        enc.setBuffer(casters.instances, offset: 0, index: 6)
        enc.setBytes(&sp, length: sp.count * 16, index: 8)
        enc.setBytes(&shadow, length: shadow.count * 16, index: 9)
        enc.setBuffer(structures, offset: 0, index: StructureLookup.bufferIndex)
        enc.setTexture(tiles, index: 0)
        enc.setTexture(detail.texture, index: 1)
        enc.setTextures(biomes, range: 2..<5)
        enc.setTexture(detail.rockMap, index: 7)
        let group = MTLSize(width: 8, height: 8, depth: 1)
        for layer in 0..<2 {
            var l = UInt32(layer)
            enc.setBytes(&l, length: 4, index: 7)
            let side = layer == 0 ? canopyCells : shrubCells
            enc.dispatchThreads(MTLSize(width: side, height: side, depth: 1), threadsPerThreadgroup: group)
        }
        enc.setComputePipelineState(casters.arguments)
        enc.setBuffer(meshes, offset: 0, index: 8)
        enc.setBuffer(casters.drawArguments, offset: 0, index: 9)
        enc.dispatchThreads(MTLSize(width: FloraRenderer.casterBuckets, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()

        let perCascade = FloraRenderer.plantBuckets
        for (c, cascade) in cascades.enumerated() where redraw[c] {
            let pass = MTLRenderPassDescriptor()
            pass.depthAttachment.texture = casters.maps
            pass.depthAttachment.slice = c
            pass.depthAttachment.loadAction = .clear
            pass.depthAttachment.clearDepth = 1
            pass.depthAttachment.storeAction = .store
            guard let draw = cmd.makeRenderCommandEncoder(descriptor: pass) else { return }
            draw.label = "tree shadow map \(c)"
            draw.setDepthStencilState(casters.depthState)
            draw.setCullMode(.none)
            let side = Double(cascadeSizes[c])
            draw.setViewport(MTLViewport(originX: 0, originY: 0, width: side, height: side, znear: 0, zfar: 1))
            // Leaf cards seen edge-on from the sun get a slope-scaled bias, up to 0.3 m.
            draw.setDepthBias(0, slopeScale: 1.0, clamp: Float(0.3 / cascade.depthRange))
            var cu = uniforms
            cu.viewProjection = simd_float4x4(rows: [shadow[4 * c], shadow[4 * c + 1], shadow[4 * c + 2], SIMD4(0, 0, 0, 1)])
            draw.setVertexBytes(&cu, length: MemoryLayout<TerrainRenderer.Uniforms>.stride, index: 1)
            draw.setVertexBuffer(vertices, offset: 0, index: 2)
            draw.setVertexBuffer(casters.instances, offset: 0, index: 3)
            draw.setFragmentTexture(cards, index: 6)
            let dither = cascade.ditherOffset(eye: eye)
            var ditherOffset = SIMD2<Float>(Float(dither.x), Float(dither.y))
            draw.setFragmentBytes(&ditherOffset, length: 8, index: 0)
            var capacity = UInt32(FloraRenderer.capacity)
            draw.setVertexBuffer(impostorExtents, offset: 0, index: 4)
            draw.setVertexBytes(&capacity, length: 4, index: 5)
            draw.setFragmentTexture(impostorAlbedo, index: 10)
            // Meshes nearest LOD first, then the impostors.
            for impostors in [false, true] {
                draw.setRenderPipelineState(impostors ? casters.impostorPipeline : casters.pipeline)
                for b in 0..<perCascade where (b % FloraRenderer.lodBuckets == Flora.lods) == impostors {
                    draw.drawIndexedPrimitives(type: .triangle, indexType: .uint32, indexBuffer: indices, indexBufferOffset: 0,
                                               indirectBuffer: casters.drawArguments, indirectBufferOffset: (c * perCascade + b) * 20)
                }
            }
            draw.endEncoding()
        }
    }

    /// How far beyond a cascade towards the sun its casters are kept (metres along the
    /// light): no tree top stands more than ~45 m above the ground it shades, which it
    /// reaches 45 / sin(elevation) m down the light.
    func casterReach(sun: SIMD3<Double>) -> Double {
        let l = ShadowCascades.normalized(sun)
        return Swift.min(300, 45 / Swift.max(l.z, 0.15))
    }

    /// Tree instances drawn into each shadow map last frame, and their triangles. Only
    /// meaningful once that frame has completed.
    func casterCounts() -> [(instances: Int, triangles: Int)] {
        guard let casters else { return [] }
        let args = casters.drawArguments.contents().bindMemory(to: UInt32.self, capacity: FloraRenderer.casterBuckets * 5)
        let perCascade = FloraRenderer.plantBuckets
        return (0..<FloraRenderer.cascadeCount).map { c in
            var n = 0, tris = 0
            for k in 0..<perCascade {
                let count = Int(args[(c * perCascade + k) * 5 + 1])
                n += count
                tris += count * triangles[k]
            }
            return (n, tris)
        }
    }

    /// Places `specimens` and writes their draw arguments; the scatter stays off.
    func place(_ list: [Specimen]) {
        specimens = list
        let table = meshes.contents().bindMemory(to: Mesh.self, capacity: FloraRenderer.buckets)
        let out = instances.contents().bindMemory(to: Instance.self, capacity: FloraRenderer.buckets * FloraRenderer.capacity)
        let args = arguments.contents().bindMemory(to: UInt32.self, capacity: FloraRenderer.buckets * 5)
        let count = counts.contents().bindMemory(to: UInt32.self, capacity: FloraRenderer.buckets)
        for b in 0..<FloraRenderer.buckets { count[b] = 0 }
        for s in list {
            let bucket = s.plant.map { ($0.rawValue * Flora.variants + s.variant) * FloraRenderer.lodBuckets + s.lod }
                ?? FloraRenderer.plantBuckets
            let k = Int(count[bucket])
            guard k < FloraRenderer.capacity else { continue }
            let reference = Float(s.plant?.referenceHeight ?? 1.7)
            out[bucket * FloraRenderer.capacity + k] = Instance(
                x: s.position.x, y: s.position.y, z: s.position.z, scale: s.height / reference,
                cosYaw: cos(s.yaw), sinYaw: sin(s.yaw), leanX: 0, leanY: 0, fade: 0, tint: 1, phase: Float(k), height: s.height)
            count[bucket] += 1
        }
        for b in 0..<FloraRenderer.buckets {
            let m = table[b]
            args[b * 5] = m.indexCount
            args[b * 5 + 1] = count[b]
            args[b * 5 + 2] = m.indexStart
            args[b * 5 + 3] = UInt32(bitPattern: m.baseVertex)
            args[b * 5 + 4] = UInt32(b * FloraRenderer.capacity)
        }
    }

    /// The mesh buckets (both LODs and the figure), then the impostors with their pipeline.
    func draw(_ enc: MTLRenderCommandEncoder, impostors: MTLRenderPipelineState, patches: MTLRenderPipelineState) {
        enc.setVertexBuffer(vertices, offset: 0, index: 2)
        enc.setVertexBuffer(instances, offset: 0, index: 3)
        enc.setFragmentTexture(cards, index: 6)
        // Nearest LOD first, so the depth test rejects more of the farther trees' cards.
        let order = (0..<Flora.lods).flatMap { lod in
            stride(from: lod, to: FloraRenderer.plantBuckets, by: FloraRenderer.lodBuckets)
        } + [FloraRenderer.plantBuckets]
        for b in order {
            enc.drawIndexedPrimitives(type: .triangle, indexType: .uint32, indexBuffer: indices, indexBufferOffset: 0,
                                      indirectBuffer: arguments, indirectBufferOffset: b * 20)
        }
        enc.setRenderPipelineState(impostors)
        var capacity = UInt32(FloraRenderer.capacity)
        enc.setVertexBuffer(impostorExtents, offset: 0, index: 4)
        enc.setVertexBytes(&capacity, length: 4, index: 5)
        enc.setFragmentTexture(impostorAlbedo, index: 10)
        enc.setFragmentTexture(impostorNormal, index: 11)
        for b in stride(from: Flora.lods, to: FloraRenderer.plantBuckets, by: FloraRenderer.lodBuckets) {
            enc.drawIndexedPrimitives(type: .triangle, indexType: .uint32, indexBuffer: indices, indexBufferOffset: 0,
                                      indirectBuffer: arguments, indirectBufferOffset: b * 20)
        }
        enc.setRenderPipelineState(patches)
        for p in patchLevels {
            var patchCapacity = UInt32(p.capacity)
            enc.setVertexBuffer(p.instances, offset: 0, index: 3)
            enc.setVertexBuffer(p.extents, offset: 0, index: 4)
            enc.setVertexBytes(&patchCapacity, length: 4, index: 5)
            enc.setFragmentTexture(p.albedo, index: 10)
            enc.setFragmentTexture(p.normal, index: 11)
            for b in 0..<Communities.table.count {
                enc.drawIndexedPrimitives(type: .triangle, indexType: .uint32, indexBuffer: indices, indexBufferOffset: 0,
                                          indirectBuffer: p.arguments, indirectBufferOffset: b * 20)
            }
        }
    }

    /// Trees in the depth prepass, after the terrain (same depth state and uniforms).
    func drawPrepass(_ enc: MTLRenderCommandEncoder) {
        enc.setRenderPipelineState(prepassPipeline)
        draw(enc, impostors: impostorPrepassPipeline, patches: patchPrepassPipeline)
    }

    /// Trees in the shading pass, after the terrain: the terrain's fragment textures stay
    /// bound (sky view, clouds, cloud shadows, traced sun); these add the plant textures
    /// and the ground's sky visibility and horizon map.
    /// `barkRelief`: the near bark's parallax (ParallaxParams).
    func drawShading(_ enc: MTLRenderCommandEncoder, skyVisibility: MTLTexture, horizons: MTLTexture,
                     barkRelief: SIMD4<Float>) {
        var relief = barkRelief
        enc.setFragmentBytes(&relief, length: 16, index: 5)
        enc.setRenderPipelineState(shadePipeline)
        enc.setDepthStencilState(shadeDepthState)
        enc.setFragmentTexture(bark, index: 7)
        enc.setFragmentTexture(skyVisibility, index: 8)
        enc.setFragmentTexture(horizons, index: 9)
        draw(enc, impostors: impostorShadePipeline, patches: patchShadePipeline)
    }

    /// Instances drawn last frame (both LODs, cross-fades counted twice) and their triangles.
    /// Only meaningful once that frame has completed.
    func lastCounts() -> (instances: Int, triangles: Int) {
        let args = arguments.contents().bindMemory(to: UInt32.self, capacity: FloraRenderer.buckets * 5)
        var n = 0, tris = 0
        for b in 0..<FloraRenderer.buckets {
            let k = Int(args[b * 5 + 1])
            n += k
            tris += k * triangles[b]
        }
        return (n, tris)
    }
}
#endif
