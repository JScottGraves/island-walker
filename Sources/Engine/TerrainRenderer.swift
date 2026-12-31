#if canImport(MetalKit)
import Metal
import MetalKit
import MetalFX
import os
import simd
import IslandCore
import Flora

/// The terrain renderer (plan §4.2): heights stream in tile by tile from the island's mip
/// pyramid, and a CDLOD quadtree draws them with morphing between levels, 10 m grid
/// spacing nearest the camera. Sun and sky lighting, ray-traced sun shadows and the cloud
/// layer are drawn over it, and the sea (OceanRenderer) around it.
public final class TerrainRenderer {
    struct NodeInstance {
        var origin: SIMD2<Float>
        var lod: Int32
        var quads: Int32
    }

    /// A node as the terrain draws it (TerrainShaders' TerrainDrawNode): with the slot of
    /// the vertex pool holding its baked vertices.
    struct DrawNode {
        var origin: SIMD2<Float>
        var lod: Int32
        var quads: Int32
        var slot: Int32 = -1
        var pad: Int32 = 0
    }

    /// One baked vertex (TerrainShaders' BakedVertex): two heights, two slopes, six halves
    /// (padded to 8 bytes).
    static let bakedVertexBytes = 40
    /// Vertices per slot of the pool: a full node's grid.
    static let vertexSlot = (nodeQuads + 1) * (nodeQuads + 1)
    /// Slots the pool starts with: a long view draws about 100 nodes, so this keeps those
    /// of a turn of the head around too. It grows if a frame needs more.
    static let initialVertexSlots = 256

    /// What a slot's bake read, to tell when it is out of date: the tile changes it saw
    /// (TerrainStreamer.changes), and each fine detail level's region.
    struct BakeRecord {
        var x: Double, y: Double, size: Double
        var lod: Int
        var tiles: Int
        var checked: Int
        var detail: [TerrainVertexCache.DetailRegion]
    }

    struct TerrainParams {
        var cellMetres: Float, heightOffset: Float, heightScale: Float, domainSize: Float
        var levels: Int32, tileSize: Int32, lodCount: Int32, detailLods: Int32
        var levelSize: (SIMD4<Int32>, SIMD4<Int32>)
        var levelTiles: (SIMD4<Int32>, SIMD4<Int32>)
        var pageOffset: (SIMD4<Int32>, SIMD4<Int32>)
        var morphStart: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
        var morphEnd: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
    }

    struct Uniforms {
        var viewProjection: simd_float4x4
        var inverseViewProjection: simd_float4x4
        var cameraPosition: SIMD3<Float>
        var seaLevel: Float
        var sunDirection: SIMD3<Float>
        var maxHeight: Float
        var sunRadiance: SIMD3<Float>
        var exposure: Float
        var skySH: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
                    SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
        var cloudLayer: SIMD4<Float>
        var cloudWind: SIMD4<Float>
        var previousViewProjection: simd_float4x4
        var previousCamera: SIMD4<Float>
        var frame: SIMD4<Float>
        var jitter: SIMD4<Float>
        /// The lamps (Floodlights): how many are in the frame's lamp buffer (lampLight.w, 0 by
        /// day); a lit glass's radiance, a floodlight's intensity (the halo's reference) and how
        /// monochrome their light is (lampGlass x, y, w).
        var lampLight: SIMD4<Float> = .zero
        var lampGlass: SIMD4<Float> = .zero
        /// The walker's body as three spheres hiding the sky (walkerSkyOcclusion).
        var walkerSpheres: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) = (.zero, .zero, .zero)
        /// The cirrus sheet (cirrusLayer): upper wind xy (m/s), coverage (0 off), clock (s).
        var cirrus: SIMD4<Float> = .zero
    }

    /// How terrain casts sun shadows.
    public enum Shadows: String, Sendable {
        /// Rays traced against the terrain mesh in the fragment shader (Metal ray tracing;
        /// hardware-accelerated on M3 and later).
        case rayTraced
        /// The baked 16-sector horizon map: cheaper, coarser, works on any GPU.
        case horizonMap
    }

    let device: MTLDevice
    let queue: MTLCommandQueue
    let pipeline: MTLRenderPipelineState
    let skyPipeline: MTLRenderPipelineState
    /// How edges are smoothed. Both temporal modes draw each frame with a sub-pixel jitter
    /// and accumulate frames along each pixel's motion.
    public enum Antialiasing: Equatable, Sendable {
        /// Drawn straight into the output.
        case off
        /// Our own resolve at the output size (`taaResolve`): about half a millisecond.
        case temporal
        /// Drawn at this fraction of the output size and upscaled by MetalFX's temporal
        /// scaler. On an M3 at 2560×1440 the scaler costs 7–12 ms, more than drawing
        /// at 0.75 saves, so it stays for larger outputs and comparisons.
        case upscaled(Double)
    }
    public let antialiasing: Antialiasing
    /// Fraction of the output size frames are drawn at.
    public var renderScale: Double {
        if case .upscaled(let s) = antialiasing { return s }
        return 1
    }
    /// Most pixels a frame is drawn at (nil: the drawable's own size). A larger drawable, such as
    /// a window on a Retina screen, is drawn at this many pixels in its shape and upscaled in the
    /// present pass, so every display costs what 1440p does. Needs a temporal mode: with
    /// antialiasing off the frame is drawn straight into the drawable at its own size.
    public var maxDrawnPixels: Int?
    /// The running app's budget: 2560×1440, where an M3 holds the 25 ms frame budget.
    public static let defaultPixelBudget = 2560 * 1440
    /// The size a frame for a `width`×`height` drawable is finished at: the drawable's own, or
    /// scaled down in its shape to no more than `maxPixels`.
    public static func internalSize(width: Int, height: Int, maxPixels: Int?) -> (width: Int, height: Int) {
        guard let maxPixels, width * height > maxPixels else { return (width, height) }
        let s = (Double(maxPixels) / Double(width * height)).squareRoot()
        return (Swift.max(1, Int(Double(width) * s)), Swift.max(1, Int(Double(height) * s)))
    }
    /// Colour format the frame is drawn in: the output's, or half floats to accumulate.
    let shadeFormat: MTLPixelFormat
    let motionPipeline: MTLComputePipelineState?
    let presentPipeline: MTLRenderPipelineState?
    let taaPipeline: MTLComputePipelineState?
    /// The jitter's sign as handed to MetalFX (1 or -1), for checking its convention.
    public var jitterSign: Float = 1
    let depthState: MTLDepthStencilState
    let depthPipeline: MTLRenderPipelineState
    let prepassDepthState: MTLDepthStencilState
    let skyDepthState: MTLDepthStencilState
    /// The sea in the prepass: winning ties with the floor, which
    /// a few kilometres out, where depth steps grow coarser than the shallows are deep, rounds
    /// to the water's depth (never nearer).
    let seaDepthState: MTLDepthStencilState
    let depthFormat: MTLPixelFormat
    let cloudMarch: MTLComputePipelineState
    let cloudResolve: MTLComputePipelineState
    let cloudShadowPipeline: MTLComputePipelineState
    /// Ray-traced sun visibility per pixel, from the prepass surface (nil without ray tracing).
    let sunShadowPipeline: MTLComputePipelineState?
    /// The ground's small relief towards the sun at quarter resolution (nearSunMarch), read by sunShadow.
    let nearSunPipeline: MTLComputePipelineState?
    /// The buildings' sun per pixel near one (buildingSunPass), read by sunShadow.
    let buildingSunPipeline: MTLComputePipelineState?
    /// Sunlight through the cloud layer over the island, from the cloud base up (r16Float).
    let cloudShadows: MTLTexture
    /// Tiling cloud noise baked at start: Perlin–Worley shapes (128³) and Worley edge
    /// detail (64³), both mipmapped.
    let cloudShapeNoise: MTLTexture
    let cloudDetailNoise: MTLTexture
    /// The Milky Way's glow over galactic longitude and latitude (bakeGalaxy), for the night sky.
    let galaxy: MTLTexture
    /// The cirrus sheet's atlas (cirrusAtlasBake, 1024², mipmapped) and the sunlight
    /// reaching its altitude over the sun's local elevation (Cirrus.sunTable).
    let cirrusNoise: MTLTexture
    let cirrusSun: MTLTexture
    /// Share of the sky the cirrus sheet covers (0 for none).
    public var cirrusCoverage = Cirrus.defaultCoverage
    /// Whether the sea mirrors what the last frame drew (seaReflection); off, it reflects
    /// only the sky environment (`--reflections off`, for timing).
    public var seaReflections = true
    /// Whether only the buildings and rooms in sight are drawn, and from inside a room only the
    /// outdoors seen through its openings (BuildingCulling).
    public var roomCulling = true
    /// Builds the reflection source (seaReflectionSource) from a frame's colour and depth.
    let reflectionPipeline: MTLComputePipelineState
    /// Bound where the sea finds no reflection source (the first frame at a camera, or off).
    let noReflection: MTLTexture
    /// Whether `targets.reflection` holds the last frame, drawn from the same history.
    var reflectionValid = false
    /// Per-size render targets: terrain depth (read by the cloud march), this frame's
    /// reduced-resolution clouds, and the two cloud histories the resolve ping-pongs between.
    struct Targets {
        /// Drawn size (the output's scaled by `renderScale`), output size (where antialiasing
        /// finishes the frame) and the drawable's size it is presented at.
        let width: Int, height: Int
        let outputWidth: Int, outputHeight: Int
        let drawableWidth: Int, drawableHeight: Int
        /// With temporal antialiasing: the drawn frame and each pixel's motion; then either
        /// the scaler and its output or the two histories our resolve ping-pongs between.
        let color: MTLTexture?, motion: MTLTexture?, upscaled: MTLTexture?
        let scaler: MTLFXTemporalScaler?
        let resolved: [MTLTexture]
        let depth: MTLTexture
        /// With ray tracing: each pixel's surface position and normal, and its sun visibility;
        /// with lamps as well, the light grid (lampTiles: each 16 px tile's lamps), the shadow
        /// ratio as sampled (lampRaw) and denoised (lamp, which shading reads), and its history.
        let surface: MTLTexture?, sun: MTLTexture?, nearSun: MTLTexture?, buildingSun: MTLTexture?, lamp: MTLTexture?, lampRaw: MTLTexture?
        let lampHistory: [MTLTexture], lampTiles: MTLBuffer?
        let clouds: MTLTexture, cloudDistance: MTLTexture
        let history: [MTLTexture], historyDistance: [MTLTexture]
        /// The last frame at half resolution for the sea's reflections (seaReflectionSource),
        /// with mips; only when the frame is drawn into a texture of its own.
        let reflection: MTLTexture?
    }
    var targets: Targets?
    var historyIndex = 0
    var historyValid = false
    var frameNumber = 0
    var previousViewProjection = matrix_identity_float4x4
    var previousCamera = SIMD3<Float>(0, 0, 0)
    let terrain: TerrainTiles
    let heights: TerrainHeights
    let streamer: TerrainStreamer
    let quadtree: TerrainQuadtree
    let terrainParams: TerrainParams
    let overview: Grid
    /// Index buffers of a node's full grid and of a quarter node's half-density grid.
    let nodeIndices: (full: MTLBuffer, half: MTLBuffer)
    static let maxNodes = 4096
    /// The terrain's baked vertices (terrainBake): `vertexSlot` per slot of `vertexCache`.
    var vertexPool: MTLBuffer
    var vertexCache = TerrainVertexCache(capacity: TerrainRenderer.initialVertexSlots)
    var bakeRecords: [BakeRecord?] = Array(repeating: nil, count: TerrainRenderer.initialVertexSlots)
    let bakePipeline: MTLComputePipelineState
    /// Most nodes rebaked in a frame because the data under them changed (oldest first; the
    /// rest draw their older bake meanwhile). Nodes drawn for the first time are always
    /// baked. Snapshots lift it, so every frame they draw is up to date.
    public var bakeBudget = 32
    /// The vertex pool's size in bytes.
    public var vertexPoolBytes: Int { vertexPool.length }
    let skyVisibility: MTLTexture
    let horizons: MTLTexture
    /// The overview heights the shadow mesh is built from, for `sunShadow` to tell crowns
    /// standing above that mesh from trunks and low leaves below it.
    let shadowMeshHeights: MTLTexture
    let terrainAccel: MTLAccelerationStructure?
    /// Generated ground below the data's 10 m grid, near the camera.
    let detail: TerrainDetail
    /// Plant-community ground colour (rgb) with alpha 1, or one texel of alpha 0 without one.
    let canopy: MTLTexture
    /// Tileable ground per plant community and bare rock (GroundTextures): colour with height
    /// in alpha, and normals; and the community weights they are blended by, packed four to
    /// a texture (all-zero without them, which leaves the plain community colours).
    let groundAlbedo: MTLTexture
    let groundNormal: MTLTexture
    let groundWeights: [MTLTexture]
    /// Fraction of the ground the tree crowns cover (r32Float), for shading the floor under
    /// the drawn trees until they cast shadows (zero without trees).
    let canopyCover: MTLTexture
    /// The structures' zones (StructureMap.swift), bound at StructureLookup.bufferIndex for
    /// every shader that asks what lies at a point.
    public let structureMap: StructureLookup
    let structureBuffer: MTLBuffer
    public let seaLevel: Float
    let maxHeight: Float
    /// The light baked inside the buildings (bound for them and the walker's body).
    let indoorVolumes: IndoorLightVolumes
    /// The buildings' indoor light, for the eye's adaptation (EyeAdaptation).
    public var indoorLights: IndoorLights { indoorVolumes.lights }
    /// How much brighter than the time of day's exposure to draw (the eye adapted to the
    /// dark indoors: EyeAdaptation.gain); the night's cap still holds.
    public var eyeGain: Double = 1
    private var adaptation = EyeAdaptation()

    /// The eye adapts to the light around it (IndoorLights.eye): over `dt` seconds, or at
    /// once without (a still frame, a jump). Sets `eyeGain`.
    public func adaptEye(at eye: SIMD3<Double>, forward: SIMD3<Float>, dt: Double?) {
        let f = SIMD3<Double>(Double(forward.x), Double(forward.y), Double(forward.z))
        let light = indoorVolumes.lights.eye(at: eye, looking: f)
        if let dt { adaptation.update(light: light, dt: dt) } else { adaptation.settle(light: light) }
        eyeGain = adaptation.gain
    }
    /// Buildings standing on the structures (nil when there are none).
    let buildings: BuildingRenderer?
    /// Native trees and shrubs (nil when drawn without them).
    let flora: FloraRenderer?
    /// The walker's body, drawn where `walkerPose` puts it (nil: not drawn).
    let walkerBody: WalkerBodyRenderer
    public var walkerPose: WalkerBodyPose?
    /// The buildings' hinged doors' angles (radians from shut, WalkerScene's Doors.angles); nil
    /// leaves them where they stand.
    public var doorAngles: [Float]?
    /// The walker's shadow rays against its own triangles (nil without ray tracing).
    let walkerShadows: WalkerShadowCaster?
    /// The scattered trees' trunks on the CPU, for the walker (nil without scattered trees).
    public let treeTrunks: TreeTrunks?
    /// The bake's bare-rock propensity (DetailMaps.rock) for the trunks' rock test, and the
    /// terrain's width in metres.
    let rockPropensity: Grid?
    /// Crest exposure on the propensity's grid, as the GPU reads it (TerrainDetail.rockExposure).
    let rockExposure: Grid?
    let terrainDomain: Double
    /// Grasses and sedges near the walker (nil with `--cover off` or without community maps).
    let groundCover: GroundCoverRenderer?
    /// The sea: FFT waves on a clipmap out to the horizon, over the terrain's sea floor.
    let ocean: OceanRenderer
    /// What the last frame drew and how much is still loading, for the debug overlay.
    public private(set) var stats = Stats()
    public struct Stats: Sendable {
        public var nodes = 0
        /// Triangles of the buildings drawn (each pass).
        public var buildingTriangles = 0
        /// Terrain nodes whose vertices were baked in the last frame.
        public var bakedNodes = 0
        public var residentTiles = 0
        public var loadingTiles = 0
        /// GPU time of the last completed frame drawn with `draw(in:)`, or of a settled frame
        /// in `snapshot`, in milliseconds.
        public var gpuMilliseconds = 0.0
        /// `snapshot` only: depth prepass, clouds (shadow map, march, resolve), shading.
        public var passMilliseconds: [Double] = []
        /// `snapshot` only: tree instances drawn (cross-fading ones twice) and their triangles.
        public var floraInstances = 0
        public var floraTriangles = 0
        /// `snapshot` only: ground-cover blades drawn (LOD0, LOD1).
        public var coverBlades = (0, 0)
        /// Blade clusters drawn (GroundCover.Clusters).
        public var coverClusters = 0
        /// Sea nodes drawn.
        public var oceanNodes = 0
        /// `snapshot` only: trees drawn into each shadow map, and their triangles.
        public var shadowCasters: [(instances: Int, triangles: Int)] = []
    }
    /// Which shadow path this renderer uses (ray tracing unless unsupported or declined).
    public let shadows: Shadows
    /// The sun and sky to light the next frame with; set it to move the sun.
    public var light = SunLight.reference {
        didSet { uploadSkyView() }
    }
    /// The sky-view LUT, one texture per frame in flight so an upload never overwrites
    /// one the GPU is still reading.
    let skyViews: [MTLTexture]
    var skyViewIndex = 0

    /// Baked orographic cloud coverage (islandgen's clouds-trades.r32) over the domain.
    let cloudMap: MTLTexture
    let domainSize: Float
    /// Parallax on the ground textures (ParallaxParams in TerrainShaders): depth scale (0 off),
    /// fade-out distance (m), most search steps, self-shadow strength. ISLAND_PARALLAX
    /// overrides for tuning: "depth=1.5,end=30,steps=16,shadow=1".
    public var parallax: SIMD4<Float> = TerrainRenderer.parallaxDefaults()

    /// The same for the bark of near trunks (FloraShaders: barkSurface); ISLAND_BARK_PARALLAX
    /// overrides. Off with the ground's too.
    public var barkParallax: SIMD4<Float> = TerrainRenderer.parallaxDefaults(SIMD4(1, 15, 16, 1), variable: "ISLAND_BARK_PARALLAX")

    static func parallaxDefaults(_ defaults: SIMD4<Float> = SIMD4(1, 25, 16, 1),
                                 variable: String = "ISLAND_PARALLAX") -> SIMD4<Float> {
        var p = defaults
        for pair in (ProcessInfo.processInfo.environment[variable] ?? "").split(separator: ",") {
            let kv = pair.split(separator: "=")
            guard kv.count == 2, let v = Float(kv[1]) else { continue }
            switch kv[0] {
            case "depth": p.x = v
            case "end": p.y = v
            case "steps": p.z = v
            case "shadow": p.w = v
            default: break
            }
        }
        return p
    }

    /// Local solar time (hours) for the clouds' daily cycle; keep it with `light`'s sun.
    public var hour = 9.5
    /// Day of the year (keep it with `light`'s sun): when the floodlights' photocell switches.
    public var day = SunPath.defaultDay
    /// The structures' lamps (Floodlights), lit from dusk to dawn.
    public let floodlights: Floodlights
    /// Overrides every lamp's type (a structure's "lamp" property), or `lampsOff` keeps them dark.
    public var lampType: SodiumLamp?
    public var lampsOff = false
    /// The light grid (lampTiles), the shadow rays (lampSample) and their denoising
    /// (lampDenoise), with ray tracing and lamps; and the halo pass.
    let lampTilesPipeline: MTLComputePipelineState?
    /// The headlamps' shadows from the plants and the ground (with ray tracing).
    let headlampShadows: HeadlampShadows?
    /// The floodlight's (nil without ray tracing, or without a floodlight).
    let floodlightShadows: FloodlightShadows?
    /// Bound in its maps' place without it.
    let noFloodMaps: MTLTexture
    /// Off: the plants and the ground cast no shadows in the floodlight's light.
    public var floodShadows = true
    /// The floodlight's heads lit this frame, which its maps are drawn for.
    var frameFloodlight: [Floodlights.Lamp] = []
    /// Whether they are drawn (off to compare).
    public var beamShadows = true
    let lampLightPipeline: MTLComputePipelineState?
    let lampDenoisePipeline: MTLComputePipelineState?
    let lampGlowPipeline: MTLRenderPipelineState?
    let lampGlowDepthState: MTLDepthStencilState
    /// Bound in place of the lamp texture when there is none (the shaders don't read it then).
    let noLampTexture: MTLTexture
    /// Stand-ins for the lamp buffer and light grid when no lamps are lit (the shading passes
    /// declare them).
    let noLampBuffer: MTLBuffer
    /// Where each building bulb's light can reach (Floodlights.volumes): the grids' headers and
    /// their cells' bits.
    let lampVolumeHeaders: MTLBuffer
    let lampVolumeCells: MTLBuffer
    /// Bound for the far stands' views where there is no flora (never read then).
    let noFarViews: MTLBuffer
    /// Seconds of wind so far: how far the trade wind has carried the cloud texture.
    public var clock: Double = 0
    /// Direction the trade wind blows towards (radians, x east, y north) and its speed.
    public var windDirection = 5 * Double.pi / 4
    public var windSpeed = 7.5
    /// Trade-wind inversion: the flat cap on cloud tops (normal regime ~2,000 m).
    public var inversionHeight = 2000.0

    /// Number of quads per side of a CDLOD node's grid.
    public static let nodeQuads = 64

    /// - Parameters:
    ///   - terrain: the heightfield, streamed tile by tile from its mip pyramid.
    ///   - clouds: islandgen's standing cloud coverage over the same domain.
    ///   - detailMaps: the bake's rain, drainage and hardness, to shape the fine detail.
    ///   - fineDetail: false draws only the data's own grid (for comparisons).
    ///   - flora: the plant-community maps the native trees are scattered from; nil draws
    ///     no trees. `floraSpecimens` places them by hand instead (floragen).
    ///   - structures: the bundle's man-made structures (none for a bundle without them).
    ///   - structureUpkeep: how kept they are where their properties don't say (0 abandoned … 1 maintained).
    public init(device: MTLDevice, colorFormat: MTLPixelFormat, depthFormat: MTLPixelFormat,
                terrain: TerrainTiles, shadows requested: Shadows = .rayTraced, clouds: Grid? = nil,
                detailMaps: DetailMaps? = nil, fineDetail: Bool = true, flora floraMaps: FloraMaps? = nil,
                floraSpecimens: Bool = false, groundCover coverSettings: GroundCover.Settings = .init(),
                antialiasing requestedAA: Antialiasing = .off, structures: [Structure] = [],
                structureUpkeep: Float = 0) throws {
        self.device = device
        var antialiasing = requestedAA
        if case .upscaled = antialiasing, !MTLFXTemporalScalerDescriptor.supportsDevice(device) { antialiasing = .temporal }
        self.antialiasing = antialiasing
        let temporal = antialiasing != .off
        let shadeFormat: MTLPixelFormat = temporal ? .rgba16Float : colorFormat
        self.shadeFormat = shadeFormat
        guard let queue = device.makeCommandQueue() else { throw RendererError.setup("command queue") }
        self.queue = queue
        self.terrain = terrain
        self.seaLevel = terrain.seaLevel
        self.depthFormat = depthFormat
        heights = TerrainHeights(tiles: terrain)

        let shadows: Shadows = requested == .rayTraced && device.supportsRaytracingFromRender ? .rayTraced : .horizonMap
        self.shadows = shadows
        let options = MTLCompileOptions()
        options.preserveInvariance = true  // the depth prepass and shading pass must agree
        let library = try device.makeLibrary(source: terrainShaderSource + floraShaderSource + groundCoverShaderSource + groundClusterShaderSource
                                                 + oceanShaderSource + surfLipShaderSource + buildingShaderSource
                                                 + floodlightShaderSource, options: options)
        let constants = MTLFunctionConstantValues()
        var rayTraced = shadows == .rayTraced
        constants.setConstantValue(&rayTraced, type: .bool, index: 0)
        // Trees cast shadows through their shadow maps when they are scattered (not floragen's
        // hand-placed sheets) and the sun rays read them.
        var treeShadows = rayTraced && floraMaps != nil
        constants.setConstantValue(&treeShadows, type: .bool, index: 1)
        // Buildings cast shadows through their own acceleration structure when there are any.
        var buildingShadows = rayTraced && structures.contains { Hangar($0) != nil }
        constants.setConstantValue(&buildingShadows, type: .bool, index: 2)
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = try library.makeFunction(name: "terrainVertex", constantValues: constants)
        desc.fragmentFunction = try library.makeFunction(name: "terrainFragment", constantValues: constants)
        desc.colorAttachments[0].pixelFormat = shadeFormat
        desc.depthAttachmentPixelFormat = depthFormat
        pipeline = try device.makeRenderPipelineState(descriptor: desc)
        // Depth only: the terrain is shaded (with its cloud march) once per pixel, not once
        // per overlapping triangle, and the sky only where the terrain leaves it uncovered.
        // With ray tracing it also records each pixel's surface for the sun rays.
        if shadows == .rayTraced {
            desc.fragmentFunction = library.makeFunction(name: "terrainSurface")
            desc.colorAttachments[0].pixelFormat = .rgba32Uint
            let sun = try library.makeFunction(name: "sunShadow", constantValues: constants)
            sunShadowPipeline = try device.makeComputePipelineState(function: sun)
            guard let near = library.makeFunction(name: "nearSunMarch") else { throw RendererError.setup("near sun march") }
            nearSunPipeline = try device.makeComputePipelineState(function: near)
            guard let built = library.makeFunction(name: "buildingSunPass") else { throw RendererError.setup("building sun pass") }
            buildingSunPipeline = try device.makeComputePipelineState(function: built)
        } else {
            desc.fragmentFunction = nil
            desc.colorAttachments[0].pixelFormat = .invalid  // a pass of its own, with no colour target
            sunShadowPipeline = nil
            nearSunPipeline = nil
            buildingSunPipeline = nil
        }
        depthPipeline = try device.makeRenderPipelineState(descriptor: desc)
        desc.colorAttachments[0].pixelFormat = shadeFormat
        desc.vertexFunction = library.makeFunction(name: "skyVertex")
        desc.fragmentFunction = library.makeFunction(name: "skyFragment")
        skyPipeline = try device.makeRenderPipelineState(descriptor: desc)
        if temporal {
            guard let motion = library.makeFunction(name: "motionVectors"),
                  let resolve = library.makeFunction(name: "taaResolve") else { throw RendererError.setup("motion vectors") }
            motionPipeline = try device.makeComputePipelineState(function: motion)
            taaPipeline = antialiasing == .temporal ? try device.makeComputePipelineState(function: resolve) : nil
            desc.colorAttachments[0].pixelFormat = colorFormat
            desc.depthAttachmentPixelFormat = .invalid
            desc.fragmentFunction = library.makeFunction(name: "presentFragment")
            presentPipeline = try device.makeRenderPipelineState(descriptor: desc)
        } else {
            motionPipeline = nil
            presentPipeline = nil
            taaPipeline = nil
        }
        guard let march = library.makeFunction(name: "cloudMarch"),
              let resolve = library.makeFunction(name: "cloudResolve"),
              let shadowMap = library.makeFunction(name: "cloudShadowMap") else { throw RendererError.setup("cloud kernels") }
        cloudMarch = try device.makeComputePipelineState(function: march)
        cloudResolve = try device.makeComputePipelineState(function: resolve)
        cloudShadowPipeline = try device.makeComputePipelineState(function: shadowMap)
        // ~160 m texels over an 80 km island: finer than the cloud shapes.
        let shadowDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: 512, height: 512, mipmapped: false)
        shadowDesc.usage = [.shaderRead, .shaderWrite]
        shadowDesc.storageMode = .private
        guard let shadowTexture = device.makeTexture(descriptor: shadowDesc) else { throw RendererError.setup("cloud shadow map") }
        cloudShadows = shadowTexture
        guard let shapeBake = library.makeFunction(name: "cloudShapeNoise"),
              let detailBake = library.makeFunction(name: "cloudDetailNoise") else { throw RendererError.setup("cloud noise kernels") }
        cloudShapeNoise = try TerrainRenderer.bakeNoise(device: device, queue: queue, side: 128,
                                                        kernel: try device.makeComputePipelineState(function: shapeBake))
        cloudDetailNoise = try TerrainRenderer.bakeNoise(device: device, queue: queue, side: 64,
                                                         kernel: try device.makeComputePipelineState(function: detailBake))
        guard let galaxyBake = library.makeFunction(name: "bakeGalaxy") else { throw RendererError.setup("galaxy kernel") }
        galaxy = try TerrainRenderer.bakeGalaxy(device: device, queue: queue,
                                                kernel: try device.makeComputePipelineState(function: galaxyBake))
        guard let cirrusField = library.makeFunction(name: "cirrusFieldBake"),
              let cirrusAtlas = library.makeFunction(name: "cirrusAtlasBake") else { throw RendererError.setup("cirrus kernels") }
        cirrusNoise = try TerrainRenderer.bakeCirrusAtlas(device: device, queue: queue,
                                                          field: try device.makeComputePipelineState(function: cirrusField),
                                                          atlas: try device.makeComputePipelineState(function: cirrusAtlas))
        cirrusSun = try TerrainRenderer.cirrusSunTexture(device: device)
        guard let reflectionSource = library.makeFunction(name: "seaReflectionSource") else {
            throw RendererError.setup("sea reflection source")
        }
        reflectionPipeline = try device.makeComputePipelineState(function: reflectionSource)
        let blankDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 1, height: 1, mipmapped: false)
        blankDesc.usage = .shaderRead
        guard let blank = device.makeTexture(descriptor: blankDesc) else { throw RendererError.setup("no reflection") }
        noReflection = blank

        let prepassDesc = MTLDepthStencilDescriptor()
        prepassDesc.depthCompareFunction = .less
        prepassDesc.isDepthWriteEnabled = true
        guard let pds = device.makeDepthStencilState(descriptor: prepassDesc) else { throw RendererError.setup("prepass depth state") }
        prepassDepthState = pds
        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .lessEqual
        depthDesc.isDepthWriteEnabled = false
        guard let ds = device.makeDepthStencilState(descriptor: depthDesc) else { throw RendererError.setup("depth state") }
        depthState = ds
        let skyDepthDesc = MTLDepthStencilDescriptor()
        skyDepthDesc.depthCompareFunction = .lessEqual
        skyDepthDesc.isDepthWriteEnabled = false
        guard let sds = device.makeDepthStencilState(descriptor: skyDepthDesc) else { throw RendererError.setup("sky depth state") }
        skyDepthState = sds
        let seaDepthDesc = MTLDepthStencilDescriptor()
        seaDepthDesc.depthCompareFunction = .lessEqual
        seaDepthDesc.isDepthWriteEnabled = true
        guard let seaDepth = device.makeDepthStencilState(descriptor: seaDepthDesc) else { throw RendererError.setup("sea depth state") }
        seaDepthState = seaDepth

        // Streaming and LOD. The overview level (at most 1024² samples) stays in memory for
        // node bounds, the lighting bake and the shadow mesh.
        let streamer = try TerrainStreamer(device: device, source: terrain)
        self.streamer = streamer
        let overview = try terrain.grid(level: terrain.overviewLevel())
        self.overview = overview
        maxHeight = overview.range.max
        domainSize = Float(terrain.domainMetres)
        // The finest CDLOD levels draw generated detail, each half the spacing of the next.
        let detailLods = fineDetail ? TerrainDetail.levelCount(cellMetres: terrain.cellMetres) : 0
        structureMap = StructureLookup(structures: structures, upkeep: structureUpkeep)
        structureBuffer = try structureMap.makeBuffer(device: device)
        detail = try TerrainDetail(device: device, library: library, levels: detailLods, cellMetres: terrain.cellMetres,
                                   seaLevel: terrain.seaLevel, seed: TerrainDetail.seed(of: overview), maps: detailMaps,
                                   structures: structureBuffer)
        canopy = try TerrainRenderer.canopyTexture(device: device, map: detailMaps?.canopy)
        canopyCover = try TerrainRenderer.canopyCoverTexture(device: device, maps: floraMaps, structures: structureMap,
                                                             domain: terrain.domainMetres)
        let ground = try GroundTextures.load()
        groundAlbedo = try FloraRenderer.textureArray(device: device, images: ground.albedo)
        groundNormal = try FloraRenderer.textureArray(device: device, images: ground.normal, format: .rgba8Unorm)
        let communities = detailMaps?.communities ?? []
        groundWeights = try FloraRenderer.biomeTextures(device: device,
                                                        maps: communities.isEmpty ? nil : FloraMaps(weights: communities, site: nil))
        buildings = try BuildingRenderer(device: device, queue: queue, library: library, constants: constants,
                                         colorFormat: shadeFormat, depthFormat: depthFormat,
                                         rayTraced: shadows == .rayTraced, structures: structures)
        indoorVolumes = try buildings?.indoorVolumes ?? IndoorLightVolumes(device: device, lights: IndoorLights())
        walkerBody = try WalkerBodyRenderer(device: device, queue: queue, library: library, constants: constants, colorFormat: shadeFormat,
                                            depthFormat: depthFormat, rayTraced: shadows == .rayTraced, motion: temporal)
        walkerShadows = shadows == .rayTraced ? try WalkerShadowCaster(device: device, queue: queue, library: library) : nil
        floodlights = Floodlights(structures: structures)
        noFloodMaps = try FloodlightShadows.texture(device, 1, FloodlightShadows.faceCount, "no floodlight shadow maps")
        // The walker's headlamps (Headlamps) are lamps too, so the lamp passes are always made.
        do {
            if shadows == .rayTraced {
                let f = try library.makeFunction(name: "lampSample", constantValues: constants)
                lampLightPipeline = try device.makeComputePipelineState(function: f)
                lampTilesPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "lampTiles", constantValues: constants))
                lampDenoisePipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "lampDenoise", constantValues: constants))
                headlampShadows = try HeadlampShadows(device: device, library: library, constants: constants, plants: treeShadows)
                floodlightShadows = FloodlightShadows.heads(floodlights.lamps.enumerated().map { ($0.offset, $0.element) }).isEmpty ? nil
                    : try FloodlightShadows(device: device, library: library, plants: treeShadows)
            } else {
                lampLightPipeline = nil
                lampTilesPipeline = nil
                lampDenoisePipeline = nil
                headlampShadows = nil
                floodlightShadows = nil
            }
            let glow = MTLRenderPipelineDescriptor()
            glow.vertexFunction = library.makeFunction(name: "lampGlowVertex")
            glow.fragmentFunction = library.makeFunction(name: "lampGlowFragment")
            glow.colorAttachments[0].pixelFormat = shadeFormat
            glow.colorAttachments[0].isBlendingEnabled = true
            glow.colorAttachments[0].sourceRGBBlendFactor = .one
            glow.colorAttachments[0].destinationRGBBlendFactor = .one
            glow.colorAttachments[0].sourceAlphaBlendFactor = .zero
            glow.colorAttachments[0].destinationAlphaBlendFactor = .one
            glow.depthAttachmentPixelFormat = depthFormat
            lampGlowPipeline = try device.makeRenderPipelineState(descriptor: glow)
        }
        let glowDepth = MTLDepthStencilDescriptor()
        glowDepth.depthCompareFunction = .less
        glowDepth.isDepthWriteEnabled = false
        guard let gd = device.makeDepthStencilState(descriptor: glowDepth) else { throw RendererError.setup("glow depth") }
        lampGlowDepthState = gd
        let none = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 1, height: 1, mipmapped: false)
        none.usage = [.shaderRead]
        guard let noLamp = device.makeTexture(descriptor: none) else { throw RendererError.setup("lamp placeholder") }
        noLampTexture = noLamp
        guard let nb = device.makeBuffer(length: 256, options: .storageModePrivate) else { throw RendererError.setup("lamp placeholder") }
        noLampBuffer = nb
        let headers = floodlights.volumes.headers, cells = floodlights.volumes.words
        guard let vh = headers.isEmpty ? device.makeBuffer(length: 64, options: .storageModeShared)
                : device.makeBuffer(bytes: headers, length: headers.count * 16, options: .storageModeShared),
              let vc = cells.isEmpty ? device.makeBuffer(length: 16, options: .storageModeShared)
                : device.makeBuffer(bytes: cells, length: cells.count * 4, options: .storageModeShared)
        else { throw RendererError.setup("lamp volumes") }
        lampVolumeHeaders = vh
        lampVolumeCells = vc
        guard let nf = device.makeBuffer(length: 32, options: .storageModeShared) else { throw RendererError.setup("far views placeholder") }
        noFarViews = nf
        flora = floraMaps != nil || floraSpecimens
            ? try FloraRenderer(device: device, library: library, constants: constants, colorFormat: shadeFormat,
                                depthFormat: depthFormat, rayTraced: shadows == .rayTraced, treeShadows: treeShadows,
                                maps: floraMaps,
                                seed: TerrainDetail.seed(of: overview), seaLevel: terrain.seaLevel,
                                domainSize: Float(terrain.domainMetres), structures: structureBuffer)
            : nil
        rockPropensity = detailMaps?.rock
        rockExposure = detailMaps.flatMap { TerrainDetail.rockExposure($0) }
        terrainDomain = terrain.domainMetres
        if let floraMaps, !floraSpecimens {
            treeTrunks = TreeTrunks(maps: floraMaps, structures: structureMap, seed: TerrainDetail.seed(of: overview),
                                    domain: terrain.domainMetres, seaLevel: terrain.seaLevel)
        } else {
            treeTrunks = nil
        }
        groundCover = coverSettings.enabled && !(detailMaps?.communities.isEmpty ?? true) && !floraSpecimens
            ? try GroundCoverRenderer(device: device, library: library, constants: constants, colorFormat: shadeFormat,
                                      depthFormat: depthFormat, rayTraced: shadows == .rayTraced, settings: coverSettings,
                                      structures: structureBuffer)
            : nil
        ocean = try OceanRenderer(device: device, library: library, constants: constants, colorFormat: shadeFormat,
                                  depthFormat: depthFormat, rayTraced: shadows == .rayTraced, motion: temporal,
                                  seaLevel: terrain.seaLevel,
                                  domain: terrain.domainMetres, overview: overview,
                                  // The surf's refraction on the next finer level (~39 m for Oahu).
                                  bathymetry: try? terrain.grid(level: Swift.max(terrain.overviewLevel() - 1, 0)),
                                  windTowards: 5 * Double.pi / 4, queue: queue)  // windDirection's default
        // Rings two node sizes wide: three drew 40% more triangles, mostly a few pixels across
        // far away (shading 3 ms slower at 1440p), with no relief visible in the difference.
        let tree = TerrainQuadtree(quads: TerrainRenderer.nodeQuads, cellMetres: terrain.cellMetres / Double(1 << detailLods),
                                   domain: terrain.domainMetres, overview: overview, rangeFactor: 2)
        quadtree = tree
        guard terrain.levels <= 8, tree.lodCount <= 16 else { throw RendererError.setup("terrain too large for the LOD tables") }
        func ints(_ f: (Int) -> Int) -> (SIMD4<Int32>, SIMD4<Int32>) {
            let v = (0..<8).map { $0 < terrain.levels ? Int32(f($0)) : 0 }
            return (SIMD4(v[0], v[1], v[2], v[3]), SIMD4(v[4], v[5], v[6], v[7]))
        }
        func floats(_ a: [Double]) -> (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) {
            let v = (0..<16).map { $0 < a.count ? Float(Swift.min(a[$0], 1e30)) : 1e30 }
            return (SIMD4(v[0], v[1], v[2], v[3]), SIMD4(v[4], v[5], v[6], v[7]),
                    SIMD4(v[8], v[9], v[10], v[11]), SIMD4(v[12], v[13], v[14], v[15]))
        }
        let pageOffsets = streamer.pageOffsets
        terrainParams = TerrainParams(
            cellMetres: Float(terrain.cellMetres), heightOffset: terrain.offset, heightScale: terrain.scale,
            domainSize: Float(terrain.domainMetres), levels: Int32(terrain.levels), tileSize: Int32(terrain.tileSize),
            lodCount: Int32(tree.lodCount), detailLods: Int32(detailLods),
            levelSize: ints { terrain.levelSize($0) }, levelTiles: ints { terrain.tilesPerSide($0) },
            pageOffset: ints { pageOffsets[$0] },
            morphStart: floats(tree.morphStart), morphEnd: floats(tree.morphEnd))
        func grid(_ quads: Int) -> MTLBuffer? {
            let n = quads + 1
            var idx = [UInt16]()
            idx.reserveCapacity(quads * quads * 6)
            for j in 0..<quads {
                for i in 0..<quads {
                    let a = UInt16(j * n + i), b = a + 1, c = a + UInt16(n), d = c + 1
                    idx.append(contentsOf: [a, b, d, a, d, c])
                }
            }
            return device.makeBuffer(bytes: idx, length: idx.count * 2, options: .storageModeShared)
        }
        guard let full = grid(TerrainRenderer.nodeQuads), let half = grid(TerrainRenderer.nodeQuads / 2) else {
            throw RendererError.setup("node grids")
        }
        nodeIndices = (full, half)
        guard let bake = library.makeFunction(name: "terrainBake") else { throw RendererError.setup("terrain bake kernel") }
        bakePipeline = try device.makeComputePipelineState(function: bake)
        vertexPool = try TerrainRenderer.makeVertexPool(device: device, slots: TerrainRenderer.initialVertexSlots)

        // Sky visibility and the horizon map, baked from the overview. With ray tracing the
        // horizon map decides which pixels need rays at all.
        let lighting = TerrainLighting.bake(height: overview, seaLevel: terrain.seaLevel, horizons: true)
        let skyVisDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: overview.width,
                                                                  height: overview.height, mipmapped: false)
        skyVisDesc.usage = [.shaderRead]
        skyVisDesc.storageMode = .shared
        guard let skyVis = device.makeTexture(descriptor: skyVisDesc) else { throw RendererError.setup("sky visibility") }
        lighting.sky.values.withUnsafeBytes { raw in
            skyVis.replace(region: MTLRegionMake2D(0, 0, overview.width, overview.height), mipmapLevel: 0,
                           withBytes: raw.baseAddress!, bytesPerRow: overview.width * 4)
        }
        skyVisibility = skyVis
        guard let meshHeights = device.makeTexture(descriptor: skyVisDesc) else { throw RendererError.setup("shadow mesh heights") }
        overview.values.withUnsafeBytes { raw in
            meshHeights.replace(region: MTLRegionMake2D(0, 0, overview.width, overview.height), mipmapLevel: 0,
                                withBytes: raw.baseAddress!, bytesPerRow: overview.width * 4)
        }
        shadowMeshHeights = meshHeights
        // 16 sectors as 4 RGBA slices.
        let horizonSide = lighting.horizon.isEmpty ? 1 : overview.width
        let horizonDesc = MTLTextureDescriptor()
        horizonDesc.textureType = .type2DArray
        horizonDesc.pixelFormat = .rgba8Unorm
        horizonDesc.width = horizonSide
        horizonDesc.height = horizonSide
        horizonDesc.arrayLength = 4
        horizonDesc.usage = [.shaderRead]
        horizonDesc.storageMode = .shared
        guard let horizonTexture = device.makeTexture(descriptor: horizonDesc) else { throw RendererError.setup("horizon map") }
        let sectors = TerrainLighting.sectors
        for slice in 0..<4 {
            var bytes = [UInt8](repeating: 0, count: horizonSide * horizonSide * 4)
            if !lighting.horizon.isEmpty {
                for i in 0..<(horizonSide * horizonSide) {
                    for c in 0..<4 { bytes[i * 4 + c] = lighting.horizon[i * sectors + slice * 4 + c] }
                }
            }
            horizonTexture.replace(region: MTLRegionMake2D(0, 0, horizonSide, horizonSide), mipmapLevel: 0, slice: slice,
                                   withBytes: bytes, bytesPerRow: horizonSide * 4, bytesPerImage: bytes.count)
        }
        horizons = horizonTexture

        let skyDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba32Float, width: Atmosphere.skyViewSize.width,
            height: Atmosphere.skyViewSize.height, mipmapped: false)
        skyDesc.usage = [.shaderRead]
        skyDesc.storageMode = .shared
        let coverage = clouds ?? Grid(width: 1, height: 1, cellSize: 1)
        let cloudDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: coverage.width, height: coverage.height, mipmapped: false)
        cloudDesc.usage = [.shaderRead]
        cloudDesc.storageMode = .shared
        guard let cloudTexture = device.makeTexture(descriptor: cloudDesc) else { throw RendererError.setup("cloud map") }
        coverage.values.withUnsafeBytes { raw in
            cloudTexture.replace(region: MTLRegionMake2D(0, 0, coverage.width, coverage.height), mipmapLevel: 0,
                                 withBytes: raw.baseAddress!, bytesPerRow: coverage.width * 4)
        }
        cloudMap = cloudTexture
        skyViews = try (0..<3).map { _ in
            guard let t = device.makeTexture(descriptor: skyDesc) else { throw RendererError.setup("sky-view texture") }
            return t
        }
        // Sun shadows are traced against a mesh of the overview: coarser than the drawn
        // terrain, but it holds the whole island (the shader lets rays out from below it).
        terrainAccel = shadows == .rayTraced
            ? try TerrainRenderer.buildShadowMesh(device: device, queue: queue, overview: overview)
            : nil
        uploadSkyView()
    }

    /// A shared buffer holding `nodes` (one node's room at least).
    static func buffer(_ device: MTLDevice, _ nodes: [DrawNode]) -> MTLBuffer {
        let length = Swift.max(nodes.count, 1) * MemoryLayout<DrawNode>.stride
        let b = nodes.isEmpty ? device.makeBuffer(length: length, options: .storageModeShared)
            : device.makeBuffer(bytes: nodes, length: length, options: .storageModeShared)
        guard let b else { fatalError("terrain node buffer") }
        return b
    }

    static func makeVertexPool(device: MTLDevice, slots: Int) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: slots * vertexSlot * bakedVertexBytes, options: .storageModePrivate) else {
            throw RendererError.setup("terrain vertex pool")
        }
        b.label = "terrain vertex pool"
        return b
    }

    /// A cube of tiling noise written by `kernel`, with its mip chain.
    /// ~0.09° texels over galactic latitudes within ±48°: about two pixels at 1440p.
    static func bakeGalaxy(device: MTLDevice, queue: MTLCommandQueue, kernel: MTLComputePipelineState) throws -> MTLTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 4096, height: 1024, mipmapped: false)
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .private
        guard let texture = device.makeTexture(descriptor: desc), let cmd = queue.makeCommandBuffer(),
              let compute = cmd.makeComputeCommandEncoder() else { throw RendererError.setup("galaxy") }
        compute.setComputePipelineState(kernel)
        compute.setTexture(texture, index: 0)
        compute.dispatchThreads(MTLSize(width: 4096, height: 1024, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        compute.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return texture
    }

    /// The cirrus sheet's atlas (cirrusFieldBake, then cirrusAtlasBake): one tiling square of
    /// streaky, wispy and round cirrus plus a smooth field, with its mip chain.
    static func bakeCirrusAtlas(device: MTLDevice, queue: MTLCommandQueue, field: MTLComputePipelineState,
                                atlas: MTLComputePipelineState, side: Int = 1024) throws -> MTLTexture {
        let fieldDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: side, height: side, mipmapped: false)
        fieldDesc.usage = [.shaderRead, .shaderWrite]
        fieldDesc.storageMode = .private
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: side, height: side, mipmapped: true)
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .private
        guard let fieldTexture = device.makeTexture(descriptor: fieldDesc), let texture = device.makeTexture(descriptor: desc),
              let cmd = queue.makeCommandBuffer(), let compute = cmd.makeComputeCommandEncoder() else { throw RendererError.setup("cirrus atlas") }
        let group = MTLSize(width: 8, height: 8, depth: 1)
        let grid = MTLSize(width: side, height: side, depth: 1)
        compute.setComputePipelineState(field)
        compute.setTexture(fieldTexture, index: 0)
        compute.dispatchThreads(grid, threadsPerThreadgroup: group)
        compute.setComputePipelineState(atlas)
        compute.setTextures([fieldTexture, texture], range: 0..<2)
        compute.dispatchThreads(grid, threadsPerThreadgroup: group)
        compute.endEncoding()
        guard let blit = cmd.makeBlitCommandEncoder() else { throw RendererError.setup("cirrus atlas mips") }
        blit.generateMipmaps(for: texture)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return texture
    }

    /// Cirrus.sunTable as a one-row texture (it depends on the altitude alone, not the sun).
    static func cirrusSunTexture(device: MTLDevice) throws -> MTLTexture {
        let n = Cirrus.sunTableSize
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: n, height: 1, mipmapped: false)
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: desc) else { throw RendererError.setup("cirrus sunlight") }
        // Half floats: filterable on every Apple GPU (32-bit float textures are not).
        let texels: [SIMD4<Float16>] = Cirrus.sunTable().map { SIMD4(Float16($0.r), Float16($0.g), Float16($0.b), 1) }
        texture.replace(region: MTLRegionMake2D(0, 0, n, 1), mipmapLevel: 0, withBytes: texels, bytesPerRow: n * 8)
        return texture
    }

    static func bakeNoise(device: MTLDevice, queue: MTLCommandQueue, side: Int,
                          kernel: MTLComputePipelineState) throws -> MTLTexture {
        let desc = MTLTextureDescriptor()
        desc.textureType = .type3D
        desc.pixelFormat = .rgba8Unorm
        desc.width = side
        desc.height = side
        desc.depth = side
        desc.mipmapLevelCount = Int(log2(Double(side))) + 1
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .private
        guard let texture = device.makeTexture(descriptor: desc), let cmd = queue.makeCommandBuffer(),
              let compute = cmd.makeComputeCommandEncoder() else { throw RendererError.setup("cloud noise") }
        compute.setComputePipelineState(kernel)
        compute.setTexture(texture, index: 0)
        compute.dispatchThreads(MTLSize(width: side, height: side, depth: side),
                                threadsPerThreadgroup: MTLSize(width: 4, height: 4, depth: 4))
        compute.endEncoding()
        guard let blit = cmd.makeBlitCommandEncoder() else { throw RendererError.setup("cloud noise mips") }
        blit.generateMipmaps(for: texture)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return texture
    }

    /// Convenience for an in-memory heightfield (a height.r32 or a quick bake).
    public convenience init(device: MTLDevice, colorFormat: MTLPixelFormat, depthFormat: MTLPixelFormat,
                            height: Grid, seaLevel: Float, shadows: Shadows = .rayTraced, clouds: Grid? = nil) throws {
        try self.init(device: device, colorFormat: colorFormat, depthFormat: depthFormat,
                      terrain: GridTerrain(height: height, seaLevel: seaLevel), shadows: shadows, clouds: clouds)
    }

    /// Places trees by hand (floragen's specimen sheets) instead of scattering them; needs
    /// a renderer made with `floraSpecimens`. Heights are metres; LOD 0 or 1; a nil plant is
    /// a 1.7 m scale figure.
    public func placeSpecimens(_ list: [(plant: Plant?, variant: Int, lod: Int, x: Double, y: Double, yaw: Double, height: Double)]) {
        flora?.place(list.map { s in
            FloraRenderer.Specimen(plant: s.plant, variant: s.variant, lod: s.lod,
                                   position: SIMD3(Float(s.x), Float(s.y), Float(groundHeight(x: s.x, y: s.y))),
                                   yaw: Float(s.yaw), height: Float(s.height))
        })
    }

    /// Ground height (metres) under a world position, as drawn up close: for the walker.
    public func groundHeight(x: Double, y: Double) -> Double {
        detail.height(x: x, y: y) ?? heights.height(x: x, y: y)
    }

    /// The tree trunks within `radius` of (x, y), standing where the trees are drawn.
    public func trunks(x: Double, y: Double, radius: Double) -> [TreeTrunks.Trunk] {
        treeTrunks?.trunks(x: x, y: y, radius: radius) { px, py in
            // The surface the scatter tests the ground on (floraGroundTakes), the same however
            // far the camera is.
            let base = self.heights.baseSurface(x: px, y: py)
            let slope = simd_length(base.gradient)
            func sample(_ g: Grid?, fallback: Float) -> Double {
                guard let g else { return Double(fallback) }
                return Double(g.sample(x: px / self.terrainDomain * Double(g.width) - 0.5, y: py / self.terrainDomain * Double(g.height) - 0.5))
            }
            let crest = RockCover.knife(x: px, y: py, radius: RockCover.crestRadius) { self.heights.height(x: $0, y: $1) }
            let rock = RockCover.cover(propensity: sample(self.rockPropensity, fallback: TerrainDetail.rockFallback),
                                       slope: slope, crest: crest)
            let band = RockCover.crestBand(crest: crest, exposure: sample(self.rockExposure, fallback: 0))
            return (base.height, slope, rock, band)
        } ?? []
    }

    /// Generates the fine ground around (x, y) now, so `groundHeight` there returns the
    /// detailed surface before the first frame is drawn (snapshots, spawning).
    public func prepareGround(x: Double, y: Double) {
        let eye = SIMD3(x, y, heights.height(x: x, y: y))
        streamer.request(detail.neededTiles(eye: eye, streamer: streamer), synchronously: true)
        guard let cmd = queue.makeCommandBuffer() else { return }
        detail.update(cmd, eye: eye, streamer: streamer, terrainParams: terrainParams, pages: streamer.update())
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    /// Vertices at the overview's cell centres, quads split along (i, j)–(i+1, j+1): the
    /// surface `Grid.meshHeight` and the shader's `shadowMeshHeight` reproduce.
    static func buildShadowMesh(device: MTLDevice, queue: MTLCommandQueue, overview g: Grid) throws -> MTLAccelerationStructure {
        let n = g.width
        var positions = [Float]()
        positions.reserveCapacity(n * n * 3)
        for j in 0..<n {
            for i in 0..<n {
                positions.append(contentsOf: [Float((Double(i) + 0.5) * g.cellSize), Float((Double(j) + 0.5) * g.cellSize), g[i, j]])
            }
        }
        var idx = [UInt32]()
        idx.reserveCapacity((n - 1) * (n - 1) * 6)
        for j in 0..<(n - 1) {
            for i in 0..<(n - 1) {
                let a = UInt32(j * n + i), b = a + 1, c = a + UInt32(n), d = c + 1
                idx.append(contentsOf: [a, b, d, a, d, c])
            }
        }
        guard let vb = device.makeBuffer(bytes: positions, length: positions.count * 4, options: .storageModeShared),
              let ib = device.makeBuffer(bytes: idx, length: idx.count * 4, options: .storageModeShared)
        else { throw RendererError.setup("shadow mesh") }
        return try buildAccelerationStructure(device: device, queue: queue, vertices: vb, stride: 12,
                                              indices: ib, triangles: idx.count / 3)
    }

    /// Cloud base (lifting condensation level): ~400 m at night, ~800 m early afternoon
    /// (Hartley & Chen; research/clouds.md §2).
    var cloudBase: Double { 600 - 200 * cos(2 * Double.pi * (hour - 14) / 24) }

    /// Windward orographic cloud is thickest around dawn and thinnest mid-afternoon.
    var orographicGain: Double { 0.85 + 0.15 * cos(2 * Double.pi * (hour - 7) / 24) }

    func uploadSkyView() {
        skyViewIndex = (skyViewIndex + 1) % skyViews.count
        let (w, h) = Atmosphere.skyViewSize
        var texels = [Float]()
        texels.reserveCapacity(w * h * 4)
        for c in light.skyView { texels += [Float(c.r), Float(c.g), Float(c.b), 1] }
        skyViews[skyViewIndex].replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0,
                                       withBytes: texels, bytesPerRow: w * 16)
    }

    /// One bottom-level acceleration structure over the whole terrain mesh, built once and
    /// compacted. Shares the render vertex buffer: positions are its first 12 bytes.
    static func buildAccelerationStructure(device: MTLDevice, queue: MTLCommandQueue, vertices: MTLBuffer,
                                           stride: Int, indices: MTLBuffer, triangles: Int) throws -> MTLAccelerationStructure {
        let geometry = MTLAccelerationStructureTriangleGeometryDescriptor()
        geometry.vertexBuffer = vertices
        geometry.vertexStride = stride
        geometry.vertexFormat = .float3
        geometry.indexBuffer = indices
        geometry.indexType = .uint32
        geometry.triangleCount = triangles
        geometry.opaque = true
        let desc = MTLPrimitiveAccelerationStructureDescriptor()
        desc.geometryDescriptors = [geometry]

        let sizes = device.accelerationStructureSizes(descriptor: desc)
        guard let accel = device.makeAccelerationStructure(size: sizes.accelerationStructureSize),
              let scratch = device.makeBuffer(length: sizes.buildScratchBufferSize, options: .storageModePrivate),
              let compactedSize = device.makeBuffer(length: MemoryLayout<UInt32>.size, options: .storageModeShared),
              let cmd = queue.makeCommandBuffer(), let enc = cmd.makeAccelerationStructureCommandEncoder()
        else { throw RendererError.setup("acceleration structure") }
        enc.build(accelerationStructure: accel, descriptor: desc, scratchBuffer: scratch, scratchBufferOffset: 0)
        enc.writeCompactedSize(accelerationStructure: accel, buffer: compactedSize, offset: 0)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let size = Int(compactedSize.contents().load(as: UInt32.self))
        guard let compact = device.makeAccelerationStructure(size: size),
              let cmd2 = queue.makeCommandBuffer(), let enc2 = cmd2.makeAccelerationStructureCommandEncoder()
        else { throw RendererError.setup("compacted acceleration structure") }
        enc2.copyAndCompact(sourceAccelerationStructure: accel, destinationAccelerationStructure: compact)
        enc2.endEncoding()
        cmd2.commit()
        cmd2.waitUntilCompleted()
        return compact
    }

    /// Clear colour behind the sky pass (which covers every pixel): the horizon haze, tone
    /// mapped like the terrain (linear, since the target applies the sRGB encoding on write).
    public static var skyClearColor: MTLClearColor {
        // Only shows if the sky pass is skipped; the reference sun's haze is close enough.
        let c = Look.toneMap(Look.haze)
        return MTLClearColor(red: c.r, green: c.g, blue: c.b, alpha: 1)
    }

    /// Renders one frame into the view's drawable.
    public func draw(in view: MTKView, eye: SIMD3<Double>, forward: SIMD3<Float>) {
        guard let drawable = view.currentDrawable, let cmd = queue.makeCommandBuffer() else { return }
        encode([cmd], color: drawable.texture, eye: eye, forward: forward)
        cmd.present(drawable)
        cmd.addCompletedHandler { [weak self] done in
            // Completed in order on the queue, so the frame ahead's end is already recorded.
            guard let self else { return }
            let ms = TerrainRenderer.frameGPUSeconds(start: done.gpuStartTime, end: done.gpuEndTime,
                                                     previousEnd: self.lastFrameGPUEnd.withLock { $0 }) * 1000
            self.lastFrameGPUEnd.withLock { $0 = done.gpuEndTime }
            DispatchQueue.main.async { self.stats.gpuMilliseconds = ms }
        }
        cmd.commit()
    }

    /// When the last drawn frame's command buffer finished on the GPU.
    let lastFrameGPUEnd = OSAllocatedUnfairLock(initialState: 0.0)
    /// A frame's own GPU time: from its start, or from the end of the frame ahead of it if that
    /// was still running (two frames are queued whenever the GPU can't keep up with the screen,
    /// always on a 120 Hz one), to its end. Start to end alone counts the overlap twice.
    public static func frameGPUSeconds(start: Double, end: Double, previousEnd: Double) -> Double {
        Swift.max(0, end - Swift.max(start, previousEnd))
    }

    /// Number of frames a snapshot renders at one camera so the cloud history converges.
    public static let snapshotFrames = 24
    /// The passes a snapshot times one by one (`Stats.passMilliseconds`, in this order): the
    /// frame's setup (fine detail, tree scatter and shadow maps, the sea's waves) with the depth
    /// prepass, the clouds, the sun's shadow rays, the lamps' rays, the shading of every surface,
    /// and the antialiasing resolve with the present.
    public static let timedPasses = ["depth", "clouds", "rays", "lamps", "surfaces", "post"]

    /// Renders a view offscreen and returns it as 8-bit RGB, top row first: `snapshotFrames`
    /// frames at the same camera, so the clouds look as they do in the running app.
    /// Lets tools and CI inspect what the app draws without a window or screen capture.
    /// `warmup` seconds before it, the sea runs on at 60 frames a second up to `clock` (so the
    /// whitecaps' foam has built up and faded as in the running app; the clock ends where it was).
    public func snapshot(width: Int, height: Int, eye: SIMD3<Double>, forward: SIMD3<Float>,
                         colorFormat: MTLPixelFormat = .bgra8Unorm_srgb, warmup: Double = 0) throws -> [UInt8] {
        let color = try snapshotTarget(width: width, height: height, colorFormat: colorFormat)
        let budget = bakeBudget
        bakeBudget = .max
        defer { bakeBudget = budget }
        guard let cmd = queue.makeCommandBuffer(), let timed = queue.makeCommandBuffer()
        else { throw RendererError.setup("snapshot targets") }
        // A fresh history, then enough frames at this camera for it to settle. Frames count
        // as 1/60 s apart for the trees' LOD fades, as in the running app.
        flora?.fixedFrameTime = 1.0 / 60
        historyValid = false
        ocean.resetHistory()
        adaptEye(at: eye, forward: forward, dt: nil)
        try runUp(to: clock, seconds: warmup, color: color, eye: eye, forward: forward)
        for k in 0..<TerrainRenderer.snapshotFrames {
            // Load every tile the view needs before the first frame: snapshots don't stream.
            encode([cmd], color: color, eye: eye, forward: forward, synchronousStreaming: k == 0)
        }
        cmd.commit()
        cmd.waitUntilCompleted()
        // Timing, on an idle GPU: settled frames back to back as the app draws them, then
        // one frame split into its passes, each run alone.
        let timedFrames = 8
        for _ in 0..<timedFrames { encode([timed], color: color, eye: eye, forward: forward) }
        timed.commit()
        timed.waitUntilCompleted()
        stats.gpuMilliseconds = (timed.gpuEndTime - timed.gpuStartTime) * 1000 / Double(timedFrames)
        if let counts = flora?.lastCounts() {
            stats.floraInstances = counts.instances
            stats.floraTriangles = counts.triangles
            stats.shadowCasters = treeShadowsDrawn ? flora?.casterCounts() ?? [] : []
            stats.coverBlades = groundCover?.lastDrawn ?? (0, 0)
            stats.coverClusters = groundCover?.lastClusters ?? 0
        }
        let passes = (0..<TerrainRenderer.timedPasses.count).compactMap { _ in queue.makeCommandBuffer() }
        if passes.count == TerrainRenderer.timedPasses.count {
            encode(passes, color: color, eye: eye, forward: forward)
            stats.passMilliseconds = passes.map { pass in
                pass.commit()
                pass.waitUntilCompleted()
                return (pass.gpuEndTime - pass.gpuStartTime) * 1000
            }
        }

        return rgb(color)
    }

    /// Frames as the running app draws them, history kept from one to the next: after
    /// `warmup` seconds at 60 frames a second up to `clock`, `count` frames `step` seconds
    /// apart (the frames between drawn too, 1/60 s apart), each as 8-bit RGB, top row first.
    /// For the surf's and the whitecaps' motion, and for flicker from frame to frame.
    public func snapshotSequence(width: Int, height: Int, eye: SIMD3<Double>, forward: SIMD3<Float>,
                                 count: Int, step: Double, warmup: Double,
                                 colorFormat: MTLPixelFormat = .bgra8Unorm_srgb) throws -> [[UInt8]] {
        let color = try snapshotTarget(width: width, height: height, colorFormat: colorFormat)
        let budget = bakeBudget
        bakeBudget = .max
        defer { bakeBudget = budget }
        flora?.fixedFrameTime = 1.0 / 60
        historyValid = false
        ocean.resetHistory()
        let start = clock
        walkStart = start
        // Load every tile the view needs first: snapshots don't stream.
        if let cmd = queue.makeCommandBuffer() {
            encode([cmd], color: color, eye: eye, forward: forward, synchronousStreaming: true)
            cmd.commit()
        }
        try runUp(to: start, seconds: Swift.max(warmup, 0.5), color: color, eye: eye, forward: forward)
        var frames: [[UInt8]] = []
        for k in 0..<count {
            let target = start + Double(k) * step
            let between = k == 0 ? 0 : Swift.max(Int((step * 60).rounded()) - 1, 0)
            try runUp(to: target, seconds: Double(between) / 60, color: color, eye: eye, forward: forward)
            clock = target
            guard let cmd = queue.makeCommandBuffer() else { throw RendererError.setup("snapshot frame") }
            let shot = framed(eye, forward)
            adaptEye(at: shot.eye, forward: shot.forward, dt: k == 0 ? nil : step)
            encode([cmd], color: color, eye: shot.eye, forward: shot.forward)
            cmd.commit()
            cmd.waitUntilCompleted()
            if ProcessInfo.processInfo.environment["ISLAND_LIP_DEBUG"] != nil { print(ocean.lip.debugSummary()) }
            frames.append(rgb(color))
        }
        walkStart = nil
        return frames
    }

    /// `snapshotSequence` walks the camera this fast (m/s) along `forward` on the level,
    /// at its height above the ground, for checking popping in motion (Snapshots --walk).
    public var walkSpeed: Double = 0
    private var walkStart: Double?

    /// A third-person rig for sequences (Snapshots --third-person): from the seconds since the
    /// sequence's start, the eye, where it looks and the walker's body. Replaces `walkSpeed`.
    public var rig: ((Double) -> (eye: SIMD3<Double>, forward: SIMD3<Float>, body: WalkerBodyPose?))?

    /// A sequence frame's camera at the current clock: the rig's (posing the body), else walked.
    private func framed(_ eye: SIMD3<Double>, _ forward: SIMD3<Float>) -> (eye: SIMD3<Double>, forward: SIMD3<Float>) {
        if let rig, let start = walkStart {
            let r = rig(clock - start)
            walkerPose = r.body
            return (r.eye, r.forward)
        }
        return (walked(eye, forward: forward), forward)
    }

    /// Where a walking sequence's camera is at the current clock.
    private func walked(_ eye: SIMD3<Double>, forward: SIMD3<Float>) -> SIMD3<Double> {
        guard let start = walkStart, walkSpeed != 0 else { return eye }
        let level = SIMD2(Double(forward.x), Double(forward.y))
        let length = (level.x * level.x + level.y * level.y).squareRoot()
        guard length > 1e-6 else { return eye }
        let moved = SIMD2(eye.x, eye.y) + level / length * (walkSpeed * (clock - start))
        let above = eye.z - groundHeight(x: eye.x, y: eye.y)
        return SIMD3(moved.x, moved.y, groundHeight(x: moved.x, y: moved.y) + above)
    }

    private func snapshotTarget(width: Int, height: Int, colorFormat: MTLPixelFormat) throws -> MTLTexture {
        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: colorFormat, width: width, height: height, mipmapped: false)
        colorDesc.usage = [.renderTarget]
        colorDesc.storageMode = .shared
        guard let color = device.makeTexture(descriptor: colorDesc) else { throw RendererError.setup("snapshot targets") }
        return color
    }

    /// Frames 1/60 s apart over the `seconds` before `end` (none at `end` itself), the clock
    /// set to each; committed in batches, waiting on each.
    private func runUp(to end: Double, seconds: Double, color: MTLTexture, eye: SIMD3<Double>, forward: SIMD3<Float>) throws {
        let frames = Int((seconds * 60).rounded())
        var k = 0
        while k < frames {
            guard let cmd = queue.makeCommandBuffer() else { throw RendererError.setup("snapshot warm-up") }
            for _ in 0..<Swift.min(8, frames - k) {
                clock = end - Double(frames - k) / 60
                let shot = framed(eye, forward)
                encode([cmd], color: color, eye: shot.eye, forward: shot.forward)
                k += 1
            }
            cmd.commit()
            cmd.waitUntilCompleted()
        }
        clock = end
    }

    /// The colour target as 8-bit RGB, top row first.
    private func rgb(_ color: MTLTexture) -> [UInt8] {
        let width = color.width, height = color.height
        var bgra = [UInt8](repeating: 0, count: width * height * 4)
        bgra.withUnsafeMutableBytes { buf in
            color.getBytes(buf.baseAddress!, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        }
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for p in 0..<(width * height) {
            rgb[p * 3] = bgra[p * 4 + 2]
            rgb[p * 3 + 1] = bgra[p * 4 + 1]
            rgb[p * 3 + 2] = bgra[p * 4]
        }
        return rgb
    }

    func makeTargets(outputWidth: Int, outputHeight: Int, drawableWidth: Int, drawableHeight: Int) -> Targets? {
        let drawScale = renderScale
        let width = Swift.max(1, Int((Double(outputWidth) * drawScale).rounded()))
        let height = Swift.max(1, Int((Double(outputHeight) * drawScale).rounded()))
        var color: MTLTexture?, motion: MTLTexture?, upscaled: MTLTexture?, scaler: MTLFXTemporalScaler?
        var resolved: [MTLTexture] = []
        var depthUsage: MTLTextureUsage = [.renderTarget, .shaderRead]
        func texture(_ format: MTLPixelFormat, _ w: Int, _ h: Int, _ usage: MTLTextureUsage) -> MTLTexture? {
            let t = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
            t.usage = usage
            t.storageMode = .private
            return device.makeTexture(descriptor: t)
        }
        if antialiasing == .temporal {
            color = texture(shadeFormat, width, height, [.renderTarget, .shaderRead])
            motion = texture(.rg16Float, width, height, [.shaderRead, .shaderWrite, .renderTarget])
            resolved = (0..<2).compactMap { _ in texture(shadeFormat, width, height, [.shaderRead, .shaderWrite]) }
            if color == nil || motion == nil || resolved.count < 2 { return nil }
        }
        if case .upscaled = antialiasing {
            let d = MTLFXTemporalScalerDescriptor()
            d.inputWidth = width
            d.inputHeight = height
            d.outputWidth = outputWidth
            d.outputHeight = outputHeight
            d.colorTextureFormat = shadeFormat
            d.depthTextureFormat = depthFormat
            d.motionTextureFormat = .rg16Float
            d.outputTextureFormat = shadeFormat
            d.isAutoExposureEnabled = false
            guard let s = d.makeTemporalScaler(device: device) else { return nil }
            scaler = s
            depthUsage.formUnion(s.depthTextureUsage)
            color = texture(shadeFormat, width, height, s.colorTextureUsage.union(.renderTarget))
            motion = texture(.rg16Float, width, height, s.motionTextureUsage.union([.shaderWrite, .renderTarget]))
            upscaled = texture(shadeFormat, outputWidth, outputHeight, s.outputTextureUsage.union(.shaderRead))
            if color == nil || motion == nil || upscaled == nil { return nil }
        }
        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: depthFormat, width: width, height: height, mipmapped: false)
        depthDesc.usage = depthUsage
        depthDesc.storageMode = .private
        // Clouds at no more than 360 rows (half resolution at 720p, a quarter at 1440p),
        // so their cost stays near that of a 720p frame; the history smooths the rest.
        let scale = Swift.max(2, (height + 359) / 360)
        let cloudWidth = (width + scale - 1) / scale, cloudHeight = (height + scale - 1) / scale
        func reduced(_ format: MTLPixelFormat) -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: cloudWidth, height: cloudHeight, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            return device.makeTexture(descriptor: d)
        }
        var surface: MTLTexture?, sun: MTLTexture?, nearSun: MTLTexture?, buildingSun: MTLTexture?, lamp: MTLTexture?, lampRaw: MTLTexture?
        var lampHistory: [MTLTexture] = [], lampTiles: MTLBuffer?
        if lampLightPipeline != nil {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            lamp = device.makeTexture(descriptor: d)
            let half = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Uint, width: (width + 1) / 2,
                                                                height: (height + 1) / 2, mipmapped: false)
            half.usage = [.shaderRead, .shaderWrite]
            half.storageMode = .private
            lampRaw = device.makeTexture(descriptor: half)
            lampHistory = (0..<2).compactMap { _ in device.makeTexture(descriptor: d) }
            lampTiles = device.makeBuffer(length: Floodlights.tiles(width: width, height: height).bytes, options: .storageModePrivate)
            if lamp == nil || lampRaw == nil || lampHistory.count < 2 || lampTiles == nil { return nil }
        }
        if sunShadowPipeline != nil {
            let surfaceDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Uint, width: width, height: height, mipmapped: false)
            surfaceDesc.usage = [.renderTarget, .shaderRead]
            surfaceDesc.storageMode = .private
            // Terrain visibility (r) and the sun the trees let through (g).
            let sunDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: width, height: height, mipmapped: false)
            sunDesc.usage = [.shaderRead, .shaderWrite]  // read_write in sunShadow's second pass
            sunDesc.storageMode = .private
            surface = device.makeTexture(descriptor: surfaceDesc)
            sun = device.makeTexture(descriptor: sunDesc)
            let nearDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg16Float, width: (width + 3) / 4 + 1,
                                                                    height: (height + 3) / 4 + 1, mipmapped: false)
            nearDesc.usage = [.shaderRead, .shaderWrite]
            nearDesc.storageMode = .private
            nearSun = device.makeTexture(descriptor: nearDesc)
            // −1 where no building is near, else the share of the sun they let through.
            let builtDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: width, height: height, mipmapped: false)
            builtDesc.usage = [.shaderRead, .shaderWrite]  // read_write in buildingSunPass's second pass
            builtDesc.storageMode = .private
            buildingSun = device.makeTexture(descriptor: builtDesc)
            if surface == nil || sun == nil || nearSun == nil || buildingSun == nil { return nil }
        }
        guard let depth = device.makeTexture(descriptor: depthDesc),
              let clouds = reduced(.rgba16Float), let cloudDistance = reduced(.rg32Float),
              let h0 = reduced(.rgba16Float), let h1 = reduced(.rgba16Float),
              let d0 = reduced(.rg32Float), let d1 = reduced(.rg32Float) else { return nil }
        var reflection: MTLTexture?
        if color != nil {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: (width + 1) / 2,
                                                             height: (height + 1) / 2, mipmapped: true)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            reflection = device.makeTexture(descriptor: d)
        }
        return Targets(width: width, height: height, outputWidth: outputWidth, outputHeight: outputHeight,
                       drawableWidth: drawableWidth, drawableHeight: drawableHeight,
                       color: color, motion: motion, upscaled: upscaled, scaler: scaler, resolved: resolved, depth: depth, surface: surface, sun: sun, nearSun: nearSun, buildingSun: buildingSun, lamp: lamp,
                       lampRaw: lampRaw, lampHistory: lampHistory, lampTiles: lampTiles,
                       clouds: clouds, cloudDistance: cloudDistance, history: [h0, h1], historyDistance: [d0, d1],
                       reflection: reflection)
    }

    struct FrameTerrain {
        var pages: MTLBuffer
        var nodes: MTLBuffer
        var full: Int
        var half: Int
        /// The nodes drawn, in the buffer's order.
        var selected: [TerrainQuadtree.Node]
    }

    /// Picks this frame's nodes, asks for their tiles and uploads what has loaded.
    /// The terrain nodes and tiles for a view: the tiles of all of it, but only the nodes in
    /// `drawn` (the view, or from indoors the part of it that shows the outdoors).
    func prepareTerrain(eye: SIMD3<Double>, viewProjection: simd_float4x4, drawn drawnView: simd_float4x4,
                        synchronously: Bool) -> FrameTerrain {
        // Frustum planes in camera-relative space, from the rows of the view-projection.
        func frustum(_ m: simd_float4x4) -> [SIMD4<Double>] {
            func row(_ i: Int) -> SIMD4<Double> {
                SIMD4(Double(m.columns.0[i]), Double(m.columns.1[i]), Double(m.columns.2[i]), Double(m.columns.3[i]))
            }
            let r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3)
            return [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2]
        }
        // A box is outside when its corner furthest along a plane's normal is behind it.
        func inside(_ planes: [SIMD4<Double>], _ lo: SIMD3<Double>, _ hi: SIMD3<Double>) -> Bool {
            let a: SIMD3<Double> = lo - eye, b: SIMD3<Double> = hi - eye
            for p in planes {
                let x: Double = p.x > 0 ? b.x : a.x
                let y: Double = p.y > 0 ? b.y : a.y
                let z: Double = p.z > 0 ? b.z : a.z
                let distance: Double = p.x * x + p.y * y + p.z * z + p.w
                if distance < 0 { return false }
            }
            return true
        }
        let planes = frustum(viewProjection)
        func visible(_ lo: SIMD3<Double>, _ hi: SIMD3<Double>) -> Bool { inside(planes, lo, hi) }
        var selected = quadtree.select(eye: (eye.x, eye.y, eye.z), visible: visible)
        var keys: [TerrainStreamer.Key] = []
        let detailLods = detail.levels
        for node in selected {
            let level = Swift.min(Swift.max(node.lod - detailLods, 0), terrain.levels - 1)
            keys += streamer.keys(level: level, x: node.x, y: node.y, size: node.size)
            if node.lod >= detailLods && level + 1 < terrain.levels {
                keys += streamer.keys(level: level + 1, x: node.x, y: node.y, size: node.size)
            }
        }
        keys += detail.neededTiles(eye: eye, streamer: streamer)
        streamer.request(keys, synchronously: synchronously)
        let pages = streamer.update()

        if drawnView != viewProjection {
            let through = frustum(drawnView)
            func shown(_ lo: SIMD3<Double>, _ hi: SIMD3<Double>) -> Bool { inside(through, lo, hi) }
            selected = quadtree.select(eye: (eye.x, eye.y, eye.z), visible: shown)
        }
        let full = selected.filter { !$0.half }, half = selected.filter { $0.half }
        let drawn = Array((full + half).prefix(TerrainRenderer.maxNodes))
        let count = drawn.count
        // A buffer of its own each frame: snapshots encode several frames into one command
        // buffer, and a frame's nodes and slots must not change under it before it runs.
        let draws = drawn.map {
            DrawNode(origin: SIMD2(Float($0.x), Float($0.y)), lod: Int32($0.lod),
                     quads: Int32($0.half ? TerrainRenderer.nodeQuads / 2 : TerrainRenderer.nodeQuads))
        }
        let buffer = TerrainRenderer.buffer(device, draws)
        stats.nodes = count
        stats.residentTiles = streamer.residentCount
        stats.loadingTiles = streamer.backlog
        let fullCount = Swift.min(full.count, count)
        return FrameTerrain(pages: pages, nodes: buffer, full: fullCount, half: count - fullCount, selected: drawn)
    }

    func bindTerrain(_ enc: MTLRenderCommandEncoder, frame: FrameTerrain) {
        var params = terrainParams
        enc.setVertexBytes(&params, length: MemoryLayout<TerrainParams>.stride, index: 3)
        enc.setVertexBuffer(frame.pages, offset: 0, index: 5)
        enc.setVertexTexture(streamer.tiles, index: 0)
        enc.setVertexTexture(skyVisibility, index: 1)
        enc.setVertexTexture(horizons, index: 2)
        var detailParams = detail.params
        enc.setVertexBytes(&detailParams, length: MemoryLayout<TerrainDetail.Params>.stride, index: 6)
        enc.setVertexTexture(detail.texture, index: 3)
    }

    /// Each lamp's light for this frame: nothing by day (count 0), otherwise every lamp whose
    /// light reaches the view (Floodlights.visible) in the frame's lamp buffer, nearest first,
    /// with its pose, cone, colour and intensity at the photocell's warm-up for `hour` and `day`;
    /// and ahead of them the walker's headlamps (Headlamps), where its body is drawn.
    func setLamps(_ u: inout Uniforms) {
        u.lampLight = .zero
        u.lampGlass = .zero
        frameLamps = nil
        visibleLamps = []
        frameHeadlamps = 0
        frameFloodlight = []
        defer { if frameHeadlamps == 0 { lastHeadlamps = [] } }
        var data: [Floodlights.GPULamp] = []
        // The headlamps first: always the nearest, and never culled (they light what is in view).
        if let pose = walkerPose, let colour = Headlamps.light(hour: hour, day: day, enabled: headlamps && !lampsOff) {
            let lamps = Headlamps.lamps(pose: pose)
            for (k, lamp) in lamps.enumerated() {
                let moving = k >= lastHeadlamps.count || lastHeadlamps[k].position != lamp.position
                    || lastHeadlamps[k].direction != lamp.direction
                data.append(Floodlights.GPULamp(lamp, colour: SIMD3<Float>(colour), moving: moving))
            }
            lastHeadlamps = lamps
            frameHeadlamps = lamps.count
        }
        let light = lampsOff ? [] : floodlights.light(hour: hour, day: day, override: lampType)
        var offsets = lampOffsets
        if let k = Self.swingLamp { offsets[k] = Floodlights.swing(clock: clock) }
        defer { lastLampOffsets = offsets }
        if !light.isEmpty {
            let eye = SIMD3<Double>(u.cameraPosition)
            visibleLamps = Array(Floodlights.visible(floodlights.posed(offsets), viewProjection: u.viewProjection, eye: eye)
                .prefix(Floodlights.maxVisibleLamps - data.count))
            // The nearest floodlight, unless it is being moved.
            let heads = floodShadows && floodlightShadows != nil
                ? FloodlightShadows.heads(visibleLamps.filter { offsets[$0] == nil }.map { ($0, floodlights.lamps[$0]) }) : []
            frameFloodlight = heads.sorted { $0.index < $1.index }.map(\.lamp)
            data += visibleLamps.map { k -> Floodlights.GPULamp in
                let offset = offsets[k] ?? .zero
                return floodlights.frameLamp(k, colour: SIMD3<Float>(light[k].colour) * Float(light[k].output),
                                             offset: offset, moving: offset != (lastLampOffsets[k] ?? .zero),
                                             mapped: heads.contains { $0.index == k })
            }
        }
        guard !data.isEmpty else { return }
        frameLamps = device.makeBuffer(bytes: data, length: data.count * MemoryLayout<Floodlights.GPULamp>.stride,
                                       options: .storageModeShared)
        u.lampLight = SIMD4(0, 0, 0, Float(data.count))
        u.lampGlass = SIMD4(Floodlights.glassRadiance, Floodlights.intensity, 0,
                            Float(visibleLamps.isEmpty ? 0 : floodlights.monochrome(override: lampType, of: visibleLamps)))
    }

    /// The sun shadow texture already written while the sun was down (nil by day): the sun
    /// rays are skipped while it stays down.
    weak var darkSunTexture: MTLTexture?
    /// Whether the trees' shadow maps were drawn this frame (not while the sun stays down).
    var treeShadowsDrawn = false
    /// Whether the sun is below the horizon and gives no light at all.
    static func sunIsDown(_ light: SunLight) -> Bool {
        light.direction.z < -0.03 && Swift.max(light.sun.r, light.sun.g, light.sun.b) < 1e-6
    }

    /// Whether the walker's eyes light the way at night (Headlamps); `lampsOff` darkens them too.
    public var headlamps = true
    /// How many headlamps lead this frame's lamp buffer (0 or 2), and last frame's, to tell
    /// whether they moved.
    var frameHeadlamps = 0
    var lastHeadlamps: [Floodlights.Lamp] = []
    /// Whether the headlamps are lit this frame (their lenses glow).
    var headlampsLit: Bool { frameHeadlamps > 0 }

    /// How far (m) lamps are moved from their places this frame, by lamp index, and last frame.
    public var lampOffsets: [Int: SIMD3<Float>] = [:]
    var lastLampOffsets: [Int: SIMD3<Float>] = [:]
    /// This frame's offsets of the buildings' bulbs, by their order among them (IndoorRelight).
    private func bulbOffsets() -> [Int: SIMD3<Float>] {
        guard !lastLampOffsets.isEmpty, floodlights.lamps.count(where: \.indoor) == indoorVolumes.lights.placed.reduce(0, { $0 + $1.light.lamps.count })
        else { return [:] }
        var out: [Int: SIMD3<Float>] = [:]
        for (n, k) in floodlights.lamps.indices.filter({ floodlights.lamps[$0].indoor }).enumerated() { out[n] = lastLampOffsets[k] }
        return out
    }
    private var lastRelightClock = 0.0
    /// ISLAND_SWING_DOOR=k swings door k open and shut, 6 s a swing, to test the light that follows it.
    static let swingDoor = ProcessInfo.processInfo.environment["ISLAND_SWING_DOOR"].flatMap(Int.init)
    /// ISLAND_SWING_LAMP=k swings lamp k (Floodlights.swing), to test moving lamps.
    static let swingLamp = ProcessInfo.processInfo.environment["ISLAND_SWING_LAMP"].flatMap(Int.init)
    /// The lamps in this frame's lamp buffer (indices into floodlights.lamps), and the buffer.
    var visibleLamps: [Int] = []
    var frameLamps: MTLBuffer?
    /// Which of the two lamp shadow histories is this frame's.
    var lampHistoryIndex = 0

    /// Gives each of the frame's nodes its slot of the vertex pool and encodes the bake of
    /// those new to the pool or whose data has changed (within `bakeBudget`). After the fine
    /// detail's update, which the bake reads.
    func bakeTerrain(_ cmd: MTLCommandBuffer, frame: FrameTerrain) {
        stats.bakedNodes = 0
        let nodes = frame.selected
        guard !nodes.isEmpty else { return }
        let keys = nodes.map {
            TerrainVertexCache.Key(x: Float($0.x), y: Float($0.y), lod: Int32($0.lod), half: $0.half)
        }
        let levels = detail.levels
        let regions = (0..<levels).map { k -> TerrainVertexCache.DetailRegion in
            let l = detail.level(k)
            return TerrainVertexCache.DetailRegion(origin: l.origin, valid: l.valid != 0)
        }
        let changes = streamer.changes
        let size = Int32(TerrainDetail.size)
        // The samples of detail level k a node's bake reads (its grid, a grid step round it
        // for the slopes).
        func span(_ r: BakeRecord, _ k: Int) -> (SIMD2<Int32>, SIMD2<Int32>) {
            let spacing = detail.spacing(k)
            let step = Double(terrainParams.cellMetres) * pow(2, Double(r.lod - levels))
            let lo = SIMD2(Int32(((r.x - step) / spacing).rounded(.down)), Int32(((r.y - step) / spacing).rounded(.down)))
            let hi = SIMD2(Int32(((r.x + r.size + step) / spacing).rounded(.down)),
                           Int32(((r.y + r.size + step) / spacing).rounded(.down))) &+ 1
            return (lo, hi)
        }
        func reach(_ lod: Int) -> Double { Double(terrainParams.cellMetres) * pow(2, Double(lod - levels)) + 20 }
        let plan = vertexCache.plan(keys, budget: bakeBudget) { slot in
            guard var r = bakeRecords[slot] else { return true }
            if r.lod < levels {
                for k in r.lod..<levels {
                    let (lo, hi) = span(r, k)
                    if !TerrainVertexCache.detailUnchanged(lo: lo, hi: hi, baked: r.detail[k], now: regions[k], size: size) {
                        return true
                    }
                }
            }
            if r.checked != changes {
                let pad = reach(r.lod)
                if streamer.latestChange(x: r.x - pad, y: r.y - pad, size: r.size + 2 * pad) > r.tiles { return true }
                r.checked = changes
                bakeRecords[slot] = r
            }
            return false
        }
        if plan.grew || vertexCache.capacity > bakeRecords.count {
            guard let pool = try? TerrainRenderer.makeVertexPool(device: device, slots: vertexCache.capacity) else {
                fatalError("terrain vertex pool of \(vertexCache.capacity) slots")
            }
            vertexPool = pool
            bakeRecords = Array(repeating: nil, count: vertexCache.capacity)
        }
        let out = frame.nodes.contents().bindMemory(to: DrawNode.self, capacity: nodes.count)
        for (k, slot) in plan.slots.enumerated() { out[k].slot = Int32(slot) }
        guard !plan.bake.isEmpty else { return }
        let list = plan.bake.map { out[$0] }
        for i in plan.bake {
            let node = nodes[i]
            bakeRecords[plan.slots[i]] = BakeRecord(x: node.x, y: node.y, size: node.size, lod: node.lod, tiles: changes,
                                                    checked: changes, detail: regions)
        }
        stats.bakedNodes = plan.bake.count
        guard let enc = cmd.makeComputeCommandEncoder() else { return }
        enc.label = "terrain bake"
        enc.setComputePipelineState(bakePipeline)
        var params = terrainParams
        enc.setBytes(&params, length: MemoryLayout<TerrainParams>.stride, index: 0)
        var detailParams = detail.params
        enc.setBytes(&detailParams, length: MemoryLayout<TerrainDetail.Params>.stride, index: 1)
        enc.setBuffer(frame.pages, offset: 0, index: 2)
        enc.setBuffer(TerrainRenderer.buffer(device, list), offset: 0, index: 3)
        enc.setBuffer(vertexPool, offset: 0, index: 4)
        enc.setTexture(streamer.tiles, index: 0)
        enc.setTexture(skyVisibility, index: 1)
        enc.setTexture(detail.texture, index: 2)
        enc.setTexture(detail.rockMap, index: 3)
        let row = TerrainRenderer.nodeQuads + 1
        enc.dispatchThreads(MTLSize(width: row, height: row, depth: plan.bake.count),
                            threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        enc.endEncoding()
    }

    /// The frame's terrain with only those of its (baked) nodes that `keep` takes.
    func terrainNodes(of frame: FrameTerrain, keep: (TerrainQuadtree.Node) -> Bool) -> FrameTerrain {
        let kept = frame.selected.indices.filter { keep(frame.selected[$0]) }
        let all = frame.nodes.contents().bindMemory(to: DrawNode.self, capacity: Swift.max(frame.selected.count, 1))
        let full = kept.count { $0 < frame.full }
        return FrameTerrain(pages: frame.pages, nodes: TerrainRenderer.buffer(device, kept.map { all[$0] }), full: full,
                            half: kept.count - full, selected: kept.map { frame.selected[$0] })
    }

    func drawTerrain(_ enc: MTLRenderCommandEncoder, frame: FrameTerrain) {
        let stride = MemoryLayout<DrawNode>.stride
        enc.setVertexBuffer(vertexPool, offset: 0, index: 8)
        let quads = TerrainRenderer.nodeQuads
        if frame.full > 0 {
            enc.setVertexBuffer(frame.nodes, offset: 0, index: 4)
            enc.drawIndexedPrimitives(type: .triangle, indexCount: quads * quads * 6, indexType: .uint16,
                                      indexBuffer: nodeIndices.full, indexBufferOffset: 0, instanceCount: frame.full)
        }
        if frame.half > 0 {
            enc.setVertexBuffer(frame.nodes, offset: frame.full * stride, index: 4)
            enc.drawIndexedPrimitives(type: .triangle, indexCount: (quads / 2) * (quads / 2) * 6, indexType: .uint16,
                                      indexBuffer: nodeIndices.half, indexBufferOffset: 0, instanceCount: frame.half)
        }
    }

    /// Encodes one frame. With three command buffers, the depth prepass, the cloud passes and
    /// the shading pass go one into each, so each can be timed on its own.
    private func encode(_ cmds: [MTLCommandBuffer], color: MTLTexture, eye: SIMD3<Double>, forward: SIMD3<Float>,
                        synchronousStreaming: Bool = false) {
        // One command buffer for the frame, or one per pass to time them apart (`timedPasses`).
        func buffer(_ k: Int) -> MTLCommandBuffer { cmds[Swift.min(k, cmds.count - 1)] }
        let cmd = buffer(0), cloudCmd = buffer(1), raysCmd = buffer(2), lampsCmd = buffer(3), shadeCmd = buffer(4),
            postCmd = buffer(5)
        // Only the temporal modes finish the frame in a texture of their own that can be upscaled.
        let output = TerrainRenderer.internalSize(width: color.width, height: color.height,
                                                  maxPixels: presentPipeline == nil ? nil : maxDrawnPixels)
        if targets?.drawableWidth != color.width || targets?.drawableHeight != color.height
            || targets?.outputWidth != output.width || targets?.outputHeight != output.height {
            targets = makeTargets(outputWidth: output.width, outputHeight: output.height,
                                  drawableWidth: color.width, drawableHeight: color.height)
            historyValid = false
        }
        guard let targets else { return }
        let width = targets.width, height = targets.height
        let aspect = Float(width) / Float(Swift.max(height, 1))
        let proj = Matrix.perspective(fovY: 60 * .pi / 180, aspect: aspect, near: 0.3, far: 150_000)
        // Culling, LOD and motion use the plain projection; drawing uses it shifted by this
        // frame's sub-pixel jitter (Halton 2, 3 over 8 frames), which moves where each pixel
        // samples the scene to (0.5, 0.5) + jitter (pixels, y down) for the scaler to combine.
        let viewProjection = proj * Matrix.lookDirection(forward)
        var jittered = proj
        var jitter = SIMD2<Float>(0, 0)
        if antialiasing != .off {
            jitter = SIMD2(TerrainRenderer.halton(frameNumber % 8 + 1, 2), TerrainRenderer.halton(frameNumber % 8 + 1, 3)) - 0.5
            jittered.columns.2.x += 2 * jitter.x / Float(width)
            jittered.columns.2.y -= 2 * jitter.y / Float(height)
        }
        let drawViewProjection = jittered * Matrix.lookDirection(forward)
        func f3(_ c: RGB) -> SIMD3<Float> { SIMD3(Float(c.r), Float(c.g), Float(c.b)) }
        func f4(_ k: Int) -> SIMD4<Float> { let c = light.skySH[k]; return SIMD4(Float(c.r), Float(c.g), Float(c.b), 0) }
        let d = light.direction
        var u = Uniforms(
            viewProjection: drawViewProjection,
            inverseViewProjection: drawViewProjection.inverse,
            cameraPosition: SIMD3<Float>(Float(eye.x), Float(eye.y), Float(eye.z)),
            seaLevel: seaLevel,
            sunDirection: SIMD3<Float>(Float(d.x), Float(d.y), Float(d.z)),
            maxHeight: maxHeight,
            sunRadiance: f3(light.sun),
            exposure: Float(Swift.min(light.exposure * eyeGain, SunPath.maxExposure)),
            skySH: (f4(0), f4(1), f4(2), f4(3), f4(4), f4(5), f4(6), f4(7), f4(8)),
            cloudLayer: SIMD4(Float(cloudBase), Float(inversionHeight),
                              // Wrapped to keep the noise coordinates small enough for Float.
                              Float(clock.truncatingRemainder(dividingBy: 86_400 * 4)), domainSize),
            cloudWind: SIMD4(Float(cos(windDirection) * windSpeed), Float(sin(windDirection) * windSpeed),
                             // The night sky's turn: the sun's hour angle (radians).
                             Float(orographicGain), Float((hour - 12) * Double.pi / 12)),
            previousViewProjection: previousViewProjection,
            previousCamera: SIMD4(previousCamera, 0),
            frame: SIMD4(Float(width), Float(height), Float(frameNumber % 4096), historyValid ? 1 : 0),
            jitter: SIMD4(jitter.x, jitter.y, Float(renderScale), antialiasing != .off ? 1 : 0))
        setLamps(&u)
        u.cirrus = SIMD4(Float(Cirrus.wind.x), Float(Cirrus.wind.y), Float(cirrusCoverage), u.cloudLayer.z)
        // The walker's body: this frame's matrices (and last frame's, for its motion) and its
        // parts placed for the sun and lamp rays.
        let walkerDraw = walkerPose.map { walkerBody.draw(pose: $0, eye: eye, historyValid: historyValid,
                                                            lens: headlampsLit ? Headlamps.lensRadiance : 0) }
        if walkerPose == nil { walkerBody.matrices.previous = nil }
        walkerShadows?.update(cmd, pose: walkerPose)
        var doors = doorAngles
        if let k = Self.swingDoor, let count = buildings?.doorAngles.count, k < count {
            doors = doors ?? buildings?.doorAngles
            doors?[k] = Float(0.7 - 0.7 * cos(clock))
        }
        if let doors { buildings?.updateDoors(cmd, angles: doors) }
        buildings?.relightIndoors(cmd, lampOffsets: bulbOffsets(), dt: abs(clock - lastRelightClock), settle: synchronousStreaming)
        lastRelightClock = clock
        u.walkerSpheres = WalkerBodyRenderer.occluders(walkerPose)
        let skyView = skyViews[skyViewIndex]
        // The buildings' rooms in sight; from inside one the outdoors is culled to the part of the
        // picture its openings show it in.
        let outdoors = buildings.map { $0.look(from: eye, viewProjection: viewProjection, size: SIMD2(Double(width), Double(height)),
                                               culled: roomCulling) } ?? .full
        stats.buildingTriangles = buildings?.visible.triangles ?? 0
        let outdoorView = BuildingCulling.crop(viewProjection, to: outdoors)
        let frameTerrain = prepareTerrain(eye: eye, viewProjection: viewProjection, drawn: outdoorView,
                                          synchronously: synchronousStreaming)
        // 0. Fine detail for the ground the camera has moved over, then this frame's trees on it
        // and their shadow maps.
        detail.update(cmd, eye: eye, streamer: streamer, terrainParams: terrainParams, pages: frameTerrain.pages)
        bakeTerrain(cmd, frame: frameTerrain)
        flora?.scatter(cmd, uniforms: &u, eye: eye, forward: forward, viewProjection: outdoorView, terrainParams: terrainParams,
                       detail: detail, pages: frameTerrain.pages, tiles: streamer.tiles)
        groundCover?.update(cmd, uniforms: &u, eye: eye, viewProjection: outdoorView, renderHeight: height,
                            groundHeight: groundHeight(x: eye.x, y: eye.y), terrainParams: terrainParams, detail: detail,
                            pages: frameTerrain.pages, tiles: streamer.tiles, weights: groundWeights, canopyCover: canopyCover,
                            flora: flora, forward: forward)
        // Once the sun is down and gives no light, one frame leaves its shadow texture dark and
        // later frames skip its rays, and the trees' shadow maps only they read: whatever it
        // holds is multiplied by no sunlight (the time back pays for the lamps' shadow rays).
        let sunDown = TerrainRenderer.sunIsDown(light)
        let sunAlreadyDark = sunDown && targets.sun != nil && darkSunTexture === targets.sun
        darkSunTexture = sunDown ? targets.sun : nil
        treeShadowsDrawn = !sunAlreadyDark
        if treeShadowsDrawn {
            flora?.renderShadows(cmd, uniforms: &u, eye: eye, forward: forward, sun: SIMD3(d.x, d.y, d.z),
                                 aspect: Double(aspect), terrainParams: terrainParams, detail: detail,
                                 pages: frameTerrain.pages, tiles: streamer.tiles)
        }
        // The sea's waves for this moment, its nodes and the sky it reflects.
        ocean.update(cmd, uniforms: &u, eye: eye, viewProjection: outdoorView, time: clock, skyView: skyView, cloudMap: cloudMap,
                     cirrusNoise: cirrusNoise, cirrusSun: cirrusSun)
        // The last frame for the sea to mirror, if it was drawn from this history.
        let mirror = seaReflections && historyValid && reflectionValid ? targets.reflection ?? noReflection : noReflection
        stats.oceanNodes = ocean.drawnNodes
        ocean.updateLip(cmd, uniforms: &u, terrainParams: terrainParams, eye: eye, time: clock)

        // 1. Terrain depth.
        let depthPass = MTLRenderPassDescriptor()
        depthPass.depthAttachment.texture = targets.depth
        depthPass.depthAttachment.loadAction = .clear
        depthPass.depthAttachment.storeAction = .store
        depthPass.depthAttachment.clearDepth = 1
        if let surface = targets.surface {
            depthPass.colorAttachments[0].texture = surface
            depthPass.colorAttachments[0].loadAction = .dontCare  // read only where depth < 1
            depthPass.colorAttachments[0].storeAction = .store
        }
        guard let enc = cmd.makeRenderCommandEncoder(descriptor: depthPass) else { return }
        enc.label = "depth"
        enc.setRenderPipelineState(depthPipeline)
        enc.setDepthStencilState(prepassDepthState)
        enc.setCullMode(.none)
        enc.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
        enc.setFragmentBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
        bindTerrain(enc, frame: frameTerrain)
        drawTerrain(enc, frame: frameTerrain)
        buildings?.drawPrepass(enc)
        flora?.drawPrepass(enc)
        groundCover?.drawPrepass(enc)
        if let walkerDraw, walkerDraw.info.x > 0.001 {
            enc.setDepthStencilState(prepassDepthState)
            walkerBody.drawPrepass(enc, draw: walkerDraw, motion: targets.motion)
        }
        // Then the sea, in the same depth and surface buffers, so sun rays, clouds, motion and
        // haze all see the water (and the terrain under it is never shaded: the water shades its
        // floor). It writes its own motion straight into `motion`, the camera's fills in the rest.
        enc.setDepthStencilState(seaDepthState)
        bindTerrain(enc, frame: frameTerrain)
        ocean.drawPrepass(enc, uniforms: &u, motion: targets.motion)
        enc.endEncoding()
        // The camera's motion wherever nothing wrote its own this frame (motionWithParity).
        if let motionPipeline, let motion = targets.motion, let enc = cmd.makeComputeCommandEncoder() {
            enc.label = "motion"
            var m = MotionParams(inverseJittered: drawViewProjection.inverse, current: viewProjection,
                                 previous: historyValid ? previousViewProjection : viewProjection,
                                 cameraStep: SIMD4(historyValid ? u.cameraPosition - previousCamera : .zero, Float(frameNumber % 4096 & 1)))
            enc.setComputePipelineState(motionPipeline)
            enc.setBytes(&m, length: MemoryLayout<MotionParams>.stride, index: 0)
            enc.setTextures([targets.depth, motion], range: 0..<2)
            enc.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            enc.endEncoding()
        }
        flora?.buildHzb(cmd, depth: targets.depth, viewProjection: viewProjection, eye: eye, forward: forward)
        // 2. The cloud shadow map, then clouds at reduced resolution, marched up to that depth
        // and blended into the history.
        let previous = historyIndex, next = 1 - historyIndex
        guard let compute = cloudCmd.makeComputeCommandEncoder() else { return }
        compute.label = "clouds"
        let group = MTLSize(width: 8, height: 8, depth: 1)
        compute.setComputePipelineState(cloudShadowPipeline)
        compute.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
        compute.setTextures([cloudMap, cloudShadows, cloudShapeNoise, cloudDetailNoise, cirrusNoise], range: 0..<5)
        compute.dispatchThreads(MTLSize(width: cloudShadows.width, height: cloudShadows.height, depth: 1),
                                threadsPerThreadgroup: group)
        let grid = MTLSize(width: targets.clouds.width, height: targets.clouds.height, depth: 1)
        compute.setComputePipelineState(cloudMarch)
        compute.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
        compute.setTextures([targets.depth, skyView, cloudMap, targets.clouds, targets.cloudDistance,
                             cloudShapeNoise, cloudDetailNoise], range: 0..<7)
        compute.dispatchThreads(grid, threadsPerThreadgroup: group)
        compute.setComputePipelineState(cloudResolve)
        compute.setTextures([targets.clouds, targets.cloudDistance, targets.history[previous], targets.historyDistance[previous],
                             targets.history[next], targets.historyDistance[next]], range: 0..<6)
        compute.dispatchThreads(grid, threadsPerThreadgroup: group)
        compute.endEncoding()

        // 3. Sun rays from every terrain pixel (after the cloud shadow map, which skips them
        // under thick cloud); at night not at all (sunAlreadyDark).
        if !sunAlreadyDark, let sunShadowPipeline, let nearSunPipeline, let terrainAccel, let surface = targets.surface,
           let sun = targets.sun, let nearSun = targets.nearSun, let rays = raysCmd.makeComputeCommandEncoder() {
            rays.label = "sun rays"
            // The ground's small relief towards the sun, at one pixel per 4×4 block (nearSunMarch).
            rays.setComputePipelineState(nearSunPipeline)
            rays.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
            var params = terrainParams
            rays.setBytes(&params, length: MemoryLayout<TerrainParams>.stride, index: 1)
            rays.setBuffer(frameTerrain.pages, offset: 0, index: 2)
            var detailParams = detail.params
            rays.setBytes(&detailParams, length: MemoryLayout<TerrainDetail.Params>.stride, index: 3)
            rays.setTextures([surface, targets.depth, streamer.tiles, detail.texture, nearSun], range: 0..<5)
            rays.dispatchThreads(MTLSize(width: nearSun.width, height: nearSun.height, depth: 1), threadsPerThreadgroup: group)
            // The buildings' sun: one pixel per 4×4 block, the rest of the 2×2 grid, then every pixel, each
            // sharing its neighbours' answer where they settle it (buildingSunPass).
            if let buildings, let accel = buildings.accel, let buildingSunPipeline, let built = targets.buildingSun {
                rays.setComputePipelineState(buildingSunPipeline)
                rays.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
                rays.setAccelerationStructure(accel, bufferIndex: 4)
                rays.setBuffer(structureBuffer, offset: 0, index: StructureLookup.bufferIndex)
                var origin = buildings.accelOrigin
                rays.setBytes(&origin, length: 12, index: 5)
                rays.setTextures([surface, targets.depth, built, horizons, cloudShadows, shadowMeshHeights], range: 0..<6)
                for pass: UInt32 in [0, 1, 2] {
                    var pass = pass
                    rays.setBytes(&pass, length: 4, index: 2)
                    let step = 4 >> Int(pass)
                    rays.dispatchThreads(MTLSize(width: (width + step - 1) / step, height: (height + step - 1) / step, depth: 1),
                                         threadsPerThreadgroup: group)
                }
                rays.setTexture(built, index: 8)
            }
            rays.setComputePipelineState(sunShadowPipeline)
            rays.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
            rays.setAccelerationStructure(terrainAccel, bufferIndex: 1)
            rays.setTextures([surface, targets.depth, horizons, cloudShadows, sun, shadowMeshHeights], range: 0..<6)
            if let maps = flora?.casters?.maps, var trees = flora?.shadowParams {
                rays.setTexture(maps, index: 6)
                rays.setBytes(&trees, length: trees.count * 16, index: 3)
            }
            walkerShadows?.bind(rays, raysIndex: 7, accelIndex: 8)
            rays.setTexture(nearSun, index: 7)
            // The terrain at one pixel per 2×2 block, then the rest where those disagree.
            var pass: UInt32 = 0
            rays.setBytes(&pass, length: 4, index: 2)
            rays.dispatchThreads(MTLSize(width: (width + 1) / 2, height: (height + 1) / 2, depth: 1), threadsPerThreadgroup: group)
            pass = 1
            rays.setBytes(&pass, length: 4, index: 2)
            rays.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: group)
            rays.endEncoding()
        }

        // The lamps' shadows at night: the light grid, a few shadow rays per 2×2 block, and
        // their denoising.
        let lampsLit = u.lampLight.w > 0.5
        if lampsLit, let lampLightPipeline, let lampTilesPipeline, let lampDenoisePipeline, let frameLamps,
           let surface = targets.surface, let lamp = targets.lamp, let raw = targets.lampRaw, let tiles = targets.lampTiles,
           let headlampShadows {
            // What stands in the headlamps' beams.
            var beam = HeadlampShadows.Uniforms()
            if beamShadows, let view = HeadlampShadows.View(lastHeadlamps) {
                beam = view.uniforms(eye: eye)
                // (Hand-placed sheets of plants cast none, as in the sun.)
                let flora = flora?.specimens == nil ? flora : nil
                if let flora {
                    headlampShadows.plants?.scatter(lampsCmd, view: view, mapSize: HeadlampShadows.mapSize, eye: eye, uniforms: u,
                                                  flora: flora, terrainParams: terrainParams, detail: detail, pages: frameTerrain.pages, tiles: streamer.tiles)
                }
                let near = terrainNodes(of: frameTerrain) { view.reaches(x: $0.x, y: $0.y, size: $0.size) }
                headlampShadows.draw(lampsCmd, view: view, eye: eye, uniforms: u, flora: flora,
                                     cover: groundCover) { enc in
                    bindTerrain(enc, frame: near)
                    drawTerrain(enc, frame: near)
                }
            }
            // And in the floodlight's.
            var flood = FloodlightShadows.Uniforms()
            if let floodlightShadows, let head = frameFloodlight.first {
                let reach = Double(head.reach)
                let stamp = streamer.latestChange(x: Double(head.position.x) - reach, y: Double(head.position.y) - reach, size: 2 * reach)
                floodlightShadows.update(lampsCmd, heads: frameFloodlight, stamp: stamp, all: synchronousStreaming, uniforms: u,
                                         flora: flora?.specimens == nil ? flora : nil, terrainParams: terrainParams, detail: detail,
                                         pages: frameTerrain.pages, tiles: streamer.tiles) { self.heights.height(x: $0, y: $1) }
                flood = floodlightShadows.uniforms(eye: eye)
                if let groundCover {
                    // Round a point ahead of the camera, on the ground.
                    let ahead = SIMD2<Double>(Double(forward.x), Double(forward.y)), l = simd_length(ahead)
                    let c = SIMD2(eye.x, eye.y) + (l > 1e-3 ? ahead / l * FloodlightShadows.grassAhead : .zero)
                    flood.grass = floodlightShadows.drawGrass(lampsCmd, centre: SIMD3(c.x, c.y, heights.height(x: c.x, y: c.y)), eye: eye,
                                                              uniforms: u, cover: groundCover) ?? BeamUniforms()
                }
            }
            guard let enc = lampsCmd.makeComputeCommandEncoder() else { return }
            enc.label = "lamps"
            enc.setComputePipelineState(lampTilesPipeline)
            enc.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
            enc.setBuffer(frameLamps, offset: 0, index: 1)
            enc.setBuffer(tiles, offset: 0, index: 2)
            enc.setBuffer(lampVolumeHeaders, offset: 0, index: 3)
            enc.setBuffer(lampVolumeCells, offset: 0, index: 6)
            enc.setTextures([surface, targets.depth], range: 0..<2)
            let grid = Floodlights.tiles(width: width, height: height)
            enc.dispatchThreadgroups(MTLSize(width: grid.across, height: grid.down, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            enc.setComputePipelineState(lampLightPipeline)
            enc.setTextures([surface, targets.depth, raw, headlampShadows.map], range: 0..<4)
            enc.setBytes(&beam, length: MemoryLayout<HeadlampShadows.Uniforms>.stride, index: 9)
            enc.setTextures([floodlightShadows?.maps ?? noFloodMaps, floodlightShadows?.grassMap ?? headlampShadows.map], range: 4..<6)
            enc.setBytes(&flood, length: MemoryLayout<FloodlightShadows.Uniforms>.stride, index: 10)
            walkerShadows?.bind(enc, raysIndex: 7, accelIndex: 8)
            if let buildings, let accel = buildings.accel {
                enc.setAccelerationStructure(accel, bufferIndex: 4)
                var origin = buildings.accelOrigin
                enc.setBytes(&origin, length: 12, index: 5)
            }
            enc.dispatchThreads(MTLSize(width: raw.width, height: raw.height, depth: 1), threadsPerThreadgroup: group)
            lampHistoryIndex ^= 1
            enc.setComputePipelineState(lampDenoisePipeline)
            enc.setBuffer(frameLamps, offset: 0, index: 1)
            enc.setBuffer(tiles, offset: 0, index: 2)
            enc.setTextures([raw, surface, targets.depth, targets.lampHistory[lampHistoryIndex ^ 1],
                             targets.lampHistory[lampHistoryIndex], lamp], range: 0..<6)
            enc.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: group)
            enc.endEncoding()
        }
        // The shaders read the lamp texture only when lamps are lit with ray tracing.
        if targets.lamp == nil { u.lampLight.w = 0 }

        // 4. Sky where nothing covers it, then the nearest surface (terrain, trees, ground cover,
        // then the sea over its own floor), all with clouds.
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = targets.color ?? color
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = TerrainRenderer.skyClearColor
        pass.depthAttachment.texture = targets.depth
        pass.depthAttachment.loadAction = .load
        pass.depthAttachment.storeAction = .dontCare
        guard let shade = shadeCmd.makeRenderCommandEncoder(descriptor: pass) else { return }
        shade.label = "shade"
        shade.setRenderPipelineState(skyPipeline)
        shade.setDepthStencilState(skyDepthState)
        shade.setCullMode(.none)
        shade.setFragmentBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
        shade.setFragmentTextures([skyView, cloudMap, targets.history[next], targets.historyDistance[next], cloudShadows],
                                  range: 0..<5)
        ocean.bindSky(shade)
        shade.setFragmentTexture(mirror, index: 14)
        shade.setFragmentTexture(galaxy, index: 20)
        shade.setFragmentTextures([cirrusNoise, cirrusSun], range: 22..<24)
        shade.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)

        shade.setRenderPipelineState(pipeline)
        shade.setDepthStencilState(depthState)
        shade.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
        bindTerrain(shade, frame: frameTerrain)
        if let sun = targets.sun { shade.setFragmentTexture(sun, index: 5) }
        shade.setFragmentTexture(lampsLit ? targets.lamp ?? noLampTexture : noLampTexture, index: 21)
        shade.setFragmentBuffer(lampsLit ? frameLamps ?? noLampBuffer : noLampBuffer, offset: 0, index: 28)
        shade.setFragmentBuffer(lampsLit ? targets.lampTiles ?? noLampBuffer : noLampBuffer, offset: 0, index: 29)
        shade.setFragmentTexture(canopy, index: 6)
        shade.setFragmentTexture(canopyCover, index: 7)
        shade.setFragmentTextures([groundAlbedo, groundNormal] + groundWeights, range: 12..<17)
        var floraRange = SIMD4<Float>(flora?.canopyRange ?? 0, flora?.casters != nil ? flora?.shadowRange ?? 0 : 0,
                                      flora?.patchRange ?? 0, 0)
        shade.setFragmentBytes(&floraRange, length: 16, index: 2)
        // The stand patches' colour, for the canopy shading past their range (FarStands).
        var farStands = flora?.farStands ?? [SIMD4<Float>](repeating: .zero, count: 2 * Communities.table.count)
        shade.setFragmentBytes(&farStands, length: farStands.count * 16, index: 5)
        if let farViews = flora?.farViews { shade.setFragmentBuffer(farViews, offset: 0, index: 6) }
        else { shade.setFragmentBuffer(noFarViews, offset: 0, index: 6) }
        var coverRange = groundCover?.terrainRange ?? .zero
        shade.setFragmentBytes(&coverRange, length: 16, index: 3)
        var parallaxParams = parallax
        shade.setFragmentBytes(&parallaxParams, length: 16, index: 4)
        shade.setFragmentBuffer(structureBuffer, offset: 0, index: StructureLookup.bufferIndex)
        indoorVolumes.bind(shade, hour: hour, day: day, off: lampsOff)
        drawTerrain(shade, frame: frameTerrain)
        buildings?.drawShading(shade, skyVisibility: skyVisibility, horizons: horizons)
        if let walkerDraw, walkerDraw.info.x > 0.001 {
            walkerBody.drawShading(shade, draw: walkerDraw, skyVisibility: skyVisibility, horizons: horizons)
        }
        flora?.drawShading(shade, skyVisibility: skyVisibility, horizons: horizons,
                           barkRelief: parallax.x > 0 ? barkParallax : .zero)
        groundCover?.drawShading(shade, skyVisibility: skyVisibility, horizons: horizons)
        // The sea, where the prepass left it nearest.
        shade.setDepthStencilState(depthState)
        shade.setFragmentTextures([skyView, cloudMap, targets.history[next], targets.historyDistance[next], cloudShadows],
                                  range: 0..<5)
        if let sun = targets.sun { shade.setFragmentTexture(sun, index: 5) }
        bindTerrain(shade, frame: frameTerrain)
        shade.setFragmentTexture(mirror, index: 14)
        ocean.drawShading(shade, uniforms: &u, terrainParams: terrainParams, pages: frameTerrain.pages, tiles: streamer.tiles)
        // Then the breakers' lips and spray over it.
        ocean.drawLip(shade, uniforms: &u)
        // Halos round the lit lamps (not the headlamps, which lead the buffer).
        if lampsLit, frameLamps != nil, !visibleLamps.isEmpty, let lampGlowPipeline {
            shade.setRenderPipelineState(lampGlowPipeline)
            shade.setDepthStencilState(lampGlowDepthState)
            shade.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
            shade.setFragmentBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
            shade.setVertexBuffer(frameLamps ?? noLampBuffer, offset: frameHeadlamps * MemoryLayout<Floodlights.GPULamp>.stride, index: 28)
            shade.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6, instanceCount: visibleLamps.count)
        }
        shade.endEncoding()

        // The sea's reflection source for the next frame: this frame at half resolution, its
        // tone mapping undone, with mips for rough water's blur. Not when no sea is drawn (indoors,
        // inland): a frame that comes upon the sea mirrors only the sky environment once.
        reflectionValid = false
        if seaReflections, ocean.drawnNodes > 0, let reflection = targets.reflection, let drawn = targets.color,
           let enc = postCmd.makeComputeCommandEncoder() {
            enc.label = "reflection source"
            enc.setComputePipelineState(reflectionPipeline)
            enc.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
            enc.setTextures([drawn, targets.depth, reflection, skyView], range: 0..<4)
            enc.dispatchThreads(MTLSize(width: reflection.width, height: reflection.height, depth: 1), threadsPerThreadgroup: group)
            enc.endEncoding()
            if let blit = postCmd.makeBlitCommandEncoder() {
                blit.label = "reflection mips"
                blit.generateMipmaps(for: reflection)
                blit.endEncoding()
                reflectionValid = true
            }
        }


        // 5. With upscaling: the frames so far accumulated to the output size, then copied into it.
        // The present pass scales the output up to the drawable when it was finished smaller.
        var drawableSize = SIMD2<Float>(Float(color.width), Float(color.height))
        if let scaler = targets.scaler, let drawn = targets.color, let motion = targets.motion,
           let upscaled = targets.upscaled, let presentPipeline {
            scaler.colorTexture = drawn
            scaler.depthTexture = targets.depth
            scaler.motionTexture = motion
            scaler.outputTexture = upscaled
            scaler.inputContentWidth = width
            scaler.inputContentHeight = height
            // MetalFX takes the offset the other way round from ours (checked against native
            // renders: 3 dB closer this way).
            scaler.jitterOffsetX = -jitterSign * jitter.x
            scaler.jitterOffsetY = -jitterSign * jitter.y
            scaler.motionVectorScaleX = Float(width)
            scaler.motionVectorScaleY = Float(height)
            scaler.isDepthReversed = false
            scaler.reset = !historyValid
            scaler.encode(commandBuffer: postCmd)
            let present = MTLRenderPassDescriptor()
            present.colorAttachments[0].texture = color
            present.colorAttachments[0].loadAction = .dontCare
            present.colorAttachments[0].storeAction = .store
            guard let enc = postCmd.makeRenderCommandEncoder(descriptor: present) else { return }
            enc.label = "present"
            enc.setRenderPipelineState(presentPipeline)
            enc.setFragmentBytes(&drawableSize, length: 8, index: 0)
            enc.setFragmentTexture(upscaled, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
        } else if let taaPipeline, let drawn = targets.color, let motion = targets.motion, let presentPipeline,
                  let resolve = postCmd.makeComputeCommandEncoder() {
            // 5. Or our own resolve: this frame blended into the history along each pixel's motion.
            let history = targets.resolved[historyIndex], output = targets.resolved[1 - historyIndex]
            resolve.label = "taa"
            resolve.setComputePipelineState(taaPipeline)
            var valid: Float = historyValid ? 1 : 0
            resolve.setBytes(&valid, length: 4, index: 0)
            var sunHeight = u.sunDirection.z
            resolve.setBytes(&sunHeight, length: 4, index: 1)
            resolve.setTextures([drawn, motion, targets.depth, history, output], range: 0..<5)
            resolve.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: group)
            resolve.endEncoding()
            let present = MTLRenderPassDescriptor()
            present.colorAttachments[0].texture = color
            present.colorAttachments[0].loadAction = .dontCare
            present.colorAttachments[0].storeAction = .store
            guard let enc = postCmd.makeRenderCommandEncoder(descriptor: present) else { return }
            enc.label = "present"
            enc.setRenderPipelineState(presentPipeline)
            enc.setFragmentBytes(&drawableSize, length: 8, index: 0)
            enc.setFragmentTexture(output, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
        }

        historyIndex = next
        historyValid = true
        frameNumber += 1
        previousViewProjection = viewProjection
        previousCamera = u.cameraPosition
    }

    /// The radical inverse of `index` in `base`: Halton's low-discrepancy sequence in 0..<1.
    static func halton(_ index: Int, _ base: Int) -> Float {
        var f: Float = 1, r: Float = 0, i = index
        while i > 0 {
            f /= Float(base)
            r += f * Float(i % base)
            i /= base
        }
        return r
    }
}

/// MotionParams in TerrainShaders.
struct MotionParams {
    var inverseJittered: simd_float4x4
    var current: simd_float4x4
    var previous: simd_float4x4
    var cameraStep: SIMD4<Float>
}

extension TerrainRenderer {
    /// Crown cover per cell from the community weights and each community's canopy
    /// stems per hectare (Communities.table), taking a crown as ~25 m² and crowns as
    /// randomly placed: cover = 1 − exp(−stems × area).
    /// Cut to nothing over the structures' footprints where trees may not grow, by the share
    /// of each cell they cover, so no crown shade shows on a runway.
    static func canopyCoverTexture(device: MTLDevice, maps: FloraMaps?, structures: StructureLookup,
                                   domain: Double) throws -> MTLTexture {
        let first = maps?.weights.first
        let w = first?.width ?? 1, h = first?.height ?? 1
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: w, height: h, mipmapped: false)
        d.usage = [.shaderRead]
        d.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: d) else { throw RendererError.setup("canopy cover") }
        var cover = [Float](repeating: 0, count: w * h)
        if let maps {
            let crownArea = 25.0
            for (k, entry) in Communities.table.enumerated() where k < maps.weights.count {
                let g = maps.weights[k]
                guard g.width == w, g.height == h, entry.canopy > 0 else { continue }
                let c = Float(1 - exp(-entry.canopy * crownArea / 10_000))
                for i in 0..<(w * h) { cover[i] += g.values[i] * c }
            }
        }
        if !structures.zones.isEmpty, maps != nil {
            let cell = Float(domain) / Float(w)
            for j in 0..<h {
                for i in 0..<w where cover[j * w + i] > 0 {
                    let x0 = Float(i) * cell, y0 = Float(j) * cell
                    guard structures.clearance(x: x0 + 0.5 * cell, y: y0 + 0.5 * cell) < cell else { continue }
                    cover[j * w + i] *= 1 - structures.restrictedFraction(x0: x0, y0: y0, size: cell)
                }
            }
        }
        cover.withUnsafeBytes { raw in
            tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: raw.baseAddress!, bytesPerRow: w * 4)
        }
        return tex
    }

    static func canopyTexture(device: MTLDevice, map: ColourMap?) throws -> MTLTexture {
        let w = map?.width ?? 1, h = map?.height ?? 1
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: w, height: h, mipmapped: false)
        d.usage = [.shaderRead]
        d.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: d) else { throw RendererError.setup("canopy map") }
        var texels = [Float](repeating: 0, count: w * h * 4)
        if let map {
            for i in 0..<(w * h) {
                texels[4 * i] = map.rgb[3 * i]
                texels[4 * i + 1] = map.rgb[3 * i + 1]
                texels[4 * i + 2] = map.rgb[3 * i + 2]
                texels[4 * i + 3] = 1
            }
        }
        texels.withUnsafeBytes { raw in
            tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: raw.baseAddress!, bytesPerRow: w * 16)
        }
        return tex
    }
}

public enum RendererError: Error {
    case setup(String)
}
#endif
