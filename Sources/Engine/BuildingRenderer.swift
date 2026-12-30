#if canImport(MetalKit)
import Metal
import simd
import IslandCore
import Flora

/// The structures that stand up off the ground (IslandCore Buildings: the airfield's hangar,
/// and every structure that names a model made in Blender, StructureModel), built once at load into one world-space mesh,
/// textured models' maps in ModelTextures. Drawn after the terrain in the
/// depth prepass (writing the surface the sun rays trace from) and shaded with equal depth
/// like the trees; with ray tracing, `sunShadow` also traces each pixel near them against
/// their own acceleration structure, so they shade the ground, each other and themselves
/// (the sun through the door and the gaps in the roof).
final class BuildingRenderer {
    /// One vertex as BuildingVertex in MSL: world position and material, normal and packed
    /// paint colour, pattern coordinates and height above the floor, and for textured models
    /// their texture coordinates and texture set (−1 for the rest). Positions first, for the
    /// acceleration structure.
    struct Vertex {
        var position: SIMD4<Float>
        var normal: SIMD4<Float>
        var pattern: SIMD4<Float>
        var surface = SIMD4<Float>(0, 0, -1, 0)
    }

    /// The world-space mesh of every building, with the textured models' maps; triangles of
    /// MASK materials (cut out by their alpha) last, from `maskedFrom` (an index into
    /// `indices`).
    struct Mesh {
        var vertices: [Vertex]
        var indices: [UInt32]
        var textures: ModelTextures.Library
        var maskedFrom: Int
        /// The triangles the rays are traced against: all but untraced materials' (an inside
        /// skin the outside already shades).
        var tracedIndices: [UInt32]
        /// The models with an inside, their light baked (IndoorLight).
        var indoor = IndoorLights()
        /// The hinged doors, in the order WalkerScene finds them: each one's hinge (world xy)
        /// and its vertices, which stand at the door's first angle (`open`).
        var doors: [Door] = []
        /// Two float4 a door vertex as it stands shut (world position with its door's index;
        /// normal), and where each goes in `vertices`.
        var doorRest: [SIMD4<Float>] = []
        var doorTargets: [UInt32] = []
        /// Which of `indices` each building's rooms are, for drawing only what is in sight.
        var culling = BuildingCulling()
    }

    struct Door {
        var hinge: SIMD2<Double>
        var vertices: Range<Int>
        var open: Float
        /// Its structure's id, and where it may swing to in that structure's frame.
        var structure: String
        var sweep: RoomPlan.Box
    }

    let vertices: MTLBuffer
    let indices: MTLBuffer
    let indexCount: Int
    /// Indices from here on are MASK materials' triangles, drawn in the prepass with a cut out.
    let maskedFrom: Int
    /// What of them is in sight, and this frame's answer (`look`).
    let culling: BuildingCulling
    private(set) var visible: BuildingCulling.Visible
    let textures: ModelTextures
    /// The kit surfaces' colour and detail arrays (KitSurfaces; one blank layer when no
    /// building uses them), at fragment textures 18 and 19.
    let kitSurfaces: [MTLTexture]
    let prepassPipeline: MTLRenderPipelineState
    let maskedPrepassPipeline: MTLRenderPipelineState?
    let shadePipeline: MTLRenderPipelineState
    let shadeDepthState: MTLDepthStencilState
    /// Their triangles for the sun rays (nil without ray tracing), relative to `accelOrigin`
    /// so the small parts keep their shape (floats this far from the domain's corner keep
    /// only ~4 mm).
    let accel: MTLAccelerationStructure?
    let accelOrigin: SIMD3<Float>
    /// The triangles' positions relative to accelOrigin, packed (the acceleration structure's).
    private let accelVertices: MTLBuffer?
    /// Their indoor light on the GPU: with ray tracing kept up with the doors and lamps
    /// (`relightIndoors`), without it as baked with the doorways open.
    private(set) var indoorVolumes: IndoorLightVolumes!
    /// What the indoor light's rays are traced against.
    private var indoorRays: IndoorRelight.Rays? {
        guard let accel, let accelVertices, let accelIndices else { return nil }
        return IndoorRelight.Rays(accel: accel, origin: accelOrigin, positions: accelVertices, vertices: vertices, indices: accelIndices)
    }
    /// The traced triangles' indices (Mesh.tracedIndices).
    private let accelIndices: MTLBuffer?
    /// The hinged doors: where each vertex stands shut and goes (Mesh.doorRest, doorTargets),
    /// the kernel that turns them, and the angles they were last turned to. With doors the
    /// acceleration structure is refit (in place) when one moves, with `refitScratch`.
    private let doors: [Door]
    private let doorRest: MTLBuffer?
    private let doorTargets: MTLBuffer?
    private let doorCount: Int
    private let posePipeline: MTLComputePipelineState?
    private(set) var doorAngles: [Float]
    private let accelDescriptor: MTLPrimitiveAccelerationStructureDescriptor?
    private let refitScratch: MTLBuffer?

    /// World-space triangles of every building among `structures`, or nil when there are none.
    /// Without `bakeIndoor` the indoor light's probes are only placed (IndoorRelight lights them).
    static func mesh(_ structures: [Structure], bakeIndoor: Bool = true) -> Mesh? {
        var vertices: [Vertex] = [], indices: [UInt32] = [], masked: [UInt32] = [], traced: [UInt32] = []
        var culling = BuildingCulling()
        var library = ModelTextures.Library()
        // Each model's sets join the library once, however many structures stand from it.
        var setBase: [String: Int] = [:]
        var models: [(structure: Structure, model: StructureModel)] = []
        var doors: [Door] = []
        for s in structures {
            let m: BuildingMesh
            var setOffset = 0
            var cutoffs: [Float?] = []
            if let hangar = Hangar(s), s.properties["model"] == nil {
                m = hangar.mesh()
            } else {
                do {
                    // A hangar from a model is turned so its door faces the hangar's door side.
                    guard let model = try Hangar.model(s) ?? StructureModel(s), let name = s.properties["model"]
                    else { continue }
                    m = model.mesh
                    models.append((s, model))
                    if !model.textureSets.isEmpty {
                        if let base = setBase[name] { setOffset = base } else {
                            setOffset = library.add(model)
                            setBase[name] = setOffset
                        }
                    }
                    cutoffs = model.textureSets.map(\.alphaCutoff)
                } catch {
                    print("structure \(s.id): can't load its model: \(error)")
                    continue
                }
            }
            let axis = s.axis
            let base = UInt32(vertices.count)
            for d in models.last.flatMap({ $0.structure.id == s.id ? $0.model.doors : nil }) ?? [] {
                let h = s.world(u: d.hinge.x, v: d.hinge.y)
                doors.append(Door(hinge: SIMD2(h.x, h.y), vertices: (Int(base) + d.vertices.lowerBound)..<(Int(base) + d.vertices.upperBound),
                                  open: Float(d.open), structure: s.id, sweep: BuildingCulling.sweep(of: d, m)))
            }
            for v in m.vertices {
                let u = Double(v.position.x), w = Double(v.position.y)
                let p = s.world(u: u, v: w)
                // +u along the axis, +v to its right: (ay, −ax).
                let nx = Double(v.normal.x) * axis.x + Double(v.normal.y) * axis.y
                let ny = Double(v.normal.x) * axis.y - Double(v.normal.y) * axis.x
                // Textured: the library's set; a kit surface: its layer.
                let set = v.material == .surface ? Float(v.surfaceLayer)
                    : v.textureSet >= 0 ? Float(v.textureSet + setOffset) : -1
                vertices.append(Vertex(position: SIMD4(Float(p.x), Float(p.y), Float(s.elevation) + v.position.z,
                                                       Float(v.material.rawValue)),
                                       normal: SIMD4(Float(nx), Float(ny), v.normal.z, packColour(v.colour)),
                                       pattern: SIMD4(v.uv.x, v.uv.y, v.position.z, 0),
                                       surface: SIMD4(v.texcoord.x, v.texcoord.y, set, 0)))
            }
            // Its triangles by the cells they are seen from (all outside without a room plan),
            // a door's wherever it swings.
            let model = models.last.flatMap { $0.structure.id == s.id ? $0.model : nil }
            let plan = model?.plan.flatMap { $0.problems.isEmpty ? $0 : nil }
            if let problems = model?.plan?.problems, !problems.isEmpty {
                print("structure \(s.id): rooms not used: \(problems.joined(separator: "; "))")
            }
            let sweeps = (model?.doors ?? []).map { d in (vertices: d.vertices, box: BuildingCulling.sweep(of: d, m)) }
            var groups: [UInt64: (opaque: [UInt32], masked: [UInt32])] = [:]
            for t in stride(from: 0, to: m.indices.count - 2, by: 3) {
                let tri = m.indices[t..<(t + 3)].map { $0 + base }
                let v = m.vertices[Int(m.indices[t])]
                let cut = v.textureSet >= 0 && v.textureSet < cutoffs.count && cutoffs[v.textureSet] != nil
                let cells = plan.map { plan in
                    plan.cells(touching: sweeps.first { $0.vertices.contains(Int(m.indices[t])) }?.box
                        ?? RoomPlan.Box(around: (0..<3).map { SIMD3<Double>(m.vertices[Int(m.indices[t + $0])].position) }))
                } ?? RoomPlan.outside
                if cut { groups[cells, default: ([], [])].masked += tri } else { groups[cells, default: ([], [])].opaque += tri }
                if v.traced { traced += tri }
            }
            if !m.vertices.isEmpty {
                let still = RoomPlan.Box(around: m.vertices.map { SIMD3<Double>($0.position) })
                var building = BuildingCulling.Building(structure: s, box: sweeps.reduce(still) { $0.union($1.box) }, plan: plan, groups: [])
                // `masked` ranges count from the first masked index until all of them are known.
                for (cells, g) in groups.sorted(by: { $0.key < $1.key }) {
                    building.groups.append(.init(cells: cells, opaque: indices.count..<(indices.count + g.opaque.count),
                                                 masked: masked.count..<(masked.count + g.masked.count)))
                    indices += g.opaque
                    masked += g.masked
                }
                culling.buildings.append(building)
            }
        }
        for b in culling.buildings.indices {
            for g in culling.buildings[b].groups.indices {
                let r = culling.buildings[b].groups[g].masked
                culling.buildings[b].groups[g].masked = (r.lowerBound + indices.count)..<(r.upperBound + indices.count)
            }
        }
        // Each door's vertices as they stand shut (to turn from), then turned to where it stands at first.
        var rest: [SIMD4<Float>] = [], targets: [UInt32] = []
        for (n, d) in doors.enumerated() {
            for k in d.vertices {
                rest += [SIMD4(vertices[k].position.x, vertices[k].position.y, vertices[k].position.z, Float(n)),
                         vertices[k].normal]
                targets.append(UInt32(k))
            }
        }
        for d in doors where d.open != 0 {
            let c = Float(cos(Double(d.open))), sn = Float(sin(Double(d.open)))
            for k in d.vertices {
                var v = vertices[k]
                let q = SIMD2(v.position.x, v.position.y) - SIMD2<Float>(d.hinge)
                let r = SIMD2(c * q.x - sn * q.y, sn * q.x + c * q.y) + SIMD2<Float>(d.hinge)
                v.position.x = r.x
                v.position.y = r.y
                let n = SIMD2(v.normal.x, v.normal.y)
                v.normal.x = c * n.x - sn * n.y
                v.normal.y = sn * n.x + c * n.y
                vertices[k] = v
            }
        }
        return vertices.isEmpty ? nil : Mesh(vertices: vertices, indices: indices + masked, textures: library,
                                             maskedFrom: indices.count, tracedIndices: traced,
                                             // ISLAND_INDOOR=off: outdoor light indoors (to compare).
                                             indoor: ProcessInfo.processInfo.environment["ISLAND_INDOOR"] == "off" ? IndoorLights()
                                                 : IndoorLights(models, baked: bakeIndoor),
                                             doors: doors, doorRest: rest, doorTargets: targets, culling: culling)
    }

    /// A paint colour as one float, 8 bits a channel (whole numbers below 2²⁴ are exact).
    static func packColour(_ c: SIMD3<Float>) -> Float {
        let q = SIMD3<UInt32>((simd_clamp(c, .zero, .one) * 255).rounded(.toNearestOrEven))
        return Float(q.x << 16 | q.y << 8 | q.z)
    }

    static func unpackColour(_ f: Float) -> SIMD3<Float> {
        let q = UInt32(f)
        return SIMD3(Float(q >> 16 & 255), Float(q >> 8 & 255), Float(q & 255)) / 255
    }

    init?(device: MTLDevice, queue: MTLCommandQueue, library: MTLLibrary, constants: MTLFunctionConstantValues,
          colorFormat: MTLPixelFormat, depthFormat: MTLPixelFormat, rayTraced: Bool, structures: [Structure]) throws {
        guard let mesh = Self.mesh(structures, bakeIndoor: !rayTraced) else { return nil }
        guard let vb = device.makeBuffer(bytes: mesh.vertices, length: mesh.vertices.count * MemoryLayout<Vertex>.stride,
                                         options: .storageModeShared),
              let ib = device.makeBuffer(bytes: mesh.indices, length: mesh.indices.count * 4, options: .storageModeShared)
        else { throw RendererError.setup("building mesh") }
        vb.label = "buildings"
        vertices = vb
        indices = ib
        indexCount = mesh.indices.count
        maskedFrom = mesh.maskedFrom
        culling = mesh.culling
        visible = mesh.culling.everything
        doors = mesh.doors
        doorAngles = mesh.doors.map(\.open)
        doorCount = mesh.doorTargets.count
        if mesh.doorTargets.isEmpty {
            doorRest = nil
            doorTargets = nil
            posePipeline = nil
        } else {
            doorRest = device.makeBuffer(bytes: mesh.doorRest, length: mesh.doorRest.count * 16, options: .storageModeShared)
            doorTargets = device.makeBuffer(bytes: mesh.doorTargets, length: mesh.doorTargets.count * 4, options: .storageModeShared)
            guard let f = library.makeFunction(name: "poseDoors") else { throw RendererError.setup("poseDoors") }
            posePipeline = try device.makeComputePipelineState(function: f)
        }
        textures = try ModelTextures(device: device, queue: queue, library: mesh.textures)
        kitSurfaces = try Self.kitSurfaceTextures(device: device,
                                                  used: mesh.vertices.contains { Int($0.position.w) == BuildingMaterial.surface.rawValue })

        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = library.makeFunction(name: "buildingVertex")
        desc.depthAttachmentPixelFormat = depthFormat
        if rayTraced {
            desc.fragmentFunction = library.makeFunction(name: "buildingSurface")
            desc.colorAttachments[0].pixelFormat = .rgba32Uint
        } else {
            desc.fragmentFunction = nil
            desc.colorAttachments[0].pixelFormat = .invalid
        }
        prepassPipeline = try device.makeRenderPipelineState(descriptor: desc)
        if mesh.maskedFrom < mesh.indices.count {
            desc.fragmentFunction = library.makeFunction(name: rayTraced ? "buildingSurfaceMasked" : "buildingMasked")
            maskedPrepassPipeline = try device.makeRenderPipelineState(descriptor: desc)
        } else {
            maskedPrepassPipeline = nil
        }
        desc.fragmentFunction = try library.makeFunction(name: "buildingFragment", constantValues: constants)
        desc.colorAttachments[0].pixelFormat = colorFormat
        shadePipeline = try device.makeRenderPipelineState(descriptor: desc)
        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .equal
        depthDesc.isDepthWriteEnabled = false
        guard let ds = device.makeDepthStencilState(descriptor: depthDesc) else { throw RendererError.setup("building depth state") }
        shadeDepthState = ds
        let origin = Self.accelOrigin(structures)
        accelOrigin = origin
        if rayTraced {
            let local = mesh.vertices.flatMap { v -> [Float] in
                let p = SIMD3(v.position.x, v.position.y, v.position.z) - origin
                return [p.x, p.y, p.z]
            }
            guard let lb = device.makeBuffer(bytes: local, length: local.count * 4, options: .storageModeShared) else {
                throw RendererError.setup("building ray vertices")
            }
            accelVertices = lb
            guard let tb = device.makeBuffer(bytes: mesh.tracedIndices, length: Swift.max(mesh.tracedIndices.count, 3) * 4,
                                             options: .storageModeShared) else {
                throw RendererError.setup("building ray indices")
            }
            accelIndices = tb
            if mesh.doors.isEmpty {
                accel = try TerrainRenderer.buildAccelerationStructure(device: device, queue: queue, vertices: lb, stride: 12,
                                                                       indices: tb, triangles: mesh.tracedIndices.count / 3)
                accelDescriptor = nil
                refitScratch = nil
            } else {
                // Refit when a door turns: built for that, and not compacted.
                let geometry = MTLAccelerationStructureTriangleGeometryDescriptor()
                geometry.vertexBuffer = lb
                geometry.vertexStride = 12
                geometry.vertexFormat = .float3
                geometry.indexBuffer = tb
                geometry.indexType = .uint32
                geometry.triangleCount = mesh.tracedIndices.count / 3
                geometry.opaque = true
                let desc = MTLPrimitiveAccelerationStructureDescriptor()
                desc.geometryDescriptors = [geometry]
                desc.usage = .refit
                let sizes = device.accelerationStructureSizes(descriptor: desc)
                guard let a = device.makeAccelerationStructure(size: sizes.accelerationStructureSize),
                      let scratch = device.makeBuffer(length: sizes.buildScratchBufferSize, options: .storageModePrivate),
                      let refit = device.makeBuffer(length: Swift.max(sizes.refitScratchBufferSize, 16), options: .storageModePrivate),
                      let cmd = queue.makeCommandBuffer(), let enc = cmd.makeAccelerationStructureCommandEncoder()
                else { throw RendererError.setup("building acceleration structure") }
                enc.build(accelerationStructure: a, descriptor: desc, scratchBuffer: scratch, scratchBufferOffset: 0)
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                accel = a
                accelDescriptor = desc
                refitScratch = refit
            }
        } else {
            accelVertices = nil
            accelIndices = nil
            accel = nil
            accelDescriptor = nil
            refitScratch = nil
        }
        indoorVolumes = try indoorRays.map { rays in
            try IndoorLightVolumes(relight: IndoorRelight(device: device, queue: queue, mesh: mesh, rays: rays))
        } ?? IndoorLightVolumes(device: device, lights: mesh.indoor)
    }

    /// The indoor light's share of this frame: follows the doors as they stand and the lamps, moved
    /// by `lampOffsets` (world m, by their order among the buildings' bulbs), over the next frames;
    /// at once with `settle`.
    func relightIndoors(_ cmd: MTLCommandBuffer, lampOffsets: [Int: SIMD3<Float>], dt: Double, settle: Bool) {
        guard let relight = indoorVolumes.relight, let rays = indoorRays else { return }
        relight.update(cmd, rays: rays, doors: doorAngles, lampOffsets: lampOffsets, dt: dt, settle: settle)
    }

    var triangleCount: Int { indexCount / 3 }

    /// KitSurfaces' layers as two arrays (colour sRGB, detail linear) with mips; a blank 1²
    /// layer each when `used` is false.
    static func kitSurfaceTextures(device: MTLDevice, used: Bool) throws -> [MTLTexture] {
        guard used else {
            let blank = FloraTextures.Image(size: 1, mips: [[128, 128, 128, 255]])
            return [try FloraRenderer.textureArray(device: device, images: [blank]),
                    try FloraRenderer.textureArray(device: device, images: [blank], format: .rgba8Unorm)]
        }
        var colour: [FloraTextures.Image] = [], detail: [FloraTextures.Image] = []
        for layer in KitSurfaces.layers {
            guard let urls = KitSurfaces.urls(layer) else { throw RendererError.setup("kit surface \(layer) missing") }
            let (n, c) = try FloraTextures.decode(url: urls.colour)
            let (m, d) = try FloraTextures.decode(url: urls.detail)
            guard n == m else { throw RendererError.setup("kit surface \(layer): sizes differ") }
            colour.append(FloraTextures.Image(size: n, mips: FloraTextures.mipChain(c, size: n, preserveCoverage: false)))
            detail.append(FloraTextures.Image(size: m, mips: FloraTextures.mipChain(d, size: m, preserveCoverage: false,
                                                                                    linearData: true)))
        }
        return [try FloraRenderer.textureArray(device: device, images: colour),
                try FloraRenderer.textureArray(device: device, images: detail, format: .rgba8Unorm)]
    }

    /// Turns the doors to `angles` (radians from shut, counter-clockwise, in Mesh.doors' order:
    /// WalkerScene's Doors.angles) in this frame's command buffer, before the prepass, and refits
    /// the sun rays' acceleration structure; nothing when none has moved.
    func updateDoors(_ cmd: MTLCommandBuffer, angles: [Float]) {
        guard let posePipeline, let doorRest, let doorTargets, angles.count == doors.count, angles != doorAngles
        else { return }
        doorAngles = angles
        var turns = zip(doors, angles).flatMap { d, a -> [Float] in
            [Float(d.hinge.x), Float(d.hinge.y), cos(a), sin(a)]
        }
        var origin = SIMD4<Float>(accelOrigin, accel == nil ? 0 : 1)
        var count = UInt32(doorCount)
        guard let enc = cmd.makeComputeCommandEncoder() else { return }
        enc.label = "doors"
        enc.setComputePipelineState(posePipeline)
        enc.setBuffer(vertices, offset: 0, index: 0)
        enc.setBuffer(doorRest, offset: 0, index: 1)
        enc.setBuffer(doorTargets, offset: 0, index: 2)
        enc.setBytes(&turns, length: turns.count * 4, index: 3)
        enc.setBuffer(accelVertices ?? vertices, offset: 0, index: 4)
        enc.setBytes(&origin, length: 16, index: 5)
        enc.setBytes(&count, length: 4, index: 6)
        enc.dispatchThreads(MTLSize(width: doorCount, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: Swift.min(doorCount, 64), height: 1, depth: 1))
        enc.endEncoding()
        if let accel, let accelDescriptor, let refitScratch, let build = cmd.makeAccelerationStructureCommandEncoder() {
            build.label = "doors refit"
            build.refit(sourceAccelerationStructure: accel, descriptor: accelDescriptor, destinationAccelerationStructure: nil,
                        scratchBuffer: refitScratch, scratchBufferOffset: 0)
            build.endEncoding()
        }
    }

    /// Where the sun rays' copy of the triangles is centred: the first building's centre, to
    /// the metre (the buildings stand together on the airfield).
    static func accelOrigin(_ structures: [Structure]) -> SIMD3<Float> {
        guard let s = structures.first(where: { Hangar($0) != nil || $0.properties["model"] != nil }) else { return .zero }
        return SIMD3(Float(s.x.rounded()), Float(s.y.rounded()), Float(s.elevation.rounded()))
    }

    /// Picks what this frame draws (all of it with `culled` off); the part of the picture the
    /// outdoors shows in.
    func look(from eye: SIMD3<Double>, viewProjection: simd_float4x4, size: SIMD2<Double>, culled: Bool) -> RoomPlan.Rect? {
        visible = culled ? culling.visible(from: eye, viewProjection: viewProjection, size: size) : culling.everything
        return visible.outdoors
    }

    private func draw(_ enc: MTLRenderCommandEncoder, _ ranges: [Range<Int>]) {
        enc.setVertexBuffer(vertices, offset: 0, index: 2)
        for range in ranges {
            enc.drawIndexedPrimitives(type: .triangle, indexCount: range.count, indexType: .uint32, indexBuffer: indices,
                                      indexBufferOffset: range.lowerBound * 4)
        }
    }

    /// In the depth prepass, after the terrain (same depth state and uniforms): MASK
    /// materials' triangles after the rest, cut out by their alpha.
    func drawPrepass(_ enc: MTLRenderCommandEncoder) {
        enc.setRenderPipelineState(prepassPipeline)
        draw(enc, visible.opaque)
        if let maskedPrepassPipeline {
            enc.setRenderPipelineState(maskedPrepassPipeline)
            textures.bindForMask(enc)
            draw(enc, visible.masked)
        }
    }

    /// In the shading pass, after the terrain, whose fragment textures (sky view, clouds,
    /// cloud shadows, traced sun) and structure map stay bound; this adds the ground's sky
    /// visibility and horizon map.
    func drawShading(_ enc: MTLRenderCommandEncoder, skyVisibility: MTLTexture, horizons: MTLTexture) {
        enc.setRenderPipelineState(shadePipeline)
        enc.setDepthStencilState(shadeDepthState)
        enc.setFragmentTexture(skyVisibility, index: 8)
        enc.setFragmentTexture(horizons, index: 9)
        textures.bind(enc)
        enc.setFragmentTextures(kitSurfaces, range: 18..<20)
        draw(enc, visible.opaque + visible.masked)
    }
}
#endif
