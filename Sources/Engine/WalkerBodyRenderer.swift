#if canImport(MetalKit)
import Metal
import simd
import IslandCore

/// Where the walker's body stands and how it sits, for the renderer (the Walker module's
/// Body.Pose and its Gait's parts, with how solid the camera leaves it).
public struct WalkerBodyPose: Sendable, Equatable {
    /// The feet's centre (m, world).
    public var position: SIMD3<Double>
    /// Radians: clockwise from north; nose up; right side down.
    public var heading: Double
    public var pitch: Double
    public var roll: Double
    /// 1 solid, 0 not drawn (its shadow stays); dithered between.
    public var opacity: Double
    /// Each of the model's parts' rigid transform in the body frame (Walker's Gait.Pose):
    /// from where it was modelled to where it is now. Empty: stood as modelled.
    public var parts: [simd_double4x4]

    public init(position: SIMD3<Double>, heading: Double, pitch: Double = 0, roll: Double = 0, opacity: Double = 1,
                parts: [simd_double4x4] = []) {
        self.position = position
        self.heading = heading
        self.pitch = pitch
        self.roll = roll
        self.opacity = opacity
        self.parts = parts
    }

    /// Body frame (x right, y forward, z up) → world directions.
    var rotation: simd_double3x3 {
        let h = heading
        let turn = simd_double3x3(columns: (SIMD3(cos(h), -sin(h), 0), SIMD3(sin(h), cos(h), 0), SIMD3(0, 0, 1)))
        let cp = cos(pitch), sp = sin(pitch)
        let nose = simd_double3x3(columns: (SIMD3(1, 0, 0), SIMD3(0, cp, sp), SIMD3(0, -sp, cp)))
        let cr = cos(roll), sr = sin(roll)
        let lean = simd_double3x3(columns: (SIMD3(cr, 0, -sr), SIMD3(0, 1, 0), SIMD3(sr, 0, cr)))
        return turn * nose * lean
    }

    /// Part k's transform from its modelled place in the body frame to the world.
    func world(_ k: Int) -> simd_double4x4 {
        let r = rotation
        let place = simd_double4x4(columns: (SIMD4(r.columns.0, 0), SIMD4(r.columns.1, 0), SIMD4(r.columns.2, 0),
                                             SIMD4(position, 1)))
        return k < parts.count ? place * parts[k] : place
    }
}

/// The walker's body: the robot macaque modelled in Blender (models/robot_macaque.py,
/// Models/robot-macaque.glb), one rigid mesh per part, each moved by its own matrix every
/// frame (one draw; each vertex names its part). Shaded like the buildings: the Meshy parts
/// from Meshy's own textures (kTextured, ModelTextures), the rest in its yellow and
/// gunmetal paint (black stencils, red labels) worn through to stainless steel (kWalker), its
/// stainless rams, rusted frame, rubber, its eyes' lenses and the tiny red and blue LEDs
/// round them, always lit. In the depth prepass
/// it writes the surface the sun and lamp rays trace from and its own motion for the temporal
/// antialiasing; its shadows are traced from a rounded box round each part (TerrainShaders:
/// walkerVisibility).
final class WalkerBodyRenderer {
    /// The most parts drawn (kWalkerParts in MSL) and shadow boxes (kWalkerBoxes).
    static let maxParts = 24
    static let maxBoxes = 20

    /// WalkerDraw in MSL: each part's matrix from its modelled place to camera-relative space,
    /// this frame and last frame (to last frame's camera); opacity, whether last frame is
    /// known, the LEDs' radiance.
    struct Draw {
        var now: [simd_float4x4]
        var before: [simd_float4x4]
        var info: SIMD4<Float>

        /// The bytes of WalkerDraw.
        var bytes: [SIMD4<Float>] {
            var out: [SIMD4<Float>] = []
            out.reserveCapacity(WalkerBodyRenderer.maxParts * 8 + 1)
            for list in [now, before] {
                for k in 0..<WalkerBodyRenderer.maxParts {
                    let m = k < list.count ? list[k] : (list.first ?? matrix_identity_float4x4)
                    out += [m.columns.0, m.columns.1, m.columns.2, m.columns.3]
                }
            }
            out.append(info)
            return out
        }
    }

    /// WalkerShadow in MSL: a rounded box round each part (centre and rounding; unit axes and
    /// half extents), a sphere round them all and how many there are.
    struct Shadow {
        var centre = [SIMD4<Float>](repeating: .zero, count: WalkerBodyRenderer.maxBoxes)
        var axisX = [SIMD4<Float>](repeating: .zero, count: WalkerBodyRenderer.maxBoxes)
        var axisY = [SIMD4<Float>](repeating: .zero, count: WalkerBodyRenderer.maxBoxes)
        var axisZ = [SIMD4<Float>](repeating: .zero, count: WalkerBodyRenderer.maxBoxes)
        var bounds = SIMD4<Float>.zero
        var count = 0
        static let none = Shadow()

        var bytes: [SIMD4<Float>] { centre + axisX + axisY + axisZ + [bounds, SIMD4(Float(count), 0, 0, 0)] }
    }

    // ---- The model ----

    /// A part's box for the shadows, in the body frame as modelled: centre, axes (columns),
    /// half extents and the rounding of its edges.
    struct Box {
        var part: Int
        var centre: SIMD3<Double>
        var axes: simd_double3x3
        var half: SIMD3<Double>
        var round: Double
    }

    struct Model {
        var vertices: [BuildingRenderer.Vertex] = []
        var names: [String] = []
        var boxes: [Box] = []
        var trunk: [Int] = []   // pelvis, abdomen, chest: the sky's occluders
        /// The textured parts' maps (Meshy's textures, baked onto the parts).
        var textures = ModelTextures.Library()
    }

    static let model: Model = (try? load()) ?? Model()
    static var partCount: Int { model.names.count }

    /// Engine material codes of the walker's own surfaces (BuildingShaders).
    enum Code {
        static let paint: Float = 10, stainless: Float = 11, light: Float = 12, lens: Float = 13, textured: Float = 14
    }

    /// The robot macaque's mesh in the body frame (x right, y forward, z up, feet's centre on
    /// the ground at the origin; StructureModel's (u, v, up) is (x, −y, z)), each vertex's part
    /// in pattern w; its pattern laid in metres on the part as modelled, so wear stays put on
    /// a moving part.
    static func load() throws -> Model {
        let source = try StructureModel.named("robot-macaque")
        var out = Model()
        out.names = source.parts.map(\.name)
        _ = out.textures.add(source)
        var partOf = [Int](repeating: 0, count: source.mesh.vertices.count)
        for (k, p) in source.parts.enumerated() { for i in p.vertices { partOf[i] = k } }
        var points = [[SIMD3<Double>]](repeating: [], count: source.parts.count)
        for i in source.mesh.indices {
            let v = source.mesh.vertices[Int(i)]
            let p = SIMD3<Float>(v.position.x, -v.position.y, v.position.z)
            let n = SIMD3<Float>(v.normal.x, -v.normal.y, v.normal.z)
            let k = partOf[Int(i)]
            points[k].append(SIMD3<Double>(p))
            let code: Float
            switch v.material {
            case .galvanised: code = Code.stainless
            case .steel: code = 4
            case .rubber: code = 7
            case .lamp: code = Code.light
            case .textured: code = Code.textured
            default: code = v.colour.max() < 0.03 ? Code.lens : Code.paint
            }
            let a = abs(n)
            let uv = a.x > a.y && a.x > a.z ? SIMD2(p.y, p.z) : a.y > a.z ? SIMD2(p.x, p.z) : SIMD2(p.x, p.y)
            out.vertices.append(BuildingRenderer.Vertex(position: SIMD4(p, code),
                                                        normal: SIMD4(n, BuildingRenderer.packColour(v.colour)),
                                                        pattern: SIMD4(uv.x, uv.y, p.z, Float(k)),
                                                        surface: SIMD4(v.texcoord.x, v.texcoord.y, Float(v.textureSet), 0)))
        }
        // Boxes round the parts (fingers and toes are too small to matter).
        for (k, name) in out.names.enumerated() where !name.hasSuffix("fingers") && !name.hasSuffix("toes") {
            if let box = fit(points[k], part: k) { out.boxes.append(box) }
        }
        out.boxes = Array(out.boxes.prefix(maxBoxes))
        out.trunk = ["pelvis", "abdomen", "chest"].compactMap { out.names.firstIndex(of: $0) }
        return out
    }

    /// A box round the points along their principal axes, its edges rounded by half its
    /// thinnest half extent (a limb's box rounds towards its cylinder).
    static func fit(_ points: [SIMD3<Double>], part: Int) -> Box? {
        guard points.count >= 4 else { return nil }
        let mean = points.reduce(.zero, +) / Double(points.count)
        var cov = simd_double3x3()
        for p in points {
            let d = p - mean
            cov = cov + simd_double3x3(columns: (d * d.x, d * d.y, d * d.z))
        }
        let axes = eigenvectors(cov)
        // Extent along each axis, leaving out the outer 2% either side: a few loose bits (a
        // ring's flange, a cable) would otherwise stretch the box well past the bulk of the part.
        let local = points.map { axes.transpose * ($0 - mean) }
        var lo = SIMD3<Double>(), hi = SIMD3<Double>()
        for k in 0..<3 {
            let sorted = local.map { $0[k] }.sorted()
            let cut = Int(Double(sorted.count) * 0.02)
            lo[k] = sorted[cut]
            hi[k] = sorted[sorted.count - 1 - cut]
        }
        let half = (hi - lo) / 2
        return Box(part: part, centre: mean + axes * ((hi + lo) / 2), axes: axes, half: half,
                   round: 0.5 * half.min())
    }

    /// The eigenvectors of a symmetric matrix (columns, right-handed), by Jacobi rotations.
    static func eigenvectors(_ m: simd_double3x3) -> simd_double3x3 {
        var a = m, v = matrix_identity_double3x3
        for _ in 0..<32 {
            for (p, q) in [(0, 1), (0, 2), (1, 2)] {
                let apq = a[q][p]
                if abs(apq) < 1e-15 { continue }
                let theta = (a[q][q] - a[p][p]) / (2 * apq)
                let t = (theta >= 0 ? 1 : -1) / (abs(theta) + (theta * theta + 1).squareRoot())
                let c = 1 / (t * t + 1).squareRoot(), s = t * c
                var r = matrix_identity_double3x3
                r[p][p] = c; r[q][q] = c; r[q][p] = s; r[p][q] = -s
                a = r.transpose * a * r
                v = v * r
            }
        }
        if simd_dot(simd_cross(v.columns.0, v.columns.1), v.columns.2) < 0 { v.columns.2 = -v.columns.2 }
        return v
    }

    /// The robot's mesh as drawn.
    static func mesh() -> [BuildingRenderer.Vertex] { model.vertices }

    // ---- Per frame ----

    /// This frame's matrices, and the pose remembered for the next frame's motion.
    struct Matrices {
        var previous: (parts: [simd_double4x4], eye: SIMD3<Double>)?

        /// This frame's matrices for the pose seen from `eye`.
        mutating func draw(pose: WalkerBodyPose, eye: SIMD3<Double>, historyValid: Bool) -> Draw {
            let count = Swift.max(WalkerBodyRenderer.partCount, 1)
            let world = (0..<count).map { pose.world($0) }
            func relative(_ m: simd_double4x4, _ eye: SIMD3<Double>) -> simd_float4x4 {
                var r = m
                r.columns.3 -= SIMD4(eye, 0)
                let c = r.columns
                return simd_float4x4(columns: (SIMD4<Float>(c.0), SIMD4<Float>(c.1), SIMD4<Float>(c.2), SIMD4<Float>(c.3)))
            }
            let now = world.map { relative($0, eye) }
            var before = now
            var known: Float = 0
            if historyValid, let p = previous, p.parts.count == count {
                before = p.parts.map { relative($0, p.eye) }
                known = 1
            }
            previous = (world, eye)
            return Draw(now: now, before: before, info: SIMD4(Float(pose.opacity), known, Float(WalkerBodyRenderer.ledRadiance), 0))
        }
    }

    // ---- Lights and shadows ----

    /// The eyes' indicator LEDs, always on: their radiance times their own colour (red or
    /// blue, the model's `lamp_red` and `lamp_blue`).
    static let ledRadiance = 4.0

    /// Three spheres in the trunk (pelvis, abdomen, chest) for its occlusion of the sky.
    static func occluders(_ pose: WalkerBodyPose?) -> (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) {
        guard let pose, model.trunk.count == 3 else { return (.zero, .zero, .zero) }
        func sphere(_ k: Int) -> SIMD4<Float> {
            guard let box = model.boxes.first(where: { $0.part == k }) else { return .zero }
            let c = pose.world(k) * SIMD4(box.centre, 1)
            return SIMD4(Float(c.x), Float(c.y), Float(c.z), 0.3)
        }
        return (sphere(model.trunk[0]), sphere(model.trunk[1]), sphere(model.trunk[2]))
    }

    /// The pose's boxes for the sun and lamp rays.
    static func shadow(_ pose: WalkerBodyPose?) -> Shadow {
        guard let pose, !model.boxes.isEmpty else { return .none }
        var s = Shadow()
        var lo = SIMD3<Double>(repeating: .infinity), hi = -lo
        for (i, box) in model.boxes.enumerated() {
            let w = pose.world(box.part)
            let r = simd_double3x3(SIMD3(w.columns.0.x, w.columns.0.y, w.columns.0.z),
                                   SIMD3(w.columns.1.x, w.columns.1.y, w.columns.1.z),
                                   SIMD3(w.columns.2.x, w.columns.2.y, w.columns.2.z))
            let c4 = w * SIMD4(box.centre, 1)
            let c = SIMD3(c4.x, c4.y, c4.z)
            let axes = r * box.axes
            func f4(_ v: SIMD3<Double>, _ w: Double) -> SIMD4<Float> { SIMD4(Float(v.x), Float(v.y), Float(v.z), Float(w)) }
            s.centre[i] = f4(c, box.round)
            s.axisX[i] = f4(axes.columns.0, box.half.x)
            s.axisY[i] = f4(axes.columns.1, box.half.y)
            s.axisZ[i] = f4(axes.columns.2, box.half.z)
            let reach = simd_length(box.half)
            lo = simd_min(lo, c - SIMD3(repeating: reach))
            hi = simd_max(hi, c + SIMD3(repeating: reach))
        }
        s.count = model.boxes.count
        s.bounds = SIMD4(SIMD3<Float>((lo + hi) / 2), Float(simd_length(hi - lo) / 2))
        return s
    }

    // ---- Drawing ----

    let vertices: MTLBuffer
    let vertexCount: Int
    let solidPrepass: MTLRenderPipelineState
    let fadePrepass: MTLRenderPipelineState
    let shadePipeline: MTLRenderPipelineState
    let shadeDepthState: MTLDepthStencilState
    let textures: ModelTextures
    var matrices = Matrices()

    init(device: MTLDevice, queue: MTLCommandQueue, library: MTLLibrary, constants: MTLFunctionConstantValues, colorFormat: MTLPixelFormat,
         depthFormat: MTLPixelFormat, rayTraced: Bool, motion: Bool) throws {
        let mesh = Self.mesh()
        guard !mesh.isEmpty else { throw RendererError.setup("walker model (Models/robot-macaque.glb)") }
        guard let vb = device.makeBuffer(bytes: mesh, length: mesh.count * MemoryLayout<BuildingRenderer.Vertex>.stride,
                                         options: .storageModeShared) else { throw RendererError.setup("walker mesh") }
        vb.label = "walker body"
        vertices = vb
        vertexCount = mesh.count
        textures = try ModelTextures(device: device, queue: queue, library: Self.model.textures)
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = library.makeFunction(name: "walkerPrepassVertex")
        desc.depthAttachmentPixelFormat = depthFormat
        desc.colorAttachments[0].pixelFormat = rayTraced ? .rgba32Uint : .invalid
        desc.fragmentFunction = library.makeFunction(name: rayTraced ? (motion ? "walkerSurfaceMotion" : "walkerSurfaceFade")
                                                                     : (motion ? "walkerMotion" : "walkerFade"))
        solidPrepass = try device.makeRenderPipelineState(descriptor: desc)
        desc.fragmentFunction = library.makeFunction(name: rayTraced ? "walkerSurfaceFade" : "walkerFade")
        fadePrepass = try device.makeRenderPipelineState(descriptor: desc)
        desc.vertexFunction = library.makeFunction(name: "walkerShadeVertex")
        desc.fragmentFunction = try library.makeFunction(name: "buildingFragment", constantValues: constants)
        desc.colorAttachments[0].pixelFormat = colorFormat
        shadePipeline = try device.makeRenderPipelineState(descriptor: desc)
        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .equal
        depthDesc.isDepthWriteEnabled = false
        guard let ds = device.makeDepthStencilState(descriptor: depthDesc) else { throw RendererError.setup("walker depth state") }
        shadeDepthState = ds
    }

    func draw(pose: WalkerBodyPose, eye: SIMD3<Double>, historyValid: Bool) -> Draw {
        matrices.draw(pose: pose, eye: eye, historyValid: historyValid)
    }

    /// Last in the depth prepass but for the sea (same uniforms bound): solid, it writes its
    /// own motion into `motion`; fading, dithered, the camera's motion stands in.
    func drawPrepass(_ enc: MTLRenderCommandEncoder, draw: Draw, motion: MTLTexture?) {
        let bytes = draw.bytes
        let solid = draw.info.x >= 0.999 && motion != nil
        enc.setRenderPipelineState(solid ? solidPrepass : fadePrepass)
        enc.setVertexBuffer(vertices, offset: 0, index: 2)
        bytes.withUnsafeBytes {
            enc.setVertexBytes($0.baseAddress!, length: $0.count, index: 15)
            enc.setFragmentBytes($0.baseAddress!, length: $0.count, index: 15)
        }
        if solid, let motion { enc.setFragmentTexture(motion, index: 10) }
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: vertexCount)
    }

    /// In the shading pass after the buildings (their textures and structure map still bound).
    func drawShading(_ enc: MTLRenderCommandEncoder, draw: Draw, skyVisibility: MTLTexture, horizons: MTLTexture) {
        let bytes = draw.bytes
        enc.setRenderPipelineState(shadePipeline)
        enc.setDepthStencilState(shadeDepthState)
        enc.setFragmentTexture(skyVisibility, index: 8)
        enc.setFragmentTexture(horizons, index: 9)
        textures.bind(enc)
        enc.setVertexBuffer(vertices, offset: 0, index: 2)
        bytes.withUnsafeBytes { enc.setVertexBytes($0.baseAddress!, length: $0.count, index: 15) }
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: vertexCount)
    }
}

extension MTLComputeCommandEncoder {
    /// Binds the walker's shadow boxes (WalkerShadow).
    func setWalkerShadow(_ s: WalkerBodyRenderer.Shadow, index: Int) {
        s.bytes.withUnsafeBytes { setBytes($0.baseAddress!, length: $0.count, index: index) }
    }
}
#endif
