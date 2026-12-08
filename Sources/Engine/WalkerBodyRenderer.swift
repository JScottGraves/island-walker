#if canImport(MetalKit)
import Metal
import simd
import IslandCore

/// Where the walker's body stands and how it sits, for the renderer (the Walker module's
/// Body.Pose, with how solid the camera leaves it).
public struct WalkerBodyPose: Sendable, Equatable {
    /// The feet's centre (m, world).
    public var position: SIMD3<Double>
    /// Radians: clockwise from north; nose up; right side down.
    public var heading: Double
    public var pitch: Double
    public var roll: Double
    /// 1 solid, 0 not drawn (its shadow stays); dithered between.
    public var opacity: Double

    public init(position: SIMD3<Double>, heading: Double, pitch: Double = 0, roll: Double = 0, opacity: Double = 1) {
        self.position = position
        self.heading = heading
        self.pitch = pitch
        self.roll = roll
        self.opacity = opacity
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
}

/// The walker's stand-in body (a grey robot-macaque-sized block for now): a rounded box a
/// metre tall, 1.2 m long and 0.6 m wide with a head block at the front. Drawn like the
/// buildings (their shading, kWalker: grey painted metal) from a small mesh in its own frame
/// moved by a matrix each frame; in the depth prepass it writes the surface the sun and lamp
/// rays trace from and its own motion for the temporal antialiasing; its shadows are traced
/// from its two rounded boxes (TerrainShaders: walkerVisibility, a march through their distance).
final class WalkerBodyRenderer {
    /// WalkerDraw in MSL.
    struct Draw {
        var model: simd_float4x4
        var previous: simd_float4x4
        var info: SIMD4<Float>
    }

    /// WalkerShadow in MSL.
    struct Shadow {
        var centre: (SIMD4<Float>, SIMD4<Float>)
        var axisX: (SIMD4<Float>, SIMD4<Float>)
        var axisY: (SIMD4<Float>, SIMD4<Float>)
        var axisZ: (SIMD4<Float>, SIMD4<Float>)
        var bounds: SIMD4<Float>
        var round: (Float, Float)
        static let none = Shadow(centre: (.zero, .zero), axisX: (.zero, .zero), axisY: (.zero, .zero), axisZ: (.zero, .zero),
                                 bounds: .zero, round: (0, 0))
    }

    /// The body's boxes in its frame: centre, half extents and the rounding of their edges.
    static let boxes: [(centre: SIMD3<Double>, half: SIMD3<Double>, round: Double)] = [
        (SIMD3(0, 0, 0.51), SIMD3(0.3, 0.6, 0.49), 0.1),       // body: 1.2 × 0.6 × 0.98 m on the feet
        (SIMD3(0, 0.72, 0.82), SIMD3(0.16, 0.15, 0.15), 0.05),  // head, at the front
    ]

    let vertices: MTLBuffer
    let vertexCount: Int
    let solidPrepass: MTLRenderPipelineState
    let fadePrepass: MTLRenderPipelineState
    let shadePipeline: MTLRenderPipelineState
    let shadeDepthState: MTLDepthStencilState
    /// Last frame's pose and camera, for the motion vectors.
    var previous: (rotation: simd_double3x3, position: SIMD3<Double>, eye: SIMD3<Double>)?

    init(device: MTLDevice, library: MTLLibrary, constants: MTLFunctionConstantValues, colorFormat: MTLPixelFormat,
         depthFormat: MTLPixelFormat, rayTraced: Bool, motion: Bool) throws {
        let mesh = Self.mesh()
        guard let vb = device.makeBuffer(bytes: mesh, length: mesh.count * MemoryLayout<BuildingRenderer.Vertex>.stride,
                                         options: .storageModeShared) else { throw RendererError.setup("walker mesh") }
        vb.label = "walker body"
        vertices = vb
        vertexCount = mesh.count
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

    /// Rounded boxes: each face a grid whose points are pulled in to the box shrunk by the
    /// rounding and pushed back out along their direction from it.
    static func mesh() -> [BuildingRenderer.Vertex] {
        var out: [BuildingRenderer.Vertex] = []
        let colour = BuildingRenderer.packColour(SIMD3(0.5, 0.5, 0.5))
        for box in boxes {
            let n = 8
            let inner = box.half - SIMD3(repeating: box.round)
            func point(_ q: SIMD3<Double>) -> (p: SIMD3<Double>, n: SIMD3<Double>) {
                let s = q * box.half
                let c = simd_clamp(s, -inner, inner)
                var d = s - c
                let l = simd_length(d)
                d = l > 1e-9 ? d / l : SIMD3(0, 0, 1)
                return (box.centre + c + d * box.round, d)
            }
            // Six faces: (axis, sign); u and v span the face so u × v points out.
            for axis in 0..<3 {
                for sign in [-1.0, 1.0] {
                    let a = (axis + 1) % 3, b = (axis + 2) % 3
                    func corner(_ i: Int, _ j: Int) -> SIMD3<Double> {
                        var q = SIMD3<Double>(repeating: 0)
                        q[axis] = sign
                        q[a] = -1 + 2 * Double(i) / Double(n)
                        q[b] = (-1 + 2 * Double(j) / Double(n)) * sign
                        return q
                    }
                    for j in 0..<n {
                        for i in 0..<n {
                            let quad = [corner(i, j), corner(i + 1, j), corner(i + 1, j + 1), corner(i, j + 1)].map(point)
                            for k in [0, 1, 2, 0, 2, 3] {
                                let v = quad[k]
                                // Box-projected pattern coordinates (m), height above the feet.
                                let dominant = abs(v.n.x) > abs(v.n.y) ? (abs(v.n.x) > abs(v.n.z) ? 0 : 2) : (abs(v.n.y) > abs(v.n.z) ? 1 : 2)
                                let uv = dominant == 0 ? SIMD2(v.p.y, v.p.z) : dominant == 1 ? SIMD2(v.p.x, v.p.z) : SIMD2(v.p.x, v.p.y)
                                out.append(BuildingRenderer.Vertex(
                                    position: SIMD4(Float(v.p.x), Float(v.p.y), Float(v.p.z), 10),   // kWalker
                                    normal: SIMD4(Float(v.n.x), Float(v.n.y), Float(v.n.z), colour),
                                    pattern: SIMD4(Float(uv.x), Float(uv.y), Float(v.p.z), 0)))
                            }
                        }
                    }
                }
            }
        }
        // Wound so the front faces are counter-clockwise from outside (the draws cull nothing,
        // but keep it tidy).
        return out
    }

    /// This frame's matrices for the pose seen from `eye`, and the pose remembered for the next.
    func draw(pose: WalkerBodyPose, eye: SIMD3<Double>, historyValid: Bool) -> Draw {
        let r = pose.rotation
        func matrix(_ rotation: simd_double3x3, _ translation: SIMD3<Double>) -> simd_float4x4 {
            let c = rotation.columns
            return simd_float4x4(columns: (SIMD4(Float(c.0.x), Float(c.0.y), Float(c.0.z), 0),
                                           SIMD4(Float(c.1.x), Float(c.1.y), Float(c.1.z), 0),
                                           SIMD4(Float(c.2.x), Float(c.2.y), Float(c.2.z), 0),
                                           SIMD4(Float(translation.x), Float(translation.y), Float(translation.z), 1)))
        }
        let model = matrix(r, pose.position - eye)
        var known: Float = 0
        var before = model
        if historyValid, let p = previous {
            before = matrix(p.rotation, p.position - p.eye)
            known = 1
        }
        previous = (r, pose.position, eye)
        return Draw(model: model, previous: before, info: SIMD4(Float(pose.opacity), known, 0, 0))
    }

    /// Three spheres along the body (back, middle, front) for its occlusion of the sky.
    static func occluders(_ pose: WalkerBodyPose?) -> (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) {
        guard let pose else { return (.zero, .zero, .zero) }
        let r = pose.rotation
        func sphere(_ y: Double) -> SIMD4<Float> {
            let c = pose.position + r * SIMD3(0, y, 0.5)
            return SIMD4(Float(c.x), Float(c.y), Float(c.z), 0.36)
        }
        return (sphere(-0.36), sphere(0), sphere(0.36))
    }

    /// The pose's boxes for the sun and lamp rays.
    static func shadow(_ pose: WalkerBodyPose?) -> Shadow {
        guard let pose else { return .none }
        let r = pose.rotation
        var s = Shadow.none
        func f4(_ v: SIMD3<Double>, _ w: Double) -> SIMD4<Float> { SIMD4(Float(v.x), Float(v.y), Float(v.z), Float(w)) }
        var lo = SIMD3<Double>(repeating: .infinity), hi = -lo
        var parts: [(SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)] = []
        for box in boxes {
            let c = pose.position + r * box.centre
            parts.append((f4(c, 1), f4(r.columns.0, box.half.x), f4(r.columns.1, box.half.y), f4(r.columns.2, box.half.z)))
            lo = simd_min(lo, c - SIMD3(repeating: simd_length(box.half)))
            hi = simd_max(hi, c + SIMD3(repeating: simd_length(box.half)))
        }
        s.centre = (parts[0].0, parts[1].0)
        s.axisX = (parts[0].1, parts[1].1)
        s.axisY = (parts[0].2, parts[1].2)
        s.axisZ = (parts[0].3, parts[1].3)
        s.bounds = f4((lo + hi) / 2, simd_length(hi - lo) / 2)
        s.round = (Float(boxes[0].round), Float(boxes[1].round))
        return s
    }

    /// Last in the depth prepass but for the sea (same uniforms bound): solid, it writes its
    /// own motion into `motion`; fading, dithered, the camera's motion stands in.
    func drawPrepass(_ enc: MTLRenderCommandEncoder, draw: Draw, motion: MTLTexture?) {
        var d = draw
        let solid = d.info.x >= 0.999 && motion != nil
        enc.setRenderPipelineState(solid ? solidPrepass : fadePrepass)
        enc.setVertexBuffer(vertices, offset: 0, index: 2)
        enc.setVertexBytes(&d, length: MemoryLayout<Draw>.stride, index: 15)
        enc.setFragmentBytes(&d, length: MemoryLayout<Draw>.stride, index: 15)
        if solid, let motion { enc.setFragmentTexture(motion, index: 10) }
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: vertexCount)
    }

    /// In the shading pass after the buildings (their textures and structure map still bound).
    func drawShading(_ enc: MTLRenderCommandEncoder, draw: Draw, skyVisibility: MTLTexture, horizons: MTLTexture) {
        var d = draw
        enc.setRenderPipelineState(shadePipeline)
        enc.setDepthStencilState(shadeDepthState)
        enc.setFragmentTexture(skyVisibility, index: 8)
        enc.setFragmentTexture(horizons, index: 9)
        enc.setVertexBuffer(vertices, offset: 0, index: 2)
        enc.setVertexBytes(&d, length: MemoryLayout<Draw>.stride, index: 15)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: vertexCount)
    }
}
#endif
