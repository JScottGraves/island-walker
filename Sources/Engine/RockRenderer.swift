#if canImport(MetalKit)
import Foundation
import Metal
import simd
import IslandCore

/// The basalt kit (IslandCore RockKit, research/pali-rock.md option F): overhanging ledges,
/// dike fins, pinnacles, columns and outcrops standing on the bare rock round the camera
/// (RockField). Their instances are written when the field changes (every half cell the
/// camera moves, not every frame): drawn instanced in the depth prepass and the shading pass,
/// each piece in its full and coarse copies dithered across between them and faded out at the
/// field's edge (RockShaders); for the sun rays, one acceleration structure per piece built at
/// load and one of instances over them rebuilt with the field.
final class RockRenderer {
    /// Pieces stand this far round the camera; they fade out over its last 100 m (kRockFade...).
    static let radius = 500.0

    let kit: RockKit
    private(set) var field: RockField
    let vertices: MTLBuffer
    /// Where each piece's full (0) and coarse (1) copies start in `vertices`, and their counts.
    let ranges: [[Range<Int>]]
    let prepassPipeline: MTLRenderPipelineState
    let shadePipeline: MTLRenderPipelineState
    let shadeDepthState: MTLDepthStencilState
    /// One per piece (nil without ray tracing).
    let pieceAccels: [MTLAccelerationStructure]
    /// The pieces' tallest top, scaled as large as they come (the shadows' reach).
    let tallest: Float
    private let device: MTLDevice
    /// The field's instances as RockInstanceGPU (rebuilt when it changes), and where each
    /// piece's run of them starts and how many.
    private(set) var instances: MTLBuffer?
    private var runs: [(first: Int, count: Int)] = []
    /// The instance acceleration structure over the field (and what it holds alive).
    private(set) var accel: MTLAccelerationStructure?
    private var accelOrigin = SIMD3<Float>.zero
    private var pendingBuild: (MTLAccelerationStructure, MTLInstanceAccelerationStructureDescriptor, MTLBuffer)?

    init(device: MTLDevice, queue: MTLCommandQueue, library: MTLLibrary, constants: MTLFunctionConstantValues,
         colorFormat: MTLPixelFormat, depthFormat: MTLPixelFormat, rayTraced: Bool, seed: UInt64) throws {
        self.device = device
        kit = try RockKit.load()
        field = RockField(kit: kit, seed: seed, radius: RockRenderer.radius)
        var packed: [Float] = []
        var ranges: [[Range<Int>]] = []
        for p in kit.pieces {
            var r: [Range<Int>] = []
            for lod in [p.lod0, p.lod1] {
                let start = packed.count / 6
                for v in lod { packed += [v.position.x, v.position.y, v.position.z, v.normal.x, v.normal.y, v.normal.z] }
                r.append(start..<(packed.count / 6))
            }
            ranges.append(r)
        }
        guard let vb = device.makeBuffer(bytes: packed, length: packed.count * 4, options: .storageModeShared)
        else { throw RendererError.setup("rock vertices") }
        vb.label = "basalt kit"
        vertices = vb
        self.ranges = ranges
        tallest = Float(kit.pieces.map(\.hi.z).max() ?? 1) * 1.25

        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = library.makeFunction(name: "rockVertex")
        desc.depthAttachmentPixelFormat = depthFormat
        if rayTraced {
            desc.fragmentFunction = library.makeFunction(name: "rockSurface")
            desc.colorAttachments[0].pixelFormat = .rgba32Uint
        } else {
            desc.fragmentFunction = library.makeFunction(name: "rockDepth")
            desc.colorAttachments[0].pixelFormat = .invalid
        }
        prepassPipeline = try device.makeRenderPipelineState(descriptor: desc)
        desc.fragmentFunction = try library.makeFunction(name: "rockFragment", constantValues: constants)
        desc.colorAttachments[0].pixelFormat = colorFormat
        shadePipeline = try device.makeRenderPipelineState(descriptor: desc)
        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .equal
        depthDesc.isDepthWriteEnabled = false
        guard let ds = device.makeDepthStencilState(descriptor: depthDesc) else { throw RendererError.setup("rock depth state") }
        shadeDepthState = ds

        if rayTraced {
            pieceAccels = try kit.pieces.map { p in
                // Only the triangles above the ground line's lowest reach: the sunk base never
                // stands between the sun and anything, and leaving it out shrinks the boxes rays test.
                var kept: [RockPiece.Vertex] = []
                for t in stride(from: 0, to: p.lod0.count - 2, by: 3) where
                    max(p.lod0[t].position.z, p.lod0[t + 1].position.z, p.lod0[t + 2].position.z) > -Float(RockScatter.buried) {
                    kept += p.lod0[t..<(t + 3)]
                }
                let corners = kept.flatMap { [$0.position.x, $0.position.y, $0.position.z] }
                let indices = (0..<UInt32(kept.count)).map { $0 }
                guard let vb = device.makeBuffer(bytes: corners, length: corners.count * 4, options: .storageModeShared),
                      let ib = device.makeBuffer(bytes: indices, length: indices.count * 4, options: .storageModeShared)
                else { throw RendererError.setup("rock ray mesh") }
                return try TerrainRenderer.buildAccelerationStructure(device: device, queue: queue, vertices: vb, stride: 12,
                                                                     indices: ib, triangles: kept.count / 3)
            }
            // An empty field's structure (one instance nothing meets), so there is always one to bind.
            let empty = try prepareAccel(instances: [], origin: .zero)
            guard let cmd = queue.makeCommandBuffer() else { throw RendererError.setup("rock acceleration structure") }
            encodeBuild(cmd)
            cmd.commit()
            cmd.waitUntilCompleted()
            accel = empty
        } else {
            pieceAccels = []
        }
    }

    /// Stands the field round `eye` (on `ground`), rewriting the instances and encoding a new
    /// acceleration structure's build into `cmd` when its rocks changed.
    func update(_ cmd: MTLCommandBuffer, eye: SIMD3<Double>, ground: RockScatter.Ground) {
        guard field.update(centre: SIMD2(eye.x, eye.y), ground: ground) else { return }
        let list = field.instances
        runs = kit.pieces.indices.map { _ in (0, 0) }
        var gpu: [Float] = []
        gpu.reserveCapacity(list.count * 8)
        for (k, r) in list.enumerated() {
            if runs[r.piece].count == 0 { runs[r.piece].first = k }
            runs[r.piece].count += 1
            gpu += [Float(r.position.x), Float(r.position.y), Float(r.position.z), Float(r.yaw),
                    Float(r.scale), Float(kit.pieces[r.piece].hi.z * r.scale), 0, 0]
        }
        instances = gpu.isEmpty ? nil : device.makeBuffer(bytes: gpu, length: gpu.count * 4, options: .storageModeShared)
        instances?.label = "rock instances"
        guard !pieceAccels.isEmpty else { return }
        // Relative to the field's centre to the metre, where floats keep the millimetres.
        let origin = SIMD3<Float>(Float(eye.x.rounded()), Float(eye.y.rounded()), Float(eye.z.rounded()))
        if let a = try? prepareAccel(instances: list, origin: origin) {
            encodeBuild(cmd)
            accel = a
        }
    }

    /// A new instance acceleration structure for `list` (its build waiting for encodeBuild).
    private func prepareAccel(instances list: [RockInstance], origin: SIMD3<Float>) throws -> MTLAccelerationStructure {
        var bytes: [Float] = []
        let opaque = MTLAccelerationStructureInstanceOptions([.opaque, .disableTriangleCulling]).rawValue
        for r in list {
            let s = Float(r.scale), c = Float(cos(r.yaw)), n = Float(sin(r.yaw))
            let place = SIMD3<Float>(Float(r.position.x), Float(r.position.y), Float(r.position.z)) - origin
            bytes += [c * s, n * s, 0, -n * s, c * s, 0, 0, 0, s, place.x, place.y, place.z,
                      Float(bitPattern: opaque), Float(bitPattern: 0xFF), Float(bitPattern: 0), Float(bitPattern: UInt32(r.piece))]
        }
        if list.isEmpty {
            // Nothing meets it: mask 0, shrunk to a point far below.
            bytes = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1e5, Float(bitPattern: opaque), Float(bitPattern: 0), 0, 0]
        }
        guard let buffer = device.makeBuffer(bytes: bytes, length: bytes.count * 4, options: .storageModeShared)
        else { throw RendererError.setup("rock instances") }
        let desc = MTLInstanceAccelerationStructureDescriptor()
        desc.instancedAccelerationStructures = pieceAccels
        desc.instanceCount = max(list.count, 1)
        desc.instanceDescriptorBuffer = buffer
        desc.instanceDescriptorType = .default
        desc.usage = .preferFastBuild
        let sizes = device.accelerationStructureSizes(descriptor: desc)
        guard let a = device.makeAccelerationStructure(size: sizes.accelerationStructureSize),
              let scratch = device.makeBuffer(length: max(sizes.buildScratchBufferSize, 16), options: .storageModePrivate)
        else { throw RendererError.setup("rock acceleration structure") }
        a.label = "rocks"
        pendingBuild = (a, desc, scratch)
        accelOrigin = origin
        return a
    }

    private func encodeBuild(_ cmd: MTLCommandBuffer) {
        guard let (a, desc, scratch) = pendingBuild, let enc = cmd.makeAccelerationStructureCommandEncoder() else { return }
        enc.label = "rock build"
        enc.build(accelerationStructure: a, descriptor: desc, scratchBuffer: scratch, scratchBufferOffset: 0)
        enc.endEncoding()
        pendingBuild = nil
    }

    /// RockRays in MSL.
    struct Rays {
        var origin: SIMD4<Float>
        var field: SIMD4<Float>
    }

    /// Binds the rays (RockRays) and the instance acceleration structure, with the pieces' own
    /// structures made resident.
    func bind(_ enc: MTLComputeCommandEncoder, raysIndex: Int, accelIndex: Int, centre: SIMD3<Double>, enabled: Bool) {
        guard let accel else { return }
        let count = enabled ? field.instances.count : 0
        var r = Rays(origin: SIMD4(accelOrigin, 1),
                     field: SIMD4(Float(centre.x), Float(centre.y), count > 0 ? Float(RockRenderer.radius) : 0, tallest))
        enc.setBytes(&r, length: MemoryLayout<Rays>.stride, index: raysIndex)
        enc.setAccelerationStructure(accel, bufferIndex: accelIndex)
        enc.useResources(pieceAccels, usage: .read)
    }

    private func draw(_ enc: MTLRenderCommandEncoder) {
        guard let instances else { return }
        enc.setVertexBuffer(vertices, offset: 0, index: 2)
        enc.setVertexBuffer(instances, offset: 0, index: 3)
        for (piece, run) in runs.enumerated() where run.count > 0 {
            for lod in 0..<2 {
                var l = Int32(lod)
                enc.setVertexBytes(&l, length: 4, index: 4)
                let r = ranges[piece][lod]
                enc.drawPrimitives(type: .triangle, vertexStart: r.lowerBound, vertexCount: r.count,
                                   instanceCount: run.count, baseInstance: run.first)
            }
        }
    }

    /// In the depth prepass, after the terrain (same depth state and uniforms).
    func drawPrepass(_ enc: MTLRenderCommandEncoder) {
        guard instances != nil else { return }
        enc.setRenderPipelineState(prepassPipeline)
        draw(enc)
    }

    /// In the shading pass, after the terrain, whose fragment textures (sky view, clouds, cloud
    /// shadows, traced sun, ground textures) stay bound; this adds the ground's sky visibility
    /// and horizon map.
    func drawShading(_ enc: MTLRenderCommandEncoder, skyVisibility: MTLTexture, horizons: MTLTexture,
                     restore: MTLDepthStencilState) {
        guard instances != nil else { return }
        enc.setRenderPipelineState(shadePipeline)
        enc.setDepthStencilState(shadeDepthState)
        enc.setFragmentTexture(skyVisibility, index: 8)
        enc.setFragmentTexture(horizons, index: 9)
        draw(enc)
        enc.setDepthStencilState(restore)
    }

    /// The colliders of the rocks within `radius` of (x, y), for the walker.
    func colliders(x: Double, y: Double, radius: Double) -> [RockCollider] {
        field.colliders(x: x, y: y, radius: radius)
    }
}
#endif
