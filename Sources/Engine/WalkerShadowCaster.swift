#if canImport(MetalKit)
import Metal
import simd

/// The walker's shadows in the sun and the lamps (TerrainShaders: walkerVisibility): rays
/// traced against its parts' own triangles, fingers and toes too. Each rigid part's triangles
/// go into a primitive acceleration structure once, at load; every frame an instance
/// acceleration structure over them is rebuilt with the parts where the pose puts them.
///
/// The instances are written on the GPU (walkerInstances, from bytes set on the encoder) into
/// one buffer the build reads, so each frame's build sees its own pose in the GPU's order of
/// work: a snapshot encodes dozens of frames before any of them runs, which would outrun a
/// ring of CPU-written buffers.
final class WalkerShadowCaster {
    /// WalkerRays in MSL: the world point the instances stand relative to, and a sphere round
    /// the posed parts relative to it (radius 0: no body).
    struct Rays: Equatable {
        var origin = SIMD4<Float>.zero
        var bounds = SIMD4<Float>.zero
        static let none = Rays()
    }

    /// WalkerInstance in MSL (MTLAccelerationStructureInstanceDescriptor).
    struct Instance {
        var transform: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>, SIMD3<Float>)
        var options: UInt32
        var mask: UInt32
        var intersectionFunctionTableOffset: UInt32
        var accelerationStructureIndex: UInt32

        /// The 64 packed bytes the build reads.
        var bytes: [Float] {
            let t = transform
            return [t.0.x, t.0.y, t.0.z, t.1.x, t.1.y, t.1.z, t.2.x, t.2.y, t.2.z, t.3.x, t.3.y, t.3.z,
                    Float(bitPattern: options), Float(bitPattern: mask),
                    Float(bitPattern: intersectionFunctionTableOffset), Float(bitPattern: accelerationStructureIndex)]
        }
    }

    /// One per part, in the model's order.
    let parts: [MTLAccelerationStructure]
    /// Each part's bounding box as modelled (body frame).
    let partBounds: [(lo: SIMD3<Double>, hi: SIMD3<Double>)]
    let instances: MTLBuffer
    let accel: MTLAccelerationStructure
    let scratch: MTLBuffer
    let descriptor: MTLInstanceAccelerationStructureDescriptor
    let writer: MTLComputePipelineState
    /// The last pose's rays (none before the first or without a body).
    private(set) var rays = Rays.none

    /// The parts of `triangles` (three corners each, per part; WalkerBodyRenderer's model by
    /// default) in the body frame.
    init(device: MTLDevice, queue: MTLCommandQueue, library: MTLLibrary,
         triangles: [[SIMD3<Float>]] = WalkerBodyRenderer.model.triangles) throws {
        let used = triangles.filter { $0.count >= 3 }
        guard !used.isEmpty, used.count == triangles.count else { throw RendererError.setup("walker shadow parts") }
        var parts: [MTLAccelerationStructure] = []
        var bounds: [(lo: SIMD3<Double>, hi: SIMD3<Double>)] = []
        for corners in triangles {
            let count = corners.count / 3 * 3
            var packed = [Float]()
            packed.reserveCapacity(count * 3)
            var lo = SIMD3<Double>(repeating: .infinity), hi = -lo
            for p in corners.prefix(count) {
                packed += [p.x, p.y, p.z]
                lo = simd_min(lo, SIMD3<Double>(p))
                hi = simd_max(hi, SIMD3<Double>(p))
            }
            let indices = (0..<UInt32(count)).map { $0 }
            guard let vb = device.makeBuffer(bytes: packed, length: packed.count * 4, options: .storageModeShared),
                  let ib = device.makeBuffer(bytes: indices, length: indices.count * 4, options: .storageModeShared)
            else { throw RendererError.setup("walker shadow mesh") }
            parts.append(try TerrainRenderer.buildAccelerationStructure(device: device, queue: queue, vertices: vb, stride: 12,
                                                                        indices: ib, triangles: count / 3))
            bounds.append((lo, hi))
        }
        self.parts = parts
        partBounds = bounds
        let stride = 64
        guard MemoryLayout<MTLAccelerationStructureInstanceDescriptor>.stride == stride,
              let instances = device.makeBuffer(length: parts.count * stride, options: .storageModePrivate)
        else { throw RendererError.setup("walker instances") }
        instances.label = "walker shadow instances"
        self.instances = instances
        let desc = MTLInstanceAccelerationStructureDescriptor()
        desc.instancedAccelerationStructures = parts
        desc.instanceCount = parts.count
        desc.instanceDescriptorBuffer = instances
        desc.instanceDescriptorType = .default
        desc.usage = .preferFastBuild
        descriptor = desc
        let sizes = device.accelerationStructureSizes(descriptor: desc)
        guard let accel = device.makeAccelerationStructure(size: sizes.accelerationStructureSize),
              let scratch = device.makeBuffer(length: Swift.max(sizes.buildScratchBufferSize, 16), options: .storageModePrivate)
        else { throw RendererError.setup("walker acceleration structure") }
        accel.label = "walker shadow"
        self.accel = accel
        self.scratch = scratch
        writer = try device.makeComputePipelineState(function: library.makeFunction(name: "walkerInstances")
                                                     .orThrow("walkerInstances"))
        // Built once standing as modelled, so it is valid to bind before the first pose.
        guard let cmd = queue.makeCommandBuffer() else { throw RendererError.setup("walker acceleration structure") }
        update(cmd, pose: WalkerBodyPose(position: .zero, heading: 0))
        cmd.commit()
        cmd.waitUntilCompleted()
        rays = .none
    }

    /// The parts' instances for a pose, relative to `origin` (world).
    func instanceList(_ pose: WalkerBodyPose, origin: SIMD3<Double>) -> [Instance] {
        parts.indices.map { k in
            let m = pose.world(k)
            func column(_ c: SIMD4<Double>) -> SIMD3<Float> { SIMD3<Float>(Float(c.x), Float(c.y), Float(c.z)) }
            let place = column(m.columns.3 - SIMD4(origin, 0))
            // Opaque, both faces.
            let options = MTLAccelerationStructureInstanceOptions([.opaque, .disableTriangleCulling]).rawValue
            return Instance(transform: (column(m.columns.0), column(m.columns.1), column(m.columns.2), place),
                            options: options, mask: 0xFF, intersectionFunctionTableOffset: 0, accelerationStructureIndex: UInt32(k))
        }
    }

    /// A sphere round the posed parts' boxes, relative to `origin`.
    func sphere(_ pose: WalkerBodyPose, origin: SIMD3<Double>) -> SIMD4<Float> {
        var lo = SIMD3<Double>(repeating: .infinity), hi = -lo
        for (k, b) in partBounds.enumerated() {
            let m = pose.world(k)
            for corner in 0..<8 {
                let p = SIMD3(corner & 1 == 0 ? b.lo.x : b.hi.x, corner & 2 == 0 ? b.lo.y : b.hi.y, corner & 4 == 0 ? b.lo.z : b.hi.z)
                let w = m * SIMD4(p, 1)
                let q = SIMD3(w.x, w.y, w.z) - origin
                lo = simd_min(lo, q)
                hi = simd_max(hi, q)
            }
        }
        // A centimetre of margin over the corners' float rounding.
        return SIMD4(SIMD3<Float>((lo + hi) / 2), Float(simd_length(hi - lo) / 2 + 0.01))
    }

    /// Encodes this frame's build for the pose (none: the rays see no body, nothing is built).
    func update(_ cmd: MTLCommandBuffer, pose: WalkerBodyPose?) {
        guard let pose else {
            rays = .none
            return
        }
        // The origin a float can hold exactly, so the shader's p − origin keeps the millimetres.
        let origin = SIMD3<Double>(SIMD3<Float>(pose.position))
        let bytes = instanceList(pose, origin: origin).flatMap(\.bytes)
        var count = UInt32(parts.count)
        guard let enc = cmd.makeComputeCommandEncoder() else { return }
        enc.label = "walker instances"
        enc.setComputePipelineState(writer)
        bytes.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 0) }
        enc.setBuffer(instances, offset: 0, index: 1)
        enc.setBytes(&count, length: 4, index: 2)
        enc.dispatchThreads(MTLSize(width: parts.count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: Swift.min(parts.count, 32), height: 1, depth: 1))
        enc.endEncoding()
        guard let build = cmd.makeAccelerationStructureCommandEncoder() else { return }
        build.label = "walker shadow build"
        build.build(accelerationStructure: accel, descriptor: descriptor, scratchBuffer: scratch, scratchBufferOffset: 0)
        build.endEncoding()
        rays = Rays(origin: SIMD4(SIMD3<Float>(origin), 1), bounds: sphere(pose, origin: origin))
    }

    /// Binds the rays (WalkerRays) and the instance acceleration structure, with the parts' own
    /// acceleration structures it points to made resident.
    func bind(_ enc: MTLComputeCommandEncoder, raysIndex: Int, accelIndex: Int) {
        var r = rays
        enc.setBytes(&r, length: MemoryLayout<Rays>.stride, index: raysIndex)
        enc.setAccelerationStructure(accel, bufferIndex: accelIndex)
        enc.useResources(parts, usage: .read)
    }
}

private extension Optional {
    func orThrow(_ what: String) throws -> Wrapped {
        guard let self else { throw RendererError.setup(what) }
        return self
    }
}
#endif
