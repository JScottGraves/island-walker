#if canImport(MetalKit)
import Foundation
import Metal
import simd
import IslandCore
import Flora

/// The shadows the plants and the ground cast in the walker's headlamps: a depth map drawn each
/// frame from between the two eyes, over their beams, with the trees and shrubs near enough to
/// stand in them (floraBeamCasters: their own placement and vertices, so shadows sway with their
/// leaves) and the grass and the terrain as this frame draws them. Those two are only what the
/// camera sees, which is enough: with the lamps in view too, so is all that stands between them and
/// anything they light. The lamps' shadow pass looks it up for the headlamps
/// (FloodlightShaders: beamLight); the buildings, props and the walker's own limbs are traced
/// there as for any lamp.
final class HeadlampShadows {
    typealias View = BeamView
    typealias Uniforms = BeamUniforms

    static let mapSize = 1024

    let map: MTLTexture
    private let depthState: MTLDepthStencilState
    private let terrain: MTLRenderPipelineState
    private let grass: MTLRenderPipelineState
    /// The plants in the beams (nil without scattered plants): they light well under a hectare.
    let plants: BeamPlants?

    /// `plants`: whether there are scattered plants to cast shadows.
    init(device: MTLDevice, library: MTLLibrary, constants: MTLFunctionConstantValues, plants: Bool) throws {
        let mapDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: HeadlampShadows.mapSize,
                                                               height: HeadlampShadows.mapSize, mipmapped: false)
        mapDesc.usage = [.renderTarget, .shaderRead]
        mapDesc.storageMode = .private
        let depth = MTLDepthStencilDescriptor()
        depth.depthCompareFunction = .less
        depth.isDepthWriteEnabled = true
        guard let map = device.makeTexture(descriptor: mapDesc), let depthState = device.makeDepthStencilState(descriptor: depth)
        else { throw RendererError.setup("headlamp shadow map") }
        map.label = "headlamp shadow map"
        (self.map, self.depthState) = (map, depthState)
        let desc = MTLRenderPipelineDescriptor()
        desc.depthAttachmentPixelFormat = .depth32Float
        desc.vertexFunction = try library.makeFunction(name: "terrainVertex", constantValues: constants)
        terrain = try device.makeRenderPipelineState(descriptor: desc)
        desc.vertexFunction = library.makeFunction(name: "coverVertex")
        grass = try device.makeRenderPipelineState(descriptor: desc)
        self.plants = plants ? try BeamPlants(device: device, library: library, capacity: 512) : nil
    }

    /// Pushes surfaces edge-on to the lamps back a little, as leaf cards and the ground far ahead are.
    static func setBias(_ enc: MTLRenderCommandEncoder) { enc.setDepthBias(0, slopeScale: 1.5, clamp: 0.002) }

    /// Clears the map and draws into it: `ground` the terrain's nodes (its buffers bound but for
    /// the uniforms), then the grass (`cover`) and the plants already found (`BeamPlants.scatter`).
    func draw(_ cmd: MTLCommandBuffer, view: View, eye: SIMD3<Double>, uniforms: TerrainRenderer.Uniforms, flora: FloraRenderer?,
              cover: GroundCoverRenderer?, ground: (MTLRenderCommandEncoder) -> Void) {
        let pass = MTLRenderPassDescriptor()
        pass.depthAttachment.texture = map
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth = 1
        pass.depthAttachment.storeAction = .store
        guard let enc = cmd.makeRenderCommandEncoder(descriptor: pass) else { return }
        enc.label = "headlamp shadow map"
        enc.setDepthStencilState(depthState)
        enc.setCullMode(.none)
        HeadlampShadows.setBias(enc)
        var u = uniforms
        u.viewProjection = view.matrix(eye: eye)
        enc.setVertexBytes(&u, length: MemoryLayout<TerrainRenderer.Uniforms>.stride, index: 1)
        enc.setRenderPipelineState(terrain)
        ground(enc)
        if let cover {
            enc.setRenderPipelineState(grass)
            cover.draw(enc)
        }
        if let plants, let flora { plants.draw(enc, flora: flora) }
        enc.endEncoding()
    }
}

/// A lamp shadow map's view: from a lamp (the middle of the two eyes, along their beams).
struct BeamView: Equatable {
    var origin: SIMD3<Double>
    var axis: SIMD3<Double>
    var right: SIMD3<Double>
    var up: SIMD3<Double>
    /// Half the way from one lamp to the other sharing the map (m).
    var halfSpread: Double

    /// Nothing nearer than this casts (it is the walker's own head, which its rays cover), nor
    /// anything past the lamps' reach.
    var near = 0.15
    var far = Double(Floodlights.headlampReach) + 1
    /// The map's half width at 1 m: the beam's cone and a little of the faint ring round it.
    var halfTan = tan(Headlamps.outerCone + 3 * .pi / 180)
    /// A lens's radius (m), for the soft edge of its shadows.
    var lensRadius = 0.015
    /// What stands nearer the lamp than this (m) blurs no wider than here.
    var nearest = 0.7
    /// How far (m) towards the lamp a pixel of a tree, and of a far tree's flat picture, is
    /// looked up, clear of its own leaves (0 for a picture: no shadows on it).
    var treeOffset = 0.03, impostorOffset = 0.0

    init(origin: SIMD3<Double>, axis: SIMD3<Double>, right: SIMD3<Double>, halfSpread: Double) {
        (self.origin, self.axis, self.right, self.halfSpread) = (origin, axis, right, halfSpread)
        up = simd_cross(right, axis)
    }

    /// Of the lit headlamps (nil for none).
    init?(_ lamps: [Floodlights.Lamp]) {
        guard let first = lamps.first, let last = lamps.last else { return nil }
        origin = 0.5 * (SIMD3<Double>(first.position) + SIMD3<Double>(last.position))
        axis = simd_normalize(SIMD3<Double>(first.direction) + SIMD3<Double>(last.direction))
        // Across the map runs from eye to eye, so the wider blur of a shadow does too.
        let apart = SIMD3<Double>(last.position) - SIMD3<Double>(first.position)
        var side = apart - axis * simd_dot(apart, axis)
        if simd_length(side) < 1e-6 { side = simd_cross(axis, abs(axis.z) < 0.99 ? SIMD3(0, 0, 1) : SIMD3(1, 0, 0)) }
        right = simd_normalize(side)
        up = simd_cross(right, axis)
        halfSpread = 0.5 * simd_length(apart)
    }

    /// Camera-relative points (to `eye`) to the map's clip space.
    func matrix(eye: SIMD3<Double>) -> simd_float4x4 {
        let o = origin - eye, t = 1 / halfTan
        let a = far / (far - near), b = a * near
        func row(_ v: SIMD3<Double>, _ w: Double) -> SIMD4<Float> { SIMD4(Float(v.x), Float(v.y), Float(v.z), Float(w)) }
        return simd_float4x4(rows: [row(right * t, -t * simd_dot(right, o)), row(up * t, -t * simd_dot(up, o)),
                                    row(axis * a, -a * simd_dot(axis, o) - b), row(axis, -simd_dot(axis, o))])
    }

    func uniforms(eye: SIMD3<Double>, mapSize: Int = HeadlampShadows.mapSize) -> BeamUniforms {
        func four(_ v: SIMD3<Double>, _ w: Double) -> SIMD4<Float> { SIMD4(Float(v.x), Float(v.y), Float(v.z), Float(w)) }
        return BeamUniforms(matrix: matrix(eye: eye), origin: four(origin - eye, 1), axis: four(axis, halfTan),
                        right: four(right, halfSpread + lensRadius), up: four(up, lensRadius),
                        range: SIMD4(Float(near), Float(far), Float(mapSize), 0),
                        offsets: SIMD4(Float(nearest), Float(treeOffset), Float(impostorOffset), 0))
    }

    /// Whether a level square of the ground (its low corner and side, m) may stand in the lamps'
    /// reach.
    func reaches(x: Double, y: Double, size: Double) -> Bool {
        let dx = Swift.max(x - origin.x, origin.x - (x + size), 0), dy = Swift.max(y - origin.y, origin.y - (y + size), 0)
        return dx * dx + dy * dy < far * far
    }
}

/// BeamShadow in MSL.
struct BeamUniforms {
    var matrix = matrix_identity_float4x4
    /// The lamps' middle, camera-relative; 1 if the map was drawn (0: no shadows).
    var origin = SIMD4<Float>.zero
    /// Along the beams; the map's half width at 1 m.
    var axis = SIMD4<Float>.zero
    /// Across and up the map, each with the light's half size that way (m).
    var right = SIMD4<Float>.zero
    var up = SIMD4<Float>.zero
    /// Near and far (m), the map's side (texels).
    var range = SIMD4<Float>.zero
    /// How near a blocker is searched for, how far towards the lamp trees and far trees' pictures
    /// are looked up (m), and how dark a floodlight's grass map shades (0–1).
    var offsets = SIMD4<Float>.zero
}

/// The plants that cast in a lamp's shadow map: found on the GPU where the view stands
/// (floraBeamCasters: their own placement), drawn with their own vertices.
final class BeamPlants {
    /// Plants a (plant, variant, LOD) bucket holds.
    let capacity: Int
    private let pipeline: MTLRenderPipelineState
    private let scatterPipeline: MTLComputePipelineState
    private let arguments: MTLComputePipelineState
    private let counts: MTLBuffer
    private let instances: MTLBuffer
    private let drawArguments: MTLBuffer

    init(device: MTLDevice, library: MTLLibrary, capacity: Int) throws {
        let buckets = FloraRenderer.plantBuckets
        guard let counts = device.makeBuffer(length: buckets * 4, options: .storageModePrivate),
              let instances = device.makeBuffer(length: buckets * capacity * MemoryLayout<FloraRenderer.Instance>.stride, options: .storageModePrivate),
              let drawArguments = device.makeBuffer(length: buckets * 20, options: .storageModePrivate),
              let scatter = library.makeFunction(name: "floraBeamCasters"), let arguments = library.makeFunction(name: "floraCasterArguments")
        else { throw RendererError.setup("lamp shadow casters") }
        (self.capacity, self.counts, self.instances, self.drawArguments) = (capacity, counts, instances, drawArguments)
        let desc = MTLRenderPipelineDescriptor()
        desc.depthAttachmentPixelFormat = .depth32Float
        desc.vertexFunction = library.makeFunction(name: "floraVertex")
        desc.fragmentFunction = library.makeFunction(name: "floraCasterDepth")
        pipeline = try device.makeRenderPipelineState(descriptor: desc)
        scatterPipeline = try device.makeComputePipelineState(function: scatter)
        self.arguments = try device.makeComputePipelineState(function: arguments)
    }

    /// Draws those `scatter` found (the uniforms, with the map's matrix, bound at vertex buffer 1).
    func draw(_ enc: MTLRenderCommandEncoder, flora: FloraRenderer) {
        enc.setRenderPipelineState(pipeline)
        enc.setVertexBuffer(flora.vertices, offset: 0, index: 2)
        enc.setVertexBuffer(instances, offset: 0, index: 3)
        enc.setFragmentTexture(flora.cards, index: 6)
        var dither = SIMD2<Float>.zero
        enc.setFragmentBytes(&dither, length: 8, index: 0)
        for b in 0..<FloraRenderer.plantBuckets where b % FloraRenderer.lodBuckets != Flora.lods {
            enc.drawIndexedPrimitives(type: .triangle, indexType: .uint32, indexBuffer: flora.indices, indexBufferOffset: 0,
                                      indirectBuffer: drawArguments, indirectBufferOffset: b * 20)
        }
    }

    /// Finds the plants standing in the view: trees and shrubs out to `shrubReach` (m), trees to
    /// the view's far end.
    func scatter(_ cmd: MTLCommandBuffer, view: BeamView, mapSize: Int, shrubReach: Double = .infinity, eye: SIMD3<Double>, uniforms: TerrainRenderer.Uniforms, flora: FloraRenderer,
                       terrainParams: TerrainRenderer.TerrainParams, detail: TerrainDetail, pages: MTLBuffer, tiles: MTLTexture) {
        guard let blit = cmd.makeBlitCommandEncoder() else { return }
        blit.label = "lamp casters clear"
        blit.fill(buffer: counts, range: 0..<counts.length, value: 0)
        blit.endEncoding()
        guard let enc = cmd.makeComputeCommandEncoder() else { return }
        enc.label = "lamp casters"
        let middle = SIMD2<Float>(Float(view.origin.x), Float(view.origin.y)), away = Float(simd_distance(view.origin, eye))
        // The widest crowns stand some 10 m past the reach and still hang into it.
        let layers = [(Communities.canopyCell, view.far + 10), (Communities.shrubCell, Swift.min(view.far, shrubReach) + 10)].map { cell, far in
            let size = Float(cell), reach = Float(far), side = Int((2 * reach / size).rounded(.up)) + 2
            let first = (middle / size).rounded(.down) - Float(side / 2)
            return (side: side, look: [SIMD4(first.x, first.y, first.x, first.y), SIMD4(Float(side), Float(side), away + reach, 0)])
        }
        var u = uniforms, p = flora.params(eye: eye, viewProjection: matrix_identity_float4x4), t = terrainParams, d = detail.params
        p[FloraRenderer.countsParam].z = Float(capacity)
        var beam = view.uniforms(eye: eye, mapSize: mapSize)
        enc.setComputePipelineState(scatterPipeline)
        enc.setBytes(&u, length: MemoryLayout<TerrainRenderer.Uniforms>.stride, index: 0)
        enc.setBytes(&p, length: p.count * 16, index: 1)
        enc.setBytes(&t, length: MemoryLayout<TerrainRenderer.TerrainParams>.stride, index: 2)
        enc.setBytes(&d, length: MemoryLayout<TerrainDetail.Params>.stride, index: 3)
        enc.setBuffer(pages, offset: 0, index: 4)
        enc.setBuffer(counts, offset: 0, index: 5)
        enc.setBuffer(instances, offset: 0, index: 6)
        enc.setBytes(&beam, length: MemoryLayout<BeamUniforms>.stride, index: 9)
        enc.setBuffer(flora.structures, offset: 0, index: StructureLookup.bufferIndex)
        enc.setTexture(tiles, index: 0)
        enc.setTexture(detail.texture, index: 1)
        enc.setTextures(flora.biomes, range: 2..<5)
        enc.setTexture(detail.rockMap, index: 7)
        for layer in 0..<2 {
            var l = UInt32(layer), look = layers[layer].look
            enc.setBytes(&look, length: look.count * 16, index: 8)
            enc.setBytes(&l, length: 4, index: 7)
            enc.dispatchThreads(MTLSize(width: layers[layer].side, height: layers[layer].side, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        }
        enc.setComputePipelineState(arguments)
        enc.setBuffer(flora.meshes, offset: 0, index: 8)
        enc.setBuffer(drawArguments, offset: 0, index: 9)
        enc.dispatchThreads(MTLSize(width: FloraRenderer.plantBuckets, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
    }
}
#endif
