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
    /// The map's view: from the middle of the two eyes, along their beams.
    struct View: Equatable {
        var origin: SIMD3<Double>
        var axis: SIMD3<Double>
        var right: SIMD3<Double>
        var up: SIMD3<Double>
        /// Half the way from one eye to the other (m).
        var halfSpread: Double

        /// Nothing nearer than this casts (it is the walker's own head, which its rays cover), nor
        /// anything past the lamps' reach.
        static let near = 0.15
        static let far = Double(Floodlights.headlampReach) + 1
        /// The map's half width at 1 m: the beam's cone and a little of the faint ring round it.
        static let halfTan = tan(Headlamps.outerCone + 3 * .pi / 180)
        /// A lens's radius (m), for the soft edge of its shadows.
        static let lensRadius = 0.015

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
            let o = origin - eye, t = 1 / View.halfTan
            let a = View.far / (View.far - View.near), b = a * View.near
            func row(_ v: SIMD3<Double>, _ w: Double) -> SIMD4<Float> { SIMD4(Float(v.x), Float(v.y), Float(v.z), Float(w)) }
            return simd_float4x4(rows: [row(right * t, -t * simd_dot(right, o)), row(up * t, -t * simd_dot(up, o)),
                                        row(axis * a, -a * simd_dot(axis, o) - b), row(axis, -simd_dot(axis, o))])
        }

        func uniforms(eye: SIMD3<Double>) -> Uniforms {
            func four(_ v: SIMD3<Double>, _ w: Double) -> SIMD4<Float> { SIMD4(Float(v.x), Float(v.y), Float(v.z), Float(w)) }
            return Uniforms(matrix: matrix(eye: eye), origin: four(origin - eye, 1), axis: four(axis, View.halfTan),
                            right: four(right, halfSpread + View.lensRadius), up: four(up, View.lensRadius),
                            range: SIMD4(Float(View.near), Float(View.far), Float(HeadlampShadows.mapSize), 0))
        }

        /// Whether a level square of the ground (its low corner and side, m) may stand in the lamps'
        /// reach.
        func reaches(x: Double, y: Double, size: Double) -> Bool {
            let dx = Swift.max(x - origin.x, origin.x - (x + size), 0), dy = Swift.max(y - origin.y, origin.y - (y + size), 0)
            return dx * dx + dy * dy < View.far * View.far
        }
    }

    /// BeamShadow in MSL.
    struct Uniforms {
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
    }

    static let mapSize = 1024
    /// Plants a (plant, variant, LOD) bucket holds: the beam lights well under a hectare.
    static let capacity = 512

    let map: MTLTexture
    private let depthState: MTLDepthStencilState
    private let terrain: MTLRenderPipelineState
    private let plants: MTLRenderPipelineState?
    private let grass: MTLRenderPipelineState
    private let scatter: MTLComputePipelineState?
    private let arguments: MTLComputePipelineState?
    private let counts: MTLBuffer
    private let instances: MTLBuffer
    private let drawArguments: MTLBuffer

    /// `plants`: whether there are scattered plants to cast shadows.
    init(device: MTLDevice, library: MTLLibrary, constants: MTLFunctionConstantValues, plants: Bool) throws {
        let mapDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: HeadlampShadows.mapSize,
                                                               height: HeadlampShadows.mapSize, mipmapped: false)
        mapDesc.usage = [.renderTarget, .shaderRead]
        mapDesc.storageMode = .private
        let depth = MTLDepthStencilDescriptor()
        depth.depthCompareFunction = .less
        depth.isDepthWriteEnabled = true
        let buckets = FloraRenderer.plantBuckets
        guard let map = device.makeTexture(descriptor: mapDesc), let depthState = device.makeDepthStencilState(descriptor: depth),
              let counts = device.makeBuffer(length: buckets * 4, options: .storageModePrivate),
              let instances = device.makeBuffer(length: buckets * HeadlampShadows.capacity * MemoryLayout<FloraRenderer.Instance>.stride,
                                                options: .storageModePrivate),
              let drawArguments = device.makeBuffer(length: buckets * 20, options: .storageModePrivate)
        else { throw RendererError.setup("headlamp shadow map") }
        map.label = "headlamp shadow map"
        (self.map, self.depthState, self.counts, self.instances, self.drawArguments) = (map, depthState, counts, instances, drawArguments)
        let desc = MTLRenderPipelineDescriptor()
        desc.depthAttachmentPixelFormat = .depth32Float
        desc.vertexFunction = try library.makeFunction(name: "terrainVertex", constantValues: constants)
        terrain = try device.makeRenderPipelineState(descriptor: desc)
        desc.vertexFunction = library.makeFunction(name: "coverVertex")
        grass = try device.makeRenderPipelineState(descriptor: desc)
        if plants {
            desc.vertexFunction = library.makeFunction(name: "floraVertex")
            desc.fragmentFunction = library.makeFunction(name: "floraCasterDepth")
            self.plants = try device.makeRenderPipelineState(descriptor: desc)
            guard let scatter = library.makeFunction(name: "floraBeamCasters"), let arguments = library.makeFunction(name: "floraCasterArguments")
            else { throw RendererError.setup("headlamp caster kernels") }
            self.scatter = try device.makeComputePipelineState(function: scatter)
            self.arguments = try device.makeComputePipelineState(function: arguments)
        } else {
            (self.plants, self.scatter, self.arguments) = (nil, nil, nil)
        }
    }

    /// Pushes surfaces edge-on to the lamps back a little, as leaf cards and the ground far ahead are.
    static func setBias(_ enc: MTLRenderCommandEncoder) { enc.setDepthBias(0, slopeScale: 1.5, clamp: 0.002) }

    /// Clears the map and draws into it: `ground` the terrain's nodes (its buffers bound but for
    /// the uniforms), then the grass (`cover`) and the plants found by `scatterPlants`.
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
        if let plants, let flora {
            enc.setRenderPipelineState(plants)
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
        enc.endEncoding()
    }

    /// Finds the plants standing in the beams.
    func scatterPlants(_ cmd: MTLCommandBuffer, view: View, eye: SIMD3<Double>, uniforms: TerrainRenderer.Uniforms, flora: FloraRenderer,
                       terrainParams: TerrainRenderer.TerrainParams, detail: TerrainDetail, pages: MTLBuffer, tiles: MTLTexture) {
        guard let scatter, let arguments, let blit = cmd.makeBlitCommandEncoder() else { return }
        blit.label = "headlamp casters clear"
        blit.fill(buffer: counts, range: 0..<counts.length, value: 0)
        blit.endEncoding()
        guard let enc = cmd.makeComputeCommandEncoder() else { return }
        enc.label = "headlamp casters"
        // The widest crowns stand some 10 m past the reach and still hang into it.
        let reach = Float(View.far) + 10
        let middle = SIMD2<Float>(Float(view.origin.x), Float(view.origin.y))
        func cells(_ size: Float) -> (first: SIMD2<Float>, side: Int) {
            let side = Int((2 * reach / size).rounded(.up)) + 2
            return ((middle / size).rounded(.down) - Float(side / 2), side)
        }
        let canopy = cells(Float(Communities.canopyCell)), shrubs = cells(Float(Communities.shrubCell))
        let sides = [canopy.side, shrubs.side], away = Float(simd_distance(view.origin, eye))
        var look: [SIMD4<Float>] = [SIMD4(canopy.first.x, canopy.first.y, shrubs.first.x, shrubs.first.y),
                                    SIMD4(Float(canopy.side), Float(shrubs.side), away + reach, 0)]
        var u = uniforms, p = flora.params(eye: eye, viewProjection: matrix_identity_float4x4), t = terrainParams, d = detail.params
        p[FloraRenderer.countsParam].z = Float(HeadlampShadows.capacity)
        var beam = view.uniforms(eye: eye)
        enc.setComputePipelineState(scatter)
        enc.setBytes(&u, length: MemoryLayout<TerrainRenderer.Uniforms>.stride, index: 0)
        enc.setBytes(&p, length: p.count * 16, index: 1)
        enc.setBytes(&t, length: MemoryLayout<TerrainRenderer.TerrainParams>.stride, index: 2)
        enc.setBytes(&d, length: MemoryLayout<TerrainDetail.Params>.stride, index: 3)
        enc.setBuffer(pages, offset: 0, index: 4)
        enc.setBuffer(counts, offset: 0, index: 5)
        enc.setBuffer(instances, offset: 0, index: 6)
        enc.setBytes(&look, length: look.count * 16, index: 8)
        enc.setBytes(&beam, length: MemoryLayout<Uniforms>.stride, index: 9)
        enc.setBuffer(flora.structures, offset: 0, index: StructureLookup.bufferIndex)
        enc.setTexture(tiles, index: 0)
        enc.setTexture(detail.texture, index: 1)
        enc.setTextures(flora.biomes, range: 2..<5)
        enc.setTexture(detail.rockMap, index: 7)
        for layer in 0..<2 {
            var l = UInt32(layer)
            enc.setBytes(&l, length: 4, index: 7)
            enc.dispatchThreads(MTLSize(width: sides[layer], height: sides[layer], depth: 1),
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
