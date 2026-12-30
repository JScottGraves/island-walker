#if canImport(MetalKit)
import Foundation
import Metal
import simd
import IslandCore
import Flora

/// The shadows the plants and the ground cast in the floodlight's light, which reaches 220 m
/// every way: five square maps round its heads (four sides and down; nothing stands over it),
/// holding the trees and shrubs (BeamPlants, at rest: no sway) and a sheet of the ground. The
/// lamp stays put, so they are kept from frame to frame and drawn again, one a frame, only when
/// the terrain tiles under them change. One more small map, drawn each frame, holds the grass the
/// camera sees near it. The lamps' shadow pass looks them up (FloodlightShaders: floodLight); the
/// buildings, props and the walker are traced there as for any lamp.
final class FloodlightShadows {
    static let mapSize = 2048, grassMapSize = 2048
    /// The grass map covers this far (m) round a point this far ahead of the camera: a texel is
    /// about a blade's width.
    static let grassRadius = 14.0, grassAhead = 10.0
    static let faceCount = 5
    /// Lamps dimmer than this (door lights) have no maps.
    static let least: Float = 10
    /// Shrubs further off than this (m) cast none: a texel or two of dim light.
    static let shrubReach = 110.0

    /// The grass's shadows fade out between these distances from the lamp (m): further off its
    /// light is dim, and looking them up costs as much as beside it.
    static let grassReach = (from: 50.0, to: 70.0)
    static func grassStrength(_ distance: Double) -> Double {
        Swift.min(Swift.max((grassReach.to - distance) / (grassReach.to - grassReach.from), 0), 1)
    }

    /// FloodShadow in MSL.
    struct Uniforms {
        var faces = (BeamUniforms(), BeamUniforms(), BeamUniforms(), BeamUniforms(), BeamUniforms())
        var grass = BeamUniforms()
    }

    /// The floodlight's heads among `lamps`: the first bright enough outdoor lamp and those within
    /// 3 m of it, which share the maps.
    static func heads(_ lamps: [(index: Int, lamp: Floodlights.Lamp)]) -> [(index: Int, lamp: Floodlights.Lamp)] {
        let bright = lamps.filter { !$0.lamp.indoor && !$0.lamp.headlamp && $0.lamp.intensity >= least }
        guard let first = bright.first else { return [] }
        return bright.filter { simd_distance($0.lamp.position, first.lamp.position) < 3 }
    }

    /// The five views: east, north, west, south, down, each a little over a right angle wide so
    /// they overlap (floodLight picks one by the longest axis).
    static func views(_ heads: [Floodlights.Lamp]) -> [BeamView] {
        guard !heads.isEmpty else { return [] }
        let origin = heads.map { SIMD3<Double>($0.position) }.reduce(.zero, +) / Double(heads.count)
        let spread = heads.map { simd_distance(SIMD3<Double>($0.position), origin) }.max() ?? 0
        let axes: [SIMD3<Double>] = [SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(-1, 0, 0), SIMD3(0, -1, 0), SIMD3(0, 0, -1)]
        return axes.map { axis in
            var v = BeamView(origin: origin, axis: axis, right: axis.z == 0 ? simd_cross(axis, SIMD3(0, 0, 1)) : SIMD3(1, 0, 0),
                             halfSpread: spread)
            v.far = Double(heads.map(\.reach).max() ?? 0) + 1
            v.halfTan = 1.06
            settle(&v)
            return v
        }
    }

    /// What all of a floodlight's views share.
    private static func settle(_ v: inout BeamView) {
        v.near = 0.5
        v.lensRadius = 0.15
        v.nearest = 25
        // Past the sway the maps leave out, and past a far tree's own crown.
        v.treeOffset = 0.5
        v.impostorOffset = 4
    }

    /// The view over the grass: from the heads, over `radius` metres round `centre`.
    static func grassView(_ face: BeamView, centre: SIMD3<Double>, radius: Double) -> BeamView {
        let l = centre - face.origin, d = Swift.max(simd_length(l), 1), axis = simd_length(l) > 1e-3 ? simd_normalize(l) : SIMD3(0, 0, -1)
        let side = simd_cross(axis, abs(axis.z) < 0.99 ? SIMD3(0, 0, 1) : SIMD3(0, 1, 0))
        var v = BeamView(origin: face.origin, axis: axis, right: simd_normalize(side), halfSpread: face.halfSpread)
        v.far = face.far
        v.halfTan = Swift.min(radius / d, 1.2)
        settle(&v)
        v.treeOffset = 0.15
        return v
    }

    /// Which faces to draw this frame: none while nothing under them has changed.
    struct Schedule {
        /// Per face, the terrain's change count it was drawn at (nil: not drawn) and the frame.
        private(set) var drawn = [(stamp: Int, frame: Int)?](repeating: nil, count: faceCount)
        /// Frames between two drawings of a face, so tiles streaming in don't redraw it each time.
        static let rest = 60

        /// `all`: every one that is due, not just one.
        mutating func next(stamp: Int, frame: Int, all: Bool) -> [Int] {
            let due = drawn.indices.filter { k in
                guard let d = drawn[k] else { return true }
                return d.stamp != stamp && (all || frame - d.frame >= Self.rest)
            }.sorted { (drawn[$0]?.frame ?? -1, $0) < (drawn[$1]?.frame ?? -1, $1) }
            let now = all ? due : Array(due.prefix(1))
            for k in now { drawn[k] = (stamp, frame) }
            return now
        }
    }

    /// A sheet of the ground round a lamp for the maps, a little under the real one: so its own
    /// coarseness shades nothing, and only banks and hills do.
    struct Ground {
        var points: [SIMD3<Float>] = []
        var indices: [UInt32] = []
        static let step = 2.0
        /// How far under the ground (m), beside the lamp and more with the distance.
        static func drop(_ distance: Double) -> Double { 0.4 + 0.004 * distance }

        init(round origin: SIMD3<Double>, reach: Double, height: (Double, Double) -> Double) {
            let n = Int((reach / Self.step).rounded(.up)), side = 2 * n + 1
            points.reserveCapacity(side * side)
            for j in -n...n {
                for i in -n...n {
                    let dx = Double(i) * Self.step, dy = Double(j) * Self.step
                    let z = height(origin.x + dx, origin.y + dy) - Self.drop((dx * dx + dy * dy).squareRoot())
                    points.append(SIMD3(Float(dx), Float(dy), Float(z - origin.z)))
                }
            }
            indices.reserveCapacity(4 * n * n * 6)
            for j in 0..<(side - 1) {
                for i in 0..<(side - 1) {
                    let a = UInt32(j * side + i), b = a + 1, c = a + UInt32(side), d = c + 1
                    indices += [a, b, c, c, b, d]
                }
            }
        }
    }

    let maps: MTLTexture, grassMap: MTLTexture
    private let device: MTLDevice
    private let depthState: MTLDepthStencilState
    private let ground: MTLRenderPipelineState
    private let grass: MTLRenderPipelineState
    private let plants: BeamPlants?
    private var sheet: (vertices: MTLBuffer, indices: MTLBuffer, count: Int)?
    /// The faces as drawn (their lamp), and which are.
    private(set) var faces: [BeamView] = []
    private var schedule = Schedule()
    private var frame = 0

    static func texture(_ device: MTLDevice, _ size: Int, _ layers: Int, _ name: String) throws -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: size, height: size, mipmapped: false)
        if layers > 1 { d.textureType = .type2DArray; d.arrayLength = layers }
        d.usage = [.renderTarget, .shaderRead]
        d.storageMode = .private
        guard let t = device.makeTexture(descriptor: d) else { throw RendererError.setup(name) }
        t.label = name
        return t
    }

    init(device: MTLDevice, library: MTLLibrary, plants: Bool) throws {
        self.device = device
        maps = try Self.texture(device, Self.mapSize, Self.faceCount, "floodlight shadow maps")
        grassMap = try Self.texture(device, Self.grassMapSize, 1, "floodlight grass shadow map")
        let depth = MTLDepthStencilDescriptor()
        depth.depthCompareFunction = .less
        depth.isDepthWriteEnabled = true
        guard let depthState = device.makeDepthStencilState(descriptor: depth) else { throw RendererError.setup("floodlight shadow maps") }
        self.depthState = depthState
        let desc = MTLRenderPipelineDescriptor()
        desc.depthAttachmentPixelFormat = .depth32Float
        desc.vertexFunction = library.makeFunction(name: "beamGroundVertex")
        ground = try device.makeRenderPipelineState(descriptor: desc)
        desc.vertexFunction = library.makeFunction(name: "coverVertex")
        grass = try device.makeRenderPipelineState(descriptor: desc)
        self.plants = plants ? try BeamPlants(device: device, library: library, capacity: 2048) : nil
    }

    private func pass(_ cmd: MTLCommandBuffer, _ map: MTLTexture, slice: Int, _ label: String) -> MTLRenderCommandEncoder? {
        let pass = MTLRenderPassDescriptor()
        pass.depthAttachment.texture = map
        pass.depthAttachment.slice = slice
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth = 1
        pass.depthAttachment.storeAction = .store
        guard let enc = cmd.makeRenderCommandEncoder(descriptor: pass) else { return nil }
        enc.label = label
        enc.setDepthStencilState(depthState)
        enc.setCullMode(.none)
        HeadlampShadows.setBias(enc)
        return enc
    }

    /// Draws the faces that need it round the `heads`. `stamp`: the terrain's change count there;
    /// `height`: the ground's (m).
    func update(_ cmd: MTLCommandBuffer, heads: [Floodlights.Lamp], stamp: Int, all: Bool, uniforms: TerrainRenderer.Uniforms,
                flora: FloraRenderer?, terrainParams: TerrainRenderer.TerrainParams, detail: TerrainDetail, pages: MTLBuffer,
                tiles: MTLTexture, height: (Double, Double) -> Double) {
        let views = Self.views(heads)
        guard let origin = views.first?.origin else { return }
        frame += 1
        if faces != views {
            faces = views
            schedule = Schedule()
            let g = Ground(round: origin, reach: views[0].far, height: height)
            sheet = device.makeBuffer(bytes: g.points.flatMap { [$0.x, $0.y, $0.z] }, length: g.points.count * 12).flatMap { v in
                device.makeBuffer(bytes: g.indices, length: g.indices.count * 4).map { (v, $0, g.indices.count) }
            }
        }
        for k in schedule.next(stamp: stamp, frame: frame, all: all) {
            // As seen from the lamp, in still air.
            var u = uniforms
            u.cameraPosition = SIMD3<Float>(origin)
            u.viewProjection = views[k].matrix(eye: SIMD3<Double>(u.cameraPosition))
            u.cloudWind = .zero
            u.cloudLayer.z = 0
            if let flora {
                plants?.scatter(cmd, view: views[k], mapSize: Self.mapSize, shrubReach: Self.shrubReach, eye: SIMD3<Double>(u.cameraPosition),
                                uniforms: u, flora: flora, terrainParams: terrainParams, detail: detail, pages: pages, tiles: tiles)
            }
            guard let enc = pass(cmd, maps, slice: k, "floodlight shadow map") else { return }
            if let sheet {
                var m = views[k].matrix(eye: origin)
                enc.setRenderPipelineState(ground)
                enc.setVertexBytes(&m, length: 64, index: 0)
                enc.setVertexBuffer(sheet.vertices, offset: 0, index: 1)
                enc.drawIndexedPrimitives(type: .triangle, indexCount: sheet.count, indexType: .uint32, indexBuffer: sheet.indices, indexBufferOffset: 0)
            }
            if let plants, let flora {
                enc.setVertexBytes(&u, length: MemoryLayout<TerrainRenderer.Uniforms>.stride, index: 1)
                plants.draw(enc, flora: flora)
            }
            enc.endEncoding()
        }
    }

    /// Draws the grass near the camera as the floodlight sees it, round `centre`; nil too far
    /// from it.
    func drawGrass(_ cmd: MTLCommandBuffer, centre: SIMD3<Double>, eye: SIMD3<Double>, uniforms: TerrainRenderer.Uniforms,
                   cover: GroundCoverRenderer) -> BeamUniforms? {
        guard let face = faces.first else { return nil }
        let strength = Self.grassStrength(simd_distance(centre, face.origin))
        guard strength > 0 else { return nil }
        let view = Self.grassView(face, centre: centre, radius: Self.grassRadius)
        guard let enc = pass(cmd, grassMap, slice: 0, "floodlight grass shadow map") else { return nil }
        var u = uniforms
        u.viewProjection = view.matrix(eye: eye)
        enc.setVertexBytes(&u, length: MemoryLayout<TerrainRenderer.Uniforms>.stride, index: 1)
        enc.setRenderPipelineState(grass)
        cover.draw(enc)
        enc.endEncoding()
        var out = view.uniforms(eye: eye, mapSize: Self.grassMapSize)
        out.offsets.w = Float(strength)
        return out
    }

    /// The faces drawn so far for the shaders (those not yet drawn cast no shadow).
    func uniforms(eye: SIMD3<Double>) -> Uniforms {
        guard faces.count == Self.faceCount else { return Uniforms() }
        let f = faces.indices.map { k in schedule.drawn[k] == nil ? BeamUniforms() : faces[k].uniforms(eye: eye, mapSize: Self.mapSize) }
        return Uniforms(faces: (f[0], f[1], f[2], f[3], f[4]))
    }
}
#endif
