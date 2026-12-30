import Metal
import XCTest
import simd
@testable import Engine
import IslandCore

/// The lamps' three GPU passes (FloodlightShaders: lampTiles, lampSample, lampDenoise) run on a
/// flat wall whose answer is known: the light grid lists the lamps it should, and the denoised
/// share of the light the shadows let through settles on the truth, evenly over the screen.
final class LampPassTests: XCTestCase {
    static let probeSource = """
    // The true share of the light at each pixel: `seen` has a bit per lamp that nothing hides.
    kernel void lampTruthProbe(constant Uniforms &u [[buffer(0)]], const device LampData *lamps [[buffer(1)]],
                               constant uint &seen [[buffer(2)]], device float *out [[buffer(3)]],
                               texture2d<uint, access::read> surface [[texture(0)]],
                               depth2d<float, access::read> depth [[texture(1)]],
                               uint2 g [[thread_position_in_grid]]) {
        SunSurface s = sunSurface(surface, depth, g);
        float3 whole = float3(0.0), through = float3(0.0);
        for (uint k = 0u; k < uint(u.lampLight.w); k++) {
            float3 toLamp;
            float dist;
            float3 f = lampWeight(lamps[k], s, toLamp, dist);
            whole += f;
            if (((seen >> k) & 1u) != 0u) through += f;
        }
        out[g.y * surface.get_width() + g.x] = through.g / whole.g;
    }

    // The random numbers a 2×2 block's traced pixel gets this frame: one for picking a lamp, two
    // for the bulb's disc.
    kernel void lampRandomProbe(constant Uniforms &u [[buffer(0)]], device float4 *out [[buffer(1)]],
                                uint2 gid [[thread_position_in_grid]]) {
        uint2 g = gid * 2u + lampBlockPixel(u);
        out[gid.y * 32u + gid.x] = float4(lampRandom(u, g, 3u), lampRandom2(u, g, 7u), 0.0);
    }

    // A level plate (centre, half side) seen from the headlamps.
    vertex float4 beamPlateVertex(uint k [[vertex_id]], constant float4x4 &m [[buffer(0)]], constant float4 &plate [[buffer(1)]]) {
        float2 corner = float2(k == 1u || k == 2u || k == 4u ? 1.0 : -1.0, k >= 2u && k != 3u ? 1.0 : -1.0);
        return m * float4(plate.xyz + float3(corner * plate.w, 0.0), 1.0);
    }

    kernel void beamHoldsProbe(constant BeamShadow &b [[buffer(0)]], const device float4 *balls [[buffer(1)]],
                               device uint *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
        out[i] = beamHolds(b, balls[i].xyz, balls[i].w) ? 1u : 0u;
    }

    kernel void lampPackSurface(const device packed_float3 *points [[buffer(0)]],
                                texture2d<uint, access::write> surface [[texture(0)]],
                                uint2 g [[thread_position_in_grid]]) {
        float3 p = float3(points[g.y * surface.get_width() + g.x]);
        surface.write(uint4(as_type<uint>(p.x), as_type<uint>(p.y), as_type<uint>(p.z),
                            pack_float_to_snorm2x16(octEncode(float3(0.0, 0.0, 1.0))) & ~(kTreeSurface | kImpostorSurface)), g);
    }
    """

    /// The passes on a wall of `width` × `height` pixels in the plane z = 0, facing up.
    final class Bench {
        let device: MTLDevice, queue: MTLCommandQueue, library: MTLLibrary
        let width: Int, height: Int, pixel: Float
        let surface: MTLTexture, depth: MTLTexture, raw: MTLTexture, out: MTLTexture, history: [MTLTexture]
        let tiles: MTLBuffer, volumes: MTLBuffer
        let tilesPipeline: MTLComputePipelineState, samplePipeline: MTLComputePipelineState, denoisePipeline: MTLComputePipelineState
        let walkerBody: WalkerShadowCaster
        /// The headlamps' shadow map, off until `beam(_:plates:)` draws it.
        let beamMap: MTLTexture
        var beam = HeadlampShadows.Uniforms()
        /// The floodlight's maps, off until `flood(_:plates:)` draws them; its grass map is empty.
        let floodMaps: MTLTexture, grassMap: MTLTexture
        var flood = FloodlightShadows.Uniforms()
        static let eye = SIMD3<Double>(0, 0, 5)
        var accel: MTLAccelerationStructure!
        var tilesAcross: Int { (width + 15) / 16 }

        init(width: Int = 128, height: Int = 64, pixel: Float = 0.01) throws {
            guard let device = MTLCreateSystemDefaultDevice(), device.supportsRaytracing else { throw XCTSkip("no ray tracing") }
            self.device = device
            self.width = width; self.height = height; self.pixel = pixel
            queue = try XCTUnwrap(device.makeCommandQueue())
            library = try LampPassTests.library.get()
            let constants = MTLFunctionConstantValues()
            var yes = true
            for k in 0..<3 { constants.setConstantValue(&yes, type: .bool, index: k) }
            let library = self.library
            func pipeline(_ name: String) throws -> MTLComputePipelineState {
                try device.makeComputePipelineState(function: library.makeFunction(name: name, constantValues: constants))
            }
            tilesPipeline = try pipeline("lampTiles")
            samplePipeline = try pipeline("lampSample")
            denoisePipeline = try pipeline("lampDenoise")
            func texture(_ format: MTLPixelFormat, _ w: Int, _ h: Int, _ usage: MTLTextureUsage = [.shaderRead, .shaderWrite]) throws -> MTLTexture {
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
                d.usage = usage
                d.storageMode = format == .depth32Float ? .private : .shared
                return try XCTUnwrap(device.makeTexture(descriptor: d))
            }
            surface = try texture(.rgba32Uint, width, height)
            depth = try texture(.depth32Float, width, height, [.shaderRead, .renderTarget])
            raw = try texture(.rgba32Uint, (width + 1) / 2, (height + 1) / 2)
            out = try texture(.rgba16Float, width, height)
            history = [try texture(.rgba16Float, width, height), try texture(.rgba16Float, width, height)]
            tiles = try XCTUnwrap(device.makeBuffer(length: Floodlights.tiles(width: width, height: height).bytes, options: .storageModeShared))
            volumes = try XCTUnwrap(device.makeBuffer(length: 64, options: .storageModeShared))
            beamMap = try texture(.depth32Float, HeadlampShadows.mapSize, HeadlampShadows.mapSize, [.shaderRead, .renderTarget])
            let faces = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: FloodlightShadows.mapSize,
                                                                 height: FloodlightShadows.mapSize, mipmapped: false)
            faces.textureType = .type2DArray
            faces.arrayLength = FloodlightShadows.faceCount
            faces.usage = [.shaderRead, .renderTarget]
            faces.storageMode = .private
            floodMaps = try XCTUnwrap(device.makeTexture(descriptor: faces))
            grassMap = try texture(.depth32Float, FloodlightShadows.grassMapSize, FloodlightShadows.grassMapSize, [.shaderRead, .renderTarget])
            walkerBody = try WalkerShadowCaster(device: device, queue: queue, library: library)
            // Every pixel at the same depth, short of the sky's.
            let pass = MTLRenderPassDescriptor()
            pass.depthAttachment.texture = depth
            pass.depthAttachment.loadAction = .clear
            pass.depthAttachment.storeAction = .store
            pass.depthAttachment.clearDepth = 0.9
            var points: [Float] = []
            for j in 0..<height { for i in 0..<width { points += [(Float(i) + 0.5) * pixel, (Float(j) + 0.5) * pixel, 0] } }
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            try XCTUnwrap(cmd.makeRenderCommandEncoder(descriptor: pass)).endEncoding()
            // No walker: its bounds are empty, but the kernels still want its structure built.
            walkerBody.update(cmd, pose: nil)
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            enc.setComputePipelineState(try pipeline("lampPackSurface"))
            enc.setBuffer(device.makeBuffer(bytes: points, length: points.count * 4), offset: 0, index: 0)
            enc.setTexture(surface, index: 0)
            dispatch(enc, width, height)
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            // A plate far below the wall, until a test puts something in the way.
            try block([(SIMD3(0, 0, -100), 0.1)])
        }

        private func dispatch(_ enc: MTLComputeCommandEncoder, _ w: Int, _ h: Int) {
            enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        }

        /// Level square plates (centre, half side) as the buildings the rays meet.
        func block(_ plates: [(centre: SIMD3<Float>, half: Float)]) throws {
            var v: [Float] = [], t: [UInt32] = []
            for p in plates {
                let b = UInt32(v.count / 3), c = p.centre, h = p.half
                v += [c.x - h, c.y - h, c.z, c.x + h, c.y - h, c.z, c.x + h, c.y + h, c.z, c.x - h, c.y + h, c.z]
                t += [b, b + 1, b + 2, b, b + 2, b + 3]
            }
            accel = try TerrainRenderer.buildAccelerationStructure(
                device: device, queue: queue, vertices: try XCTUnwrap(device.makeBuffer(bytes: v, length: v.count * 4)), stride: 12,
                indices: try XCTUnwrap(device.makeBuffer(bytes: t, length: t.count * 4)), triangles: t.count / 3)
        }

        /// Draws level plates into the headlamps' shadow map, as HeadlampShadows does the plants
        /// and the ground.
        func beam(_ view: HeadlampShadows.View, plates: [(centre: SIMD3<Float>, half: Float)]) throws {
            beam = view.uniforms(eye: Bench.eye)
            try draw(view, into: beamMap, slice: 0, plates: plates)
        }

        /// The same for the floodlight's five maps.
        func flood(_ heads: [Floodlights.Lamp], plates: [(centre: SIMD3<Float>, half: Float)]) throws {
            let v = FloodlightShadows.views(heads), f = v.map { $0.uniforms(eye: Bench.eye, mapSize: FloodlightShadows.mapSize) }
            flood.faces = (f[0], f[1], f[2], f[3], f[4])
            for k in v.indices { try draw(v[k], into: floodMaps, slice: k, plates: plates) }
        }

        /// And for its grass.
        func floodGrass(_ view: BeamView, plates: [(centre: SIMD3<Float>, half: Float)]) throws {
            flood.grass = view.uniforms(eye: Bench.eye, mapSize: FloodlightShadows.grassMapSize)
            flood.grass.offsets.w = 1
            try draw(view, into: grassMap, slice: 0, plates: plates)
        }

        private func draw(_ view: BeamView, into map: MTLTexture, slice: Int, plates: [(centre: SIMD3<Float>, half: Float)]) throws {
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = library.makeFunction(name: "beamPlateVertex")
            desc.depthAttachmentPixelFormat = .depth32Float
            let less = MTLDepthStencilDescriptor()
            less.depthCompareFunction = .less
            less.isDepthWriteEnabled = true
            let pass = MTLRenderPassDescriptor()
            pass.depthAttachment.texture = map
            pass.depthAttachment.slice = slice
            pass.depthAttachment.loadAction = .clear
            pass.depthAttachment.clearDepth = 1
            pass.depthAttachment.storeAction = .store
            let cmd = try XCTUnwrap(queue.makeCommandBuffer()), enc = try XCTUnwrap(cmd.makeRenderCommandEncoder(descriptor: pass))
            enc.setRenderPipelineState(try device.makeRenderPipelineState(descriptor: desc))
            enc.setDepthStencilState(device.makeDepthStencilState(descriptor: less))
            HeadlampShadows.setBias(enc)
            var m = view.matrix(eye: Bench.eye)
            enc.setVertexBytes(&m, length: 64, index: 0)
            for p in plates {
                var plate = SIMD4<Float>(p.centre - SIMD3<Float>(Bench.eye), p.half)
                enc.setVertexBytes(&plate, length: 16, index: 1)
                enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6)
            }
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
        }

        func uniforms(frame: Int, lamps: Int) -> TerrainRenderer.Uniforms {
            let size = MemoryLayout<TerrainRenderer.Uniforms>.stride
            let zeroed = UnsafeMutableRawPointer.allocate(byteCount: size, alignment: 16)
            defer { zeroed.deallocate() }
            zeroed.initializeMemory(as: UInt8.self, repeating: 0, count: size)
            var u = zeroed.load(as: TerrainRenderer.Uniforms.self)
            // Looking straight down at the wall, a pixel of it to a pixel of the screen.
            u.cameraPosition = SIMD3(0, 0, 5)
            u.previousCamera = SIMD4(0, 0, 5, 0)
            let w = Float(width) * pixel, h = Float(height) * pixel
            u.previousViewProjection = simd_float4x4(columns: (SIMD4(2 / w, 0, 0, 0), SIMD4(0, -2 / h, 0, 0), SIMD4(0, 0, 0, 0), SIMD4(-1, 1, 0, 1)))
            u.frame = SIMD4(Float(width), Float(height), Float(frame), frame > 0 ? 1 : 0)
            u.jitter = SIMD4(0, 0, 1, 1)
            u.lampLight.w = Float(lamps)
            return u
        }

        /// Runs `frames` frames from a fresh history; `each` sees every frame's textures.
        func run(_ lamps: [Floodlights.GPULamp], frames: Int, each: (Int) -> Void = { _ in }) throws {
            let buffer = try XCTUnwrap(device.makeBuffer(bytes: lamps, length: lamps.count * MemoryLayout<Floodlights.GPULamp>.stride))
            for f in 0..<frames {
                var u = uniforms(frame: f, lamps: lamps.count)
                let cmd = try XCTUnwrap(queue.makeCommandBuffer()), enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
                enc.setBytes(&u, length: MemoryLayout<TerrainRenderer.Uniforms>.stride, index: 0)
                enc.setBuffer(buffer, offset: 0, index: 1)
                enc.setBuffer(tiles, offset: 0, index: 2)
                enc.setBuffer(volumes, offset: 0, index: 3)
                enc.setBuffer(volumes, offset: 0, index: 6)
                enc.setComputePipelineState(tilesPipeline)
                enc.setTextures([surface, depth], range: 0..<2)
                enc.dispatchThreadgroups(MTLSize(width: tilesAcross, height: (height + 15) / 16, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
                enc.setComputePipelineState(samplePipeline)
                enc.setTexture(raw, index: 2)
                enc.setTexture(beamMap, index: 3)
                enc.setBytes(&beam, length: MemoryLayout<HeadlampShadows.Uniforms>.stride, index: 9)
                enc.setTextures([floodMaps, grassMap], range: 4..<6)
                enc.setBytes(&flood, length: MemoryLayout<FloodlightShadows.Uniforms>.stride, index: 10)
                enc.setAccelerationStructure(accel, bufferIndex: 4)
                var origin = SIMD4<Float>.zero
                enc.setBytes(&origin, length: 12, index: 5)
                walkerBody.bind(enc, raysIndex: 7, accelIndex: 8)
                dispatch(enc, raw.width, raw.height)
                enc.setComputePipelineState(denoisePipeline)
                enc.setTextures([raw, surface, depth, history[f & 1], history[1 - (f & 1)], out], range: 0..<6)
                dispatch(enc, width, height)
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                each(f)
            }
        }

        /// A tile's words: its count, then its lamps.
        func tile(_ x: Int, _ y: Int) -> [UInt32] {
            let p = tiles.contents().bindMemory(to: UInt32.self, capacity: tiles.length / 4)
            return Array(UnsafeBufferPointer(start: p + (y * tilesAcross + x) * 16, count: 16))
        }

        /// The denoised share (green) at every pixel.
        func share() -> [Float] {
            var half = [Float16](repeating: 0, count: width * height * 4)
            out.getBytes(&half, bytesPerRow: width * 8, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
            return (0..<width * height).map { Float(half[$0 * 4 + 1]) }
        }

        /// This frame's sampled share (green), one a 2×2 block.
        func sampled() -> [Float] {
            var words = [UInt32](repeating: 0, count: raw.width * raw.height * 4)
            raw.getBytes(&words, bytesPerRow: raw.width * 16, from: MTLRegionMake2D(0, 0, raw.width, raw.height), mipmapLevel: 0)
            return (0..<raw.width * raw.height).map { Float(Float16(bitPattern: UInt16(words[$0 * 4] >> 16))) }
        }

        /// What `share` should be, `seen` holding a bit per lamp nothing hides.
        func truth(_ lamps: [Floodlights.GPULamp], seen: UInt32) throws -> [Float] {
            var u = uniforms(frame: 0, lamps: lamps.count), seen = seen
            let result = try XCTUnwrap(device.makeBuffer(length: width * height * 4, options: .storageModeShared))
            let cmd = try XCTUnwrap(queue.makeCommandBuffer()), enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            enc.setComputePipelineState(try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "lampTruthProbe"))))
            enc.setBytes(&u, length: MemoryLayout<TerrainRenderer.Uniforms>.stride, index: 0)
            enc.setBytes(lamps, length: lamps.count * MemoryLayout<Floodlights.GPULamp>.stride, index: 1)
            enc.setBytes(&seen, length: 4, index: 2)
            enc.setBuffer(result, offset: 0, index: 3)
            enc.setTextures([surface, depth], range: 0..<2)
            dispatch(enc, width, height)
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            return Array(UnsafeBufferPointer(start: result.contents().bindMemory(to: Float.self, capacity: width * height), count: width * height))
        }
    }

    static let library = Result { () throws -> MTLLibrary in
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        return try device.makeLibrary(source: terrainShaderSource + floraShaderSource + groundCoverShaderSource
                                          + oceanShaderSource + surfLipShaderSource + buildingShaderSource
                                          + floodlightShaderSource + probeSource, options: MTLCompileOptions())
    }

    func bulb(_ x: Float, _ y: Float, _ z: Float, intensity: Float = 4) -> Floodlights.GPULamp {
        Floodlights.GPULamp(Floodlights.Lamp(position: SIMD3(x, y, z), direction: SIMD3(0, 0, -1), cosInner: 0.2, cosOuter: 0,
                                             type: .incandescent, intensity: intensity, indoor: true), colour: .one)
    }

    func headlamp(_ x: Float, _ y: Float, _ z: Float) -> Floodlights.GPULamp {
        Floodlights.GPULamp(Floodlights.Lamp(position: SIMD3(x, y, z), direction: SIMD3(0, 0, -1), cosInner: 0.5, cosOuter: 0.2,
                                             type: .led, intensity: 3, headlamp: true), colour: .one)
    }

    /// Every 2×2 block's first pixel, of a 128 × 64 picture.
    func blocks(_ picture: [Float]) -> [Float] {
        var out: [Float] = []
        for y in stride(from: 0, to: 64, by: 2) { for x in stride(from: 0, to: 128, by: 2) { out.append(picture[y * 128 + x]) } }
        return out
    }

    func rms(_ a: [Float], _ b: [Float], where keep: (Int) -> Bool = { _ in true }) -> Float {
        let k = a.indices.filter(keep)
        return (k.reduce(0) { $0 + (a[$1] - b[$1]) * (a[$1] - b[$1]) } / Float(k.count)).squareRoot()
    }

    /// The light grid's buffer has room for every tile, those cut off by the picture's edges too.
    func testTilesCoverThePicture() {
        XCTAssertEqual(Floodlights.maxVisibleLamps % 32, 0)
        XCTAssertEqual(Floodlights.tileLamps & (Floodlights.tileLamps + 1), 0, "masks the count")
        let t = Floodlights.tiles(width: 2560, height: 1441)
        XCTAssertEqual(t.across, 160)
        XCTAssertEqual(t.down, 91)
        XCTAssertEqual(t.bytes, 160 * 91 * 64)
    }

    /// Hundreds of lamps scattered round a wide wall: each tile lists just the lamps within reach
    /// of one of the pixels it tests, nearest (lowest index) first.
    func testTilesListTheLampsInReach() throws {
        let bench = try Bench(width: 256, height: 128, pixel: 0.25)
        var rng = SplitMix64(seed: 7)
        func random(_ lo: Float, _ hi: Float) -> Float { lo + (hi - lo) * Float(rng.next() % 10_000) / 10_000 }
        let lamps = (0..<Floodlights.maxVisibleLamps).map { _ in bulb(random(-20, 84), random(-20, 52), random(1, 12)) }
        try bench.run(lamps, frames: 1)
        var listed = 0
        for y in 0..<8 {
            for x in 0..<16 {
                let want = lamps.indices.filter { k in
                    let p = lamps[k].position
                    return (0..<64).contains { t in
                        let q = SIMD3((Float(x * 16 + (t % 8) * 2) + 0.5) * 0.25, (Float(y * 16 + (t / 8) * 2) + 0.5) * 0.25, 0)
                        return simd_distance(SIMD3(p.x, p.y, p.z), q) < lamps[k].extra.y
                    }
                }.prefix(15)
                let words = bench.tile(x, y), n = Int(words[0] & 15)
                XCTAssertEqual(words[1...].prefix(n).map(Int.init), Array(want), "tile \(x), \(y)")
                listed += n
            }
        }
        XCTAssertGreaterThan(listed, 128, "lamps to list")
    }

    /// Tiles with the same lamps say so in their first word (the denoiser blends across their
    /// edge), and tiles with others don't.
    func testTilesWithTheSameLampsShareAWord() throws {
        let bench = try Bench(width: 128, height: 64, pixel: 0.25)   // 32 × 16 m
        try bench.run([bulb(2, 8, 2), bulb(30, 8, 2)], frames: 1)
        let left = bench.tile(0, 1), next = bench.tile(1, 1), right = bench.tile(7, 1)
        XCTAssertEqual(left[0] & 15, 1)
        XCTAssertEqual(right[0] & 15, 1)
        XCTAssertEqual(left[1], 0)
        XCTAssertEqual(right[1], 1)
        XCTAssertEqual(left[0], next[0], "the same lamp")
        XCTAssertNotEqual(left[0], right[0], "one lamp each, but not the same one")
    }

    /// Five bulbs about as bright as each other, two hidden: one ray stands for four of them, the
    /// noisiest case there is. The denoised answer is close to the truth, and as close along the light grid's
    /// tile edges as inside the tiles (they once showed as a 16 px grid on the walls).
    func testDenoisedShareIsTrueAndShowsNoTiles() throws {
        let bench = try Bench()
        let lamps = [bulb(0.6, 0.32, 2.1), bulb(-0.4, 0.32, 2), bulb(1.7, 0.32, 2), bulb(0.6, -0.8, 2), bulb(0.6, 1.4, 2)]
        try bench.block([(SIMD3(1.7, 0.32, 1.9), 0.2), (SIMD3(0.6, 1.4, 1.9), 0.2)])
        let truth = try bench.truth(lamps, seen: 0b01011)
        var edge: Float = 0, inside: Float = 0, step: Float = 0, last: [Float] = []
        try bench.run(lamps, frames: 40) { f in
            let s = bench.share()
            if f >= 24 {
                func atEdge(_ k: Int) -> Bool { [0, 1, 14, 15].contains(k % 128 % 16) || [0, 1, 14, 15].contains(k / 128 % 16) }
                // Not the screen's own border, where neighbours run out.
                func inner(_ k: Int) -> Bool { (4..<124).contains(k % 128) && (4..<60).contains(k / 128) }
                edge += self.rms(s, truth) { inner($0) && atEdge($0) } / 16
                inside += self.rms(s, truth) { inner($0) && !atEdge($0) } / 16
                step += self.rms(s, last) / 16
            }
            last = s
        }
        print(String(format: "lamp share: rms error %.4f at tile edges, %.4f inside; %.4f from frame to frame", edge, inside, step))
        XCTAssertLessThan(inside, 0.025)
        XCTAssertLessThan(edge, 1.15 * inside)
        XCTAssertLessThan(step, 0.01)
    }

    /// One strong lamp and two dim ones, one of those hidden: every block's samples average to the
    /// truth over time, so nothing stays too bright or too dark.
    func testSamplesAverageToTheTruthInEveryBlock() throws {
        let bench = try Bench()
        let lamps = [bulb(0.6, 0.32, 2, intensity: 10), bulb(0.3, 0.32, 2.2, intensity: 1), bulb(0.9, 0.32, 2.2, intensity: 1)]
        try bench.block([(SIMD3(0.9, 0.32, 2.05), 0.15)])
        let truth = try bench.truth(lamps, seen: 0b011)
        var sum = [Float](repeating: 0, count: 64 * 32)
        try bench.run(lamps, frames: 128) { _ in for (k, v) in bench.sampled().enumerated() { sum[k] += v / 128 } }
        let want = blocks(truth), error = rms(sum, want)
        let bias: Float = (sum.reduce(0, +) - want.reduce(0, +)) / Float(sum.count)
        print(String(format: "lamp samples over 128 frames: rms error %.4f, bias %+.4f", error, bias))
        XCTAssertLessThan(error, 0.004)
        XCTAssertEqual(bias, 0, accuracy: 0.001)
    }

    /// The walker's two eyes stand so close that they share a shadow ray: with one hidden and the
    /// other not the share is still their light's, half of it here.
    func testHeadlampsShareTheirShadow() throws {
        let bench = try Bench()
        let lamps = [headlamp(0.55, 0.32, 2), headlamp(0.75, 0.32, 2)]
        let open = try bench.truth(lamps, seen: 0b11), half = try bench.truth(lamps, seen: 0b01)
        try bench.run(lamps, frames: 8)
        XCTAssertEqual(rms(bench.share(), open), 0, accuracy: 1e-3, "nothing in the way")
        try bench.block([(SIMD3(0.75, 0.32, 1.85), 0.08)])
        var sum = [Float](repeating: 0, count: 64 * 32), always = 0
        try bench.run(lamps, frames: 64) { _ in
            let s = bench.sampled()
            for (k, v) in s.enumerated() { sum[k] += v / 64 }
            always += s.filter { $0 > 0.01 && $0 < 0.99 }.count
        }
        let want = blocks(half)
        print(String(format: "headlamps, one hidden: rms error %.4f", rms(sum, want)))
        XCTAssertLessThan(rms(sum, want), 0.02)
        XCTAssertEqual(always, 0, "one ray for the pair: all of their light or none of it")
    }

    /// The walker's eyes at `at`, looking along `direction`.
    func eyes(_ at: SIMD3<Float>, _ direction: SIMD3<Float>) -> [Floodlights.Lamp] {
        let d = simd_normalize(direction), side = simd_normalize(simd_cross(d, abs(d.z) < 0.9 ? SIMD3(0, 0, 1) : SIMD3(0, 1, 0)))
        return [-0.05, 0.05].map { (x: Float) in
            Floodlights.Lamp(position: at + side * x, direction: d, cosInner: cos(10 * .pi / 180), cosOuter: cos(30 * .pi / 180),
                             type: .led, intensity: 3, headlamp: true)
        }
    }

    /// Something in the headlamps' shadow map shades what is behind it, and only that; the edge is
    /// soft by the two eyes' width.
    func testTheBeamMapCastsShadows() throws {
        let bench = try Bench(pixel: 0.02)   // 2.56 × 1.28 m
        let lamps = eyes(SIMD3(1.28, 0.64, 2.5), SIMD3(0, 0, -1)), gpu = lamps.map { Floodlights.GPULamp($0, colour: .one) }
        // Twice as big on the wall as in the air: half a side of 0.4 m, ± 0.065 m of soft edge.
        try bench.beam(XCTUnwrap(HeadlampShadows.View(lamps)), plates: [(SIMD3(1.28, 0.64, 1.25), 0.2)])
        try bench.run(gpu, frames: 24)
        let s = bench.share()
        var shaded: Float = 0, lit: Float = 1, soft = 0
        for y in 4..<60 { for x in 4..<124 {
            let p = SIMD2((Float(x) + 0.5) * 0.02 - 1.28, (Float(y) + 0.5) * 0.02 - 0.64), away = Swift.max(abs(p.x), abs(p.y)), v = s[y * 128 + x]
            if away < 0.3 { shaded = Swift.max(shaded, v) }
            if away > 0.52 { lit = Swift.min(lit, v) }
            if v > 0.2 && v < 0.8 { soft += 1 }
        } }
        print("beam map: at most \(shaded) behind the plate, at least \(lit) beside it, \(soft) pixels between")
        XCTAssertLessThan(shaded, 0.04)
        XCTAssertGreaterThan(lit, 0.99)
        XCTAssertGreaterThan(soft, 60)
        // Not drawn: no shadow.
        bench.beam.origin.w = 0
        try bench.run(gpu, frames: 1)
        XCTAssertGreaterThan(bench.share().min()!, 0.99)
    }

    /// The ground is in the map too, and doesn't shade itself, however flat the beams graze it (the
    /// walker's eyes are 1.2 m up and light it for 35 m).
    func testTheGroundDoesNotShadeItself() throws {
        let bench = try Bench(pixel: 0.25)   // 32 × 16 m
        for down in [Float(0.05), 0.15, 0.4] {
            let lamps = eyes(SIMD3(-1, 8, 1.2), SIMD3(1, 0, -down)), gpu = lamps.map { Floodlights.GPULamp($0, colour: .one) }
            try bench.beam(XCTUnwrap(HeadlampShadows.View(lamps)), plates: [(SIMD3(0, 0, 0), 60)])
            try bench.run(gpu, frames: 8)
            let dark = zip(bench.share(), try bench.truth(gpu, seen: 0b11)).filter { $1.isFinite && $0 < 0.98 }.count
            XCTAssertEqual(dark, 0, "pixels of open ground in shadow, looking \(down) down")
        }
    }

    /// A bank half a metre high hides the ground behind it from the eyes, and none before it.
    func testABankHidesTheGroundBehindIt() throws {
        let bench = try Bench(pixel: 0.25)
        let lamps = eyes(SIMD3(-1, 8, 1.2), SIMD3(1, 0, -0.1)), gpu = lamps.map { Floodlights.GPULamp($0, colour: .one) }
        // A shelf from 9 to 11 m along, 0.5 m up: its far edge's shadow ends 12 / 0.7 × 1.2 m out.
        try bench.beam(XCTUnwrap(HeadlampShadows.View(lamps)), plates: [(SIMD3(0, 0, 0), 60), (SIMD3(10, 8, 0.5), 1)])
        try bench.run(gpu, frames: 24)
        let s = bench.share(), row = 32
        func at(_ x: Float) -> Float { s[row * 128 + Int(x / 0.25)] }
        XCTAssertGreaterThan(at(7), 0.98)
        XCTAssertGreaterThan(at(14), 0.98, "light passing under the shelf")
        XCTAssertLessThan(at(17.8), 0.05)
        XCTAssertGreaterThan(at(23), 0.98)
    }

    /// A floodlight's two heads, 0.6 m apart, `up` metres over the wall's middle.
    func heads(_ at: SIMD3<Float>) -> [Floodlights.Lamp] {
        [-0.3, 0.3].map { (x: Float) in
            Floodlights.Lamp(position: at + SIMD3(x, 0, 0), direction: SIMD3(0, 0, -1), cosInner: cos(40 * .pi / 180),
                             cosOuter: cos(80 * .pi / 180), type: .sodium(.highPressure), intensity: 40)
        }
    }

    /// Something in the floodlight's maps shades what is behind it, across the seam where one map
    /// gives way to the next, and nothing else; lamps without maps shine on.
    func testTheFloodlightMapsCastShadows() throws {
        let bench = try Bench(pixel: 0.4)   // 51 × 26 m
        // Over the wall's left end, so the seam between down and east runs across it 10 m along.
        let lamps = heads(SIMD3(5, 13, 10)), mapped = lamps.map { Floodlights.GPULamp($0, colour: .one, mapped: true) }
        // Open ground 0.4 m down, as FloodlightShadows.Ground is: no shadow anywhere.
        let sheet = (centre: SIMD3<Float>(0, 0, -0.4), half: Float(200))
        try bench.flood(lamps, plates: [sheet])
        try bench.run(mapped, frames: 8)
        XCTAssertGreaterThan(bench.share().min()!, 0.98, "open ground in shadow")
        // A shelf 5 m up, from 4 to 8 m along: twice as far on the ground, 8 to 16 m from the pole.
        try bench.flood(lamps, plates: [sheet, (SIMD3(11, 13, 5), 2)])
        try bench.run(mapped, frames: 24)
        let s = bench.share(), row = 32
        func at(_ x: Float) -> Float { s[row * 128 + Int((x + 5) / 0.4)] }
        for x: Float in [9.5, 10, 10.5, 12, 14] { XCTAssertLessThan(at(x), 0.05, "\(x) m") }
        for x: Float in [1, 6, 18, 30] { XCTAssertGreaterThan(at(x), 0.98, "\(x) m") }
        XCTAssertGreaterThan(s[4 * 128 + Int(17 / 0.4)], 0.98, "beside the shadow")
        // A lamp without maps.
        try bench.run(lamps.map { Floodlights.GPULamp($0, colour: .one) }, frames: 1)
        XCTAssertGreaterThan(bench.share().min()!, 0.99)
    }

    /// The grass map shades too, where it reaches.
    func testTheFloodlightGrassMapCastsShadows() throws {
        let bench = try Bench(pixel: 0.1)
        let lamps = heads(SIMD3(-20, 3.2, 9)), mapped = lamps.map { Floodlights.GPULamp($0, colour: .one, mapped: true) }
        try bench.flood(lamps, plates: [(SIMD3(0, 0, -0.4), 200)])
        let view = FloodlightShadows.grassView(FloodlightShadows.views(lamps)[0], centre: SIMD3(6, 3.2, 0), radius: 20)
        // 0.9 m up at 24 m from the pole: its shadow falls a ninth further on, 26.7 ± 0.6 m.
        try bench.floodGrass(view, plates: [(SIMD3(4, 3.2, 0.9), 0.5)])
        try bench.run(mapped, frames: 24)
        let s = bench.share(), row = 32 * 128
        XCTAssertLessThan(s[row + 67], 0.1)
        XCTAssertGreaterThan(s[row + 50], 0.95)
        XCTAssertGreaterThan(s[row + 90], 0.95)
    }

    /// No plant that could cast in the map is left out (beamHolds), and few that can't are kept.
    func testTheBeamKeepsWhatItSees() throws {
        let bench = try Bench()
        let view = try XCTUnwrap(HeadlampShadows.View(eyes(SIMD3(3, 4, 6), SIMD3(1, 0.5, -0.1))))
        var b = view.uniforms(eye: Bench.eye), rng = SplitMix64(seed: 3)
        func random(_ lo: Float, _ hi: Float) -> Float { lo + (hi - lo) * Float(rng.next() % 100_000) / 100_000 }
        let balls = (0..<4000).map { _ in SIMD4<Float>(random(-45, 45), random(-45, 45), random(-12, 20), random(0.5, 6)) }
        let out = try XCTUnwrap(bench.device.makeBuffer(length: balls.count * 4, options: .storageModeShared))
        let cmd = try XCTUnwrap(bench.queue.makeCommandBuffer()), enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(try bench.device.makeComputePipelineState(function: XCTUnwrap(bench.library.makeFunction(name: "beamHoldsProbe"))))
        enc.setBytes(&b, length: MemoryLayout<HeadlampShadows.Uniforms>.stride, index: 0)
        enc.setBuffer(bench.device.makeBuffer(bytes: balls, length: balls.count * 16), offset: 0, index: 1)
        enc.setBuffer(out, offset: 0, index: 2)
        enc.dispatchThreads(MTLSize(width: balls.count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let kept = out.contents().bindMemory(to: UInt32.self, capacity: balls.count), m = view.matrix(eye: Bench.eye)
        var seen = 0, held = 0
        for (k, ball) in balls.enumerated() {
            held += Int(kept[k])
            let touches = (0..<200).contains { _ in
                let d = simd_normalize(SIMD3(random(-1, 1), random(-1, 1), random(-1, 1)))
                let c = m * SIMD4(SIMD3(ball.x, ball.y, ball.z) + d * ball.w * random(0, 1), 1)
                return c.w > 0 && abs(c.x) < c.w && abs(c.y) < c.w && c.z > 0 && c.z < c.w
            }
            if touches { seen += 1; XCTAssertEqual(kept[k], 1, "ball \(ball)") }
        }
        XCTAssertGreaterThan(seen, 100)
        XCTAssertLessThan(Float(held), 1.6 * Float(seen))
    }

    /// A block's random numbers cover their range evenly within the few frames the denoiser
    /// blends (it traces another of its pixels each frame), and neighbouring blocks' differ.
    func testRandomNumbersCoverTheirRange() throws {
        let bench = try Bench()
        let probe = try bench.device.makeComputePipelineState(function: XCTUnwrap(bench.library.makeFunction(name: "lampRandomProbe")))
        let result = try XCTUnwrap(bench.device.makeBuffer(length: 32 * 32 * 16, options: .storageModeShared))
        let frames = 16
        var values = [[SIMD4<Float>]](repeating: [], count: 32 * 32)
        for f in 0..<frames {
            var u = bench.uniforms(frame: f, lamps: 1)
            let cmd = try XCTUnwrap(bench.queue.makeCommandBuffer()), enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            enc.setComputePipelineState(probe)
            enc.setBytes(&u, length: MemoryLayout<TerrainRenderer.Uniforms>.stride, index: 0)
            enc.setBuffer(result, offset: 0, index: 1)
            enc.dispatchThreads(MTLSize(width: 32, height: 32, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            let p = result.contents().bindMemory(to: SIMD4<Float>.self, capacity: 32 * 32)
            for k in values.indices { values[k].append(p[k]) }
        }
        // The widest gap between a block's values (round the ends), its mean over the blocks: 1/16
        // if perfectly even, about 0.21 for 16 unrelated numbers.
        let gaps = values.map { v -> Float in
            let s = v.map { $0.x }.sorted()
            return zip(s, s.dropFirst()).map { $1 - $0 }.reduce(1 - s.last! + s.first!, Swift.max)
        }
        let mean = gaps.reduce(0, +) / Float(gaps.count)
        print(String(format: "picks: widest gap %.3f of the range over %d frames", mean, frames))
        XCTAssertLessThan(mean, 0.13)
        // The bulb's disc as each block's frames find it: how much of it straight edges hide, at
        // eight angles and three distances from its middle, with one point a frame and with a
        // penumbra's four (lampVisibility).
        for points in [1, 4] {
            var square: Float = 0
            for v in values {
                for e in 0..<24 {
                    let angle = Float(e % 8) / 8 * 2 * Float.pi, off = [Float(-0.5), 0.2, 0.7][e / 8]
                    let truth = (acos(-off) + off * (1 - off * off).squareRoot()) / Float.pi
                    var hits = 0
                    for r in v {
                        for k in 0..<points {
                            let radius = (r.y + 0.25 * Float(k)).truncatingRemainder(dividingBy: 1).squareRoot()
                            let turn = 2 * Float.pi * (r.z + 0.75 * Float(k))
                            if radius * cos(turn - angle) < off { hits += 1 }
                        }
                    }
                    let error = Float(hits) / Float(points * frames) - truth
                    square += error * error / Float(24 * values.count)
                }
            }
            // As many unrelated points would be out by about 0.105 and 0.053.
            print(String(format: "bulb's disc, %d points a frame over %d frames: out by %.4f", points, frames, square.squareRoot()))
            XCTAssertLessThan(square.squareRoot(), points == 1 ? 0.05 : 0.018)
        }
        // The picks of the nine blocks the denoiser averages: spread out too.
        var worst: Float = 0
        for y in 1..<31 { for x in 1..<31 {
            let s = (0..<9).map { values[(y + $0 / 3 - 1) * 32 + x + $0 % 3 - 1][0].x }.sorted()
            worst += zip(s, s.dropFirst()).map { $1 - $0 }.reduce(1 - s.last! + s.first!, Swift.max) / 900
        } }
        print(String(format: "nine neighbours' picks: widest gap %.3f", worst))
        XCTAssertLessThan(worst, 0.22)
    }
}
