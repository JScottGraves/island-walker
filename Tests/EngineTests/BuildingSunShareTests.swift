import Metal
import XCTest
import simd
@testable import Engine

/// The rule buildingSunPass shares the buildings' sun by (TerrainShaders: sharedBuildingSun):
/// a pixel takes its neighbours' answer from the coarser grid only where they settle it, and
/// traces for itself elsewhere. The buildings' rays are the costly part of the sun inside a
/// building, so most of a room has to share; a shadow's edge and a penumbra must not.
final class BuildingSunShareTests: XCTestCase {
    static let probeSource = """
    kernel void buildingShareProbe(texture2d<uint, access::read> surface [[texture(0)]],
                                   depth2d<float, access::read> depth [[texture(1)]],
                                   texture2d<float, access::read_write> built [[texture(2)]],
                                   constant uint4 &q [[buffer(0)]], device float *out [[buffer(1)]],
                                   uint i [[thread_position_in_grid]]) {
        uint2 g = q.xy;
        SunSurface s = sunSurface(surface, depth, g);
        out[0] = sharedBuildingSun(surface, depth, built, s, g, uint2(built.get_width(), built.get_height()), 5.0, q.z);
    }

    kernel void buildingSharePack(const device packed_float3 *normals [[buffer(0)]],
                                  constant float &pixel [[buffer(1)]],
                                  texture2d<uint, access::write> surface [[texture(0)]],
                                  uint2 g [[thread_position_in_grid]]) {
        float3 p = float3((float2(g) + 0.5) * pixel, 0.0);
        float3 n = normalize(float3(normals[g.y * surface.get_width() + g.x]));
        surface.write(uint4(as_type<uint>(p.x), as_type<uint>(p.y), as_type<uint>(p.z),
                            pack_float_to_snorm2x16(octEncode(n)) & ~(kTreeSurface | kImpostorSurface)), g);
    }
    """

    static let size = 32
    static let up = SIMD3<Float>(0, 0, 1)

    struct Bench {
        let device: MTLDevice, queue: MTLCommandQueue
        let surface: MTLTexture, depth: MTLTexture, built: MTLTexture
        let probe: MTLComputePipelineState, pack: MTLComputePipelineState

        init() throws {
            guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
            self.device = device
            queue = try XCTUnwrap(device.makeCommandQueue())
            let library = try device.makeLibrary(source: terrainShaderSource + BuildingSunShareTests.probeSource, options: MTLCompileOptions())
            probe = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "buildingShareProbe")))
            pack = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "buildingSharePack")))
            func texture(_ format: MTLPixelFormat, _ usage: MTLTextureUsage) throws -> MTLTexture {
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: size, height: size, mipmapped: false)
                d.usage = usage
                d.storageMode = format == .depth32Float ? .private : .shared
                return try XCTUnwrap(device.makeTexture(descriptor: d))
            }
            surface = try texture(.rgba32Uint, [.shaderRead, .shaderWrite])
            depth = try texture(.depth32Float, [.shaderRead, .renderTarget])
            built = try texture(.r16Float, [.shaderRead, .shaderWrite])
            // Every pixel at the same depth, short of the sky's.
            let pass = MTLRenderPassDescriptor()
            pass.depthAttachment.texture = depth
            pass.depthAttachment.loadAction = .clear
            pass.depthAttachment.storeAction = .store
            pass.depthAttachment.clearDepth = 0.9
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            try XCTUnwrap(cmd.makeRenderCommandEncoder(descriptor: pass)).endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            try floor()
        }

        /// A floor in z = 0, 1 cm a pixel, facing `normal(x, y)`.
        func floor(_ normal: (Int, Int) -> SIMD3<Float> = { _, _ in BuildingSunShareTests.up }) throws {
            var normals: [Float] = []
            for y in 0..<size { for x in 0..<size { let n = normal(x, y); normals += [n.x, n.y, n.z] } }
            var pixel: Float = 0.01
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            enc.setComputePipelineState(pack)
            enc.setBuffer(device.makeBuffer(bytes: normals, length: normals.count * 4), offset: 0, index: 0)
            enc.setBytes(&pixel, length: 4, index: 1)
            enc.setTexture(surface, index: 0)
            enc.dispatchThreads(MTLSize(width: size, height: size, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
        }

        /// The buildings' sun already found: `value(x, y)` at every pixel.
        func answers(_ value: (Int, Int) -> Float) {
            var values: [Float16] = []
            for y in 0..<size { for x in 0..<size { values.append(Float16(value(x, y))) } }
            built.replace(region: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0, withBytes: values, bytesPerRow: size * 2)
        }

        /// What the pixel at (x, y) takes from the grid `spacing` apart, or −1 to trace.
        func shared(_ x: Int, _ y: Int, spacing: Int) throws -> Float {
            var q = SIMD4<UInt32>(UInt32(x), UInt32(y), UInt32(spacing), 0)
            let out = try XCTUnwrap(device.makeBuffer(length: 4, options: .storageModeShared))
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            enc.setComputePipelineState(probe)
            enc.setTextures([surface, depth, built], range: 0..<3)
            enc.setBytes(&q, length: 16, index: 0)
            enc.setBuffer(out, offset: 0, index: 1)
            enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            return out.contents().load(as: Float.self)
        }
    }

    func testFlatShadowSharesFromTheCoarseGrid() throws {
        let bench = try Bench()
        bench.answers { _, _ in 0 }
        XCTAssertEqual(try bench.shared(14, 12, spacing: 4), 0)
        XCTAssertEqual(try bench.shared(14, 14, spacing: 4), 0)
    }

    func testSunlitFloorSharesFromTheCoarseGrid() throws {
        let bench = try Bench()
        bench.answers { _, _ in 1 }
        XCTAssertEqual(try bench.shared(14, 12, spacing: 4), 1)
    }

    /// A wide penumbra's dither leaves runs of agreeing samples; spread over 4×4 blocks they
    /// turned into dark blotches (the hangar's apron at 16:00).
    func testPenumbraNearbyIsTracedNotShared() throws {
        let bench = try Bench()
        // Its own corners (12, 12) and (16, 12) agree, a sample of the ring round them doesn't.
        bench.answers { x, y in x == 20 && y == 16 ? 0.5 : 0 }
        XCTAssertEqual(try bench.shared(14, 12, spacing: 4), -1)
        bench.answers { x, y in x == 8 && y == 8 ? 1 : 0 }
        XCTAssertEqual(try bench.shared(14, 12, spacing: 4), -1)
    }

    /// The last pass, from the 2×2 grid, keeps the old rule: its four corners are enough.
    func testFineGridTakesItsFourCorners() throws {
        let bench = try Bench()
        bench.answers { x, y in x == 10 && y == 10 ? 0.5 : 1 }
        XCTAssertEqual(try bench.shared(13, 13, spacing: 2), 1)
    }

    func testShadowEdgeIsTraced() throws {
        let bench = try Bench()
        bench.answers { x, _ in x < 14 ? 0 : 1 }
        XCTAssertEqual(try bench.shared(13, 13, spacing: 2), -1)
        XCTAssertEqual(try bench.shared(14, 12, spacing: 4), -1)
    }

    func testNoBuildingNearIsNotShared() throws {
        let bench = try Bench()
        bench.answers { x, y in x == 16 && y == 12 ? -1 : 0 }
        XCTAssertEqual(try bench.shared(14, 12, spacing: 4), -1)
    }

    /// The kit's walls and the ground are bumpy: neighbours tilted well apart still share, or
    /// nearly every pixel of a room would trace.
    func testBumpySurfaceShares() throws {
        let bench = try Bench()
        let tilt = simd_normalize(SIMD3<Float>(1, 0, 0.6))
        try bench.floor { x, y in (x + y) % 4 == 0 ? tilt : BuildingSunShareTests.up }
        bench.answers { _, _ in 0 }
        XCTAssertEqual(try bench.shared(14, 12, spacing: 4), 0)
        XCTAssertEqual(try bench.shared(13, 13, spacing: 2), 0)
    }

    func testFacingTheOtherWayIsNotShared() throws {
        let bench = try Bench()
        try bench.floor { x, y in x == 12 && y == 12 ? -BuildingSunShareTests.up : BuildingSunShareTests.up }
        bench.answers { _, _ in 0 }
        XCTAssertEqual(try bench.shared(14, 12, spacing: 4), -1)
    }
}
