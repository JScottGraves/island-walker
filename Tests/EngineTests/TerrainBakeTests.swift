import Metal
import XCTest
@testable import Engine

/// The terrain's baked vertices (TerrainShaders: terrainBake) against the surface the vertex
/// shader used to derive per vertex: at both ends of the morph a baked vertex holds exactly
/// the height of the live surface (its own LOD's at its grid point, the next LOD's at the
/// point it slides to), so a fully morphed vertex still meets the coarser neighbouring node.
final class TerrainBakeTests: XCTestCase {
    static let probeSource = """
    kernel void bakeProbe(uint3 gid [[thread_position_in_grid]],
                          constant TerrainParams &t [[buffer(0)]],
                          constant DetailParams &d [[buffer(1)]],
                          const device int *pages [[buffer(2)]],
                          const device TerrainDrawNode *nodes [[buffer(3)]],
                          device float4 *out [[buffer(4)]],
                          texture2d_array<ushort, access::read> tiles [[texture(0)]],
                          texture2d_array<float, access::read> detail [[texture(2)]]) {
        TerrainDrawNode node = nodes[gid.z];
        uint row = uint(node.quads + 1);
        if (gid.x >= row || gid.y >= row) return;
        float2 g = float2(gid.xy);
        float spacing = ldexp(t.cellMetres, node.lod - t.detailLods);
        float2 xy = node.origin + g * spacing;
        float2 xy1 = xy - fmod(g, 2.0) * spacing;
        out[uint(node.slot) * kBakeSlot + gid.y * row + gid.x] = float4(
            surfaceHeight(t, d, detail, pages, tiles, node.lod, 0.0, xy),
            surfaceHeight(t, d, detail, pages, tiles, node.lod, 1.0, xy1),
            terrainRidge(t, pages, tiles, xy), terrainRidge(t, pages, tiles, xy1));
    }
    """

    struct Baked {
        var h0: Float, h1: Float
        var slope0: SIMD2<Float>, slope1: SIMD2<Float>
        var shade: SIMD4<Float16>
        var rock: SIMD2<Float16>
    }

    func testBakedVerticesHoldTheLiveSurfaceAtBothEndsOfTheMorph() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        XCTAssertEqual(MemoryLayout<Baked>.stride, TerrainRenderer.bakedVertexBytes)
        XCTAssertEqual(MemoryLayout<TerrainRenderer.DrawNode>.stride, 24)
        let options = MTLCompileOptions()
        options.preserveInvariance = true
        let library = try device.makeLibrary(source: terrainShaderSource + TerrainBakeTests.probeSource, options: options)
        let constants = MTLFunctionConstantValues()
        var no = false
        for k in 0..<3 { constants.setConstantValue(&no, type: .bool, index: k) }
        let bake = try device.makeComputePipelineState(function: library.makeFunction(name: "terrainBake")!)
        let probe = try device.makeComputePipelineState(function: library.makeFunction(name: "bakeProbe")!)

        // Two data levels of 10 m and 20 m samples in 64² tiles (2×2 tiles, then one), all
        // resident, of rough random heights; no fine detail.
        let tileSize = 64
        let tilesDesc = MTLTextureDescriptor()
        tilesDesc.textureType = .type2DArray
        tilesDesc.pixelFormat = .r16Uint
        tilesDesc.width = tileSize
        tilesDesc.height = tileSize
        tilesDesc.arrayLength = 5
        tilesDesc.storageMode = .shared
        let tiles = device.makeTexture(descriptor: tilesDesc)!
        var rng = SystemRandomNumberGenerator()
        for slice in 0..<5 {
            let raw = (0..<(tileSize * tileSize)).map { _ in UInt16.random(in: 0...20_000, using: &rng) }
            raw.withUnsafeBytes {
                tiles.replace(region: MTLRegionMake2D(0, 0, tileSize, tileSize), mipmapLevel: 0, slice: slice,
                              withBytes: $0.baseAddress!, bytesPerRow: tileSize * 2, bytesPerImage: tileSize * tileSize * 2)
            }
        }
        let pages: [Int32] = [0, 1, 2, 3, 4]
        let pageBuffer = device.makeBuffer(bytes: pages, length: pages.count * 4, options: .storageModeShared)!
        let far: Float = 1e30
        var params = TerrainRenderer.TerrainParams(
            cellMetres: 10, heightOffset: -100, heightScale: 0.05, domainSize: 1280, levels: 2, tileSize: Int32(tileSize),
            lodCount: 2, detailLods: 0,
            levelSize: (SIMD4(128, 64, 0, 0), .zero), levelTiles: (SIMD4(2, 1, 0, 0), .zero),
            pageOffset: (SIMD4(0, 4, 0, 0), .zero),
            morphStart: (SIMD4(600, far, far, far), SIMD4(repeating: far), SIMD4(repeating: far), SIMD4(repeating: far)),
            morphEnd: (SIMD4(800, far, far, far), SIMD4(repeating: far), SIMD4(repeating: far), SIMD4(repeating: far)))
        let none = TerrainDetail.Level(origin: .zero, spacing: 1, valid: 0)
        var detailParams = TerrainDetail.Params(levels: 0, size: Int32(TerrainDetail.size), seed: 0, seaLevel: 0,
                                                level: (none, none, none, none, none, none, none, none))
        let one = MTLTextureDescriptor()
        one.textureType = .type2DArray
        one.pixelFormat = .r32Float
        one.width = 1
        one.height = 1
        one.storageMode = .shared
        let detail = device.makeTexture(descriptor: one)!
        let skyDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: 1, height: 1, mipmapped: false)
        skyDesc.storageMode = .shared
        let sky = device.makeTexture(descriptor: skyDesc)!
        var half: Float = 0.5
        sky.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &half, bytesPerRow: 4)

        // A full LOD-0 node, a half one beside it, and the LOD-1 root (no next level to morph to).
        let nodes = [TerrainRenderer.DrawNode(origin: SIMD2(0, 0), lod: 0, quads: 64, slot: 0),
                     TerrainRenderer.DrawNode(origin: SIMD2(640, 320), lod: 0, quads: 32, slot: 1),
                     TerrainRenderer.DrawNode(origin: SIMD2(0, 0), lod: 1, quads: 64, slot: 2)]
        let nodeBuffer = device.makeBuffer(bytes: nodes, length: nodes.count * MemoryLayout<TerrainRenderer.DrawNode>.stride,
                                           options: .storageModeShared)!
        let count = nodes.count * TerrainRenderer.vertexSlot
        let pool = device.makeBuffer(length: count * TerrainRenderer.bakedVertexBytes, options: .storageModeShared)!
        let live = device.makeBuffer(length: count * 16, options: .storageModeShared)!
        let cmd = device.makeCommandQueue()!.makeCommandBuffer()!
        for (pipeline, out) in [(bake, pool), (probe, live)] {
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pipeline)
            enc.setBytes(&params, length: MemoryLayout<TerrainRenderer.TerrainParams>.stride, index: 0)
            enc.setBytes(&detailParams, length: MemoryLayout<TerrainDetail.Params>.stride, index: 1)
            enc.setBuffer(pageBuffer, offset: 0, index: 2)
            enc.setBuffer(nodeBuffer, offset: 0, index: 3)
            enc.setBuffer(out, offset: 0, index: 4)
            enc.setTexture(tiles, index: 0)
            enc.setTexture(sky, index: 1)
            enc.setTexture(detail, index: 2)
            enc.setTexture(sky, index: 3)   // any 1×1 map stands in for the rock propensity
            enc.dispatchThreads(MTLSize(width: 65, height: 65, depth: nodes.count),
                                threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            enc.endEncoding()
        }
        cmd.commit()
        cmd.waitUntilCompleted()

        let baked = pool.contents().bindMemory(to: Baked.self, capacity: count)
        let expected = live.contents().bindMemory(to: SIMD4<Float>.self, capacity: count)
        var checked = 0
        for node in nodes {
            let row = Int(node.quads) + 1
            for v in 0..<(row * row) {
                let i = Int(node.slot) * TerrainRenderer.vertexSlot + v
                let b = baked[i], e = expected[i]
                XCTAssertEqual(b.h0, e.x, "node \(node.slot) vertex \(v): height at morph 0")
                XCTAssertEqual(b.h1, e.y, "node \(node.slot) vertex \(v): height fully morphed")
                XCTAssertEqual(Float(b.shade.x), e.z, accuracy: 0.002 * Swift.max(1, abs(e.z)))
                XCTAssertEqual(Float(b.shade.y), e.w, accuracy: 0.002 * Swift.max(1, abs(e.w)))
                XCTAssertEqual(Float(b.shade.z), 0.5)
                checked += 1
            }
            // Even vertices don't slide: both ends sit at the same point.
            if node.lod == 0 {
                let i = Int(node.slot) * TerrainRenderer.vertexSlot + 2 * row + 2
                XCTAssertEqual(baked[i].shade.x, baked[i].shade.y)
            }
        }
        XCTAssertEqual(checked, 2 * 65 * 65 + 33 * 33)
    }
}
