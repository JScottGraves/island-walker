import Metal
import simd
import XCTest
import Flora
import IslandCore
@testable import Engine

/// Whether a tree stands on a slope is the ground's say, not the camera's: the scatter's
/// steepness and sea tests read the same surface wherever the camera is. They used to read
/// the terrain level drawn at the tree's distance (finer triangles close up, coarser ones and
/// their morph further out), so a tree on ground near its steepest slope came and went as the
/// walker moved: whole trees popping in close by, on the pali.
final class FloraSlopeTests: XCTestCase {
    static let probeSource = """
    kernel void slopeProbe(constant Uniforms &u [[buffer(0)]],
                           constant FloraParams &f [[buffer(1)]],
                           constant TerrainParams &t [[buffer(2)]],
                           constant DetailParams &d [[buffer(3)]],
                           const device int *pages [[buffer(4)]],
                           device float4 *out [[buffer(5)]],
                           constant int4 &grid [[buffer(6)]],
                           const device uchar *structures [[buffer(20)]],
                           texture2d_array<ushort, access::read> tiles [[texture(0)]],
                           texture2d_array<float, access::read> detail [[texture(1)]],
                           texture2d<float> biome0 [[texture(2)]],
                           texture2d<float> biome1 [[texture(3)]],
                           texture2d<float> biome2 [[texture(4)]],
                           texture2d<float> rockMap [[texture(5)]],
                           uint2 gid [[thread_position_in_grid]]) {
        if (int(gid.x) >= grid.w || int(gid.y) >= grid.w) return;
        FloraInstance inst;
        int plant = -1, variant = 0;
        float2 rockTest;
        bool grows = floraCandidate(u, f, t, d, pages, tiles, detail, biome0, biome1, biome2, rockMap, structures, grid.z == 0,
                                    grid.xy + int2(gid), 1e5, inst, plant, variant, rockTest)
            && floraRockTakes(t, pages, tiles, rockMap, inst.position.xy, rockTest.x, rockTest.y, grid.z == 0);
        out[gid.y * uint(grid.w) + gid.x] = float4(grows ? float(plant) : -1.0, grows ? inst.position.z : 0.0, 0.0, 0.0);
    }

    kernel void baseProbe(constant TerrainParams &t [[buffer(2)]],
                          const device int *pages [[buffer(4)]],
                          device float4 *out [[buffer(5)]],
                          constant float2 *points [[buffer(6)]],
                          texture2d_array<ushort, access::read> tiles [[texture(0)]],
                          uint i [[thread_position_in_grid]]) {
        BaseSurface b = baseSurface(t, pages, tiles, points[i]);
        out[i] = float4(b.height, b.gradient, 0.0);
    }

    kernel void rockProbe(constant TerrainParams &t [[buffer(2)]],
                          const device int *pages [[buffer(4)]],
                          device float4 *out [[buffer(5)]],
                          constant float2 *points [[buffer(6)]],
                          texture2d_array<ushort, access::read> tiles [[texture(0)]],
                          texture2d<float> rockMap [[texture(1)]],
                          uint i [[thread_position_in_grid]]) {
        BaseSurface b = baseSurface(t, pages, tiles, points[i]);
        out[i] = float4(groundRock(t, pages, tiles, rockMap, b, points[i]), length(b.gradient),
                        crestKnife(t, pages, tiles, 0, points[i], kCrestRadius));
    }
    """

    /// A rock map (TerrainDetail's maps[3]): propensity rising east, exposure rising north.
    static let rockSide = 16
    static func rockValues() -> (propensity: Grid, exposure: Grid) {
        var p = Grid(width: rockSide, height: rockSide, cellSize: cell * Double(side) / Double(rockSide))
        var e = p
        for j in 0..<rockSide {
            for i in 0..<rockSide {
                p[i, j] = Float(0.2 + 0.7 * Double(i) / Double(rockSide - 1))
                e[i, j] = Float(0.8 * Double(j) / Double(rockSide - 1))
            }
        }
        return (p, e)
    }

    static func rockTexture(device: MTLDevice) throws -> MTLTexture {
        let (p, e) = rockValues()
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg32Float, width: rockSide, height: rockSide, mipmapped: false)
        d.storageMode = .shared
        let tex = try XCTUnwrap(device.makeTexture(descriptor: d))
        var values = [Float]()
        for k in 0..<p.count { values += [p.values[k], e.values[k]] }
        values.withUnsafeBytes {
            tex.replace(region: MTLRegionMake2D(0, 0, rockSide, rockSide), mipmapLevel: 0, withBytes: $0.baseAddress!,
                        bytesPerRow: rockSide * 8)
        }
        return tex
    }

    static let cell = 10.0, side = 128, tileSize = 64
    static let offset: Float = -100, scale: Float = 0.05

    /// Ground rising in x more steeply further north (rise 0.4 to 1.6 per metre), so every
    /// plant's steepest slope runs across it, with bumps; level 1 the same without the noise.
    static func groundHeight(_ x: Double, _ y: Double) -> Double {
        let rise = 0.4 + 1.2 * y / (cell * Double(side))
        return rise * x + 3 * sin(x / 23 + y / 41) * cos(y / 17)
    }

    struct Terrain {
        let tiles: MTLTexture, pages: MTLBuffer, detail: MTLTexture
        var params: TerrainRenderer.TerrainParams
        var detailParams: TerrainDetail.Params
        /// Level-0 heights in metres, row-major.
        let level0: [Float]
    }

    /// `coarseOffset`: metres added to level 1 alone, as the coarse levels' smoothing lowers
    /// a rounded hilltop below the ground drawn there.
    static func terrain(device: MTLDevice, coarseOffset: Double = 0) throws -> Terrain {
        let desc = MTLTextureDescriptor()
        desc.textureType = .type2DArray
        desc.pixelFormat = .r16Uint
        desc.width = tileSize
        desc.height = tileSize
        desc.arrayLength = 5
        desc.storageMode = .shared
        let tiles = try XCTUnwrap(device.makeTexture(descriptor: desc))
        var rng = SplitMix64(seed: 0x51_09e5)
        func raw(_ metres: Double) -> UInt16 { UInt16((Float(metres) - offset) / scale) }
        var level0 = [Float](repeating: 0, count: side * side)
        // Level 0: 2×2 tiles of 10 m samples, then level 1: one tile of 20 m samples.
        for slice in 0..<5 {
            let spacing = slice < 4 ? cell : 2 * cell
            let ox = slice < 4 ? (slice % 2) * tileSize : 0, oy = slice < 4 ? (slice / 2) * tileSize : 0
            var values = [UInt16](repeating: 0, count: tileSize * tileSize)
            for j in 0..<tileSize {
                for i in 0..<tileSize {
                    let x = (Double(ox + i) + 0.5) * spacing, y = (Double(oy + j) + 0.5) * spacing
                    let noise = slice < 4 ? 1.5 * (rng.unit() * 2 - 1) : 0
                    let r = raw(groundHeight(x, y) + noise + (slice < 4 ? 0 : coarseOffset))
                    values[j * tileSize + i] = r
                    if slice < 4 { level0[(oy + j) * side + ox + i] = offset + scale * Float(r) }
                }
            }
            values.withUnsafeBytes {
                tiles.replace(region: MTLRegionMake2D(0, 0, tileSize, tileSize), mipmapLevel: 0, slice: slice,
                              withBytes: $0.baseAddress!, bytesPerRow: tileSize * 2, bytesPerImage: tileSize * tileSize * 2)
            }
        }
        let pageList: [Int32] = [0, 1, 2, 3, 4]
        let pages = try XCTUnwrap(device.makeBuffer(bytes: pageList, length: pageList.count * 4, options: .storageModeShared))
        let far: Float = 1e30
        let params = TerrainRenderer.TerrainParams(
            cellMetres: Float(cell), heightOffset: offset, heightScale: scale, domainSize: Float(cell) * Float(side),
            levels: 2, tileSize: Int32(tileSize), lodCount: 2, detailLods: 0,
            levelSize: (SIMD4(128, 64, 0, 0), .zero), levelTiles: (SIMD4(2, 1, 0, 0), .zero),
            pageOffset: (SIMD4(0, 4, 0, 0), .zero),
            morphStart: (SIMD4(600, far, far, far), SIMD4(repeating: far), SIMD4(repeating: far), SIMD4(repeating: far)),
            morphEnd: (SIMD4(800, far, far, far), SIMD4(repeating: far), SIMD4(repeating: far), SIMD4(repeating: far)))
        let none = TerrainDetail.Level(origin: .zero, spacing: 1, valid: 0)
        let detailParams = TerrainDetail.Params(levels: 0, size: Int32(TerrainDetail.size), seed: 0, seaLevel: 0,
                                                level: (none, none, none, none, none, none, none, none))
        let one = MTLTextureDescriptor()
        one.textureType = .type2DArray
        one.pixelFormat = .r32Float
        one.width = 1
        one.height = 1
        one.storageMode = .shared
        let detail = try XCTUnwrap(device.makeTexture(descriptor: one))
        return Terrain(tiles: tiles, pages: pages, detail: detail, params: params, detailParams: detailParams, level0: level0)
    }

    func testTreesOnSteepGroundDoNotDependOnTheCameraDistance() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        var terrain = try Self.terrain(device: device)
        let domain = Self.cell * Double(Self.side), seed: UInt32 = 0x5eed_1234
        let maps = TreeTrunkTests.maps(side: 64, domain: domain)
        let lookup = StructureLookup(structures: [], upkeep: 0)
        let library = try device.makeLibrary(source: terrainShaderSource + floraShaderSource + Self.probeSource,
                                             options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "slopeProbe")))
        let biomes = try FloraRenderer.biomeTextures(device: device, maps: maps)
        let rock = try Self.rockTexture(device: device)
        let structureBuffer = try lookup.makeBuffer(device: device)
        var params = [SIMD4<Float>](repeating: .zero, count: 6)
        params.append(SIMD4(Float(Communities.canopyCell), Float(Communities.shrubCell), 0, 0))
        params.append(SIMD4(0, 0, -1000, Float(domain)))  // no sea
        params.append(.zero)
        params.append(.zero)
        params.append(SIMD4(0, 0, 0, Float(seed % 65536)))
        params += FloraRenderer.scatterTables()

        let uniformsSize = MemoryLayout<TerrainRenderer.Uniforms>.stride
        let eyeOffset = try XCTUnwrap(MemoryLayout<TerrainRenderer.Uniforms>.offset(of: \.cameraPosition))
        let queue = try XCTUnwrap(device.makeCommandQueue())

        // The cells over the middle of the ground, seen from close by (the finest level, at
        // morph 0) and from far off (the coarser level), both layers.
        func scatter(eye: SIMD3<Float>, layer: Int, cellSize: Double) throws -> [SIMD4<Float>] {
            let first = Int32((150 / cellSize).rounded(.up)), n = Int32(1000 / cellSize)
            var grid = SIMD4<Int32>(first, first, Int32(layer), n)
            let uniforms = try XCTUnwrap(device.makeBuffer(length: uniformsSize, options: .storageModeShared))
            var e = eye
            memcpy(uniforms.contents() + eyeOffset, &e, 12)
            let out = try XCTUnwrap(device.makeBuffer(length: Int(n * n) * 16, options: .storageModeShared))
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            enc.setComputePipelineState(pipeline)
            enc.setBuffer(uniforms, offset: 0, index: 0)
            enc.setBytes(&params, length: params.count * 16, index: 1)
            enc.setBytes(&terrain.params, length: MemoryLayout<TerrainRenderer.TerrainParams>.stride, index: 2)
            enc.setBytes(&terrain.detailParams, length: MemoryLayout<TerrainDetail.Params>.stride, index: 3)
            enc.setBuffer(terrain.pages, offset: 0, index: 4)
            enc.setBuffer(out, offset: 0, index: 5)
            enc.setBytes(&grid, length: 16, index: 6)
            enc.setBuffer(structureBuffer, offset: 0, index: 20)
            enc.setTexture(terrain.tiles, index: 0)
            enc.setTexture(terrain.detail, index: 1)
            enc.setTextures(biomes, range: 2..<5)
            enc.setTexture(rock, index: 5)
            enc.dispatchThreads(MTLSize(width: Int(n), height: Int(n), depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            let p = out.contents().bindMemory(to: SIMD4<Float>.self, capacity: Int(n * n))
            return Array(UnsafeBufferPointer(start: p, count: Int(n * n)))
        }

        let centre = 0.5 * domain
        let near = SIMD3<Float>(Float(centre), Float(centre), Float(Self.groundHeight(centre, centre)) + 2)
        let far = SIMD3<Float>(Float(centre - 3000), Float(centre), Float(Self.groundHeight(centre, centre)))
        var trees = 0, changed: [String] = []
        for (layer, size) in [(0, Communities.canopyCell), (1, Communities.shrubCell)] {
            let close = try scatter(eye: near, layer: layer, cellSize: size)
            let away = try scatter(eye: far, layer: layer, cellSize: size)
            for k in close.indices {
                if close[k].x >= 0 { trees += 1 }
                if close[k].x != away[k].x {
                    changed.append("layer \(layer) cell #\(k): plant \(close[k].x) close by, \(away[k].x) from afar")
                }
            }
        }
        print("slope test: \(trees) plants close by, \(changed.count) differ from afar")
        XCTAssertGreaterThan(trees, 10_000)
        XCTAssertEqual(changed.count, 0, changed.prefix(10).joined(separator: "\n"))
    }

    /// The ground cover's tufts likewise: which blades the cull keeps (all of them, with the
    /// range, frustum and occlusion out of the way) doesn't depend on how far off the camera
    /// is. Their slope limit is the generation's, on the 10 m data; the cull used to drop
    /// blades again on the drawn level's slope, which changed as the walker moved.
    func testGroundCoverOnSteepGroundDoesNotDependOnTheCameraDistance() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        var terrain = try Self.terrain(device: device)
        let library = try device.makeLibrary(source: terrainShaderSource + floraShaderSource + groundCoverShaderSource,
                                             options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "coverCull")))
        // ʻUki tufts (the species that grows on the steepest ground) over the middle of the ground.
        let species = Float(GroundCover.Species.allCases.count - 1)
        var rng = SplitMix64(seed: 11)
        let count = 20_000
        var seeds: [SIMD4<Float>] = []
        for _ in 0..<count {
            seeds.append(SIMD4(Float(200 + 880 * rng.unit()), Float(200 + 880 * rng.unit()), 1, 0.5))
            seeds.append(SIMD4(1, 0, 1, species + 0.1))
        }
        let seedBuffer = try XCTUnwrap(device.makeBuffer(bytes: seeds, length: seeds.count * 16, options: .storageModeShared))
        var slotCount = UInt32(count)
        var params = [SIMD4<Float>](repeating: .zero, count: 6)
        params.append(SIMD4(50_000, 100_000, 1, 0))     // range: no thinning, no end, on the ground
        params.append(SIMD4(1, Float(count), Float(count), 0))
        params.append(SIMD4(0, 1440, 0, 0))
        var hzbInfo = [SIMD4<Float>](repeating: .zero, count: 6)  // eye.w 0: no occlusion test
        let hzbDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: 1, height: 1, mipmapped: false)
        let hzb = try XCTUnwrap(device.makeTexture(descriptor: hzbDesc))
        let uniformsSize = MemoryLayout<TerrainRenderer.Uniforms>.stride
        let eyeOffset = try XCTUnwrap(MemoryLayout<TerrainRenderer.Uniforms>.offset(of: \.cameraPosition))
        let queue = try XCTUnwrap(device.makeCommandQueue())

        func kept(eye: SIMD3<Float>) throws -> Int {
            let uniforms = try XCTUnwrap(device.makeBuffer(length: uniformsSize, options: .storageModeShared))
            var e = eye
            memcpy(uniforms.contents() + eyeOffset, &e, 12)
            let drawCounts = try XCTUnwrap(device.makeBuffer(length: 8, options: .storageModeShared))
            memset(drawCounts.contents(), 0, 8)
            let blades = try XCTUnwrap(device.makeBuffer(length: 2 * count * 48, options: .storageModeShared))
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            enc.setComputePipelineState(pipeline)
            enc.setBuffer(uniforms, offset: 0, index: 0)
            enc.setBytes(&slotCount, length: 4, index: 2)
            enc.setBytes(&params, length: params.count * 16, index: 3)
            enc.setBuffer(seedBuffer, offset: 0, index: 5)
            enc.setBytes(&terrain.params, length: MemoryLayout<TerrainRenderer.TerrainParams>.stride, index: 6)
            enc.setBuffer(terrain.pages, offset: 0, index: 7)
            enc.setBytes(&terrain.detailParams, length: MemoryLayout<TerrainDetail.Params>.stride, index: 10)
            enc.setBuffer(drawCounts, offset: 0, index: 11)
            enc.setBuffer(blades, offset: 0, index: 12)
            enc.setBytes(&hzbInfo, length: hzbInfo.count * 16, index: 13)
            enc.setTexture(terrain.tiles, index: 0)
            enc.setTexture(terrain.detail, index: 8)
            enc.setTexture(hzb, index: 9)
            enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            let n = drawCounts.contents().bindMemory(to: UInt32.self, capacity: 2)
            return Int(n[0] + n[1])
        }

        let centre = 0.5 * Self.cell * Double(Self.side)
        let h = Float(Self.groundHeight(centre, centre))
        let close = try kept(eye: SIMD3(Float(centre), Float(centre), h + 2))
        let away = try kept(eye: SIMD3(Float(centre - 3000), Float(centre), h))
        print("cover slope test: \(close) of \(count) blades kept close by, \(away) from afar")
        XCTAssertGreaterThan(close, count / 2)
        XCTAssertEqual(close, away)
    }

    func testBladesCloseByStayInViewWhereTheCoarseLevelsLieLow() throws {
        // A rounded hilltop's coarse levels lie metres below the ground drawn on it; the cull
        // tested blades against the view there, so those close by, near the frustum's floor,
        // were dropped: a ring with no grass round the walker.
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let library = try device.makeLibrary(source: terrainShaderSource + floraShaderSource + groundCoverShaderSource,
                                             options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "coverCull")))
        // ʻUki tufts (the species that grows on the steepest ground) over the middle of the ground.
        let species = Float(GroundCover.Species.allCases.count - 1)
        var rng = SplitMix64(seed: 11)
        let count = 20_000
        var seeds: [SIMD4<Float>] = []
        for _ in 0..<count {
            seeds.append(SIMD4(Float(200 + 880 * rng.unit()), Float(200 + 880 * rng.unit()), 1, 0.5))
            seeds.append(SIMD4(1, 0, 1, species + 0.1))
        }
        let seedBuffer = try XCTUnwrap(device.makeBuffer(bytes: seeds, length: seeds.count * 16, options: .storageModeShared))
        var slotCount = UInt32(count)
        // One frustum plane: everything above the eye's height less 12 m in view (a camera
        // looking down a hill: blades a few metres off sit close to the frustum's floor).
        let floorZ = Float(Self.groundHeight(0.5 * Self.cell * Double(Self.side), 0.5 * Self.cell * Double(Self.side))) - 10
        var params = [SIMD4<Float>](repeating: .zero, count: 6)
        params.append(SIMD4(50_000, 100_000, 1, 0))     // range: no thinning, no end, on the ground
        params.append(SIMD4(1, Float(count), Float(count), 0))
        params.append(SIMD4(0, 1440, 0, 0))
        var hzbInfo = [SIMD4<Float>](repeating: .zero, count: 6)  // eye.w 0: no occlusion test
        let hzbDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: 1, height: 1, mipmapped: false)
        let hzb = try XCTUnwrap(device.makeTexture(descriptor: hzbDesc))
        let uniformsSize = MemoryLayout<TerrainRenderer.Uniforms>.stride
        let eyeOffset = try XCTUnwrap(MemoryLayout<TerrainRenderer.Uniforms>.offset(of: \.cameraPosition))
        let queue = try XCTUnwrap(device.makeCommandQueue())

        func kept(eye: SIMD3<Float>, terrain: Terrain) throws -> Int {
            var terrain = terrain
            params[0] = SIMD4(0, 0, 1, eye.z - floorZ)
            let uniforms = try XCTUnwrap(device.makeBuffer(length: uniformsSize, options: .storageModeShared))
            var e = eye
            memcpy(uniforms.contents() + eyeOffset, &e, 12)
            let drawCounts = try XCTUnwrap(device.makeBuffer(length: 8, options: .storageModeShared))
            memset(drawCounts.contents(), 0, 8)
            let blades = try XCTUnwrap(device.makeBuffer(length: 2 * count * 48, options: .storageModeShared))
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            enc.setComputePipelineState(pipeline)
            enc.setBuffer(uniforms, offset: 0, index: 0)
            enc.setBytes(&slotCount, length: 4, index: 2)
            enc.setBytes(&params, length: params.count * 16, index: 3)
            enc.setBuffer(seedBuffer, offset: 0, index: 5)
            enc.setBytes(&terrain.params, length: MemoryLayout<TerrainRenderer.TerrainParams>.stride, index: 6)
            enc.setBuffer(terrain.pages, offset: 0, index: 7)
            enc.setBytes(&terrain.detailParams, length: MemoryLayout<TerrainDetail.Params>.stride, index: 10)
            enc.setBuffer(drawCounts, offset: 0, index: 11)
            enc.setBuffer(blades, offset: 0, index: 12)
            enc.setBytes(&hzbInfo, length: hzbInfo.count * 16, index: 13)
            enc.setTexture(terrain.tiles, index: 0)
            enc.setTexture(terrain.detail, index: 8)
            enc.setTexture(hzb, index: 9)
            enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            let n = drawCounts.contents().bindMemory(to: UInt32.self, capacity: 2)
            return Int(n[0] + n[1])
        }

        let centre = 0.5 * Self.cell * Double(Self.side)
        let h = Float(Self.groundHeight(centre, centre))
        let eye = SIMD3(Float(centre), Float(centre), h + 2)
        let level = try kept(eye: eye, terrain: Self.terrain(device: device))
        let low = try kept(eye: eye, terrain: Self.terrain(device: device, coarseOffset: -8))
        print("cover hilltop test: \(level) kept with the coarse level on the ground, \(low) with it 8 m low")
        XCTAssertGreaterThan(level, count / 20)
        XCTAssertEqual(low, level, "which blades are in view is the drawn ground's say, not the coarse levels'")
    }

    /// The walker's trunks (TerrainRenderer.trunks) take the same test on the CPU, on the
    /// same Catmull-Rom surface: TerrainHeights.baseSurface against the shader's baseSurface.
    func testCPUBaseSurfaceMatchesTheShaders() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        var terrain = try Self.terrain(device: device)
        let library = try device.makeLibrary(source: terrainShaderSource + floraShaderSource + Self.probeSource,
                                             options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "baseProbe")))
        var rng = SplitMix64(seed: 7)
        let points = (0..<2000).map { _ in SIMD2<Float>(Float(20 + 1240 * rng.unit()), Float(20 + 1240 * rng.unit())) }
        let pointBuffer = try XCTUnwrap(device.makeBuffer(bytes: points, length: points.count * 8, options: .storageModeShared))
        let out = try XCTUnwrap(device.makeBuffer(length: points.count * 16, options: .storageModeShared))
        let cmd = try XCTUnwrap(device.makeCommandQueue()?.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(pipeline)
        enc.setBytes(&terrain.params, length: MemoryLayout<TerrainRenderer.TerrainParams>.stride, index: 2)
        enc.setBuffer(terrain.pages, offset: 0, index: 4)
        enc.setBuffer(out, offset: 0, index: 5)
        enc.setBuffer(pointBuffer, offset: 0, index: 6)
        enc.setTexture(terrain.tiles, index: 0)
        enc.dispatchThreads(MTLSize(width: points.count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let gpu = out.contents().bindMemory(to: SIMD4<Float>.self, capacity: points.count)
        let side = Self.side, level0 = terrain.level0
        for (k, p) in points.enumerated() {
            let cpu = TerrainHeights.baseSurface(x: Double(p.x), y: Double(p.y), cellMetres: Self.cell) { i, j in
                level0[Swift.min(Swift.max(j, 0), side - 1) * side + Swift.min(Swift.max(i, 0), side - 1)]
            }
            XCTAssertEqual(cpu.height, Double(gpu[k].x), accuracy: 0.01, "height at \(p)")
            XCTAssertEqual(cpu.gradient.x, Double(gpu[k].y), accuracy: 1e-3, "x slope at \(p)")
            XCTAssertEqual(cpu.gradient.y, Double(gpu[k].z), accuracy: 1e-3, "y slope at \(p)")
        }
    }

    /// The walker's trunks give way to rock and the crest band as the scatter's plants do:
    /// RockCover's cover, crest band and knife on the CPU against the shader's groundRock.
    func testCPURockMatchesTheShaders() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        var terrain = try Self.terrain(device: device)
        let library = try device.makeLibrary(source: terrainShaderSource + floraShaderSource + Self.probeSource,
                                             options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "rockProbe")))
        let rock = try Self.rockTexture(device: device)
        var rng = SplitMix64(seed: 9)
        let points = (0..<2000).map { _ in SIMD2<Float>(Float(60 + 1160 * rng.unit()), Float(60 + 1160 * rng.unit())) }
        let pointBuffer = try XCTUnwrap(device.makeBuffer(bytes: points, length: points.count * 8, options: .storageModeShared))
        let out = try XCTUnwrap(device.makeBuffer(length: points.count * 16, options: .storageModeShared))
        let cmd = try XCTUnwrap(device.makeCommandQueue()?.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        enc.setComputePipelineState(pipeline)
        enc.setBytes(&terrain.params, length: MemoryLayout<TerrainRenderer.TerrainParams>.stride, index: 2)
        enc.setBuffer(terrain.pages, offset: 0, index: 4)
        enc.setBuffer(out, offset: 0, index: 5)
        enc.setBuffer(pointBuffer, offset: 0, index: 6)
        enc.setTexture(terrain.tiles, index: 0)
        enc.setTexture(rock, index: 1)
        enc.dispatchThreads(MTLSize(width: points.count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let gpu = out.contents().bindMemory(to: SIMD4<Float>.self, capacity: points.count)
        let side = Self.side, level0 = terrain.level0, domain = Self.cell * Double(side)
        // levelHeight: bilinear on the level-0 samples, which sit at cell centres.
        func height(_ x: Double, _ y: Double) -> Double {
            let fx = x / Self.cell - 0.5, fy = y / Self.cell - 0.5
            let i = Int(fx.rounded(.down)), j = Int(fy.rounded(.down))
            let tx = fx - Double(i), ty = fy - Double(j)
            func at(_ a: Int, _ b: Int) -> Double {
                Double(level0[Swift.min(Swift.max(b, 0), side - 1) * side + Swift.min(Swift.max(a, 0), side - 1)])
            }
            return (at(i, j) * (1 - tx) + at(i + 1, j) * tx) * (1 - ty) + (at(i, j + 1) * (1 - tx) + at(i + 1, j + 1) * tx) * ty
        }
        let (propensity, exposure) = Self.rockValues()
        var rocky = 0, banded = 0
        for (k, p) in points.enumerated() {
            let x = Double(p.x), y = Double(p.y)
            let base = TerrainHeights.baseSurface(x: x, y: y, cellMetres: Self.cell) { i, j in
                level0[Swift.min(Swift.max(j, 0), side - 1) * side + Swift.min(Swift.max(i, 0), side - 1)]
            }
            let crest = RockCover.knife(x: x, y: y, radius: RockCover.crestRadius, height: height)
            func sample(_ g: Grid) -> Double {
                Double(g.sample(x: x / domain * Double(g.width) - 0.5, y: y / domain * Double(g.height) - 0.5))
            }
            let cover = RockCover.cover(propensity: sample(propensity), slope: simd_length(base.gradient), crest: crest)
            let band = RockCover.crestBand(crest: crest, exposure: sample(exposure))
            XCTAssertEqual(crest, Double(gpu[k].w), accuracy: 2e-3, "crest at \(p)")
            XCTAssertEqual(cover, Double(gpu[k].x), accuracy: 0.02, "rock at \(p)")
            XCTAssertEqual(band, Double(gpu[k].y), accuracy: 0.02, "crest band at \(p)")
            if cover > 0.1 { rocky += 1 }
            if band > 0.1 { banded += 1 }
        }
        XCTAssertGreaterThan(rocky, 100, "the steep ground shows rock")
        XCTAssertGreaterThan(banded, 100, "the exposed ground is crest band")
    }
}
