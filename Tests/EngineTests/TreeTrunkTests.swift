import Metal
import XCTest
import Flora
import IslandCore
@testable import Engine

/// The walker's tree trunks (TreeTrunks) stand where the GPU scatter draws the trees: the
/// CPU's pick of every hash-grid cell against the shader's own (floraCellPosition, floraPick).
final class TreeTrunkTests: XCTestCase {
    static let probeSource = """
    kernel void trunkProbe(constant FloraParams &f [[buffer(0)]],
                           device float4 *out [[buffer(1)]],
                           constant int4 &grid [[buffer(2)]],
                           const device uchar *structures [[buffer(20)]],
                           texture2d<float> biome0 [[texture(0)]],
                           texture2d<float> biome1 [[texture(1)]],
                           texture2d<float> biome2 [[texture(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
        if (int(gid.x) >= grid.w || int(gid.y) >= grid.w) return;
        bool canopy = grid.z == 0;
        uint h;
        float2 xy = floraCellPosition(f, canopy, grid.xy + int2(gid), h);
        int plant = -1;
        float height = 0.0;
        bool grows = floraPick(f, biome0, biome1, biome2, structures, canopy, xy, h, plant, height);
        out[gid.y * uint(grid.w) + gid.x] = float4(xy, grows ? float(plant) : -1.0, grows ? height : 0.0);
    }
    """

    /// Smooth made-up community maps: every community somewhere, overlapping, summing to 1.
    static func maps(side: Int, domain: Double) -> FloraMaps {
        let n = Communities.table.count
        var weights = (0..<n).map { _ in Grid(width: side, height: side, cellSize: domain / Double(side)) }
        var site = Grid(width: side, height: side, cellSize: domain / Double(side))
        for j in 0..<side {
            for i in 0..<side {
                let x = Double(i) / Double(side), y = Double(j) / Double(side)
                var w = (0..<n).map { k -> Double in
                    let a = Double(k) * 2.399
                    return Swift.max(0, sin(6 * x * cos(a) + 5 * y * sin(a) + Double(k)) + 0.3)
                }
                let sum = w.reduce(0, +)
                if sum > 0 { w = w.map { $0 / sum } }
                for k in 0..<n { weights[k][i, j] = Float(w[k]) }
                site[i, j] = Float(0.5 + 0.5 * sin(9 * x + 4 * y))
            }
        }
        return FloraMaps(weights: weights, site: site)
    }

    func testTrunksStandWhereTheGPUPutsTheTrees() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let domain = 4000.0, seed: UInt32 = 0x5eed_1234
        let maps = Self.maps(side: 96, domain: domain)
        let lookup = StructureLookup(structures: [], upkeep: 0)
        let trunks = TreeTrunks(maps: maps, structures: lookup, seed: seed, domain: domain, seaLevel: 0)

        let library = try device.makeLibrary(source: terrainShaderSource + floraShaderSource + Self.probeSource,
                                             options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "trunkProbe")))
        let biomes = try FloraRenderer.biomeTextures(device: device, maps: maps)
        let structureBuffer = try lookup.makeBuffer(device: device)
        var params = [SIMD4<Float>](repeating: .zero, count: 6)
        params.append(SIMD4(Float(Communities.canopyCell), Float(Communities.shrubCell), 0, 0))
        params.append(SIMD4(0, 0, 0, Float(domain)))
        params.append(.zero)
        params.append(.zero)
        params.append(SIMD4(0, 0, 0, Float(seed % 65536)))
        params += FloraRenderer.scatterTables()
        let side = 256
        let out = try XCTUnwrap(device.makeBuffer(length: side * side * 16, options: .storageModeShared))
        let queue = try XCTUnwrap(device.makeCommandQueue())

        var compared = 0, plants = 0, mismatches: [String] = []
        // Patches across the domain, both layers.
        for (layer, origin) in [(0, SIMD2<Int32>(10, 20)), (0, SIMD2<Int32>(500, 300)), (1, SIMD2<Int32>(40, 1200)),
                                (1, SIMD2<Int32>(900, 100))] {
            var grid = SIMD4<Int32>(origin.x, origin.y, Int32(layer), Int32(side))
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            enc.setComputePipelineState(pipeline)
            enc.setBytes(&params, length: params.count * 16, index: 0)
            enc.setBuffer(out, offset: 0, index: 1)
            enc.setBytes(&grid, length: 16, index: 2)
            enc.setBuffer(structureBuffer, offset: 0, index: 20)
            enc.setTextures(biomes, range: 0..<3)
            enc.dispatchThreads(MTLSize(width: side, height: side, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            let gpu = out.contents().bindMemory(to: SIMD4<Float>.self, capacity: side * side)
            for j in 0..<side {
                for i in 0..<side {
                    let g = gpu[j * side + i]
                    let cell = SIMD2<Int32>(origin.x + Int32(i), origin.y + Int32(j))
                    let (xy, h) = trunks.position(canopy: layer == 0, cell: cell)
                    XCTAssertEqual(xy, SIMD2(g.x, g.y), "cell \(cell)")
                    let cpu = trunks.pick(canopy: layer == 0, xy: xy, hash: h)
                    compared += 1
                    if g.z >= 0 { plants += 1 }
                    if (cpu?.plant.rawValue ?? -1) != Int(g.z) || abs(Float(cpu?.height ?? 0) - g.w) > 1e-3 {
                        mismatches.append("layer \(layer) cell \(cell): CPU \(String(describing: cpu)), GPU \(g)")
                    }
                }
            }
        }
        // Plenty of plants were picked, and the CPU agrees with the GPU on (nearly) every cell:
        // a pick that sits on a threshold to float rounding may go either way.
        print("trunk pick: \(compared) cells, \(plants) plants, \(mismatches.count) mismatches")
        XCTAssertGreaterThan(plants, compared / 10)
        XCTAssertLessThanOrEqual(mismatches.count, compared / 10_000, mismatches.prefix(10).joined(separator: "\n"))
    }

    func testTrunksNearAPointAreTheBlockingPlants() {
        let domain = 4000.0
        let trunks = TreeTrunks(maps: Self.maps(side: 96, domain: domain), structures: StructureLookup(structures: [], upkeep: 0),
                                seed: 7, domain: domain, seaLevel: 0)
        var found: [TreeTrunks.Trunk] = []
        for k in 0..<20 {
            found += trunks.trunks(x: 300 + Double(k) * 150, y: 1700, radius: 10, ground: { _, _ in (50, 0, 0, 0) })
        }
        XCTAssertFalse(found.isEmpty)
        for t in found {
            XCTAssertNotNil(t.plant.trunkRadius)
            XCTAssertGreaterThan(t.radius, 0.05)
            XCTAssertLessThan(t.radius, 0.8)
        }
        // In the sea, none.
        XCTAssertTrue(trunks.trunks(x: 1000, y: 1700, radius: 10, ground: { _, _ in (-2, 0, 0, 0) }).isEmpty)
    }

    /// None on bare rock; on the crest band only the shrubs' (floraGroundTakes).
    func testTrunksGiveWayToRockAndTheCrestBand() {
        let domain = 4000.0
        let trunks = TreeTrunks(maps: Self.maps(side: 96, domain: domain), structures: StructureLookup(structures: [], upkeep: 0),
                                seed: 7, domain: domain, seaLevel: 0)
        func all(_ rock: Double, _ band: Double) -> [TreeTrunks.Trunk] {
            (0..<40).flatMap { k in
                trunks.trunks(x: 200 + Double(k) * 90, y: 1700, radius: 12, ground: { _, _ in (50, 0, rock, band) })
            }
        }
        let open = all(0, 0)
        XCTAssertTrue(all(1, 0).isEmpty, "bare rock")
        let crest = all(0, 1)
        XCTAssertFalse(crest.isEmpty)
        XCTAssertLessThan(crest.count, open.count)
        // What stands on the band (the shrub layer) stood there anyway.
        for t in crest { XCTAssertTrue(open.contains(t)) }
    }
}
