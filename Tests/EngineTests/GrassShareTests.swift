import Metal
import XCTest
import IslandCore
@testable import Engine

/// The edge of a structure's grass-only ground against the natural ground
/// (structureGrassShare): feathered in lobes over 10–25 m, not ruled along the zone's box.
final class GrassShareTests: XCTestCase {
    let strip = Structure(id: "airstrip-1", kind: "airstrip", x: 33285, y: 18405, heading: 61, elevation: 22.2, slope: 0.0141,
                          zones: [
                            StructureZone(name: "runway", halfLength: 750, halfWidth: 15, surface: .paved, plants: .none, graded: true),
                            StructureZone(name: "strip", halfLength: 810, halfWidth: 45, surface: .mownGrass, plants: .grassOnly, graded: true),
                          ],
                          embankment: 20, properties: ["upkeep": "0.3"])

    /// The grass-only share at (u, v) round the strip, the upkeep it reports and the mown share.
    func shares(_ points: [SIMD2<Double>]) throws -> [SIMD4<Float>] {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let probe = """
        kernel void grassProbe(const device uchar *sm [[buffer(20)]], const device float2 *points [[buffer(1)]],
                               device float4 *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
            float upkeep;
            float g = structureGrassShare(sm, points[i], upkeep);
            out[i] = float4(g, upkeep, structureMownShare(structureAt(sm, points[i]), points[i]), 0.0);
        }
        """
        let source = terrainShaderSource + floraShaderSource + groundCoverShaderSource + oceanShaderSource + probe
        let library = try device.makeLibrary(source: source, options: MTLCompileOptions())
        let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "grassProbe")!)
        let bytes = StructureLookup(structures: [strip]).bytes()
        let sm = bytes.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        let world = points.map { p -> SIMD2<Float> in let w = strip.world(u: p.x, v: p.y); return SIMD2(Float(w.x), Float(w.y)) }
        let pb = world.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        let out = device.makeBuffer(length: points.count * 16, options: .storageModeShared)!
        let cmd = device.makeCommandQueue()!.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(sm, offset: 0, index: 20)
        enc.setBuffer(pb, offset: 0, index: 1)
        enc.setBuffer(out, offset: 0, index: 2)
        enc.dispatchThreads(MTLSize(width: points.count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let o = out.contents().bindMemory(to: SIMD4<Float>.self, capacity: points.count)
        return Array(UnsafeBufferPointer(start: o, count: points.count))
    }

    /// Across an edge `edge` m out from the centre line, every 0.5 m, at stations every 5 m
    /// along 1 km of the strip's side: where `pick` crosses a half wanders over 10–40 m, and
    /// it never steps from 0.9 to 0.1 in under 2.5 m (`meanWidth` on average).
    func checkFeathered(edge: Double, inside: Double = 32, meanWidth: Double = 8, _ pick: (SIMD4<Float>) -> Float, _ what: String) throws {
        let stations = stride(from: -500.0, through: 500.0, by: 5.0).map { $0 }
        let offsets = stride(from: -inside, through: 32.0, by: 0.5).map { $0 }
        var points: [SIMD2<Double>] = []
        for u in stations { for o in offsets { points.append(SIMD2(u, edge + o)) } }
        let got = try shares(points)
        var halfway: [Double] = []
        var widths: [Double] = []
        for i in stations.indices {
            let row = got[(i * offsets.count)..<((i + 1) * offsets.count)].map { Double(pick($0)) }
            XCTAssertEqual(row.first!, 1, accuracy: 1e-4, "\(what) deep inside")
            XCTAssertEqual(row.last!, 0, accuracy: 1e-4, "\(what) well outside")
            if let k = row.firstIndex(where: { $0 < 0.5 }) { halfway.append(offsets[k]) }
            let a = row.firstIndex(where: { $0 < 0.9 }) ?? 0, b = row.lastIndex(where: { $0 > 0.1 }) ?? 0
            widths.append(offsets[b] - offsets[a])
        }
        let spread = halfway.max()! - halfway.min()!
        XCTAssertGreaterThan(spread, 10, "\(what): the half line wanders \(spread) m")
        XCTAssertLessThan(spread, 40, what)
        XCTAssertGreaterThan(widths.min()!, 2.5, what)
        XCTAssertGreaterThan(widths.reduce(0, +) / Double(widths.count), meanWidth, "\(what): mean width")
    }

    /// The cut-and-fill slopes' outer edge, and the upkeep they report.
    func testSlopesEdgeIsFeatheredInLobes() throws {
        try checkFeathered(edge: strip.gradedHalfWidth + strip.embankment, { $0.x }, "grass-only share")
        let got = try shares([SIMD2(0, strip.gradedHalfWidth + 5)])
        XCTAssertEqual(got[0].y, 0.3, accuracy: 1e-4, "the strip's upkeep")
    }

    /// The graded strip's lawn edge against its slopes (the harsh line along the strip).
    func testLawnEdgeIsFeatheredInLobes() throws {
        // (Not into the runway, 30 m in.)
        try checkFeathered(edge: strip.gradedHalfWidth, inside: 22, meanWidth: 6, { $0.z }, "mown share")
    }
}
