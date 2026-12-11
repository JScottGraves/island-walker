import Metal
import XCTest
import Flora
@testable import Engine

/// The blade clusters' atlas (GroundCoverRenderer.Clusters.bake): every kind's side and top
/// cards hold some grass (sparse kinds little: kawelu's few bunches cover about 1 %), and the mips keep the cards' alpha-tested coverage, so a cluster
/// does not thin out or thicken as it recedes.
final class ClusterAtlasTests: XCTestCase {
    func coverage(_ t: MTLTexture, layer: Int, level: Int) -> Double {
        let n = max(t.width >> level, 1)
        var bytes = [UInt8](repeating: 0, count: n * n * 4)
        t.getBytes(&bytes, bytesPerRow: n * 4, bytesPerImage: n * n * 4,
                   from: MTLRegionMake2D(0, 0, n, n), mipmapLevel: level, slice: layer)
        var shown = 0
        for i in stride(from: 3, to: bytes.count, by: 4) where bytes[i] >= 128 { shown += 1 }
        return Double(shown) / Double(n * n)
    }

    func testEveryCardHoldsGrassAndTheMipsKeepItsCoverage() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let source = terrainShaderSource + floraShaderSource + groundCoverShaderSource + groundClusterShaderSource
        let library = try device.makeLibrary(source: source, options: MTLCompileOptions())
        let (atlas, _) = try GroundCoverRenderer.Clusters.bake(device: device, library: library)
        for kind in GroundCover.Clusters.Kind.allCases {
            for view in 0..<2 {
                let layer = kind.rawValue * 2 + view
                let full = coverage(atlas, layer: layer, level: 0)
                XCTAssert(full > 0.005 && full < 0.95, "\(kind) \(view == 0 ? "side" : "top") covers \(full)")
                for level in [2, 4] {
                    let c = coverage(atlas, layer: layer, level: level)
                    XCTAssertEqual(c, full, accuracy: 0.1, "\(kind) \(view == 0 ? "side" : "top") mip \(level)")
                }
            }
        }
    }
}
