import Metal
import XCTest
@testable import Engine

/// What the canopy shading continues the stand patches with (FloraRenderer.patchMeans): per
/// community, the mean linear colour and AO of its patch views, weighted by coverage, so
/// clear texels lend nothing.
final class PatchMeansTests: XCTestCase {
    func texture(_ device: MTLDevice, _ format: MTLPixelFormat, layers: Int, side: Int) throws -> MTLTexture {
        let desc = MTLTextureDescriptor()
        desc.textureType = .type2DArray
        desc.pixelFormat = format
        desc.width = side
        desc.height = side
        desc.arrayLength = layers
        desc.storageMode = .shared
        return try XCTUnwrap(device.makeTexture(descriptor: desc))
    }

    func testCoverageWeightedLinearMeanPerCommunity() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let views = FloraRenderer.impostorViews, side = 4
        let albedo = try texture(device, .rgba8Unorm_srgb, layers: 2 * views, side: side)
        let normal = try texture(device, .rgba8Unorm, layers: 2 * views, side: side)
        for layer in 0..<(2 * views) {
            var a = [UInt8](repeating: 0, count: side * side * 4), n = a
            for p in 0..<(side * side) {
                if layer < views {
                    // Community 0: half its texels sRGB 188 (linear 0.5) at full cover, AO 1;
                    // the rest a clear red that must count for nothing.
                    let covered = p % 2 == 0
                    a[p * 4 ..< p * 4 + 4] = covered ? [188, 188, 188, 255] : [255, 0, 0, 0]
                    n[p * 4 + 2] = covered ? 255 : 0
                } else {
                    // Community 1: black at full cover, white at a third of it; AO 0.6.
                    a[p * 4 ..< p * 4 + 4] = p % 2 == 0 ? [0, 0, 0, 255] : [255, 255, 255, 85]
                    n[p * 4 + 2] = 153
                }
            }
            albedo.replace(region: MTLRegionMake2D(0, 0, side, side), mipmapLevel: 0, slice: layer,
                           withBytes: a, bytesPerRow: side * 4, bytesPerImage: side * side * 4)
            normal.replace(region: MTLRegionMake2D(0, 0, side, side), mipmapLevel: 0, slice: layer,
                           withBytes: n, bytesPerRow: side * 4, bytesPerImage: side * side * 4)
        }
        let means = FloraRenderer.patchMeans(albedo: albedo, normal: normal)
        XCTAssertEqual(means.count, 2)
        XCTAssertEqual(means[0].x, 0.5029, accuracy: 0.002)
        XCTAssertEqual(means[0].y, means[0].x, accuracy: 1e-6)
        XCTAssertEqual(means[0].w, 1, accuracy: 1e-4)
        // White weighted 1/3 against black at 1: a quarter.
        XCTAssertEqual(means[1].x, 0.25, accuracy: 0.002)
        XCTAssertEqual(means[1].w, 0.6, accuracy: 0.002)
    }
}
