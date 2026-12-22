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

/// The coarser stand-patch levels (FloraRenderer.bakeMerged): baked from the level below's
/// cards, each child where floraPatches would scatter it, so the merged card shows the same
/// stand.
final class PatchMergeTests: XCTestCase {
    func testMergedPatchShowsEveryChildCardFromAbove() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let library = try device.makeLibrary(source: terrainShaderSource + floraShaderSource, options: MTLCompileOptions())
        let views = FloraRenderer.impostorViews, side = 16
        // One community whose child card is opaque all over, its normal straight at the viewer.
        let (albedo, normal) = try FloraRenderer.viewArrays(device: device, layers: views, label: "test", size: side)
        let a = [UInt8](repeating: 0, count: side * side * 4).enumerated().map { $0.offset % 4 == 3 ? 255 : 120 }
        let n: [UInt8] = (0..<(side * side)).flatMap { _ -> [UInt8] in [128, 128, 200, 255] }
        for layer in 0..<views {
            for level in 0..<albedo.mipmapLevelCount {
                let m = side >> level
                albedo.replace(region: MTLRegionMake2D(0, 0, m, m), mipmapLevel: level, slice: layer, withBytes: a.map(UInt8.init),
                               bytesPerRow: m * 4, bytesPerImage: m * m * 4)
                normal.replace(region: MTLRegionMake2D(0, 0, m, m), mipmapLevel: level, slice: layer, withBytes: n,
                               bytesPerRow: m * 4, bytesPerImage: m * m * 4)
            }
        }
        let cell: Float = 12, size = 64
        let child = SIMD4<Float>(1, 1, 2, 1)   // half-width, cover, height, sphere radius
        let merged = try FloraRenderer.bakeMerged(device: device, library: library, children: (albedo, normal, [child]),
                                                  childCell: cell, cover: nil, size: size)
        let e = merged.extents[0]
        // Children 1.5 cells out each way (±45% jitter, so cards never line up in rows), plus their own half-width.
        let diagonal = Float(2).squareRoot() * cell
        XCTAssertGreaterThan(e.x, 0.8 * 1.5 * diagonal)
        XCTAssertLessThan(e.x, 1.95 * diagonal + 1.2)
        XCTAssertEqual(e.z, 2.3, accuracy: 0.31)
        // Straight down (the middle view): 16 separate cards of ±radius × scale.
        let top = (FloraRenderer.impostorGrid / 2) * (FloraRenderer.impostorGrid + 1)
        var texels = [UInt8](repeating: 0, count: size * size * 4), normals = texels
        merged.albedo.getBytes(&texels, bytesPerRow: size * 4, bytesPerImage: size * size * 4,
                               from: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0, slice: top)
        merged.normal.getBytes(&normals, bytesPerRow: size * 4, bytesPerImage: size * size * 4,
                               from: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0, slice: top)
        let covered = (0..<(size * size)).filter { texels[$0 * 4 + 3] == 255 }
        let texel = 2 * e.w / Float(size)
        let expected = 16 * pow(2 * child.w / texel, 2)
        XCTAssertGreaterThan(Float(covered.count), 0.5 * expected)
        XCTAssertLessThan(Float(covered.count), 1.6 * expected)
        // The cards' normal, straight at the viewer, stays so whichever way each is turned.
        for p in covered {
            XCTAssertEqual(Float(normals[p * 4]), 128, accuracy: 3)
            XCTAssertEqual(Float(normals[p * 4 + 1]), 128, accuracy: 3)
            XCTAssertEqual(Float(normals[p * 4 + 2]), 200, accuracy: 2)
            XCTAssertEqual(normals[p * 4 + 3], 255)
        }
    }
}

/// The coarsest level as the canopy shading past it sees it (FloraRenderer.patchViewStats):
/// per view, the share of rays into the canopy layer that meet leaves, and the leaves' mean
/// world normal.
final class PatchViewStatsTests: XCTestCase {
    func testLeavesFacingEachViewGiveThatViewsDirection() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let views = FloraRenderer.impostorViews, side = 16
        let (albedo, normal) = try FloraRenderer.viewArrays(device: device, layers: views, label: "test", size: side)
        // Opaque over the left half of every image, each texel's normal straight at the viewer, AO 0.6.
        let a: [UInt8] = (0..<(side * side)).flatMap { p -> [UInt8] in p % side < side / 2 ? [188, 188, 188, 255] : [0, 0, 0, 0] }
        let n: [UInt8] = (0..<(side * side)).flatMap { _ -> [UInt8] in [128, 128, 153, 255] }
        for layer in 0..<views {
            albedo.replace(region: MTLRegionMake2D(0, 0, side, side), mipmapLevel: 0, slice: layer, withBytes: a,
                           bytesPerRow: side * 4, bytesPerImage: side * side * 4)
            normal.replace(region: MTLRegionMake2D(0, 0, side, side), mipmapLevel: 0, slice: layer, withBytes: n,
                           bytesPerRow: side * 4, bytesPerImage: side * side * 4)
        }
        // A 12 m cell, 10 m tall, in a sphere wide enough for every view's rays through it.
        let stats = FloraRenderer.patchViewStats(albedo: albedo, normal: normal, extents: [SIMD4(8.5, 1, 10, 12)], cell: 12)
        XCTAssertEqual(stats.count, 2 * views)
        for v in 0..<views {
            let d = FloraRenderer.impostorView(v).d
            let colour = stats[2 * v], leaves = stats[2 * v + 1]
            XCTAssertEqual(colour.x, 0.5029, accuracy: 0.002)
            // About half the rays through the box meet leaves (the image's left half).
            XCTAssertGreaterThan(colour.w, 0.3, "view \(v)")
            XCTAssertLessThan(colour.w, 0.7, "view \(v)")
            XCTAssertEqual(leaves.x, d.x, accuracy: 0.01)
            XCTAssertEqual(leaves.y, d.y, accuracy: 0.01)
            XCTAssertEqual(leaves.z, d.z, accuracy: 0.01)
            XCTAssertEqual(leaves.w, 0.6, accuracy: 0.002)
        }
    }
}
