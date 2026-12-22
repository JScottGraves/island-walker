import XCTest
import Metal
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import simd
@testable import IslandCore
@testable import Engine

/// Textured models' maps on the GPU (ModelTextures): images decoded into one array per kind
/// of map, a table of sets with their factors and layers, shared by the buildings and the
/// walker.
final class ModelTexturesTests: XCTestCase {
    /// A side² PNG of one colour (RGB, sRGB).
    static func png(side: Int, rgb: (UInt8, UInt8, UInt8)) -> Data {
        var pixels = [UInt8]()
        for _ in 0..<(side * side) { pixels += [rgb.0, rgb.1, rgb.2, 255] }
        let space = CGColorSpace(name: CGColorSpace.sRGB)!
        let ctx = CGContext(data: &pixels, width: side, height: side, bitsPerComponent: 8, bytesPerRow: side * 4, space: space,
                            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        let image = ctx.makeImage()!
        let out = NSMutableData()
        let dest = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, image, nil)
        CGImageDestinationFinalize(dest)
        return out as Data
    }

    func library() -> ModelTextures.Library {
        var model = try! StructureModel(glb: TexturedGLB.make())
        // Real images in place of the test's stand-in bytes: red base colour, a flat normal map.
        model.images = [.init(data: Self.png(side: 8, rgb: (255, 0, 0)), mimeType: "image/png"),
                        .init(data: Self.png(side: 4, rgb: (128, 128, 255)), mimeType: "image/png")]
        var lib = ModelTextures.Library()
        _ = lib.add(model)
        return lib
    }

    func testLayersPerKindAndSetTable() {
        let (layers, sets) = library().layout()
        // Image 0 is the base colour and the occlusion; image 1 the normal, metal-rough and emissive.
        XCTAssertEqual(layers[ModelTextures.Kind.baseColor.rawValue], [0])
        XCTAssertEqual(layers[ModelTextures.Kind.normal.rawValue], [1])
        XCTAssertEqual(layers[ModelTextures.Kind.metallicRoughness.rawValue], [1])
        XCTAssertEqual(layers[ModelTextures.Kind.occlusion.rawValue], [0])
        XCTAssertEqual(layers[ModelTextures.Kind.emissive.rawValue], [1])
        XCTAssertEqual(sets.count, 2)
        XCTAssertEqual(sets[0].layers, SIMD4(0, 0, 0, 0))
        XCTAssertEqual(sets[0].layers2.x, 0)
        XCTAssertEqual(sets[0].params, SIMD4(0.75, 0.5, 0.6, 0.3))
        XCTAssertEqual(sets[0].emissive, SIMD4(4, 2, 1, 0.8))
        // pbr_steel: factors only, opaque.
        XCTAssertEqual(sets[1].layers, SIMD4(repeating: -1))
        XCTAssertEqual(sets[1].layers2.x, -1)
        XCTAssertEqual(sets[1].params.w, -1)
        // The relief's depth (Material_0's extras), 0 where there's none.
        XCTAssertEqual(sets[0].relief.x, 0.025, accuracy: 1e-6)
        XCTAssertEqual(sets[1].relief.x, 0)
        XCTAssertEqual(MemoryLayout<ModelTextures.SetGPU>.stride, 96, "TextureSetGPU in MSL")
    }

    /// Two models' sets join one library, the second's moved past the first's.
    func testLibraryOffsetsSetsAndImages() throws {
        let model = try StructureModel(glb: TexturedGLB.make())
        var lib = ModelTextures.Library()
        XCTAssertEqual(lib.add(model), 0)
        XCTAssertEqual(lib.add(model), 2)
        XCTAssertEqual(lib.images.count, 4)
        XCTAssertEqual(lib.sets[2].baseColor, 2)
        XCTAssertEqual(lib.sets[2].normal, 3)
    }

    /// Texel (0, 0) of each layer of an array, as stored.
    func texel(_ texture: MTLTexture, slice: Int, device: MTLDevice, queue: MTLCommandQueue) -> [UInt8] {
        let buffer = device.makeBuffer(length: 4, options: .storageModeShared)!
        let cmd = queue.makeCommandBuffer()!
        let blit = cmd.makeBlitCommandEncoder()!
        blit.copy(from: texture, sourceSlice: slice, sourceLevel: 0, sourceOrigin: MTLOrigin(),
                  sourceSize: MTLSize(width: 1, height: 1, depth: 1), to: buffer, destinationOffset: 0,
                  destinationBytesPerRow: 4, destinationBytesPerImage: 4)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: UInt8.self), count: 4))
    }

    func testDecodesIntoArrays() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { throw XCTSkip("no Metal device") }
        let textures = try ModelTextures(device: device, queue: queue, library: library())
        XCTAssertEqual(textures.arrays.count, 5)
        let base = textures.arrays[ModelTextures.Kind.baseColor.rawValue]
        XCTAssertEqual(base.pixelFormat, .rgba8Unorm_srgb)
        XCTAssertEqual(base.width, 8)
        XCTAssertGreaterThan(base.mipmapLevelCount, 1)
        XCTAssertEqual(texel(base, slice: 0, device: device, queue: queue), [255, 0, 0, 255])
        // The normal map kept as data, not converted.
        let normal = textures.arrays[ModelTextures.Kind.normal.rawValue]
        XCTAssertEqual(normal.pixelFormat, .rgba8Unorm)
        let n = texel(normal, slice: 0, device: device, queue: queue)
        XCTAssertEqual(Int(n[0]), 128, accuracy: 1)
        XCTAssertEqual(Int(n[1]), 128, accuracy: 1)
        XCTAssertEqual(n[2], 255)
        XCTAssertEqual(textures.setCount, 2)
    }

    /// Nothing textured: 1×1 placeholders, so the shading pipelines still have their slots.
    func testEmptyLibraryBindsPlaceholders() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { throw XCTSkip("no Metal device") }
        let textures = try ModelTextures(device: device, queue: queue, library: .init())
        XCTAssertEqual(textures.arrays.map(\.width), [1, 1, 1, 1, 1])
        XCTAssertEqual(textures.setCount, 0)
    }

    /// The buildings gather the textured models' sets, and the hangar and the flat-colour
    /// models keep −1 (as before).
    func testFlatModelsHaveNoSets() throws {
        let shack = Structure(id: "t", kind: "pilot-shack", x: 0, y: 0, heading: 0, elevation: 0, slope: 0, zones: [],
                              properties: ["model": "pilot-shack"])
        let mesh = try XCTUnwrap(BuildingRenderer.mesh([shack]))
        XCTAssertTrue(mesh.textures.isEmpty)
        XCTAssertEqual(mesh.maskedFrom, mesh.indices.count)
        XCTAssertTrue(mesh.vertices.allSatisfy { $0.surface.z == -1 })
    }

    /// The rays' triangles leave out untraced ones (the Meshy hangar's inside skin) and keep
    /// everything else, the procedural hangar whole.
    func testTracedIndicesLeaveOutUntracedTriangles() throws {
        let hangar = Structure(id: "hangar-1", kind: "hangar", x: 0, y: 0, heading: 0, elevation: 0, slope: 0, zones: [],
                               properties: ["model": "hangar"])
        let mesh = try XCTUnwrap(BuildingRenderer.mesh([hangar]))
        XCTAssertGreaterThan(mesh.tracedIndices.count, mesh.indices.count / 3)
        XCTAssertLessThan(mesh.tracedIndices.count, mesh.indices.count * 2 / 3)
        XCTAssertEqual(mesh.tracedIndices.count % 3, 0)
        let plain = Structure(id: "hangar-1", kind: "hangar", x: 0, y: 0, heading: 0, elevation: 0, slope: 0, zones: [])
        let whole = try XCTUnwrap(BuildingRenderer.mesh([plain]))
        XCTAssertEqual(whole.tracedIndices, whole.indices)
    }

    /// Models from elsewhere (a Meshy export, Blender's own glTF export of a textured mesh):
    /// set ISLAND_SAMPLE_MODELS to a folder of .glb files to load each and decode its maps.
    func testSampleModels() throws {
        guard let folder = ProcessInfo.processInfo.environment["ISLAND_SAMPLE_MODELS"] else {
            throw XCTSkip("ISLAND_SAMPLE_MODELS not set")
        }
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { throw XCTSkip("no Metal device") }
        let files = try FileManager.default.contentsOfDirectory(atPath: folder).filter { $0.hasSuffix(".glb") || $0.hasSuffix(".gltf") }
        XCTAssertFalse(files.isEmpty)
        for f in files {
            let model = try StructureModel(contentsOf: URL(fileURLWithPath: folder).appendingPathComponent(f))
            XCTAssertFalse(model.textureSets.isEmpty, f)
            XCTAssertTrue(model.mesh.vertices.contains { $0.material == .textured }, f)
            var lib = ModelTextures.Library()
            _ = lib.add(model)
            for image in lib.images { XCTAssertNotNil(ModelTextures.cgImage(image), "\(f): \(image.mimeType ?? "?")") }
            let textures = try ModelTextures(device: device, queue: queue, library: lib)
            print("\(f): \(model.mesh.triangleCount) triangles, \(model.images.count) images, \(model.textureSets.count) sets, arrays \(textures.arrays.map { "\($0.width)x\($0.arrayLength)" })")
        }
    }
}
