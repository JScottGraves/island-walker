#if canImport(MetalKit)
import Foundation
import Metal
import CoreGraphics
import ImageIO
import simd
import IslandCore

/// The textures of models drawn from their own glTF PBR maps (StructureModel's `textured`
/// material: Meshy exports and any other textured glTF), for BuildingShaders' kTextured.
///
/// Every map of a kind goes into one texture2d_array (base colour and emissive in sRGB;
/// normal, metal-rough and occlusion as data), each image resampled to the array's size
/// (the largest of its images, at most `maxSize`), with mips, read trilinear and anisotropic.
/// A table of texture sets (`SetGPU`) gives each set its factors and its layer in each
/// array (−1: none). The shading pass reads them at textures 24–28 and buffer 16.
final class ModelTextures {
    /// The maps' arrays, in binding order (textures 24…28).
    enum Kind: Int, CaseIterable {
        case baseColor = 0, normal, metallicRoughness, occlusion, emissive
        var srgb: Bool { self == .baseColor || self == .emissive }
    }
    static let firstTextureIndex = 24
    static let setsBufferIndex = 16
    /// The largest an array's layers are (texels a side).
    static let maxSize = 2048

    /// TextureSet in MSL.
    struct SetGPU: Equatable {
        var baseColorFactor: SIMD4<Float>
        /// rgb: emissive factor (times strength); w: the normal map's scale.
        var emissive: SIMD4<Float>
        /// metallic, roughness, occlusion strength, alpha cutoff (−1: opaque).
        var params: SIMD4<Float>
        /// Layers: base colour, normal, metal-rough, occlusion (−1: none).
        var layers: SIMD4<Int32>
        /// Layer: emissive (−1: none); the rest spare.
        var layers2: SIMD4<Int32>
        /// x: the relief's depth (m) in the metal-rough map's red, 0: none; the rest spare.
        var relief = SIMD4<Float>(repeating: 0)
    }

    /// Every model's images and texture sets gathered into one, set indices offset per model.
    struct Library {
        var images: [StructureModel.ModelImage] = []
        var sets: [StructureModel.TextureSet] = []

        /// Adds a model's images and sets; returns the offset its vertices' sets move by.
        mutating func add(_ model: StructureModel) -> Int {
            let imageBase = images.count, setBase = sets.count
            images += model.images
            for var s in model.textureSets {
                s.baseColor = s.baseColor.map { $0 + imageBase }
                s.metallicRoughness = s.metallicRoughness.map { $0 + imageBase }
                s.normal = s.normal.map { $0 + imageBase }
                s.occlusion = s.occlusion.map { $0 + imageBase }
                s.emissive = s.emissive.map { $0 + imageBase }
                sets.append(s)
            }
            return setBase
        }

        var isEmpty: Bool { sets.isEmpty }

        /// Each kind's images in layer order, and each set's layers.
        func layout() -> (layers: [[Int]], sets: [SetGPU]) {
            var layers = [[Int]](repeating: [], count: Kind.allCases.count)
            func layer(_ image: Int?, _ kind: Kind) -> Int32 {
                guard let image else { return -1 }
                if let k = layers[kind.rawValue].firstIndex(of: image) { return Int32(k) }
                layers[kind.rawValue].append(image)
                return Int32(layers[kind.rawValue].count - 1)
            }
            let gpu = sets.map { s in
                SetGPU(baseColorFactor: s.baseColorFactor,
                       emissive: SIMD4(s.emissiveFactor, s.normalScale),
                       params: SIMD4(s.metallicFactor, s.roughnessFactor, s.occlusionStrength, s.alphaCutoff ?? -1),
                       layers: SIMD4(layer(s.baseColor, .baseColor), layer(s.normal, .normal),
                                     layer(s.metallicRoughness, .metallicRoughness), layer(s.occlusion, .occlusion)),
                       layers2: SIMD4(layer(s.emissive, .emissive), 0, 0, 0),
                       relief: SIMD4(s.reliefDepth ?? 0, 0, 0, 0))
            }
            return (layers, gpu)
        }
    }

    let arrays: [MTLTexture]
    let sets: MTLBuffer
    let setCount: Int

    /// The library's maps on the GPU; an empty library gives 1×1 placeholders (the shading
    /// pipelines read the slots whether or not anything is textured).
    init(device: MTLDevice, queue: MTLCommandQueue, library: Library, maxSize: Int = ModelTextures.maxSize) throws {
        let (layers, gpu) = library.layout()
        // Decode every image used once, at the size of each array it's in.
        var arrays: [MTLTexture] = []
        guard let cmd = queue.makeCommandBuffer(), let blit = cmd.makeBlitCommandEncoder() else {
            throw RendererError.setup("model textures")
        }
        var staging: [MTLBuffer] = []
        for kind in Kind.allCases {
            let images = layers[kind.rawValue]
            let decoded: [CGImage?] = images.map { Self.cgImage(library.images[$0]) }
            for (k, image) in decoded.enumerated() where image == nil {
                print("model textures: can't decode image \(images[k]) (\(library.images[images[k]].mimeType ?? "unknown type")); drawn white")
            }
            let side = decoded.compactMap { $0.map { Swift.max($0.width, $0.height) } }.max().map { Swift.min($0, maxSize) } ?? 1
            let desc = MTLTextureDescriptor()
            desc.textureType = .type2DArray
            desc.pixelFormat = kind.srgb ? .rgba8Unorm_srgb : .rgba8Unorm
            desc.width = side
            desc.height = side
            desc.arrayLength = Swift.max(images.count, 1)
            desc.mipmapLevelCount = Int(log2(Double(side))) + 1
            desc.usage = .shaderRead
            desc.storageMode = .private
            guard let texture = device.makeTexture(descriptor: desc) else { throw RendererError.setup("model texture array") }
            texture.label = "model maps \(kind)"
            let count = Swift.max(images.count, 1)
            var pixels = [[UInt8]](repeating: [], count: count)
            DispatchQueue.concurrentPerform(iterations: count) { k in
                let image = k < decoded.count ? decoded[k] : nil
                pixels[k] = image.flatMap { Self.rgba($0, side: side, colour: kind.srgb) } ?? Self.placeholder(kind, side: side)
            }
            for k in 0..<count {
                guard let buffer = device.makeBuffer(bytes: pixels[k], length: pixels[k].count, options: .storageModeShared) else {
                    throw RendererError.setup("model texture upload")
                }
                staging.append(buffer)
                blit.copy(from: buffer, sourceOffset: 0, sourceBytesPerRow: side * 4, sourceBytesPerImage: side * side * 4,
                          sourceSize: MTLSize(width: side, height: side, depth: 1), to: texture, destinationSlice: k,
                          destinationLevel: 0, destinationOrigin: MTLOrigin())
            }
            if desc.mipmapLevelCount > 1 { blit.generateMipmaps(for: texture) }
            arrays.append(texture)
        }
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        _ = staging
        self.arrays = arrays
        let table = gpu.isEmpty ? [SetGPU(baseColorFactor: .one, emissive: .zero, params: SIMD4(0, 1, 1, -1),
                                          layers: SIMD4(repeating: -1), layers2: SIMD4(repeating: -1))] : gpu
        guard let b = device.makeBuffer(bytes: table, length: table.count * MemoryLayout<SetGPU>.stride,
                                        options: .storageModeShared) else { throw RendererError.setup("texture sets") }
        b.label = "texture sets"
        sets = b
        setCount = gpu.count
    }

    /// Binds the arrays and the set table for buildingFragment.
    func bind(_ enc: MTLRenderCommandEncoder) {
        enc.setFragmentTextures(arrays, range: Self.firstTextureIndex..<(Self.firstTextureIndex + arrays.count))
        enc.setFragmentBuffer(sets, offset: 0, index: Self.setsBufferIndex)
    }

    /// Also for a prepass that cuts out MASK materials (base colour and the table).
    func bindForMask(_ enc: MTLRenderCommandEncoder) {
        enc.setFragmentTexture(arrays[Kind.baseColor.rawValue], index: Self.firstTextureIndex)
        enc.setFragmentBuffer(sets, offset: 0, index: Self.setsBufferIndex)
    }

    // ---- Decoding ----

    static func cgImage(_ image: StructureModel.ModelImage) -> CGImage? {
        guard let src = CGImageSourceCreateWithData(image.data as CFData, nil) else { return nil }
        return CGImageSourceCreateImageAtIndex(src, 0, [kCGImageSourceShouldCacheImmediately: true] as CFDictionary)
    }

    /// The image as side² RGBA8, unpremultiplied. Colour maps are converted to sRGB; data maps
    /// (normals, metal-rough, occlusion) keep their values as stored: drawn in their own
    /// colour space, so nothing converts them (grey ones spread to RGB as they are).
    static func rgba(_ image: CGImage, side: Int, colour: Bool) -> [UInt8]? {
        let gray = image.colorSpace?.model == .monochrome
        let space: CGColorSpace?
        if colour { space = CGColorSpace(name: CGColorSpace.sRGB) }
        else if gray { space = image.colorSpace }
        else if let own = image.colorSpace, own.model == .rgb { space = own }
        else { space = CGColorSpace(name: CGColorSpace.sRGB) }
        guard let space else { return nil }
        let rect = CGRect(x: 0, y: 0, width: side, height: side)
        if gray && !colour {
            var g = [UInt8](repeating: 0, count: side * side)
            let ok: Bool = g.withUnsafeMutableBytes { buf in
                guard let ctx = CGContext(data: buf.baseAddress, width: side, height: side, bitsPerComponent: 8,
                                          bytesPerRow: side, space: space, bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return false }
                ctx.interpolationQuality = .high
                ctx.draw(image, in: rect)
                return true
            }
            guard ok else { return nil }
            var out = [UInt8](repeating: 255, count: side * side * 4)
            for i in 0..<(side * side) { out[4 * i] = g[i]; out[4 * i + 1] = g[i]; out[4 * i + 2] = g[i] }
            return out
        }
        var pixels = [UInt8](repeating: 0, count: side * side * 4)
        let ok: Bool = pixels.withUnsafeMutableBytes { buf in
            guard let ctx = CGContext(data: buf.baseAddress, width: side, height: side, bitsPerComponent: 8,
                                      bytesPerRow: side * 4, space: space,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            ctx.interpolationQuality = .high
            ctx.draw(image, in: rect)
            return true
        }
        guard ok else { return nil }
        // CoreGraphics only draws premultiplied: undo it.
        for i in stride(from: 0, to: pixels.count, by: 4) {
            let a = Int(pixels[i + 3])
            if a > 0 && a < 255 {
                for c in 0..<3 { pixels[i + c] = UInt8(Swift.min(255, (Int(pixels[i + c]) * 255 + a / 2) / a)) }
            }
        }
        return pixels
    }

    /// What a map that couldn't be read stands in as: white, or a flat normal.
    static func placeholder(_ kind: Kind, side: Int) -> [UInt8] {
        let texel: [UInt8] = kind == .normal ? [128, 128, 255, 255] : [255, 255, 255, 255]
        return [UInt8]((0..<(side * side)).flatMap { _ in texel })
    }
}
#endif
