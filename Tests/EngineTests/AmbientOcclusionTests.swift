import Metal
import XCTest
import simd
@testable import Engine

/// The contact-shadow pass (AmbientOcclusion) over small scenes ray cast on the CPU into the
/// prepass's own textures: open ground stays open, corners darken, and what stands well in
/// front of a surface leaves no halo on it.
final class AmbientOcclusionTests: XCTestCase {
    static let width = 640, height = 360
    static let sea = SIMD3<Float>(0, 0, 1)

    /// A surface seen at a pixel: camera-relative position, normal, and whether it is the sea.
    struct Hit { var p: SIMD3<Float>, n: SIMD3<Float>, sea = false }

    /// Occlusion (the sun texture's blue) per pixel after `frames` frames' mean, and the hits.
    /// The camera stands at the origin looking along +y, tilted by `pitch`.
    func occlusion(pitch: Float, frames: Int = 8, _ settings: AmbientOcclusion.Settings = .init(),
                   scene: (SIMD3<Float>) -> Hit?) throws -> (ao: [Float], hits: [Hit?]) {
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsRaytracingFromRender else { throw XCTSkip("no ray tracing GPU") }
        let w = Self.width, h = Self.height
        let library = try device.makeLibrary(source: terrainShaderSource + floraShaderSource + groundCoverShaderSource
                                                 + oceanShaderSource + ambientOcclusionShaderSource, options: nil)
        let ao = try AmbientOcclusion(device: device, library: library)
        let targets = try XCTUnwrap(ao.makeTargets(width: w, height: h))
        let forward = SIMD3<Float>(0, cos(pitch), sin(pitch))
        let projection = Matrix.perspective(fovY: 60 * .pi / 180, aspect: Float(w) / Float(h), near: 0.3, far: 150_000)
        let m = projection * Matrix.lookDirection(forward)
        let view = AmbientOcclusion.View(inverseViewProjection: m.inverse, near: 0.3, far: 150_000, forward: forward)
        var hits: [Hit?] = [], depths: [Float] = [], surfaces: [SIMD4<UInt32>] = []
        for y in 0..<h {
            for x in 0..<w {
                let ray = view.corner + view.across * ((Float(x) + 0.5) / Float(w)) + view.down * ((Float(y) + 0.5) / Float(h))
                let hit = scene(simd_normalize(ray))
                hits.append(hit)
                guard let hit else { depths.append(1); surfaces.append(.zero); continue }
                let clip = m * SIMD4(hit.p, 1)
                depths.append(clip.z / clip.w)
                var o = SIMD2(hit.n.x, hit.n.y) / (abs(hit.n.x) + abs(hit.n.y) + abs(hit.n.z))
                if hit.n.z < 0 {
                    o = SIMD2((1 - abs(o.y)) * (o.x >= 0 ? 1 : -1), (1 - abs(o.x)) * (o.y >= 0 ? 1 : -1))
                }
                func snorm(_ v: Float) -> UInt32 { UInt32(UInt16(bitPattern: Int16((v * 32767).rounded()))) }
                let packed = hit.sea ? AmbientOcclusion.seaSurface : (snorm(o.x) | snorm(o.y) << 16) & ~0x10001
                surfaces.append(SIMD4(hit.p.x.bitPattern, hit.p.y.bitPattern, hit.p.z.bitPattern, packed))
            }
        }
        func texture(_ format: MTLPixelFormat) -> MTLTexture {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            if format == .depth32Float { d.usage = [.shaderRead, .renderTarget] }
            d.storageMode = format == .depth32Float ? .private : .shared
            return device.makeTexture(descriptor: d)!
        }
        let depth = texture(.depth32Float), surface = texture(.rgba32Uint), sun = texture(.rgba8Unorm)
        let region = MTLRegionMake2D(0, 0, w, h)
        surface.replace(region: region, mipmapLevel: 0, withBytes: surfaces, bytesPerRow: w * 16)
        let depthBuffer = device.makeBuffer(bytes: depths, length: w * h * 4, options: .storageModeShared)!
        let queue = device.makeCommandQueue()!
        var sum = [Float](repeating: 0, count: w * h)
        let lit: [UInt8] = (0..<(w * h * 4)).map { [10, 20, 255, 40][$0 & 3] }
        for frame in 0..<frames {
            sun.replace(region: region, mipmapLevel: 0, withBytes: lit, bytesPerRow: w * 4)
            let cmd = queue.makeCommandBuffer()!
            let blit = cmd.makeBlitCommandEncoder()!
            blit.copy(from: depthBuffer, sourceOffset: 0, sourceBytesPerRow: w * 4, sourceBytesPerImage: w * h * 4,
                      sourceSize: MTLSize(width: w, height: h, depth: 1), to: depth, destinationSlice: 0,
                      destinationLevel: 0, destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
            blit.endEncoding()
            ao.encode(cmd, settings: settings, view: view, frame: frame, depth: depth, surface: surface, sun: sun, targets: targets)
            cmd.commit()
            cmd.waitUntilCompleted()
            XCTAssertNil(cmd.error)
            var out = [UInt8](repeating: 0, count: w * h * 4)
            sun.getBytes(&out, bytesPerRow: w * 4, from: region, mipmapLevel: 0)
            for i in 0..<(w * h) {
                sum[i] += Float(out[4 * i + 2]) / 255 / Float(frames)
                if out[4 * i] != 10 || out[4 * i + 1] != 20 || out[4 * i + 3] != 40 {
                    XCTFail("the sun's own channels changed at \(i)")
                    return (sum, hits)
                }
            }
        }
        return (sum, hits)
    }

    /// The ground 1.7 m below the eye, and a wall facing the camera `distance` ahead.
    static func groundAndWall(_ distance: Float, _ d: SIMD3<Float>) -> Hit? {
        let ground = d.z < 0 ? -1.7 / d.z : .infinity, wall = d.y > 0 ? distance / d.y : .infinity
        let t = min(ground, wall)
        return t.isFinite ? Hit(p: d * t, n: ground < wall ? SIMD3(0, 0, 1) : SIMD3(0, -1, 0)) : nil
    }

    func testOpenGroundStaysOpen() throws {
        for pitch: Float in [-0.05, -0.4, -1.2] {
            let r = try occlusion(pitch: pitch) { d in d.z < 0 ? Hit(p: d * (-1.7 / d.z), n: SIMD3(0, 0, 1)) : nil }
            XCTAssertGreaterThan(r.ao.min()!, 0.97, "flat ground shades itself at pitch \(pitch)")
        }
    }

    func testSlopeStaysOpen() throws {
        // A 35° hillside climbing away to the right, its plane 2 m from the eye.
        let n = simd_normalize(SIMD3<Float>(-0.7, 0, 1))
        let r = try occlusion(pitch: -0.2) { d in
            let k = simd_dot(d, n)
            return k < 0 ? Hit(p: d * (-2 / k), n: n) : nil
        }
        XCTAssertGreaterThan(r.ao.min()!, 0.96)
    }

    func testCornerDarkensOnlyNearIt() throws {
        let r = try occlusion(pitch: -0.25) { Self.groundAndWall(6, $0) }
        var foot: [Float] = [], open: [Float] = []
        for (a, hit) in zip(r.ao, r.hits) {
            guard let hit, abs(hit.p.x) < 2, hit.n.z > 0.5 else { continue }
            if hit.p.y > 5.8 { foot.append(a) } else if hit.p.y < 4, hit.p.y > 2.5 { open.append(a) }
        }
        XCTAssertFalse(foot.isEmpty || open.isEmpty)
        let mean = foot.reduce(0, +) / Float(foot.count)
        // A wall hides half of the sky's cosine-weighted hemisphere from the ground at its foot.
        XCTAssertLessThan(mean, 0.7)
        XCTAssertGreaterThan(mean, 0.35)
        XCTAssertGreaterThan(open.min()!, 0.97)
    }

    func testNoHaloBehindAPost() throws {
        // A post 20 cm wide 4 m away, a wall 12 m behind it.
        let r = try occlusion(pitch: 0.3) { d in
            let t = 4 / d.y
            if abs(d.x * t) < 0.1 { return Hit(p: d * t, n: SIMD3(0, -1, 0)) }
            return Hit(p: d * (16 / d.y), n: SIMD3(0, -1, 0))
        }
        for (a, hit) in zip(r.ao, r.hits) where hit!.p.y > 10 { XCTAssertGreaterThan(a, 0.95); if a <= 0.95 { break } }
    }

    func testFarSurfacesAndSeaAreLeftAlone() throws {
        let far = try occlusion(pitch: 0) { d in Self.groundAndWall(260, d) }
        for (a, hit) in zip(far.ao, far.hits) where hit.map({ $0.p.y > 210 }) ?? true {
            XCTAssertEqual(a, 1); if a != 1 { break }
        }
        let sea = try occlusion(pitch: -0.25) { d in
            var hit = Self.groundAndWall(6, d)
            if hit?.n.z == 1 { hit?.sea = true }
            return hit
        }
        // But for the pixels right at its edge, which the upsampling blends with the wall's (the
        // sea's shading doesn't read them).
        let w = Self.width
        for i in w..<(sea.ao.count - w) where [i - 1, i, i + 1, i - w, i + w].allSatisfy({ sea.hits[$0]?.sea ?? false }) {
            XCTAssertEqual(sea.ao[i], 1)
            if sea.ao[i] != 1 { break }
        }
    }

    func testStrengthZeroDoesNothing() throws {
        var off = AmbientOcclusion.Settings()
        off.strength = 0
        XCTAssertFalse(off.enabled)
        let r = try occlusion(pitch: -0.25, frames: 1, off) { Self.groundAndWall(6, $0) }
        XCTAssertEqual(r.ao.min()!, 1)
    }
}
