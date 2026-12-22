import Foundation

/// Heights for the bark textures (0 the furrows' floor, 1 the plates' tops), which the near
/// trunks' parallax marches (FloraShaders: barkSurface). The photos carry no height, so it
/// is made from two things: the photo's own light and dark (cracks and flaked hollows are
/// dark) without its broad stains, and, for barks whose photo shows little, drawn furrows
/// running up the trunk. Both wrap with the texture. Kept in the bark's alpha, which
/// nothing else uses.
enum BarkRelief {
    struct Recipe {
        /// The drawn furrows' share of the height; the photo gives the rest.
        var furrows: Float
        /// Furrow cells around the trunk and along one repeat of the texture.
        var around: Int
        var along: Int
    }

    /// Per bark texture, in `FloraMaterial.barkTextures` order.
    static let recipes = [
        Recipe(furrows: 0.55, around: 26, along: 4),   // ʻōhiʻa: stringy, deeply split
        Recipe(furrows: 0.7, around: 30, along: 5),    // koa: the photo is nearly flat
        Recipe(furrows: 0, around: 1, along: 1),       // loulu: ring scars
        Recipe(furrows: 0, around: 1, along: 1),       // hāpuʻu: a mat of fibres
        Recipe(furrows: 0.4, around: 22, along: 4),    // ʻaʻaliʻi: shreddy strips
    ]

    /// `rgba` with its alpha replaced by the height.
    static func addHeight(to rgba: [UInt8], size n: Int, recipe: Recipe, seed: UInt32) -> [UInt8] {
        let luminance = (0..<(n * n)).map { i -> Float in
            let r = Float(rgba[i * 4]), g = Float(rgba[i * 4 + 1]), b = Float(rgba[i * 4 + 2])
            return (0.299 * r + 0.587 * g + 0.114 * b) / 255
        }
        // A light blur takes the photo's grain off; the heavy one is its stains.
        let fine = blur(luminance, size: n, radius: 1)
        let broad = blur(luminance, size: n, radius: n / 12)
        let photo = normalised((0..<(n * n)).map { fine[$0] - broad[$0] })
        var height = photo
        if recipe.furrows > 0 {
            // Blurred over a texel: sharper floors break up into dashes where they cross texels.
            let drawn = normalised(blur(furrows(size: n, recipe: recipe, seed: seed), size: n, radius: 1))
            for i in height.indices { height[i] = photo[i] * (1 - recipe.furrows) + drawn[i] * recipe.furrows }
            height = normalised(height)
        }
        var out = rgba
        for i in height.indices { out[i * 4 + 3] = UInt8((height[i] * 255).rounded()) }
        return out
    }

    /// Plates split by V-shaped furrows up the trunk: the zero lines of a noise stretched
    /// along v, bent by a second noise so they wander and meet.
    static func furrows(size n: Int, recipe: Recipe, seed: UInt32) -> [Float] {
        var out = [Float](repeating: 0, count: n * n)
        let cx = recipe.around, cy = recipe.along
        for y in 0..<n {
            for x in 0..<n {
                let u = Float(x) / Float(n), v = Float(y) / Float(n)
                let bend = 0.9 * (noise(u * 6, v * 6, 6, 6, seed &+ 1) - 0.5)
                let a = noise(u * Float(cx) + bend, v * Float(cy), cx, cy, seed &+ 2) - 0.5
                let b = noise(u * Float(cx * 2) + bend * 2, v * Float(cy * 2), cx * 2, cy * 2, seed &+ 3) - 0.5
                let wide = Swift.min(abs(a) / 0.16, 1), narrow = Swift.min(abs(b) / 0.14, 1)
                out[y * n + x] = wide.squareRoot() * (0.72 + 0.28 * narrow)
            }
        }
        return out
    }

    /// Value noise (0…1) on a lattice that wraps every `px` × `py` cells.
    static func noise(_ x: Float, _ y: Float, _ px: Int, _ py: Int, _ seed: UInt32) -> Float {
        let x0 = x.rounded(.down), y0 = y.rounded(.down)
        func fade(_ t: Float) -> Float { t * t * (3 - 2 * t) }
        let fx = fade(x - x0), fy = fade(y - y0)
        func corner(_ i: Int, _ j: Int) -> Float {
            let wi = ((i % px) + px) % px, wj = ((j % py) + py) % py
            var h = UInt32(wi) &* 0x8da6_b343 ^ UInt32(wj) &* 0xd816_3841 ^ seed &* 0xcb1a_b31f
            h ^= h >> 16; h = h &* 0x7feb_352d
            h ^= h >> 15; h = h &* 0x846c_a68b
            h ^= h >> 16
            return Float(h >> 8) / 16_777_216
        }
        let i = Int(x0), j = Int(y0)
        let top = corner(i, j) * (1 - fx) + corner(i + 1, j) * fx
        let bottom = corner(i, j + 1) * (1 - fx) + corner(i + 1, j + 1) * fx
        return top * (1 - fy) + bottom * fy
    }

    /// Three wrapping box blurs each way (nearly a Gaussian).
    static func blur(_ v: [Float], size n: Int, radius r: Int) -> [Float] {
        var a = v, b = v
        let scale = 1 / Float(2 * r + 1)
        for _ in 0..<3 {
            for vertical in [false, true] {
                let step = vertical ? n : 1, line = vertical ? 1 : n
                a.withUnsafeBufferPointer { src in
                    b.withUnsafeMutableBufferPointer { dst in
                        for l in 0..<n {
                            let o = l * line
                            var sum: Float = 0
                            for k in -r...r { sum += src[o + ((k + n) % n) * step] }
                            for k in 0..<n {
                                dst[o + k * step] = sum * scale
                                sum += src[o + ((k + r + 1) % n) * step] - src[o + ((k - r + n) % n) * step]
                            }
                        }
                    }
                }
                swap(&a, &b)
            }
        }
        return a
    }

    /// Spread over 0…1 between the 1st and 99th percentiles.
    static func normalised(_ v: [Float]) -> [Float] {
        let sorted = v.sorted()
        let lo = sorted[v.count / 100], hi = sorted[v.count * 99 / 100]
        let scale = 1 / Swift.max(hi - lo, 1e-6)
        return v.map { Swift.min(1, Swift.max(0, ($0 - lo) * scale)) }
    }
}
