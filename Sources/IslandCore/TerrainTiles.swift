import Foundation
import simd

/// Heights for the streaming renderer and the walker: square tiles of quantised samples in
/// a mip pyramid, laid out like the island bundle (value = offset + scale × sample, row 0
/// south, level 0 full resolution, each level above a 2 × 2 mean of the one below).
public protocol TerrainTiles: AnyObject, Sendable {
    /// Samples per side at level 0.
    var size: Int { get }
    /// Level-0 sample spacing in metres; sample k sits at the centre of cell k.
    var cellMetres: Double { get }
    var levels: Int { get }
    var tileSize: Int { get }
    var seaLevel: Float { get }
    var offset: Float { get }
    var scale: Float { get }
    /// One tile, `tileSize`² samples row-major; edge tiles repeat the last row and column.
    func rawTile(level: Int, tx: Int, ty: Int) throws -> [UInt16]
}

extension TerrainTiles {
    public var domainMetres: Double { Double(size) * cellMetres }

    public func levelSize(_ level: Int) -> Int { IslandBundle.levelSize(size, level: level) }

    public func tilesPerSide(_ level: Int) -> Int { (levelSize(level) + tileSize - 1) / tileSize }

    /// A whole level assembled into one grid of heights.
    public func grid(level: Int) throws -> Grid {
        let side = levelSize(level), t = tileSize, tiles = tilesPerSide(level)
        var g = Grid(width: side, height: side, cellSize: cellMetres * Double(1 << level))
        for ty in 0..<tiles {
            for tx in 0..<tiles {
                let raw = try rawTile(level: level, tx: tx, ty: ty)
                for y in 0..<t where ty * t + y < side {
                    for x in 0..<t where tx * t + x < side {
                        g[tx * t + x, ty * t + y] = offset + scale * Float(raw[y * t + x])
                    }
                }
            }
        }
        return g
    }

    /// The finest level at most `maxSide` samples across: small enough to keep whole for
    /// lighting bakes, viewpoints and culling bounds.
    public func overviewLevel(maxSide: Int = 1024) -> Int {
        var level = 0
        while level < levels - 1 && levelSize(level) > maxSide { level += 1 }
        return level
    }
}

/// The height channel of an island bundle, read tile by tile from disk.
public final class BundleTerrain: TerrainTiles {
    public let bundle: IslandBundle
    let channel: IslandBundle.Channel
    public var size: Int { channel.size }
    public var cellMetres: Double { channel.cellMetres }
    public var levels: Int { channel.levels }
    public var tileSize: Int { bundle.manifest.tileSize }
    public var seaLevel: Float { Float(bundle.manifest.seaLevel) }
    public var offset: Float { Float(channel.offset) }
    public var scale: Float { Float(channel.scale) }

    public init(bundle: IslandBundle) throws {
        self.bundle = bundle
        channel = try bundle.channel("height")
    }

    public func rawTile(level: Int, tx: Int, ty: Int) throws -> [UInt16] {
        try bundle.rawTile("height", level: level, tx: tx, ty: ty)
    }
}

/// An in-memory heightfield (a height.r32 or a quick bake) served as bundle-style tiles.
public final class GridTerrain: TerrainTiles {
    let pyramid: [Grid]
    public let tileSize: Int
    public let seaLevel: Float
    public let offset: Float
    public let scale: Float
    public var size: Int { pyramid[0].width }
    public var cellMetres: Double { pyramid[0].cellSize }
    public var levels: Int { pyramid.count }

    public init(height: Grid, seaLevel: Float, tileSize: Int = 256) {
        precondition(height.width == height.height, "terrain grids are square")
        var levels = [height]
        while levels[levels.count - 1].width > tileSize { levels.append(IslandBundle.downsample(levels[levels.count - 1])) }
        pyramid = levels
        self.tileSize = tileSize
        self.seaLevel = seaLevel
        let (lo, hi) = height.range
        offset = lo
        scale = hi > lo ? (hi - lo) / 65535 : 1
    }

    public func rawTile(level: Int, tx: Int, ty: Int) throws -> [UInt16] {
        let g = pyramid[level], t = tileSize
        var out = [UInt16](repeating: 0, count: t * t)
        for y in 0..<t {
            let gy = Swift.min(ty * t + y, g.height - 1)
            for x in 0..<t {
                let gx = Swift.min(tx * t + x, g.width - 1)
                let q = ((g[gx, gy] - offset) / scale).rounded()
                out[y * t + x] = UInt16(Swift.min(Swift.max(q, 0), 65535))
            }
        }
        return out
    }
}

/// CPU height queries against level 0 (the walker's ground), with a small cache of decoded
/// tiles. Matches what the renderer draws up close.
public final class TerrainHeights: @unchecked Sendable {
    public let tiles: TerrainTiles
    var cache: [Int: (values: [Float], used: Int)] = [:]
    var clock = 0
    let capacity: Int
    let lock = NSLock()

    public init(tiles: TerrainTiles, capacity: Int = 64) {
        self.tiles = tiles
        self.capacity = capacity
    }

    func sample(_ x: Int, _ y: Int) -> Float {
        let side = tiles.levelSize(0), t = tiles.tileSize
        let cx = Swift.min(Swift.max(x, 0), side - 1), cy = Swift.min(Swift.max(y, 0), side - 1)
        let tx = cx / t, ty = cy / t
        let key = ty * tiles.tilesPerSide(0) + tx
        clock += 1
        if cache[key] == nil {
            if cache.count >= capacity, let oldest = cache.min(by: { $0.value.used < $1.value.used })?.key {
                cache[oldest] = nil
            }
            let raw = (try? tiles.rawTile(level: 0, tx: tx, ty: ty)) ?? [UInt16](repeating: 0, count: t * t)
            let offset = tiles.offset, scale = tiles.scale
            cache[key] = (raw.map { offset + scale * Float($0) }, clock)
        }
        cache[key]!.used = clock
        return cache[key]!.values[(cy - ty * t) * t + (cx - tx * t)]
    }

    /// The smooth surface under the fine detail at (x, y), its gradient (rise per metre) and
    /// curvature (sum of second differences, m; < 0 on crests): Catmull-Rom through the level-0
    /// samples, as the shaders' baseSurface. The scattered trees' slope, sea and rock tests
    /// read it, the same wherever the camera is.
    public func baseSurface(x: Double, y: Double) -> (height: Double, gradient: SIMD2<Double>, curvature: Double) {
        lock.lock()
        defer { lock.unlock() }
        return Self.baseSurface(x: x, y: y, cellMetres: tiles.cellMetres) { sample($0, $1) }
    }

    /// The level-0 sample spacing, metres.
    public var cellMetres: Double { tiles.cellMetres }

    /// `baseSurface` over any level-0 samples (`sample(i, j)`, metres; sample k at the centre
    /// of cell k).
    public static func baseSurface(x: Double, y: Double, cellMetres: Double,
                                   sample: (Int, Int) -> Float) -> (height: Double, gradient: SIMD2<Double>, curvature: Double) {
        let sx = x / cellMetres - 0.5, sy = y / cellMetres - 0.5
        let x0 = Int(sx.rounded(.down)), y0 = Int(sy.rounded(.down))
        let fx = Float(sx - Double(x0)), fy = Float(sy - Double(y0))
        func weights(_ t: Float) -> SIMD4<Float> {
            let t2 = t * t, t3 = t2 * t
            return SIMD4(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1, -1.5 * t3 + 2 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2)
        }
        func slopes(_ t: Float) -> SIMD4<Float> {
            let t2 = t * t
            return SIMD4(-1.5 * t2 + 2 * t - 0.5, 4.5 * t2 - 5 * t, -4.5 * t2 + 4 * t + 0.5, 1.5 * t2 - t)
        }
        let wx = weights(fx), wy = weights(fy), dx = slopes(fx), dy = slopes(fy)
        var height: Float = 0, gradient = SIMD2<Float>.zero
        var p = [[Float]](repeating: [0, 0, 0, 0], count: 4)
        for j in 0..<4 {
            for i in 0..<4 { p[j][i] = sample(x0 - 1 + i, y0 - 1 + j) }
            let row = SIMD4(p[j][0], p[j][1], p[j][2], p[j][3])
            height += wy[j] * simd_dot(wx, row)
            gradient.x += wy[j] * simd_dot(dx, row)
            gradient.y += dy[j] * simd_dot(wx, row)
        }
        let c11 = p[1][0] + p[1][2] + p[0][1] + p[2][1] - 4 * p[1][1]
        let c12 = p[1][1] + p[1][3] + p[0][2] + p[2][2] - 4 * p[1][2]
        let c21 = p[2][0] + p[2][2] + p[1][1] + p[3][1] - 4 * p[2][1]
        let c22 = p[2][1] + p[2][3] + p[1][2] + p[3][2] - 4 * p[2][2]
        let bottom = c11 + (c12 - c11) * fx, top = c21 + (c22 - c21) * fx
        return (Double(height), SIMD2<Double>(gradient) / cellMetres, Double(bottom + (top - bottom) * fy))
    }

    /// Height in metres at world position (x, y), bilinear between level-0 samples.
    public func height(x: Double, y: Double) -> Double {
        lock.lock()
        defer { lock.unlock() }
        let sx = x / tiles.cellMetres - 0.5, sy = y / tiles.cellMetres - 0.5
        let x0 = Int(sx.rounded(.down)), y0 = Int(sy.rounded(.down))
        let fx = Float(sx - Double(x0)), fy = Float(sy - Double(y0))
        let h00 = sample(x0, y0), h10 = sample(x0 + 1, y0), h01 = sample(x0, y0 + 1), h11 = sample(x0 + 1, y0 + 1)
        let bottom = h00 + (h10 - h00) * fx, top = h01 + (h11 - h01) * fx
        return Double(bottom + (top - bottom) * fy)
    }
}
