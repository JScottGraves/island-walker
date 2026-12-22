import Foundation
import Engine
import Flora
import IslandCore
import IslandGen

/// Where the app's island comes from: an island bundle (islandgen --bundle) or a baked
/// `height.r32` passed on the command line, or a quick in-app bake when none is given.
enum IslandSource {
    /// The island bundle named on the command line, if the first argument is one.
    static func bundle() -> IslandBundle? {
        let args = CommandLine.arguments
        guard args.count > 1, !args[1].hasPrefix("--") else { return nil }
        let url = URL(fileURLWithPath: args[1], isDirectory: true)
        guard FileManager.default.fileExists(atPath: url.appendingPathComponent(IslandBundle.manifestName).path) else { return nil }
        do { return try IslandBundle(url: url) } catch {
            print("can't read the bundle at \(args[1]): \(error)")
            return nil
        }
    }

    /// The directory the island came from (for scarp.json and other side files).
    static var inputDirectory: URL? {
        let args = CommandLine.arguments
        guard args.count > 1, !args[1].hasPrefix("--") else { return nil }
        return URL(fileURLWithPath: args[1]).deletingLastPathComponent()
    }

    /// The terrain to render and its standing cloud coverage.
    static func terrain() -> (tiles: TerrainTiles, clouds: Grid) {
        if let bundle = bundle(), let tiles = try? BundleTerrain(bundle: bundle) {
            let size = tiles.size
            print("bundle: height \(size)² at \(tiles.cellMetres) m in \(tiles.levels) levels")
            if let clouds = try? bundle.grid("clouds-trades") {
                // Rescale the cell so the coverage spans the same domain as the heights.
                var spanning = Grid(width: clouds.width, height: clouds.height,
                                    cellSize: tiles.domainMetres / Double(clouds.width))
                spanning.values = clouds.values
                return (tiles, spanning)
            }
            let overview = (try? tiles.grid(level: tiles.overviewLevel())) ?? Grid(width: 1, height: 1, cellSize: tiles.domainMetres)
            return (tiles, Clouds.coverage(height: overview, seaLevel: tiles.seaLevel))
        }
        let grid = load()
        return (GridTerrain(height: grid, seaLevel: 0), clouds(for: grid))
    }

    /// The bake's rain, drainage and hardness maps, to shape the renderer's fine detail, and
    /// its plant-community maps, to colour the ground: from the bundle (whichever channels
    /// it has), or none for a bare heightfield.
    static func detailMaps() -> DetailMaps? {
        guard let bundle = bundle() else { return nil }
        func map(_ name: String) -> Grid? {
            guard let c = try? bundle.channel(name) else { return nil }
            var level = 0
            while level < c.levels - 1 && IslandBundle.levelSize(c.size, level: level) > 1024 { level += 1 }
            return try? bundle.grid(name, level: level)
        }
        var weights = [String: Grid]()
        for (channel, _) in Look.communities { weights[channel] = map(channel) }
        let domain = (try? bundle.channel("height")).map { Double($0.size) * $0.cellMetres } ?? 0
        let canopy = domain > 0 ? Look.canopyMap(weights: weights, domain: domain) : nil
        let communities = Look.communities.compactMap { weights[$0.channel] }
        return DetailMaps(rain: map("rain"), drainage: map("drainage"), hardness: map("hardness"), rock: map("rock"), exposure: map("exposure"), canopy: canopy,
                          communities: communities.count == Look.communities.count ? communities : [])
    }

    /// The plant-community maps the native trees are scattered from, or nil with
    /// `--flora off` or when the bundle predates the biome channels.
    static func floraMaps() -> FloraMaps? {
        guard Snapshots.option("--flora") != "off", let bundle = bundle() else { return nil }
        func map(_ name: String) -> Grid? {
            guard let c = try? bundle.channel(name) else { return nil }
            var level = 0
            while level < c.levels - 1 && IslandBundle.levelSize(c.size, level: level) > 1024 { level += 1 }
            return try? bundle.grid(name, level: level)
        }
        var weights: [Grid] = []
        for entry in Communities.table {
            guard let g = map(entry.channel) else {
                print("no \(entry.channel) in the bundle: drawing without trees (rebake with islandgen)")
                return nil
            }
            weights.append(g)
        }
        return FloraMaps(weights: weights, site: FloraMaps.site(mai: map("mai"), exposure: map("exposure")))
    }

    /// The man-made structures islandgen placed (structures.json in the bundle), or none
    /// for a bundle without them or with `--structures off` (the bundle's heights stay graded).
    /// `--models off` keeps them but drops the Blender models they name (their pads stay), for
    /// A/B timing.
    static func structures() -> [Structure] {
        guard Snapshots.option("--structures") != "off", let bundle = bundle() else { return [] }
        let all = bundle.structures()
        guard Snapshots.option("--models") == "off" else { return all }
        return all.map { s in
            var bare = s
            bare.properties["model"] = nil
            return bare
        }
    }

    /// Standing trade-wind cloud coverage: islandgen's clouds-trades.r32 next to the
    /// height map, or baked here from the heightfield if there is none.
    static func clouds(for height: Grid) -> Grid {
        let args = CommandLine.arguments
        let domain = Double(height.width) * height.cellSize
        if args.count > 1, args[1].hasSuffix(".r32") {
            let url = URL(fileURLWithPath: args[1]).deletingLastPathComponent().appendingPathComponent("clouds-trades.r32")
            if let data = FileManager.default.contents(atPath: url.path) {
                let count = data.count / MemoryLayout<Float>.size
                let side = Int(Double(count).squareRoot())
                if side * side == count, side > 0 {
                    var grid = Grid(width: side, height: side, cellSize: domain / Double(side))
                    data.withUnsafeBytes { raw in
                        for i in 0..<count { grid.values[i] = raw.loadUnaligned(fromByteOffset: i * 4, as: Float.self) }
                    }
                    return grid
                }
            }
        }
        return Clouds.coverage(height: height, seaLevel: 0)
    }

    static func load() -> Grid {
        let args = CommandLine.arguments
        if args.count > 1, args[1].hasSuffix(".r32"), let data = FileManager.default.contents(atPath: args[1]) {
            let count = data.count / MemoryLayout<Float>.size
            let side = Int(Double(count).squareRoot())
            if side * side == count {
                let domain = args.count > 2 ? Double(args[2]) ?? 80_000 : 80_000
                var grid = Grid(width: side, height: side, cellSize: domain / Double(side))
                data.withUnsafeBytes { raw in
                    for i in 0..<count { grid.values[i] = raw.loadUnaligned(fromByteOffset: i * 4, as: Float.self) }
                }
                return grid
            }
            print("\(args[1]) is not a square Float32 heightfield; baking a quick island instead")
        }
        var params = Island.Params()
        params.size = 512
        params.steps = 150
        print("baking a quick 512² island (pass a height.r32 from islandgen for a better one)")
        return Island.generate(params).height
    }
}
