import Foundation
import IslandCore
import IslandGen

// islandgen: bake an island from a seed and write preview images.
//
//   islandgen --seed 42 --size 1024 --steps 400 --out out/

func usage() -> Never {
    print("""
    usage: islandgen --shelf BUNDLE [BUNDLE ...]
             print the offshore depth profile of each island bundle's height (at half resolution)
           islandgen --score HEIGHT.r32 --cell METRES [--width N] [--sea-level M]
             score an existing float32 heightfield (square unless --width; pits are filled first) and print realism metrics
           islandgen --import HEIGHT.r32 --cell METRES --bundle DIR [--sea-level M] [--out DIR] [--refine N] [--fine FILE] [--structures on|off] [refine options]
             write a square float32 heightfield, such as the real Oahu DEM, as an island bundle (height, rain and plant communities; heights kept as they are,
             or refined N times finer with --refine), and with --out a biomes.png preview and biomes.json
           islandgen --add-rock BUNDLE [BUNDLE ...]
             add (or replace) the bare-rock propensity channel of existing island bundles, from their mai, exposure and hardness
           islandgen --rock-preview BUNDLE OUT.png [X0,Y0,X1,Y1]
             map where the runtime lays bare rock (red) and the crest band (green; RockCover) over a hillshade, optionally in a window (metres)
           islandgen [--seed N] [--size N] [--steps N] [--domain METRES] [--deposition G] [--slope-exponent N] [--reference-slope S] [--critical-slope S] [--knickpoint-slope S] [--waterfall-retreat R] [--headwall-retreat R] [--waterfall-min-q Q] [--land-exponent P] [--coast-slope A] [--rift-descent D] [--saddle-fill M] [--pond-time F] [--pond-hardness H] [--pond-share S] [--wave-retreat R] [--leeward-waves S] [--uplift U] [--flexure M] [--flexure-distance M] [--sea-shelf on|off] [--refine N] [--bundle DIR] [--structures on|off] [--profile] [--out DIR]
      --seed    random seed (default 1)
      --size    grid samples per side (default 1024)
      --steps   erosion time steps (default 400)
      --domain  domain edge length in metres (default 80000)
      --deposition  sediment deposition coefficient G, 0 for none (default 0.35)
      --slope-exponent  stream power slope exponent n, area exponent follows as n/2 (default 1)
      --reference-slope  slope at which n leaves erosion rates unchanged (default 0.1)
      --critical-slope   steepest stable wall, rise over run; 0 disables (default 0)
      --knickpoint-slope  with n > 1: erode as n = 1 below this slope, boosted above it (default 0 = pure power law)
      --waterfall-retreat  headwall retreat in m/yr at the reference discharge; 0 disables (default 0.05)
      --waterfall-min-q    smallest rain-weighted drainage (m³/yr) that drives waterfall retreat (default 3e5)
      --land-exponent      shield land profile top·(1 − r/shore)^P; 0 keeps the classic shape (default 2)
      --coast-slope        share of a straight cone mixed into the land profile, steepening the coast (default 0.35)
      --rift-descent       drop of each rift crest from summit to tip, as a share of its height (default 0.4)
      --saddle-fill        soft-maximum width in metres blending neighbouring shields, filling the saddle (default 0)
      --pond-time          share of the erosion run after which saddle lava floods in (default 0.9)
      --pond-hardness      erosion resistance multiplier of the ponded lava (default 2)
      --pond-share         share of the saddle the lava buries; the rest stands above it (default 0.7)
      --wave-retreat       sea-cliff retreat in m/yr on coasts facing the wind (default 0.004)
      --leeward-waves      share of wave retreat on coasts facing away from the wind (default 0.2)
      --uplift             uplift in m/yr, negative for subsidence (default 0)
      --flexure            flexural uplift in metres after erosion, growing inland from the coast (default 20)
      --sea-shelf          on: re-impose Oahu's reef and shelf from the eroded shoreline in place of the wave-cut platform (default on)
      --refine             also refine the height N times finer (8 takes 1024² at 78 m to 8192² at 10 m) with detail and pit filling
    refine options (with --refine, here or with --import; --fine FILE also writes the refined height):
      --detail             RMS flute amplitude in metres per unit of --flute-base plus coarse slope (rise/run) on typically dissected ground (default 10)
      --flute-base         added to the coarse slope in the flute amplitude (default 0.35)
      --flute-start        coarse slope (rise/run) where flutes start (default 0.07)
      --flute-full         coarse slope (rise/run) where flutes are full (default 0.2)
      --dissection-cap     largest flute multiplier from coarse curvature relative to the island's mean at that slope (default 2)
      --planar-walls       least such multiplier on coarse ground of 40° and steeper, however planar (default 0.6)
      --flute-across       longest flute wavelength across the slope, metres (default 80)
      --flute-along        longest flute wavelength down the slope, metres (default 480)
      --roughness          amplitude ratio between successive flute octaves (default 0.65)
      --gentle             RMS of the rounded relief on all but the flattest ground, metres (default 2)
      --gentle-start       coarse slope (rise/run) where the rounded relief starts (default 0.02)
      --gentle-full        coarse slope (rise/run) where it is full (default 0.09)
      --gentle-across      its longest wavelength across the slope, metres (default 200)
      --gentle-along       its longest wavelength down the slope, metres (default 400)
      --gentle-roughness   amplitude ratio between its successive octaves (default 0.5)
      --channel-start      drainage area in m² where the detail start fading into a channel bed (default 1e5)
      --channel-full       drainage area in m² where the channel bed is smooth (default 1e7)
      --crest-sharpen      share of the gap to the flanks' V that narrow steep crests are raised by when refining (default 1.3; 0 off)
      --crest-tip --crest-max --crest-width FULL,NONE --crest-slope START,FULL   crest sharpening shape (defaults 2 m, 45 m, 200,450 m, 0.25,0.55)
      --notch --notch-wavelength   RMS height and longest wavelength (m) of notches along sharpened crests (defaults 8, 200)
      --shore-smoothing --shore-wander --beach-slope   σ (m, 0 = off) of the smoothed coastline, its noise RMS (m) and the beach
                                   rise reshaped from it on low shores (defaults 70, 10, 0.012)
      --shoreface SLOPE,DEPTH   the beach's steep underwater step the shorebreak breaks on: slope at the waterline,
                                   depth it levels off at (defaults 0.08,2.5; 0,0 = off)
      --bundle             write the island bundle (tiled, mip-mapped maps for the runtime) to DIR
      --flexure-distance   distance inland in metres at which flexure reaches its full height (default 1500)
      --headwall-retreat   retreat of every face steeper than 0.6, m/yr at 3 m/yr rain; 0 disables (default 0)
      --profile print time spent in each pipeline phase
      --structures  place man-made structures (one airstrip) and grade the ground under them (default on)
      --out     output directory (default ./out)
    """)
    exit(2)
}

func parsed<T>(_ value: T?) -> T {
    guard let value else { usage() }
    return value
}

/// Plant community weights plus moisture, exposure and bare-rock propensity, as bundle channels.
func vegetationChannels(_ v: Vegetation.Result, hardness: Grid?) -> [(name: String, grid: Grid)] {
    // Two cells out to sea, so the sand follows the refined shore, not the 78 m grid's.
    let offshore = v.extendedOffshore(cells: 2)
    var channels: [(name: String, grid: Grid)] = Vegetation.Community.allCases.map { (name: $0.channel, grid: offshore.weight($0)) }
    channels.append((name: "mai", grid: v.mai))
    channels.append((name: "exposure", grid: v.exposure))
    channels.append((name: "rock", grid: Vegetation.rockPropensity(v, hardness: hardness)))
    return channels
}

/// Share of land per plant community, rounded, for info.json.
func biomeShares(_ v: Vegetation.Result, height: Grid, seaLevel: Float) -> [String: Double] {
    var out = [String: Double]()
    for (c, share) in v.landShares(height: height, seaLevel: seaLevel) { out[c.name] = (share * 1000).rounded() / 1000 }
    return out
}

var params = Island.Params()
var outDir = "out"
var refineFactor = 0
var refineParams = Refine.Params()
var finePath: String? = nil

/// Refinement flags shared by the generator and import modes; false if `flag` isn't one.
func parseRefine(_ flag: String, _ value: String) -> Bool {
    switch flag {
    case "--refine": refineFactor = parsed(Int(value))
    case "--fine": finePath = value
    case "--detail": refineParams.detail = parsed(Double(value))
    case "--flute-start": refineParams.fluteStart = parsed(Double(value))
    case "--flute-full": refineParams.fluteFull = parsed(Double(value))
    case "--flute-base": refineParams.fluteBase = parsed(Double(value))
    case "--dissection-cap": refineParams.dissectionCap = parsed(Double(value))
    case "--planar-walls": refineParams.planarWalls = parsed(Double(value))
    case "--gentle": refineParams.gentle = parsed(Double(value))
    case "--gentle-start": refineParams.gentleStart = parsed(Double(value))
    case "--gentle-full": refineParams.gentleFull = parsed(Double(value))
    case "--gentle-across": refineParams.gentleAcross = parsed(Double(value))
    case "--gentle-along": refineParams.gentleAlong = parsed(Double(value))
    case "--gentle-roughness": refineParams.gentleRoughness = parsed(Double(value))
    case "--flute-across": refineParams.acrossWavelength = parsed(Double(value))
    case "--flute-along": refineParams.alongWavelength = parsed(Double(value))
    case "--roughness": refineParams.roughness = parsed(Double(value))
    case "--channel-start": refineParams.channelStart = parsed(Double(value))
    case "--channel-full": refineParams.channelFull = parsed(Double(value))
    case "--crest-sharpen": refineParams.crestSharpen = parsed(Double(value))
    case "--crest-tip": refineParams.crestTip = parsed(Double(value))
    case "--crest-max": refineParams.crestMax = parsed(Double(value))
    case "--crest-width":
        let v = value.split(separator: ",").compactMap { Double($0) }
        guard v.count == 2 else { usage() }
        refineParams.crestWidth = (v[0], v[1])
    case "--crest-slope":
        let v = value.split(separator: ",").compactMap { Double($0) }
        guard v.count == 2 else { usage() }
        refineParams.crestSlope = (v[0], v[1])
    case "--notch": refineParams.notchAmplitude = parsed(Double(value))
    case "--notch-wavelength": refineParams.notchWavelength = parsed(Double(value))
    case "--shore-smoothing": refineParams.shoreSmoothing = parsed(Double(value))
    case "--shore-wander": refineParams.shoreWander = parsed(Double(value))
    case "--beach-slope": refineParams.beachSlope = parsed(Double(value))
    case "--shoreface":
        let v = value.split(separator: ",").compactMap { Double($0) }
        guard v.count == 2 else { usage() }
        (refineParams.shorefaceSlope, refineParams.shorefaceDepth) = (v[0], v[1])
    default: return false
    }
    return true
}
var bundleDir: String? = nil
var placeStructures = true

/// Places the island's structures (SitePlanner), grades `fine` under them, and writes
/// structures.json plus preview maps to `out` when given. Returns the structures and graded heights.
func planStructures(fine: Grid, coarse: Grid, seaLevel: Float, drainage: Grid?, clouds: Grid?,
                    vegetation: Vegetation.Result, windDirection: Double, seed: UInt64,
                    out: URL?) throws -> (structures: [Structure], height: Grid) {
    var context = SiteContext(fine: fine, coarse: coarse, seaLevel: seaLevel, drainage: drainage, clouds: clouds,
                              communities: vegetation.weights, windDirection: windDirection, seed: seed)
    context.mai = vegetation.mai
    context.exposure = vegetation.exposure
    let (structures, graded) = SitePlanner.plan(context)
    for s in structures {
        print(String(format: "  %@ at (%.0f, %.0f) m, heading %.0f°, %@ m, elevation %.1f m, grade %.2f%%, %@",
                     s.id, s.x, s.y, s.heading, s.zones.first.map { String(format: "%.0f × %.0f", 2 * $0.halfLength, 2 * $0.halfWidth) } ?? "?", s.elevation, s.slope * 100,
                     s.properties["designators"] ?? ""))
    }
    if let out {
        try StructureManifest(structures: structures).write(to: out.appendingPathComponent(StructureManifest.fileName))
        let domain = Double(coarse.width) * coarse.cellSize
        try Preview.write(Preview.structures(structures, over: Preview.hillshade(coarse, seaLevel: seaLevel), domain: domain),
                          to: out.appendingPathComponent("structures.png"))
        for s in structures {
            try Preview.write(Preview.structureCloseUp(s, height: fine, seaLevel: seaLevel),
                              to: out.appendingPathComponent("\(s.id)-before.png"))
            try Preview.write(Preview.structureCloseUp(s, height: graded, seaLevel: seaLevel),
                              to: out.appendingPathComponent("\(s.id)-after.png"))
        }
    }
    return (structures, graded)
}

func parseOnOff(_ value: String) -> Bool {
    switch value {
    case "on": return true
    case "off": return false
    default: usage()
    }
}
var timer: PhaseTimer?
var args = CommandLine.arguments.dropFirst()

// Shelf mode: how the sea floor falls away from the shore, for any island bundle.
if args.first == "--shelf" {
    args.removeFirst()
    guard !args.isEmpty else { usage() }
    for path in args {
        do {
            let bundle = try IslandBundle(url: URL(fileURLWithPath: path))
            let level = (try bundle.channel("height")).size > 4096 ? 1 : 0
            let h = try bundle.grid("height", level: level)
            print(ShelfProfile.measure(h, seaLevel: Float(bundle.manifest.seaLevel)).table(path))
        } catch {
            print("\(path): \(error)"); exit(1)
        }
    }
    exit(0)
}

// Rock mode: adds the bare-rock propensity channel to existing bundles from their moisture,
// exposure and (where they have it) hardness channels, without baking them again.
if args.first == "--add-rock" {
    args.removeFirst()
    guard !args.isEmpty else { usage() }
    for path in args {
        do {
            let bundle = try IslandBundle(url: URL(fileURLWithPath: path))
            let mai = try bundle.grid("mai"), exposure = try bundle.grid("exposure")
            let hardness = try? bundle.grid("hardness", level: (try bundle.channel("hardness")).size > 1024 ? 1 : 0)
            let v = Vegetation.Result(weights: [], mai: mai, exposure: exposure)
            try bundle.adding("rock", grid: Vegetation.rockPropensity(v, hardness: hardness))
            print("\(path): added rock \(mai.width)² at \(mai.cellSize) m\(hardness == nil ? " (no hardness)" : "")")
        } catch {
            print("\(path): \(error)"); exit(1)
        }
    }
    exit(0)
}

// Rock preview: where RockCover lays bare rock on a bundle's island (red over a hillshade), as
// the runtime computes it, with the share of land it covers. Optionally a window X0,Y0,X1,Y1 (m).
if args.first == "--rock-preview" {
    args.removeFirst()
    guard args.count >= 2 else { usage() }
    let bundle = try IslandBundle(url: URL(fileURLWithPath: args.removeFirst()))
    let out = URL(fileURLWithPath: args.removeFirst())
    let channel = try bundle.channel("height")
    let level = channel.size > 4096 ? 1 : 0
    let h = try bundle.grid("height", level: level)
    let full = try bundle.grid("height", level: 0)
    let rock = try bundle.grid("rock")
    let exposure = try? bundle.grid("exposure")
    let domain = Double(channel.size) * channel.cellMetres
    let window = args.first.map { $0.split(separator: ",").compactMap { Double($0) } } ?? [0, 0, domain, domain]
    guard window.count == 4 else { usage() }
    let sea = Float(bundle.manifest.seaLevel)
    func bilinear(_ g: Grid, _ x: Double, _ y: Double) -> Double {
        Double(g.sample(x: x / g.cellSize - 0.5, y: y / g.cellSize - 0.5))
    }
    let side = Swift.min(2048, Int(((window[2] - window[0]) / full.cellSize).rounded()))
    let step = (window[2] - window[0]) / Double(side)
    var view = Grid(width: side, height: side, cellSize: step)
    var cover = view, crestBand = view
    var land = 0.0, bare = 0.0, total = 0.0, banded = 0.0
    for j in 0..<side {
        for i in 0..<side {
            let x = window[0] + (Double(i) + 0.5) * step, y = window[1] + (Double(j) + 0.5) * step
            let z = bilinear(level == 0 ? h : full, x, y)
            view[i, j] = Float(z)
            guard z > Double(sea) else { continue }
            let e = full.cellSize
            let slope = hypot(bilinear(full, x + e, y) - bilinear(full, x - e, y), bilinear(full, x, y + e) - bilinear(full, x, y - e)) / (2 * e)
            let crest = RockCover.knife(x: x, y: y, radius: RockCover.crestRadius) { bilinear(full, $0, $1) }
            let p = Double(rock.sample(x: x / domain * Double(rock.width) - 0.5, y: y / domain * Double(rock.height) - 0.5))
            let c = RockCover.cover(propensity: p, slope: slope, crest: crest)
            cover[i, j] = Float(c)
            let ex = exposure.map { Double($0.sample(x: x / domain * Double($0.width) - 0.5, y: y / domain * Double($0.height) - 0.5)) } ?? 0
            let b = RockCover.crestBand(crest: crest, exposure: ex)
            crestBand[i, j] = Float(b)
            land += 1; total += c; banded += b; if c > 0.5 { bare += 1 }
        }
    }
    var image = Preview.hillshade(view, seaLevel: sea)
    for j in 0..<side {
        for i in 0..<side {
            let c = Double(cover[i, j]), b = 0.7 * Double(crestBand[i, j]) * (1 - c)
            let o = ((side - 1 - j) * side + i) * 3
            // The crest band's low cover in yellow-green, the rock in red over it.
            image.rgb[o] = UInt8(Double(image.rgb[o]) * (1 - b) + 170 * b)
            image.rgb[o + 1] = UInt8(Double(image.rgb[o + 1]) * (1 - b) + 220 * b)
            image.rgb[o + 2] = UInt8(Double(image.rgb[o + 2]) * (1 - b) + 40 * b)
            image.rgb[o] = UInt8(Swift.min(255, Double(image.rgb[o]) * (1 - c) + 230 * c))
            image.rgb[o + 1] = UInt8(Double(image.rgb[o + 1]) * (1 - 0.8 * c))
            image.rgb[o + 2] = UInt8(Double(image.rgb[o + 2]) * (1 - 0.8 * c))
        }
    }
    try Preview.write(image, to: out)
    print(String(format: "rock: mean cover %.4f of land, %.4f of land over half bare; crest band %.4f of land",
                 total / Swift.max(land, 1), bare / Swift.max(land, 1), banded / Swift.max(land, 1)))
    exit(0)
}

// Scoring mode: realism metrics for any heightfield, such as a real DEM.
if args.first == "--score" {
    var path: String?, cellSize: Double?, width: Int?, seaLevel: Float = 0
    while let flag = args.popFirst() {
        guard let value = args.popFirst() else { usage() }
        switch flag {
        case "--score": path = value
        case "--cell": cellSize = parsed(Double(value))
        case "--width": width = parsed(Int(value))
        case "--sea-level": seaLevel = parsed(Float(value))
        default: usage()
        }
    }
    guard let path, let cellSize, let data = FileManager.default.contents(atPath: path) else { usage() }
    let values = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    let w = width ?? Int(Double(values.count).squareRoot())
    guard w > 0, values.count % w == 0 else { print("size \(values.count) is not a multiple of width \(w)"); exit(1) }
    var grid = Grid(width: w, height: values.count / w, cellSize: cellSize)
    grid.values = values
    // A real DEM has flat floors, harbours and resampling noise that stop flow, which
    // would understate drainage density and Hack's exponent: fill pits first, as the
    // generator does, and report how many there were.
    let rawPits = Realism.measure(grid, seaLevel: seaLevel).pits
    PriorityFlood.fill(&grid, seaLevel: seaLevel)
    var scored = Realism.measure(grid, seaLevel: seaLevel).json
    scored["pitsBeforeFill"] = rawPits
    let json = try JSONSerialization.data(withJSONObject: scored, options: [.prettyPrinted, .sortedKeys])
    print(String(decoding: json, as: UTF8.self))
    exit(0)
}

// Import mode: a real DEM as an island bundle, to walk next to the generated islands.
if args.first == "--import" {
    var path: String?, cellSize: Double?, seaLevel: Float = 0, previewDir: String?
    while let flag = args.popFirst() {
        guard let value = args.popFirst() else { usage() }
        switch flag {
        case "--import": path = value
        case "--cell": cellSize = parsed(Double(value))
        case "--bundle": bundleDir = value
        case "--sea-level": seaLevel = parsed(Float(value))
        case "--out": previewDir = value
        case "--structures": placeStructures = parseOnOff(value)
        default: if !parseRefine(flag, value) { usage() }
        }
    }
    guard let path, let cellSize, let bundleDir, let data = FileManager.default.contents(atPath: path) else { usage() }
    let values = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    let w = Int(Double(values.count).squareRoot())
    guard w > 0, w * w == values.count else { print("\(path) is not a square float32 grid"); exit(1) }
    var grid = Grid(width: w, height: w, cellSize: cellSize)
    grid.values = values
    // Heights stay as surveyed (harbours and flat floors keep their pits), so the walk is
    // the real island. Rain comes from the same climate model as the generated islands so
    // moisture-driven materials compare like for like.
    let start = Date()
    let rain = Climate.precipitation(height: grid, seaLevel: seaLevel, params: params.climate)
    var height = grid
    if refineFactor > 1 {
        // Refining a coarse copy of a real DEM is how the refinement is calibrated: the
        // result is scored against the DEM at full resolution.
        var filled = grid
        PriorityFlood.fill(&filled, seaLevel: seaLevel)
        refineParams.factor = refineFactor
        height = Refine.refine(filled, drainageArea: Realism.drainageArea(filled, seaLevel: seaLevel),
                               seaLevel: seaLevel, params: refineParams)
        print(String(format: "refined to %d² at %.2f m in %.1f s", height.width, height.cellSize, Date().timeIntervalSince(start)))
        if let finePath { try Preview.writeRaw(height, to: URL(fileURLWithPath: finePath)) }
    }
    // Plant communities need no finer grid than a generated island's (~80 m), and the
    // cloud and drainage passes are much cheaper there.
    let coarse = Vegetation.downsample(grid, factor: Swift.max(1, Int((80 / cellSize).rounded())))
    let coarseRain = Climate.precipitation(height: coarse, seaLevel: seaLevel, params: params.climate)
    var cloudParams = Clouds.Params()
    cloudParams.windDirection = params.climate.windDirection
    let clouds = Clouds.coverage(height: coarse, seaLevel: seaLevel, params: cloudParams)
    var vegetationParams = Vegetation.Params()
    vegetationParams.windDirection = params.climate.windDirection
    let vegetation = Vegetation.bake(height: coarse, rain: coarseRain, clouds: clouds, seaLevel: seaLevel, params: vegetationParams)
    var importStructures: [Structure] = []
    if placeStructures {
        var filledCoarse = coarse
        PriorityFlood.fill(&filledCoarse, seaLevel: seaLevel)
        let outURL = previewDir.map { URL(fileURLWithPath: $0, isDirectory: true) }
        if let outURL { try FileManager.default.createDirectory(at: outURL, withIntermediateDirectories: true) }
        (importStructures, height) = try planStructures(fine: height, coarse: coarse, seaLevel: seaLevel,
                                                  drainage: Realism.drainageArea(filledCoarse, seaLevel: seaLevel),
                                                  clouds: clouds, vegetation: vegetation,
                                                  windDirection: params.climate.windDirection, seed: params.seed, out: outURL)
    }
    let channels: [(name: String, grid: Grid)] = [("height", height), ("rain", rain)] + vegetationChannels(vegetation, hardness: nil)
    let bundle = try IslandBundle.write(channels, seaLevel: Double(seaLevel),
                                        to: URL(fileURLWithPath: bundleDir, isDirectory: true))
    try StructureManifest(structures: importStructures).write(to: bundle.url.appendingPathComponent(StructureManifest.fileName))
    let h = try bundle.channel("height")
    print(String(format: "wrote bundle %@: height %d² at %.2f m in %d levels, in %.1f s", bundleDir, h.size, h.cellMetres, h.levels, Date().timeIntervalSince(start)))
    let shares = biomeShares(vegetation, height: coarse, seaLevel: seaLevel)
    if let previewDir {
        let out = URL(fileURLWithPath: previewDir, isDirectory: true)
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        try Preview.write(Preview.biomes(vegetation, height: coarse, seaLevel: seaLevel), to: out.appendingPathComponent("biomes.png"))
        try Preview.write(Preview.gray(coarseRain), to: out.appendingPathComponent("rain.png"))
        try JSONSerialization.data(withJSONObject: shares, options: [.prettyPrinted, .sortedKeys]).write(to: out.appendingPathComponent("biomes.json"))
    }
    print(String(decoding: try JSONSerialization.data(withJSONObject: shares, options: [.sortedKeys]), as: UTF8.self))
    exit(0)
}

while let flag = args.popFirst() {
    if flag == "--profile" { timer = PhaseTimer(); continue }
    guard let value = args.popFirst() else { usage() }
    switch flag {
    case "--seed": params.seed = parsed(UInt64(value))
    case "--size": params.size = parsed(Int(value))
    case "--steps": params.steps = parsed(Int(value))
    case "--domain": params.domainSize = parsed(Double(value))
    case "--deposition": params.erosion.deposition = parsed(Double(value))
    case "--slope-exponent":
        params.erosion.slopeExponent = parsed(Double(value))
        params.erosion.areaExponent = params.erosion.slopeExponent / 2
    case "--reference-slope": params.erosion.referenceSlope = parsed(Double(value))
    case "--critical-slope": params.erosion.criticalSlope = parsed(Double(value))
    case "--knickpoint-slope": params.erosion.knickpointSlope = parsed(Double(value))
    case "--waterfall-retreat": params.erosion.waterfallRetreat = parsed(Double(value))
    case "--headwall-retreat": params.erosion.headwallRetreat = parsed(Double(value))
    case "--waterfall-min-q": params.erosion.waterfallMinDischarge = parsed(Double(value))
    case "--land-exponent": params.landExponent = parsed(Double(value))
    case "--coast-slope": params.coastSlope = parsed(Double(value))
    case "--rift-descent": params.riftDescent = parsed(Double(value))
    case "--saddle-fill": params.saddleFill = parsed(Double(value))
    case "--pond-time": params.pondTime = parsed(Double(value))
    case "--pond-hardness": params.pondHardness = parsed(Float(value))
    case "--pond-share": params.pondShare = parsed(Double(value))
    case "--wave-retreat": params.erosion.waveRetreat = parsed(Double(value))
    case "--leeward-waves": params.erosion.leewardWaves = parsed(Double(value))
    case "--uplift": params.erosion.uplift = parsed(Double(value))
    case "--flexure": params.flexure = parsed(Double(value))
    case "--flexure-distance": params.flexureDistance = parsed(Double(value))
    case "--sea-shelf": params.shelf = parseOnOff(value)
    case "--bundle": bundleDir = value
    case "--structures": placeStructures = parseOnOff(value)
    case "--out": outDir = value
    default: if !parseRefine(flag, value) { usage() }
    }
}

let out = URL(fileURLWithPath: outDir, isDirectory: true)
try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)

let start = Date()
var lastReported = -1
let island = Island.generate(params, timer: timer) { fraction in
    let percent = Int(fraction * 100)
    if percent / 10 != lastReported / 10 {
        lastReported = percent
        print("eroding… \(percent)%")
    }
}
let elapsed = Date().timeIntervalSince(start)

let sea = params.erosion.seaLevel
try Preview.write(Preview.hillshade(island.height, seaLevel: sea), to: out.appendingPathComponent("hillshade.png"))
try Preview.write(Preview.flow(island.drainageArea), to: out.appendingPathComponent("flow.png"))
try Preview.write(Preview.gray(island.rain), to: out.appendingPathComponent("rain.png"))
try Preview.write(Preview.gray(island.hardness), to: out.appendingPathComponent("hardness.png"))
try Preview.writeRaw(island.height, to: out.appendingPathComponent("height.r32"))
if let scarp = island.scarp {
    // Lets IslandApp's snapshots aim the pali view at the same cliff.
    let json: [String: Double] = ["x": scarp.x, "y": scarp.y, "direction": scarp.direction, "halfLength": scarp.halfLength]
    try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys]).write(to: out.appendingPathComponent("scarp.json"))
}

// Standing trade-wind cloud coverage for the renderer, for normal and strong trades
// (research/clouds.md §3). The runtime adds drifting cumulus and the daily cycle.
var cloudParams = Clouds.Params()
cloudParams.windDirection = params.climate.windDirection
var strongCloudParams = Clouds.Params.strongTrades
strongCloudParams.windDirection = params.climate.windDirection
let clouds = timer?.measure("clouds") { Clouds.coverage(height: island.height, seaLevel: sea, params: cloudParams) }
    ?? Clouds.coverage(height: island.height, seaLevel: sea, params: cloudParams)
let strongClouds = Clouds.coverage(height: island.height, seaLevel: sea, params: strongCloudParams)
try Preview.writeRaw(clouds, to: out.appendingPathComponent("clouds-trades.r32"))
try Preview.writeRaw(strongClouds, to: out.appendingPathComponent("clouds-strong.r32"))
try Preview.write(Preview.clouds(clouds, over: Preview.hillshade(island.height, seaLevel: sea)), to: out.appendingPathComponent("clouds.png"))
let cloudInfo: [String: Any] = [
    "size": clouds.width,
    "cellMetres": clouds.cellSize,
    "windDirection": params.climate.windDirection,
    "regimes": [
        "trades": ["file": "clouds-trades.r32", "windSpeed": cloudParams.windSpeed],
        "strong": ["file": "clouds-strong.r32", "windSpeed": strongCloudParams.windSpeed],
    ],
]
try JSONSerialization.data(withJSONObject: cloudInfo, options: [.prettyPrinted, .sortedKeys]).write(to: out.appendingPathComponent("clouds.json"))
let cloudStats = Clouds.stats(coverage: clouds, height: island.height, seaLevel: sea, windDirection: params.climate.windDirection)

// Native plant communities (research/vegetation.md §5).
var vegetationParams = Vegetation.Params()
vegetationParams.windDirection = params.climate.windDirection
vegetationParams.seed = params.seed
let vegetation = timer?.measure("vegetation") { Vegetation.bake(height: island.height, rain: island.rain, clouds: clouds, seaLevel: sea, params: vegetationParams) }
    ?? Vegetation.bake(height: island.height, rain: island.rain, clouds: clouds, seaLevel: sea, params: vegetationParams)
try Preview.write(Preview.biomes(vegetation, height: island.height, seaLevel: sea), to: out.appendingPathComponent("biomes.png"))

// Ground colour from the plant communities, for the ground views.
var communityWeights = [String: Grid]()
for c in Vegetation.Community.allCases { communityWeights[c.channel] = vegetation.weight(c) }
let canopy = Look.canopyMap(weights: communityWeights, domain: params.domainSize)

// Ground-level pictures from a walker's eye height, rendered on the CPU.
let lighting = timer?.measure("lighting") { TerrainLighting.bake(height: island.height, seaLevel: sea) }
    ?? TerrainLighting.bake(height: island.height, seaLevel: sea)
if let timer { print("time by phase (\(ProcessInfo.processInfo.activeProcessorCount) cores):\n" + timer.report) }
for view in Viewpoints.automatic(height: island.height, drainageArea: island.drainageArea, seaLevel: sea, scarp: island.scarp) {
    let image = GroundView.render(island.height, camera: view.camera, seaLevel: sea, lighting: lighting, canopy: canopy)
    try Preview.write(image, to: out.appendingPathComponent("view-\(view.name).png"))
}

let land = island.height.values.filter { $0 > sea }.count
let lowland = island.height.values.filter { $0 > sea && $0 < sea + 20 }.count

// Mean land slope on each side of the island relative to the wind: the windward half
// should be the more dissected (steeper on average), not planed flat.
let wind = (cos(params.climate.windDirection), sin(params.climate.windDirection))
var summitIndex = 0
for i in 0..<island.height.count where island.height.values[i] > island.height.values[summitIndex] { summitIndex = i }
let sx = summitIndex % params.size, sy = summitIndex / params.size
var slopeSum = (windward: 0.0, leeward: 0.0), slopeCount = (windward: 0, leeward: 0)
var steep = 0 // land steeper than 35°: cliffs such as a pali
for y in 1..<(params.size - 1) {
    for x in 1..<(params.size - 1) {
        let g = island.height
        guard g[x, y] > sea + 1 else { continue }
        let gx = Double(g[x + 1, y] - g[x - 1, y]) / (2 * g.cellSize)
        let gy = Double(g[x, y + 1] - g[x, y - 1]) / (2 * g.cellSize)
        let slope = (gx * gx + gy * gy).squareRoot()
        if slope > 0.7 { steep += 1 }
        // Upwind of the summit means against the wind direction.
        if Double(x - sx) * wind.0 + Double(y - sy) * wind.1 < 0 {
            slopeSum.windward += slope; slopeCount.windward += 1
        } else {
            slopeSum.leeward += slope; slopeCount.leeward += 1
        }
    }
}
func rounded(_ v: Double, _ places: Double = 1000) -> Double { (v * places).rounded() / places }
let landKm2 = Double(land) * island.height.cellArea / 1e6
let info: [String: Any] = [
    "seed": params.seed,
    "size": params.size,
    "domainMetres": params.domainSize,
    "cellMetres": island.height.cellSize,
    "steps": params.steps,
    "slopeExponent": params.erosion.slopeExponent,
    "deposition": params.erosion.deposition,
    "referenceSlope": params.erosion.referenceSlope,
    "criticalSlope": params.erosion.criticalSlope,
    "knickpointSlope": params.erosion.knickpointSlope,
    "waterfallRetreat": params.erosion.waterfallRetreat,
    "headwallRetreat": params.erosion.headwallRetreat,
    "waterfallMinDischarge": params.erosion.waterfallMinDischarge,
    "landExponent": params.landExponent,
    "coastSlope": params.coastSlope,
    "riftDescent": params.riftDescent,
    "saddleFill": params.saddleFill,
    "pondTime": params.pondTime,
    "pondHardness": params.pondHardness,
    "pondShare": params.pondShare,
    "waveRetreat": params.erosion.waveRetreat,
    "leewardWaves": params.erosion.leewardWaves,
    "uplift": params.erosion.uplift,
    "flexure": params.flexure,
    "seaShelf": params.shelf,
    "flexureDistance": params.flexureDistance,
    "landAreaKm2": (landKm2 * 10).rounded() / 10,
    "maxHeightMetres": Double(island.height.range.max),
    "steepFraction": rounded(Double(steep) / Double(Swift.max(land, 1)), 10000),
    "lowlandFraction": rounded(Double(lowland) / Double(Swift.max(land, 1))),
    "meanSlopeWindward": rounded(slopeSum.windward / Double(Swift.max(slopeCount.windward, 1))),
    "meanSlopeLeeward": rounded(slopeSum.leeward / Double(Swift.max(slopeCount.leeward, 1))),
    "seconds": (elapsed * 10).rounded() / 10,
    "realism": Realism.measure(island.height, seaLevel: sea).json,
    "cloudLand": rounded(cloudStats.land),
    "cloudWindward": rounded(cloudStats.windward),
    "cloudLeeward": rounded(cloudStats.leeward),
    "biomes": biomeShares(vegetation, height: island.height, seaLevel: sea),
]
let json = try JSONSerialization.data(withJSONObject: info, options: [.prettyPrinted, .sortedKeys])
try json.write(to: out.appendingPathComponent("info.json"))

// Final refinement to ~10 m (plan §3.8) and the island bundle for the runtime.
var bundleHeight = island.height
if refineFactor > 1 {
    refineParams.factor = refineFactor
    refineParams.seed = params.seed
    let refineStart = Date()
    let fine = Refine.refine(island.unshelved, drainageArea: island.drainageArea, seaLevel: sea, params: refineParams,
                             seaFloor: island.height, hardness: island.hardness)
    print(String(format: "refined to %d² at %.1f m in %.1f s", fine.width, fine.cellSize, Date().timeIntervalSince(refineStart)))
    try Preview.writeRaw(fine, to: out.appendingPathComponent("height-fine.r32"))
    bundleHeight = fine
}
// Man-made structures, sited on the final heights and graded into them.
var structures: [Structure] = []
if placeStructures {
    (structures, bundleHeight) = try planStructures(fine: bundleHeight, coarse: island.height, seaLevel: sea,
                                                    drainage: island.drainageArea, clouds: clouds, vegetation: vegetation,
                                                    windDirection: params.climate.windDirection, seed: params.seed, out: out)
}
if let bundleDir {
    let bundleStart = Date()
    let channels: [(name: String, grid: Grid)] = [
        ("height", bundleHeight),
        ("rain", island.rain),
        ("drainage", island.drainageArea),
        ("hardness", island.hardness),
        ("clouds-trades", clouds),
    ] + vegetationChannels(vegetation, hardness: island.hardness)
    let bundle = try IslandBundle.write(channels, seaLevel: Double(sea), to: URL(fileURLWithPath: bundleDir, isDirectory: true))
    try StructureManifest(structures: structures).write(to: bundle.url.appendingPathComponent(StructureManifest.fileName))
    let h = try bundle.channel("height")
    print(String(format: "wrote bundle %@: height %d² in %d levels, in %.1f s", bundleDir, h.size, h.levels, Date().timeIntervalSince(bundleStart)))
}
print(String(decoding: json, as: UTF8.self))
