import IslandCore

/// The native species (docs/flora.md §2, §14). Native and indigenous Hawaiian flora only, as
/// it was before human contact.
public enum Species: Int, CaseIterable, Sendable {
    case ohia, koa, loulu, hapuu, naupaka, aalii
    /// The coastal strand's shrubs and mats, modelled in Blender (models/strand_plants.py).
    case naio, mao, ilima, pohuehue, akulikuli

    /// Hawaiian name, with ʻokina and kahakō.
    public var name: String {
        switch self {
        case .ohia: return "ʻōhiʻa lehua"
        case .koa: return "koa"
        case .loulu: return "loulu"
        case .hapuu: return "hāpuʻu"
        case .naupaka: return "naupaka kahakai"
        case .aalii: return "ʻaʻaliʻi"
        case .naio: return "naio"
        case .mao: return "maʻo"
        case .ilima: return "ʻilima"
        case .pohuehue: return "pōhuehue"
        case .akulikuli: return "ʻākulikuli"
        }
    }

    public var scientificName: String {
        switch self {
        case .ohia: return "Metrosideros polymorpha"
        case .koa: return "Acacia koa"
        case .loulu: return "Pritchardia martii"
        case .hapuu: return "Cibotium chamissoi"
        case .naupaka: return "Scaevola taccada"
        case .aalii: return "Dodonaea viscosa"
        case .naio: return "Myoporum sandwicense"
        case .mao: return "Gossypium tomentosum"
        case .ilima: return "Sida fallax"
        case .pohuehue: return "Ipomoea pes-caprae"
        case .akulikuli: return "Sesuvium portulacastrum"
        }
    }
}

/// What the renderer draws: a species in one growth form. ʻŌhiʻa grows as a tall tree in
/// the forests and as a dwarf shrub on wind-blasted summits and bogs; the same species,
/// built at small scale with denser branching.
public enum Plant: Int, CaseIterable, Sendable {
    case ohia, ohiaDwarf, koa, loulu, hapuu, naupaka, aalii
    /// Built in Blender (PlantModel): naio, maʻo and ʻilima shrubs, pōhuehue and ʻākulikuli mats.
    case naio, mao, ilima, pohuehue, akulikuli

    public var species: Species {
        switch self {
        case .ohia, .ohiaDwarf: return .ohia
        case .koa: return .koa
        case .loulu: return .loulu
        case .hapuu: return .hapuu
        case .naupaka: return .naupaka
        case .aalii: return .aalii
        case .naio: return .naio
        case .mao: return .mao
        case .ilima: return .ilima
        case .pohuehue: return .pohuehue
        case .akulikuli: return .akulikuli
        }
    }

    /// Whether its meshes come from a Blender model (Assets/plants/ID.glb) rather than a
    /// builder in Swift.
    public var modelled: Bool { rawValue >= Plant.naio.rawValue }

    /// A mat creeping over the ground rather than standing up: it barely sways and casts no
    /// tree shadow. The last plants in this order (FloraShaders: kFloraFirstMat).
    public var creeping: Bool { rawValue >= Plant.pohuehue.rawValue }

    /// File-name style identifier.
    public var id: String {
        switch self {
        case .ohia: return "ohia"
        case .ohiaDwarf: return "ohia-dwarf"
        case .koa: return "koa"
        case .loulu: return "loulu"
        case .hapuu: return "hapuu"
        case .naupaka: return "naupaka"
        case .aalii: return "aalii"
        case .naio: return "naio"
        case .mao: return "mao"
        case .ilima: return "ilima"
        case .pohuehue: return "pohuehue"
        case .akulikuli: return "akulikuli"
        }
    }

    /// Mature height in good conditions, metres; the scatter picks within it by site.
    public var heightRange: ClosedRange<Double> {
        switch self {
        case .ohia: return 6...20
        case .ohiaDwarf: return 0.5...3
        case .koa: return 12...25
        case .loulu: return 5...10
        case .hapuu: return 2...6
        case .naupaka: return 1...3
        case .aalii: return 1.5...6
        // Coastal forms: naio low and mounded (it grows to a tree inland), ʻilima prostrate
        // to knee high, the mats a hand or two deep.
        case .naio: return 0.7...2
        case .mao: return 0.5...1.5
        case .ilima: return 0.25...0.9
        case .pohuehue: return 0.2...0.4
        case .akulikuli: return 0.12...0.25
        }
    }

    /// The radius (m) round a plant built at `referenceHeight` that the walker can't enter:
    /// the trunk's base, with its stems' spread (Builders). Nil for plants it pushes through
    /// (shrubs and the dwarf ʻōhiʻa). Instances scale it with their height.
    public var trunkRadius: Double? {
        switch self {
        case .ohia: return 0.42     // 0.32 m stems, up to three leaning apart from the base
        case .koa: return 0.5       // 0.42 m, one or two stems
        case .loulu: return 0.17    // the palm's 0.14 m trunk, swollen at the base
        case .hapuu: return 0.3     // the tree fern's 0.22 m trunk, half again at the base
        case .ohiaDwarf, .naupaka, .aalii, .naio, .mao, .ilima, .pohuehue, .akulikuli: return nil
        }
    }

    /// Height the meshes are built at (metres); instances scale from it.
    public var referenceHeight: Double {
        switch self {
        case .ohia: return 14
        case .ohiaDwarf: return 1.6
        case .koa: return 18
        case .loulu: return 7.5
        case .hapuu: return 4
        case .naupaka: return 1.8
        case .aalii: return 3.5
        // As built in models/strand_plants.py (PLANTS).
        case .naio: return 1.4
        case .mao: return 1.0
        case .ilima: return 0.55
        case .pohuehue: return 0.3
        case .akulikuli: return 0.18
        }
    }
}

/// How a mesh surface is shaded: which texture it samples, whether it is an alpha-tested
/// card, a tint, and how much sunlight passes through it (leaves seen against the sun).
/// The shader gets this table as Metal constants (`metalTable`), indexed by
/// `FloraVertex.material`.
public struct FloraMaterial: Sendable {
    public var name: String
    /// Alpha-tested card (leaves, flowers, fronds) rather than opaque bark.
    public var card: Bool
    /// Layer in the card or bark texture array.
    public var layer: Int
    /// Multiplies the texture (linear).
    public var tint: RGB
    /// Share of sunlight transmitted through to the far side.
    public var transmission: Double
    /// Depth of the bark's furrows on a thick trunk (metres), for the parallax near the
    /// camera; thin branches get less (FloraShaders: barkSurface). 0: flat.
    public var relief: Double

    public init(_ name: String, card: Bool, layer: Int, tint: RGB = RGB(1, 1, 1), transmission: Double = 0,
                relief: Double = 0) {
        self.name = name; self.card = card; self.layer = layer; self.tint = tint; self.transmission = transmission
        self.relief = relief
    }

    /// Card texture layers, in texture-array order (Assets/<name>.png).
    public static let cardTextures = ["ohia-leaves", "ohia-flowers", "koa-phyllodes", "loulu-fan",
                                      "hapuu-frond", "naupaka-leaves", "aalii-leaves",
                                      // Sprigs modelled and rendered in Blender (models/strand_plants.py).
                                      "naio-leaves", "mao-leaves", "ilima-leaves", "pohuehue-leaves",
                                      "akulikuli-leaves"]
    /// Bark texture layers, in texture-array order.
    public static let barkTextures = ["ohia-bark", "koa-bark", "loulu-bark", "hapuu-bark", "aalii-bark"]

    public enum ID: Int, CaseIterable, Sendable {
        case ohiaBark, koaBark, louluTrunk, hapuuTrunk, pulu, aaliiBark, naupakaStem
        case ohiaLeaves, lehua, koaPhyllodes, louluFan, louluDead, hapuuFrond, naupakaLeaves, aaliiLeaves
        /// The Blender-modelled plants' (PlantModel): their models name these materials
        /// pbr_flora_<ID>.
        case naioBark, naioLeaves, maoStem, maoLeaves, ilimaStem, ilimaLeaves
        case pohuehueStem, pohuehueLeaves, akulikuliStem, akulikuliLeaves
        /// floragen's 1.7 m scale figure.
        case figure
    }

    /// Indexed by `ID`.
    public static let table: [FloraMaterial] = [
        FloraMaterial("ohia bark", card: false, layer: 0, relief: 0.035),
        FloraMaterial("koa bark", card: false, layer: 1, relief: 0.04),
        FloraMaterial("loulu trunk", card: false, layer: 2, relief: 0.01),
        FloraMaterial("hapuu trunk", card: false, layer: 3, relief: 0.02),
        // Golden pulu wool on the hāpuʻu crown and fiddleheads.
        FloraMaterial("pulu", card: false, layer: 3, tint: RGB(2.6, 2.0, 1.2)),
        FloraMaterial("aalii bark", card: false, layer: 4, relief: 0.012),
        // Young naupaka stems are pale green.
        FloraMaterial("naupaka stem", card: false, layer: 1, tint: RGB(0.9, 1.25, 0.8)),
        FloraMaterial("ohia leaves", card: true, layer: 0, transmission: 0.25),
        FloraMaterial("lehua", card: true, layer: 1, transmission: 0.35),
        FloraMaterial("koa phyllodes", card: true, layer: 2, transmission: 0.2),
        FloraMaterial("loulu fan", card: true, layer: 3, transmission: 0.15),
        FloraMaterial("loulu dead fan", card: true, layer: 3, tint: RGB(1.7, 1.35, 1.0), transmission: 0.05),
        FloraMaterial("hapuu frond", card: true, layer: 4, transmission: 0.4),
        FloraMaterial("naupaka leaves", card: true, layer: 5, transmission: 0.3),
        FloraMaterial("aalii leaves", card: true, layer: 6, transmission: 0.25),
        // Naio's grey-brown furrowed bark: ʻōhiʻa's, greyed.
        FloraMaterial("naio bark", card: false, layer: 0, tint: RGB(0.85, 0.85, 0.8), relief: 0.01),
        FloraMaterial("naio leaves", card: true, layer: 7, transmission: 0.25),
        // Maʻo and ʻilima: thin grey-green stems on ʻaʻaliʻi's stringy bark.
        FloraMaterial("mao stem", card: false, layer: 4, tint: RGB(0.95, 1.05, 0.85)),
        FloraMaterial("mao leaves", card: true, layer: 8, transmission: 0.2),
        FloraMaterial("ilima stem", card: false, layer: 4, tint: RGB(0.9, 0.95, 0.75)),
        FloraMaterial("ilima leaves", card: true, layer: 9, transmission: 0.25),
        // Green runners flushed red, and ʻākulikuli's red stems.
        FloraMaterial("pohuehue stem", card: false, layer: 1, tint: RGB(1.0, 1.15, 0.7)),
        FloraMaterial("pohuehue leaves", card: true, layer: 10, transmission: 0.3),
        FloraMaterial("akulikuli stem", card: false, layer: 1, tint: RGB(1.5, 0.75, 0.6)),
        FloraMaterial("akulikuli leaves", card: true, layer: 11, transmission: 0.35),
        FloraMaterial("figure", card: false, layer: 2, tint: RGB(0.55, 0.62, 0.9)),
    ]

    /// The table as Metal constants: per material, (tint rgb, transmission), (layer, card 0/1)
    /// and the relief's depth (m).
    public static var metalTable: String {
        let tints = table.map { m in
            String(format: "float4(%.4f, %.4f, %.4f, %.3f)", m.tint.r, m.tint.g, m.tint.b, m.transmission)
        }
        let layers = table.map { "int2(\($0.layer), \($0.card ? 1 : 0))" }
        let reliefs = table.map { String(format: "%.4f", $0.relief) }
        return """
        constant int kFloraMaterials = \(table.count);
        constant float4 kFloraTint[\(table.count)] = { \(tints.joined(separator: ", ")) };
        constant int2 kFloraLayer[\(table.count)] = { \(layers.joined(separator: ", ")) };
        constant float kFloraRelief[\(table.count)] = { \(reliefs.joined(separator: ", ")) };

        """
    }
}
