import Foundation

/// Where bare rock shows (research/pali-rock.md, option A): on knife-edge crests, on the
/// steepest faces, and more of both where the rock is hard and the ground dry and exposed.
/// Wet windward crests stay mostly green, rock breaking through only where they narrow to
/// an edge.
///
/// Two parts. The bake gives a coarse 0…1 *propensity* per cell (`propensity`, the bundle's
/// "rock" channel): how readily the ground there turns to bare rock. The runtime combines
/// it with the shape of the 10 m surface (`cover`): its slope and how sharply the ground
/// falls away on both sides of a crest (`knife`). Every consumer (ground textures, far albedo, pali mat, detail
/// relief, trees, stand cards, grass) calls the same `cover`, here and in its MSL twin
/// (`metal`), so plants never stand on rock the ground draws as bare or float over it.
public enum RockCover {
    /// Propensity from the bake's moisture availability (rain − PET, mm/yr), crest wind
    /// exposure (0…1) and, for generated islands, rock hardness (~0.9 typical, ~1.25 on
    /// dikes near the rifts; nil for an imported DEM).
    public static func propensity(mai: Double, exposure: Double, hardness: Double?) -> Double {
        let dry = 1 - smoothstep(-600, 1700, mai)
        let hard = hardness.map { smoothstep(0.92, 1.2, $0) } ?? 0
        return Swift.min(1, Swift.max(0, 0.2 + 0.45 * dry + 0.3 * hard + 0.25 * Swift.min(1, Swift.max(0, exposure))))
    }

    /// Share of bare rock (0…1) on ground of slope `slope` (rise over run) and crest sharpness
    /// `crest` (`knife`), for a propensity `propensity`.
    public static func cover(propensity p: Double, slope: Double, crest: Double) -> Double {
        let knife = smoothstep(0.5, 0.95, crest)
        let face = smoothstep(1.0, 2.2, slope)
        // Dry, exposed ridges show rock on their steeper flanks too, not only at the edge.
        let dryFlank = 2 * Swift.max(p - 0.5, 0) * smoothstep(0.45, 1.0, slope)
        let r = knife * (0.45 + 0.85 * p) + face * (0.1 + 0.8 * p) + 0.4 * dryFlank
        return Swift.min(1, Swift.max(0, r))
    }

    /// Share of canopy trees (and stand cards) and of shrubs left standing where the ground is
    /// half bare rock: shrubs root in its cracks.
    public static let canopyCracks = 0.1, shrubCracks = 0.35

    /// Whether a plant or blade whose hash is `r` (0…1) gives way to rock of cover `rock`: all
    /// of them on bare rock, all but `cracks` of them where it is half rock.
    public static func clears(rock: Double, r: Double, cracks: Double) -> Bool {
        r < smoothstep(0.15, 0.85, rock) * (1 + (1 - 2 * abs(rock - 0.5)) * (1 - 2 * cracks))
    }

    /// Share of grass and sedge (blades, clusters and the far grass layer alike) that gives
    /// way to rock of cover `rock`: none until the ground shows mostly rock, all of it on bare
    /// rock. Gentler than the trees' and shrubs' (`clears`): where the ground texture is still
    /// mostly green, tufts grow on it.
    public static func grassCleared(rock: Double) -> Double {
        smoothstep(0.45, 1.0, rock)
    }

    /// Distance (m) over which `knife` looks for the ground falling away: the crest bands
    /// RockCover lays bare are about this wide. At 10 m the refined islands' flutes make
    /// sharp little spurs all over the walls (their 99th-percentile curvature is 2.4 times
    /// the real Oahu DEM's), at 40 m only the main crests stand out.
    public static let crestRadius = 40.0

    /// How sharp a crest (x, y) is on the surface `height` (bilinear on the 10 m samples, or
    /// coarser): along each axis, how far the ground falls on the lower side within `radius`,
    /// over `radius` (0 if it rises on either side), the two combined as a vector. On a
    /// straight knife-edge whichever way it runs, that is its flank slope, falling off to 0
    /// between a third and a half of `radius` either side of it (by how the edge runs); more
    /// on a peak; 0 off crests. Five samples, as
    /// the plants' scatter runs it every frame.
    public static func knife(x: Double, y: Double, radius r: Double, height: (Double, Double) -> Double) -> Double {
        let c = height(x, y)
        let kx = Swift.max(0, Swift.min(c - height(x - r, y), c - height(x + r, y))) / r
        let ky = Swift.max(0, Swift.min(c - height(x, y - r), c - height(x, y + r))) / r
        return (kx * kx + ky * ky).squareRoot()
    }

    /// How much of the ground is crest band (0…1): narrow crests and windswept ridgetops,
    /// where no canopy tree or stand of them grows but low cover does: uluhe fern mats and
    /// ʻuki sedge where it is wet, ʻaʻaliʻi and grass where it is dry, bare rock (`cover`)
    /// in its middle. `crest` is `knife` (wider than the rock's edge: it starts at a gentler
    /// fall), `exposure` the bake's crest wind exposure (the bundle's "exposure" channel).
    public static func crestBand(crest: Double, exposure: Double) -> Double {
        Swift.max(smoothstep(0.3, 0.6, crest), smoothstep(0.15, 0.5, exposure))
    }

    /// Whether a plant whose hash is `r` gives way to rock or to the crest band: rock as in
    /// `clears`; canopy trees and stand cards (`canopy`) also give way to the band.
    public static func clears(rock: Double, band: Double, r: Double, canopy: Bool) -> Bool {
        clears(rock: rock, r: r, cracks: canopy ? canopyCracks : shrubCracks) || (canopy && r < band)
    }

    static func smoothstep(_ a: Double, _ b: Double, _ x: Double) -> Double {
        let t = Swift.min(1, Swift.max(0, (x - a) / (b - a)))
        return t * t * (3 - 2 * t)
    }

    /// The MSL twins of `cover` and `crestBand` (DetailShaders has `knife`'s: crestKnife).
    public static let metal = """
    // RockCover.cover (IslandCore): bare rock share from the propensity map, slope and crest.
    float rockCover(float propensity, float slope, float crest) {
        float knife = smoothstep(0.5, 0.95, crest);
        float face = smoothstep(1.0, 2.2, slope);
        float dryFlank = 2.0 * max(propensity - 0.5, 0.0) * smoothstep(0.45, 1.0, slope);
        return saturate(knife * (0.45 + 0.85 * propensity) + face * (0.1 + 0.8 * propensity) + 0.4 * dryFlank);
    }

    // RockCover.grassCleared: the share of grass and sedge bare rock clears.
    float grassCleared(float rock) {
        return smoothstep(0.45, 1.0, rock);
    }

    // RockCover.crestBand: narrow crests and windswept ridgetops, where low cover replaces trees.
    float crestBand(float crest, float exposure) {
        return max(smoothstep(0.3, 0.6, crest), smoothstep(0.15, 0.5, exposure));
    }

    """
}
