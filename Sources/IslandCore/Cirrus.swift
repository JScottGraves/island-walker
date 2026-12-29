import Foundation

/// High thin cirrus: a flat sheet of ice cloud near the tropopause, far above the trade
/// cumulus and their ~2 km inversion. Over Hawaiʻi it rides the upper westerlies (the
/// subtropical jet's flank), so it drifts against the trades below, streaked along that
/// wind. Optically thin (vertical optical depth of a few tenths at most), it shows as wisps
/// and veils lit by the sun and sky; at that height it stays sunlit for minutes after sunset
/// at the ground and takes the reddened light that grazes the lower atmosphere.
///
/// The renderer draws it per sky pixel (cirrusLayer in CloudShaders); this side holds the
/// constants and the sunlight table it reads.
public enum Cirrus {
    /// Height of the sheet above the sea (m).
    public static let altitude = 10_000.0
    /// Upper-level wind (m/s, x east, y north): ~20 m/s from the west-southwest.
    public static let wind = (x: 18.0, y: 7.0)
    /// Default share of the sky the sheet's patches cover (0 turns cirrus off).
    public static let defaultCoverage = 0.4

    /// Texels in the sunlight table.
    public static let sunTableSize = 128
    /// The table's lowest local sine of the sun's elevation: the sun is below the cirrus'
    /// own horizon a little above it (the horizon dips ~3.2° at 10 km).
    public static let sunTableLow = -0.07

    /// Where a local sine of the sun's elevation falls in the table (0…1). Square-root spaced,
    /// so the fast changes as the sun grazes the Earth get most of the texels.
    public static func sunTableCoordinate(sinElevation mu: Double) -> Double {
        (Swift.max(0, Swift.min(1, (mu - sunTableLow) / (1 - sunTableLow)))).squareRoot()
    }

    /// Sunlight reaching the cirrus where the sun stands at `sinElevation` above that
    /// point's horizon, in the renderer's units (those of `SunLight.sun`): black once the
    /// Earth is in the way, and red for the minutes the light only grazes it.
    public static func sunlight(sinElevation mu: Double) -> RGB {
        Atmosphere.transmittance(height: altitude, mu: mu) * SunPath.scale
    }

    /// `sunlight` at each texel of the table (texel k centred at coordinate (k + ½) / size).
    public static func sunTable() -> [RGB] {
        (0..<sunTableSize).map { k in
            let c = (Double(k) + 0.5) / Double(sunTableSize)
            return sunlight(sinElevation: sunTableLow + c * c * (1 - sunTableLow))
        }
    }
}
