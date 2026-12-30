import Foundation

/// The apron floodlight's lamps (docs/models.md §lamps): sodium vapour, switched by a
/// photocell as the sun sets and rises, and slow to warm up after switching on.

/// A dusk-to-dawn switch: on while the sun is more than `elevation` below the horizon.
/// Real photocells switch at a few lux, about when the sun is 2° down.
public enum Photocell {
    /// Sun elevation (radians) the cell switches at.
    public static let elevation = -2.0 * Double.pi / 180

    /// Local solar time the lamps come on in the evening of `day`, or nil when the sun never
    /// sinks that far (not on a tropical island).
    public static func switchOnHour(day: Int) -> Double? { crossing(day: day, from: 12, to: 24) }

    /// Local solar time the lamps go off in the morning of `day`.
    public static func switchOffHour(day: Int) -> Double? { crossing(day: day, from: 0, to: 12) }

    /// Minutes since the lamps came on (last evening's switching, past midnight), or nil
    /// while they are off.
    public static func minutesOn(hour: Double, day: Int) -> Double? {
        var h = hour.truncatingRemainder(dividingBy: 24)
        if h < 0 { h += 24 }
        guard SunPath.direction(hour: h, day: day).z < sin(elevation), let on = switchOnHour(day: day) else { return nil }
        return (h >= 12 ? h - on : h + 24 - on) * 60
    }

    /// Where the sun's height passes the threshold between hours `a` and `b` (bisection; it
    /// is monotonic over each half-day).
    static func crossing(day: Int, from a: Double, to b: Double) -> Double? {
        let target = sin(elevation)
        func f(_ h: Double) -> Double { SunPath.direction(hour: h, day: day).z - target }
        var lo = a, hi = b
        let flo = f(lo)
        guard flo * f(hi) < 0 else { return nil }
        for _ in 0..<60 {
            let mid = 0.5 * (lo + hi)
            if (f(mid) < 0) == (flo < 0) { lo = mid } else { hi = mid }
        }
        return 0.5 * (lo + hi)
    }
}

/// Sodium vapour lamps, the orange light of old airfields and roads.
public enum SodiumLamp: String, CaseIterable, Sendable {
    /// High pressure (SON): golden orange, a broadened sodium spectrum near 2,100 K
    /// (chromaticity x 0.52, y 0.42). Full brightness about four minutes after switching on,
    /// starting as a dim bluish-white arc in the xenon and mercury.
    case highPressure = "hps"
    /// Low pressure (SOX): the single sodium line at 589 nm, a deeper orange with no blue at
    /// all. The tube first glows a dim neon red (its starting gas), turning orange over about
    /// ten minutes as the sodium vaporises.
    case lowPressure = "lps"

    /// Linear sRGB with luminance 1 (Rec. 709 weights), negative components clipped.
    public var colour: SIMD3<Double> {
        switch self {
        case .highPressure: return Self.normalised(Self.rgb(x: 0.52, y: 0.42))
        case .lowPressure: return Self.normalised(Self.rgb(x: 0.5755, y: 0.4240))
        }
    }

    /// How far colours collapse to one hue under it (0–1): low pressure's single line shows
    /// every surface as a shade of orange, only its reflectance near 589 nm counting.
    public var monochrome: Double { self == .lowPressure ? 1 : 0 }

    /// Minutes from switching on to full output.
    public var warmUpMinutes: Double {
        switch self {
        case .highPressure: return 4.5
        case .lowPressure: return 10
        }
    }

    /// Output (0–1 of full) and colour (luminance 1) `minutesOn` minutes after switching on.
    public func state(minutesOn m: Double) -> (output: Double, colour: SIMD3<Double>) {
        if m >= warmUpMinutes { return (1, colour) }
        let t = Swift.max(m, 0)
        switch self {
        case .lowPressure:
            // Neon's red glow at 2 % until the sodium starts to vaporise after a minute.
            let neon = Self.normalised(SIMD3(1, 0.03, 0.03))
            let sodium = Self.smoothstep(1, warmUpMinutes, t)
            let c = Self.normalised(neon + (colour - neon) * Self.smoothstep(1, 4, t))
            return (0.02 + 0.98 * sodium, c)
        case .highPressure:
            let arc = Self.normalised(SIMD3(0.75, 0.85, 1.0))
            let c = Self.normalised(arc + (colour - arc) * Self.smoothstep(0.2, 1.5, t))
            return (0.05 + 0.95 * Self.smoothstep(0.5, warmUpMinutes, t), c)
        }
    }

    static func rgb(x: Double, y: Double) -> SIMD3<Double> {
        let X = x / y, Y = 1.0, Z = (1 - x - y) / y
        let r = 3.2406 * X - 1.5372 * Y - 0.4986 * Z
        let g = -0.9689 * X + 1.8758 * Y + 0.0415 * Z
        let b = 0.0557 * X - 0.2040 * Y + 1.0570 * Z
        return SIMD3(Swift.max(r, 0), Swift.max(g, 0), Swift.max(b, 0))
    }

    static func normalised(_ c: SIMD3<Double>) -> SIMD3<Double> {
        c / (0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z)
    }

    static func smoothstep(_ a: Double, _ b: Double, _ x: Double) -> Double {
        let t = Swift.min(Swift.max((x - a) / (b - a), 0), 1)
        return t * t * (3 - 2 * t)
    }
}

/// What a structure's lamp is (its "lamp" property): sodium vapour, as on the apron's
/// floodlight, or a plain incandescent bulb, as in the pilot shack's caged door light.
public enum LampType: Equatable, Sendable {
    case sodium(SodiumLamp)
    /// A tungsten filament near 2,700 K: warm white, full the instant it's switched on.
    case incandescent
    /// A neutral white LED near 4,000 K, as in a headlamp (the walker's eyes): full at once.
    case led

    /// "hps", "lps", "incandescent" or "led"; nil for anything else.
    public init?(property: String) {
        if let sodium = SodiumLamp(rawValue: property) {
            self = .sodium(sodium)
        } else if property == "incandescent" {
            self = .incandescent
        } else if property == "led" {
            self = .led
        } else {
            return nil
        }
    }

    /// Linear sRGB with luminance 1.
    public var colour: SIMD3<Double> {
        switch self {
        case .sodium(let s): return s.colour
        // 2,700 K on the Planckian locus (CIE 1931 x 0.4599, y 0.4106).
        case .incandescent: return SodiumLamp.normalised(SodiumLamp.rgb(x: 0.4599, y: 0.4106))
        // 4,000 K on the Planckian locus (x 0.3805, y 0.3768).
        case .led: return SodiumLamp.normalised(SodiumLamp.rgb(x: 0.3805, y: 0.3768))
        }
    }

    /// How far colours collapse to one hue under it (SodiumLamp.monochrome).
    public var monochrome: Double {
        if case .sodium(let s) = self { return s.monochrome }
        return 0
    }

    /// Output (0–1 of full) and colour (luminance 1) `minutesOn` minutes after switching on.
    public func state(minutesOn m: Double) -> (output: Double, colour: SIMD3<Double>) {
        switch self {
        case .sodium(let s): return s.state(minutesOn: m)
        case .incandescent, .led: return (1, colour)
        }
    }
}
