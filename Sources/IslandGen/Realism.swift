import Foundation
import IslandCore

/// Terrain statistics that can be compared between a generated island and a real DEM
/// (plan §5, acceptance criteria): hypsometry, slope distribution, drainage density,
/// Hack's law and pits. Everything is computed from the heightfield alone, with plain
/// (not rain-weighted) drainage area, so a real DEM is scored the same way.
public struct Realism: Sendable {
    /// Fraction of land area at or above each tenth of the relief (11 values, 1 → 0).
    public var hypsometry: [Double]
    /// Mean normalised elevation of land (the hypsometric integral).
    public var hypsometricIntegral: Double
    /// Fraction of land in each 5° slope band, 0–5° … 85–90° (18 values).
    public var slopeHistogram: [Double]
    /// Fraction of land steeper than 40°, the cliff tail.
    public var cliffFraction: Double
    /// Channel length per land area (km / km²), channels being cells draining ≥ `channelArea`.
    public var drainageDensity: Double
    /// Exponent h in L ∝ A^h (main stream length vs basin area), fitted over 1–100 km².
    public var hackExponent: Double
    /// Land cells with no lower neighbour that are not next to the sea (should be 0).
    public var pits: Int
    public var landAreaKm2: Double
    public var reliefMetres: Double
    /// Knife-edge crests (research/pali-rock.md): the fraction of land where, along some
    /// direction (the axes or the diagonals), the ground drops away on both sides by at least
    /// tan 35° × the distance, at 1, 2 and 4 cells. A crest rounded wider than the distance
    /// fails it, so the 1-cell share against the 4-cell one says how sharp the crests are.
    public var knife: [Double]
    /// 99th and 99.9th percentiles over land of the change of slope across a cell (the
    /// negative Laplacian × the cell; 2 × the flank slope on a knife-edge, as RockCover's crest).
    public var crestCurvature: [Double]

    public static let channelArea = 1e6 // m²

    public static func measure(_ h: Grid, seaLevel: Float = 0) -> Realism {
        let w = h.width, rows = h.height, n = h.count
        let cell = h.cellSize
        let sea = seaLevel
        var land = [Int]()
        land.reserveCapacity(n)
        var top: Float = sea
        for i in 0..<n where h.values[i] > sea {
            land.append(i)
            top = Swift.max(top, h.values[i])
        }
        let relief = Double(top - sea)
        let landCount = Swift.max(land.count, 1)

        // Hypsometry.
        var hyps = [Double](repeating: 0, count: 11)
        var integral = 0.0
        for i in land {
            let e = relief > 0 ? Double(h.values[i] - sea) / relief : 0
            integral += e
            for k in 0...10 where e >= Double(k) / 10 { hyps[k] += 1 }
        }
        hyps = hyps.map { $0 / Double(landCount) }
        integral /= Double(landCount)

        // Slopes (central differences) and steepest-descent receivers.
        var histogram = [Double](repeating: 0, count: 18)
        var cliffs = 0
        var receiver = [Int](0..<n)
        var dist = [Double](repeating: 0, count: n)
        var pits = 0
        for i in land {
            let x = i % w, y = i / w
            let xl = Swift.max(x - 1, 0), xr = Swift.min(x + 1, w - 1)
            let yd = Swift.max(y - 1, 0), yu = Swift.min(y + 1, rows - 1)
            let gx = Double(h[xr, y] - h[xl, y]) / (Double(xr - xl) * cell)
            let gy = Double(h[x, yu] - h[x, yd]) / (Double(yu - yd) * cell)
            let degrees = atan((gx * gx + gy * gy).squareRoot()) * 180 / .pi
            histogram[Swift.min(17, Int(degrees / 5))] += 1
            if degrees > 40 { cliffs += 1 }

            var best = 0.0, bestK = -1
            var touchesSea = false
            for k in 0..<8 {
                let nx = x + D8.dx[k], ny = y + D8.dy[k]
                guard h.contains(nx, ny) else { touchesSea = true; continue }
                let j = ny * w + nx
                if h.values[j] <= sea { touchesSea = true }
                let drop = Double(h.values[i] - h.values[j]) / (D8.distance[k] * cell)
                if drop > best { best = drop; bestK = k }
            }
            if bestK >= 0 {
                receiver[i] = (y + D8.dy[bestK]) * w + (x + D8.dx[bestK])
                dist[i] = D8.distance[bestK] * cell
            } else if !touchesSea {
                pits += 1
            }
        }
        histogram = histogram.map { $0 / Double(landCount) }

        // Drainage area and main stream length, accumulated from the highest cell down:
        // a receiver is always lower, so every donor is finished before its receiver.
        let order = land.sorted { h.values[$0] > h.values[$1] }
        var area = [Double](repeating: 0, count: n)
        var length = [Double](repeating: 0, count: n)
        for i in land { area[i] = h.cellArea }
        for i in order {
            let r = receiver[i]
            guard r != i, h.values[r] > sea else { continue }
            area[r] += area[i]
            length[r] = Swift.max(length[r], length[i] + dist[i])
        }

        var channelCells = 0.0
        var sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0, m = 0.0
        for i in land where area[i] >= channelArea {
            channelCells += 1
            if area[i] <= 1e8, length[i] > 0 {
                let lx = log(area[i]), ly = log(length[i])
                sx += lx; sy += ly; sxx += lx * lx; sxy += lx * ly; m += 1
            }
        }
        let landKm2 = Double(land.count) * h.cellArea / 1e6
        let density = landKm2 > 0 ? channelCells * cell / 1000 / landKm2 : 0
        let denominator = m * sxx - sx * sx
        let hack = m > 2 && denominator > 0 ? (m * sxy - sx * sy) / denominator : 0

        let crests = Self.crests(h, land: land)
        return Realism(hypsometry: hyps, hypsometricIntegral: integral, slopeHistogram: histogram,
                       cliffFraction: Double(cliffs) / Double(landCount), drainageDensity: density,
                       hackExponent: hack, pits: pits, landAreaKm2: landKm2, reliefMetres: relief,
                       knife: crests.knife, crestCurvature: crests.curvature)
    }

    /// The knife-edge shares and crest curvature percentiles (see `knife`, `crestCurvature`).
    static func crests(_ h: Grid, land: [Int]) -> (knife: [Double], curvature: [Double]) {
        let w = h.width, cell = h.cellSize
        let steep = tan(35 * Double.pi / 180)
        let steps = [1, 2, 4]
        let directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
        var counts = [Double](repeating: 0, count: steps.count)
        var curvature = [Float]()
        curvature.reserveCapacity(land.count)
        for i in land {
            let x = i % w, y = i / w
            let c = h.values[i]
            for (k, r) in steps.enumerated() {
                for (dx, dy) in directions {
                    let ax = x - dx * r, ay = y - dy * r, bx = x + dx * r, by = y + dy * r
                    guard h.contains(ax, ay), h.contains(bx, by) else { continue }
                    let run = Double(r) * cell * (dx != 0 && dy != 0 ? 2.0.squareRoot() : 1)
                    if Double(Swift.min(c - h[ax, ay], c - h[bx, by])) >= steep * run { counts[k] += 1; break }
                }
            }
            guard h.contains(x - 1, y), h.contains(x + 1, y), h.contains(x, y - 1), h.contains(x, y + 1) else { continue }
            let lap = h[x - 1, y] + h[x + 1, y] + h[x, y - 1] + h[x, y + 1] - 4 * c
            curvature.append(-lap / Float(cell))
        }
        curvature.sort()
        func quantile(_ q: Double) -> Double {
            curvature.isEmpty ? 0 : Double(curvature[Swift.min(curvature.count - 1, Int(q * Double(curvature.count)))])
        }
        let n = Double(Swift.max(land.count, 1))
        return (counts.map { $0 / n }, [quantile(0.99), quantile(0.999)])
    }

    /// Plain drainage area (m²) of every land cell by steepest descent, as `measure` counts
    /// it, for heightfields that weren't eroded here (an imported DEM). Sea cells get 0.
    public static func drainageArea(_ h: Grid, seaLevel: Float = 0) -> Grid {
        let w = h.width, n = h.count
        var area = Grid(width: w, height: h.height, cellSize: h.cellSize)
        var receiver = [Int](0..<n)
        var land = [Int]()
        for i in 0..<n where h.values[i] > seaLevel {
            land.append(i)
            area.values[i] = Float(h.cellArea)
            let x = i % w, y = i / w
            var best = 0.0
            for k in 0..<8 {
                let nx = x + D8.dx[k], ny = y + D8.dy[k]
                guard h.contains(nx, ny) else { continue }
                let j = ny * w + nx
                let drop = Double(h.values[i] - h.values[j]) / D8.distance[k]
                if drop > best { best = drop; receiver[i] = j }
            }
        }
        land.sort { h.values[$0] > h.values[$1] }
        for i in land where receiver[i] != i && h.values[receiver[i]] > seaLevel {
            area.values[receiver[i]] += area.values[i]
        }
        return area
    }

    /// JSON-ready dictionary, rounded for reading.
    public var json: [String: Any] {
        func r(_ v: Double, _ places: Double = 1000) -> Double { (v * places).rounded() / places }
        return [
            "hypsometry": hypsometry.map { r($0) },
            "hypsometricIntegral": r(hypsometricIntegral),
            "slopeHistogram5deg": slopeHistogram.map { r($0, 10000) },
            "cliffFraction": r(cliffFraction, 10000),
            "drainageDensityKmPerKm2": r(drainageDensity, 100),
            "hackExponent": r(hackExponent),
            "pits": pits,
            "landAreaKm2": r(landAreaKm2, 10),
            "reliefMetres": r(reliefMetres, 10),
            "knifeEdge1-2-4cells": knife.map { r($0, 100000) },
            "crestCurvatureP99-P999": crestCurvature.map { r($0, 1000) },
        ]
    }
}
