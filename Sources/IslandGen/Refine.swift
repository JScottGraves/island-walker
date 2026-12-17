import Foundation
import IslandCore

/// Final refinement to ~10 m (plan §3.8): upsamples the eroded heightfield and adds the
/// detail the coarse grid can't hold, then fills pits so every land cell still drains to
/// the sea.
///
/// A 78 m grid blurs steep ground into soft slopes: the real Oahu DEM has three times as
/// much land steeper than 40° at 10 m as a bicubic upsampling of its own 78 m mean. The
/// missing relief is gullies and spurs under a hundred metres across, fluting the ground
/// downhill, so the residual is rough noise stretched along the coarse downslope direction
/// and folded so that its zero lines become V-shaped gullies between rounded spurs, which
/// carries the real slopes with two thirds of the height. How much of it a cell gets
/// depends less on its coarse slope than on how dissected the coarse surface is: planar
/// foothills and talus aprons are smooth at 10 m, while ridged ground at the same slope
/// is fluted. So the flutes fade in from 4° to 11° of coarse slope and then scale with the
/// coarse curvature. A gentle layer of long, rounded swales adds a couple of metres on all
/// but the flattest ground. Channel beds and the shore stay smooth. The defaults are fitted
/// so that refining Oahu's 78 m mean reproduces, bin by bin of coarse slope, how far its
/// 10 m DEM departs from the bicubic surface and how much of it is cliff.
/// Erosion at 10 m would cost minutes per step, so none is run; the channels keep the
/// shape the coarse erosion gave them.
public enum Refine {
    public struct Params: Sendable {
        /// Fine samples per coarse sample along each axis (8 takes 1024² at 78 m to 8192² at 10 m).
        public var factor: Int = 8
        /// Flute amplitude (RMS, metres) per unit of `fluteBase` plus the coarse slope (rise
        /// over run), on ground as dissected as is typical for its slope on this island; it
        /// fades in from `fluteStart` to `fluteFull`.
        public var detail: Double = 10
        public var fluteBase: Double = 0.35
        public var fluteStart: Double = 0.07
        public var fluteFull: Double = 0.2
        /// Flutes scale with the coarse curvature relative to the island's mean at the same
        /// slope, up to `dissectionCap` times, so planar aprons stay smooth while dissected
        /// ground at the same slope is fluted.
        public var dissectionCap: Double = 2
        /// Least curvature multiplier that coarse ground of 40° and steeper gets (fading in
        /// from 20°), so even a smooth wall is fluted.
        public var planarWalls: Double = 0.6
        /// Longest wavelength of the flutes across the slope and along it, in metres;
        /// each runs down to a few fine cells.
        public var acrossWavelength: Double = 80
        public var alongWavelength: Double = 480
        /// Amplitude ratio between successive flute octaves: higher keeps more relief, and
        /// so more slope, in the shortest gullies.
        public var roughness: Double = 0.65
        /// Rounded relief (RMS, metres) on ground of `gentleFull` and steeper, fading in from
        /// `gentleStart` (rise over run), so plains stay smooth.
        public var gentle: Double = 2
        public var gentleStart: Double = 0.02
        public var gentleFull: Double = 0.09
        /// Longest wavelength of the rounded relief across and along the slope; it stops a
        /// few fine cells short of the grid, and `gentleRoughness` keeps its short octaves weak.
        public var gentleAcross: Double = 200
        public var gentleAlong: Double = 400
        public var gentleRoughness: Double = 0.5
        /// Drainage area (m²) over which the residual fades out into a channel bed.
        /// With a separate sea floor (`refine`'s `seaFloor`), the water deepens from the
        /// waterline at no more than this slope (rise over run; 1:67, varying ±40% along the
        /// coast: Oahu has as much water under 0.5 m as under 0.5–1 m, on beaches and reef flats), so
        /// the surf's bore and swash have their first decimetres of water (only within ~100 m
        /// of the shore; the cap opens up beyond it). Without it the
        /// coast refined from the unshelved grid would meet the shelf's water in a step.
        public var shoreSlope: Double = 0.015
        /// Shoreline smoothing (with a separate sea floor only): the bilinear coast of the 78 m
        /// grid zigzags cell by cell, so a beach seen from above is a sawtooth of 78 m teeth.
        /// Low ground near the shore is reshaped to a beach rising at `beachSlope` from a
        /// coastline whose signed distance field is blurred by a Gaussian of this σ (metres; 0
        /// turns it off) …
        public var shoreSmoothing: Double = 70
        /// … and wandered by this much (RMS metres) of noise `shoreWanderWavelength` long, so
        /// the smoothed shore isn't a row of identical arcs …
        public var shoreWander: Double = 10
        public var shoreWanderWavelength: Double = 400
        /// … over this rise (rise over run), fully within `beachBand.full` metres of the new
        /// shore, fading back into the refined surface by `beachBand.none` …
        /// (1.2%: the bilinear coast it replaces lay within ±0.3 m of the sea for ~65 m, and the
        /// swash needs that flat a beach to run up; 3% left it almost no swash and a hard waterline.)
        public var beachSlope: Double = 0.012
        public var beachBand: (full: Double, none: Double) = (80, 250)
        /// … and under water within `seaBand` (the shore ramp, `shoreSlope`, shapes it from there:
        /// blending the sea floor out to 250 m kept it a metre deep 100 m out instead of three).
        public var seaBand: (full: Double, none: Double) = (20, 60)
        /// Under water the beach drops as a steep shoreface (the sand step a beach's surf breaks
        /// on): `shorefaceSlope` at the waterline, levelling off towards `shorefaceDepth` metres,
        /// blended in over `shorefaceBand` (only ever deepening the floor past `seaBand.full`).
        /// The 10 m grid and the shore ramp smooth this step away, and without it every wave
        /// breaks hundreds of metres out on a 1:40–1:100 bed and spills, with no shorebreak
        /// (research/anywater.md). 0 turns it off.
        public var shorefaceSlope: Double = 0.08
        public var shorefaceDepth: Double = 2.5
        public var shorefaceBand: (full: Double, none: Double) = (60, 150)
        /// … only where the ground is this low (metres above the sea; fading out between the
        /// two), so sea cliffs and steep headlands keep their shape.
        public var beachHeight: (full: Double, none: Double) = (4, 10)
        public var channelStart: Double = 1e5
        public var channelFull: Double = 1e7
        /// Crest sharpening (research/pali-rock.md, option B): where the coarse surface is a
        /// crest between steep flanks, its rounded top is raised toward the V the flanks'
        /// tangents make, by this share of the gap (0 turns it off; past 1 the tip stands above
        /// the tangents, as the 78 m mean the coarse grid holds sits below the real crest) …
        public var crestSharpen: Double = 1.3
        /// … leaving a tip this many metres either side of the crest line rounded …
        public var crestTip: Double = 2
        /// … where the flanks are this steep (rise over run; fading in between) …
        public var crestSlope: (start: Double, full: Double) = (0.25, 0.55)
        /// … and the coarse crest is no wider than this (metres between where its flanks reach
        /// their slope; fading out between the two), raising it by at most `crestMax` metres.
        public var crestWidth: (full: Double, none: Double) = (200, 450)
        public var crestMax: Double = 45
        /// Notches, saddles and pinnacles along such crests: RMS height (metres, × 0.6…1.3 by
        /// rock hardness) and longest wavelength along the crest; folded so the notches are V-shaped.
        public var notchAmplitude: Double = 8
        public var notchWavelength: Double = 200
        // Fitted on Oahu as the flutes were (78 m mean refined against the 10 m DEM): the share
        // of land on a crest falling ≥ 35° both ways within 40 m (Realism.knife) goes from
        // 0.27% unsharpened to 0.34% (DEM 0.35%); land over 40° from 12.0% to 12.3% (DEM 10.2%).
        public var seed: UInt64 = 0
        public init() {}
    }

    /// Orientations the flute noise is built in; each cell blends the ones nearest its
    /// downslope direction, so no coordinate frame is bent across the island.
    static let orientations = 6

    /// - Parameter seaFloor: if given, the sea floor is interpolated from it instead of from
    ///   `h`, which then only shapes the land and the coastline (`Island.Result.unshelved`:
    ///   the shelf's deeper water must not pull the refined coast down).
    /// - Parameter hardness: rock hardness on `h`'s grid (generated islands), scaling the
    ///   crests' notches.
    public static func refine(_ h: Grid, drainageArea area: Grid, seaLevel: Float, params p: Params = Params(),
                              seaFloor: Grid? = nil, hardness: Grid? = nil) -> Grid {
        precondition(p.factor >= 1)
        precondition(area.width == h.width && area.height == h.height)
        precondition(seaFloor.map { $0.width == h.width && $0.height == h.height } ?? true)
        let f = p.factor
        let fineCell = h.cellSize / Double(f)
        var fine = Grid(width: h.width * f, height: h.height * f, cellSize: fineCell)

        // Coarse gradient and log drainage area, sampled bilinearly below.
        var gradX = Grid(width: h.width, height: h.height, cellSize: h.cellSize)
        var gradY = gradX, logArea = gradX
        for y in 0..<h.height {
            for x in 0..<h.width {
                let xl = Swift.max(x - 1, 0), xr = Swift.min(x + 1, h.width - 1)
                let yd = Swift.max(y - 1, 0), yu = Swift.min(y + 1, h.height - 1)
                gradX[x, y] = Float(Double(h[xr, y] - h[xl, y]) / (Double(xr - xl) * h.cellSize))
                gradY[x, y] = Float(Double(h[x, yu] - h[x, yd]) / (Double(yu - yd) * h.cellSize))
                logArea[x, y] = Float(log(Swift.max(Double(area[x, y]), 1)))
            }
        }
        // How dissected the coarse surface is: the RMS of its Laplacian over 3×3 cells,
        // relative to the island's mean at the same slope. On Oahu, coarse ground of 10–15°
        // in the most curved third has 2.7 times the residual relief of the flattest third
        // and fifty times the cliffs. Relative, because a generated island's eroded surface
        // is about half as curved as Oahu's at every slope.
        var laplacian = gradX, dissected = gradX
        let cell2 = h.cellSize * h.cellSize
        for y in 0..<h.height {
            for x in 0..<h.width {
                let xl = Swift.max(x - 1, 0), xr = Swift.min(x + 1, h.width - 1)
                let yd = Swift.max(y - 1, 0), yu = Swift.min(y + 1, h.height - 1)
                laplacian[x, y] = Float(Double(h[xl, y] + h[xr, y] + h[x, yd] + h[x, yu] - 4 * h[x, y]) / cell2)
            }
        }
        let binWidth = 0.05, bins = 30
        var binSums = [Double](repeating: 0, count: bins), binCounts = binSums
        for y in 0..<h.height {
            for x in 0..<h.width {
                var squares = 0.0, count = 0.0
                for yy in Swift.max(y - 1, 0)...Swift.min(y + 1, h.height - 1) {
                    for xx in Swift.max(x - 1, 0)...Swift.min(x + 1, h.width - 1) {
                        let l = Double(laplacian[xx, yy])
                        squares += l * l
                        count += 1
                    }
                }
                let k = (squares / count).squareRoot()
                dissected[x, y] = Float(k)
                guard h[x, y] > seaLevel else { continue }
                let s = Double(gradX[x, y] * gradX[x, y] + gradY[x, y] * gradY[x, y]).squareRoot()
                let b = Swift.min(Int(s / binWidth), bins - 1)
                binSums[b] += k
                binCounts[b] += 1
            }
        }
        // Mean curvature per slope bin; sparse bins take the next gentler bin's mean.
        var typical = [Double](repeating: 0, count: bins)
        let overall = binSums.reduce(0, +) / Swift.max(binCounts.reduce(0, +), 1)
        for b in 0..<bins {
            typical[b] = binCounts[b] >= 16 ? binSums[b] / binCounts[b] : (b > 0 ? typical[b - 1] : overall)
        }
        for y in 0..<h.height {
            for x in 0..<h.width {
                let s = Double(gradX[x, y] * gradX[x, y] + gradY[x, y] * gradY[x, y]).squareRoot()
                let t = Swift.min(Swift.max(s / binWidth - 0.5, 0), Double(bins - 1))
                let b = Swift.min(Int(t), bins - 2), w = t - Double(b)
                let mean = typical[b] * (1 - w) + typical[b + 1] * w
                dissected[x, y] = Float(mean > 0 ? Swift.min(Double(dissected[x, y]) / mean, p.dissectionCap) : 1)
            }
        }

        let crests = crestField(h, gradX: gradX, gradY: gradY, params: p)
        let notchOctaves = Swift.max(1, Int(log2(p.notchWavelength / (4 * fineCell)).rounded(.up)))
        let notchSeed = Hash.mix(p.seed ^ 0x4E4F_5443_48)
        let notchRMS = fbmRMS(gain: 0.55, octaves: notchOctaves)
        let notchFold = folded(gain: 0.55, octaves: notchOctaves)
        let octaves = Swift.max(1, Int(log2(p.acrossWavelength / (2 * fineCell)).rounded(.up)))
        let gentleOctaves = Swift.max(1, Int(log2(p.gentleAcross / (4 * fineCell)).rounded(.up)))
        let seed = Hash.mix(p.seed ^ 0x5245_4649_4E45)
        let gentleSeed = Hash.mix(p.seed ^ 0x4745_4E54_4C45)
        let rms = fbmRMS(gain: p.roughness, octaves: octaves)
        let fold = folded(gain: p.roughness, octaves: octaves)
        let gentleRMS = fbmRMS(gain: p.gentleRoughness, octaves: gentleOctaves)
        let k = orientations
        let axes = (0..<k).map { i -> (Double, Double) in
            let a = Double(i) * Double.pi / Double(k)
            return (cos(a), sin(a))
        }
        let lo = log(p.channelStart), hi = log(p.channelFull)
        let invF = 1 / Double(f)
        let width = fine.width, rowCount = fine.height
        fine.values.withUnsafeMutableBufferPointer { buffer in
            let out = SharedBuffer(buffer)
            Parallel.forRanges(rowCount) { rows in
                for y in rows {
                    let cy = (Double(y) + 0.5) * invF - 0.5
                    for x in 0..<width {
                        let cx = (Double(x) + 0.5) * invF - 0.5
                        // The coastline follows the bilinear surface: bicubic overshoot lifted
                        // the shallow shelf into a chain of islets and cut square notches
                        // into the coast. Bicubic still shapes the land and the sea floor.
                        let isLand = h.sample(x: cx, y: cy) > seaLevel
                        let base = h.sampleCubic(x: cx, y: cy)
                        let above = Swift.max(0, Double(base - seaLevel))
                        var value = isLand ? base : Swift.min(seaFloor?.sampleCubic(x: cx, y: cy) ?? base, seaLevel - 0.01)
                        if isLand {
                            let gx = Double(gradX.sample(x: cx, y: cy)), gy = Double(gradY.sample(x: cx, y: cy))
                            let s = (gx * gx + gy * gy).squareRoot()
                            let a = Double(logArea.sample(x: cx, y: cy))
                            let t = Swift.min(Swift.max((a - lo) / (hi - lo), 0), 1)
                            let channel = t * t * (3 - 2 * t)
                            let shore = Swift.min(1, above / 5)
                            let keep = (1 - channel) * shore
                            let dissection = Swift.max(Double(dissected.sample(x: cx, y: cy)), p.planarWalls * smoothstep(0.36, 0.84, s))
                            let flutes = p.detail * (p.fluteBase + Swift.min(s, 1.5)) * smoothstep(p.fluteStart, p.fluteFull, s) * dissection * keep
                            let rounded = p.gentle * smoothstep(p.gentleStart, p.gentleFull, s) * keep
                            var relief = 0.0
                            if flutes > 0.01 || rounded > 0.01 {
                                // Blend the orientations nearest the downslope direction (axes are
                                // undirected), keeping the variance of one noise.
                                let inv = s > 1e-6 ? 1 / s : 0
                                let dx = gx * inv, dy = gy * inv
                                let px = (Double(x) + 0.5) * fineCell, py = (Double(y) + 0.5) * fineCell
                                var fluteSum = 0.0, roundSum = 0.0, weights = 0.0
                                for i in 0..<k {
                                    let (ax, ay) = axes[i]
                                    let c = ax * dx + ay * dy
                                    var wt = s > 1e-6 ? Swift.max(0, 2 * c * c - 1) : 1
                                    wt *= wt
                                    guard wt > 1e-3 else { continue }
                                    let along = px * ax + py * ay, across = py * ax - px * ay
                                    if flutes > 0.01 {
                                        fluteSum += wt * Noise.fbm(along / p.alongWavelength, across / p.acrossWavelength,
                                                                   seed: seed &+ UInt64(i), octaves: octaves, gain: p.roughness)
                                    }
                                    if rounded > 0.01 {
                                        roundSum += wt * Noise.fbm(along / p.gentleAlong, across / p.gentleAcross,
                                                                   seed: gentleSeed &+ UInt64(i), octaves: gentleOctaves, gain: p.gentleRoughness)
                                    }
                                    weights += wt * wt
                                }
                                let norm = weights > 0 ? 1 / weights.squareRoot() : 0
                                // Folding the flute noise creases its zero lines into V-shaped gullies
                                // between rounded spurs: the same slopes for less height.
                                let crease = (fold.mean - abs(fluteSum * norm / rms)) / fold.rms
                                relief = flutes * crease + rounded * roundSum * norm / gentleRMS
                            }
                            if p.crestSharpen > 0 {
                                relief += keep * crestRelief(crests, cx: cx, cy: cy, gx: gx, gy: gy,
                                                             px: (Double(x) + 0.5) * fineCell, py: (Double(y) + 0.5) * fineCell,
                                                             hardness: hardness, params: p, axes: axes, seed: notchSeed,
                                                             octaves: notchOctaves, rms: notchRMS, fold: notchFold)
                            }
                            // Keep refined land above the sea where the coarse grid had land.
                            value = Swift.max(seaLevel + 0.01, base + Float(relief))
                        }
                        out[y * width + x] = value
                    }
                }
            }
        }
        if seaFloor != nil && p.shoreSmoothing > 0 {
            smoothShore(&fine, seaLevel: seaLevel, params: p)
        }
        if seaFloor != nil && p.shoreSlope > 0 {
            let values = fine.values
            let d = ShelfProfile.distanceTransform(width: width, height: rowCount) { values[$0] > seaLevel }
            let beachSeed = Hash.mix(p.seed ^ 0x4245_4143_48)
            for i in 0..<fine.count where values[i] <= seaLevel {
                // Only the beach: past 60 m the cap opens up quickly (×20 by 150 m).
                let metres = Swift.max(0.5, Double(d[i]) - 0.5) * fineCell
                guard metres < 200 else { continue }
                let px = (Double(i % width) + 0.5) * fineCell, py = (Double(i / width) + 0.5) * fineCell
                let slope = p.shoreSlope * exp(0.7 * Noise.fbm(px / 800, py / 800, seed: beachSeed, octaves: 3))
                var drop = slope * metres * exp(Swift.max(0, metres - 60) / 30)
                // Never shallower than the beach's underwater step (smoothShore's shoreface): the
                // cap raised it back to this ~1.5% ramp, and the waves spilled across it again.
                if p.shorefaceSlope > 0 && p.shorefaceDepth > 0 {
                    drop = Swift.max(drop, p.shorefaceDepth * (1 - exp(-metres * p.shorefaceSlope / p.shorefaceDepth)))
                }
                let ramp = seaLevel - Float(drop)
                fine.values[i] = Swift.min(seaLevel - 0.01, Swift.max(values[i], ramp))
            }
        }
        PriorityFlood.fill(&fine, seaLevel: seaLevel)
        return fine
    }

    /// Reshapes the low ground along the shore into a beach rising from a smoothed coastline
    /// (`Params.shoreSmoothing`): the signed distance to the shore, blurred and wandered by
    /// noise, sets the new waterline, and the ground near it is blended toward a ramp of
    /// `beachSlope` from it, on land and under water alike.
    static func smoothShore(_ fine: inout Grid, seaLevel: Float, params p: Params) {
        let w = fine.width, rows = fine.height, cell = fine.cellSize
        let values = fine.values
        let toSea = ShelfProfile.distanceTransform(width: w, height: rows) { values[$0] <= seaLevel }
        let toLand = ShelfProfile.distanceTransform(width: w, height: rows) { values[$0] > seaLevel }
        // Signed distance to the shoreline (metres, land positive), half a cell either side of it.
        var signed = [Float](repeating: 0, count: w * rows)
        for i in 0..<signed.count {
            signed[i] = Float(cell) * (values[i] > seaLevel ? toSea[i] - 0.5 : 0.5 - toLand[i])
        }
        // Three box blurs ≈ a Gaussian of σ: each box 2r + 1 wide has variance ((2r + 1)² − 1) / 12.
        let sigma = p.shoreSmoothing / cell
        let r = Swift.max(1, Int((((4 * sigma * sigma + 1).squareRoot()) - 1) / 2 + 0.5))
        for _ in 0..<3 { boxBlur(&signed, width: w, height: rows, radius: r) }

        let wanderSeed = Hash.mix(p.seed ^ 0x5348_4F52_45)
        let wanderRMS = fbmRMS(gain: 0.5, octaves: 3)
        let reach = Float(Swift.max(p.beachBand.none, p.shorefaceSlope > 0 && p.shorefaceDepth > 0 ? p.shorefaceBand.none : 0) + 4 * p.shoreWander)
        fine.values.withUnsafeMutableBufferPointer { buffer in
            let out = SharedBuffer(buffer)
            Parallel.forRanges(rows) { range in
                for y in range {
                    for x in 0..<w {
                        let i = y * w + x
                        guard abs(signed[i]) < reach else { continue }
                        let h = Double(values[i] - seaLevel)
                        let low = 1 - smoothstep(p.beachHeight.full, p.beachHeight.none, h)
                        guard low > 0 else { continue }
                        let px = (Double(x) + 0.5) * cell, py = (Double(y) + 0.5) * cell
                        let wander = p.shoreWander / wanderRMS * Noise.fbm(px / p.shoreWanderWavelength, py / p.shoreWanderWavelength,
                                                                          seed: wanderSeed, octaves: 3)
                        let s = Double(signed[i]) + wander
                        if s < 0 && p.shorefaceSlope > 0 && p.shorefaceDepth > 0 {
                            // The shoreface: steep at the waterline, levelling off at its depth.
                            let depth = p.shorefaceDepth * (1 - exp(s * p.shorefaceSlope / p.shorefaceDepth))
                            let weight = low * (1 - smoothstep(p.shorefaceBand.full, p.shorefaceBand.none, -s))
                            guard weight > 0 else { continue }
                            // Within the shore ramp's band the step replaces the ground (the
                            // smoothed waterline); past it it only deepens.
                            let target = -s < p.seaBand.full ? -depth : Swift.min(-depth, h)
                            let v = h + (target - h) * weight
                            out[i] = seaLevel + Float(Swift.min(v, -0.01))
                            continue
                        }
                        let band = s > 0 ? p.beachBand : p.seaBand
                        let weight = low * (1 - smoothstep(band.full, band.none, abs(s)))
                        guard weight > 0 else { continue }
                        let v = h + (p.beachSlope * s - h) * weight
                        // Clear of the waterline by a centimetre, on the side the blend puts it.
                        out[i] = seaLevel + Float(v > 0 ? Swift.max(v, 0.01) : Swift.min(v, -0.01))
                    }
                }
            }
        }
    }

    /// One pass of a (2r + 1)² box filter, rows then columns, edges clamped.
    static func boxBlur(_ a: inout [Float], width w: Int, height rows: Int, radius r: Int) {
        let inv = 1 / Float(2 * r + 1)
        a.withUnsafeMutableBufferPointer { buffer in
            let b = SharedBuffer(buffer)
            func line(_ n: Int, _ at: (Int) -> Int) {
                var src = [Float](repeating: 0, count: n)
                for k in 0..<n { src[k] = b[at(k)] }
                var sum: Float = 0
                for k in -r...r { sum += src[Swift.min(Swift.max(k, 0), n - 1)] }
                for k in 0..<n {
                    b[at(k)] = sum * inv
                    sum += src[Swift.min(k + r + 1, n - 1)] - src[Swift.max(k - r, 0)]
                }
            }
            Parallel.forRanges(rows) { range in
                for y in range { line(w) { y * w + $0 } }
            }
            Parallel.forRanges(w) { range in
                for x in range { line(rows) { $0 * w + x } }
            }
        }
    }

    /// Per coarse cell, where the surface is a crest: the cross-crest curvature k (1/m) along
    /// its cross-crest direction e as the tensor k·e⊗e (xx, yy, xy; interpolates without e's
    /// sign), and the flanks' slope (the lesser of the two, a coarse cell either side).
    struct Crests {
        var xx: Grid, yy: Grid, xy: Grid, flank: Grid
    }

    static func crestField(_ h: Grid, gradX: Grid, gradY: Grid, params p: Params) -> Crests {
        var xx = Grid(width: h.width, height: h.height, cellSize: h.cellSize)
        var yy = xx, xy = xx, flank = xx
        let c = h.cellSize, c2 = c * c
        for y in 1..<(h.height - 1) {
            for x in 1..<(h.width - 1) {
                let hxx = Double(h[x + 1, y] - 2 * h[x, y] + h[x - 1, y]) / c2
                let hyy = Double(h[x, y + 1] - 2 * h[x, y] + h[x, y - 1]) / c2
                let hxy = Double(h[x + 1, y + 1] - h[x + 1, y - 1] - h[x - 1, y + 1] + h[x - 1, y - 1]) / (4 * c2)
                let mean = (hxx + hyy) / 2, spread = (((hxx - hyy) / 2) * ((hxx - hyy) / 2) + hxy * hxy).squareRoot()
                let k = -(mean - spread)
                guard k > 0 else { continue }
                // The most negative curvature's direction: perpendicular to the largest's.
                let theta = 0.5 * atan2(2 * hxy, hxx - hyy) + Double.pi / 2
                let ex = cos(theta), ey = sin(theta)
                func slopeAlong(_ sx: Double, _ sy: Double) -> Double {
                    let fx = Double(x) + sx, fy = Double(y) + sy
                    return Double(gradX.sample(x: fx, y: fy)) * sx + Double(gradY.sample(x: fx, y: fy)) * sy
                }
                // Falling away both ways: the slope along +e going out is negative on that side.
                let s = Swift.max(0, Swift.min(-slopeAlong(ex, ey), -slopeAlong(-ex, -ey)))
                guard s > 0 else { continue }
                xx[x, y] = Float(k * ex * ex)
                yy[x, y] = Float(k * ey * ey)
                xy[x, y] = Float(k * ex * ey)
                flank[x, y] = Float(s)
            }
        }
        // Spread each crest over the cells either side of it (the strongest crest in 3×3), so
        // the bilinear lookup holds its full curvature and flank slope across its whole band,
        // not fading to the flanks' zeros within a cell of its line.
        var out = Crests(xx: xx, yy: yy, xy: xy, flank: flank)
        for y in 1..<(h.height - 1) {
            for x in 1..<(h.width - 1) {
                var best = -1.0, bx = x, by = y
                for yy2 in (y - 1)...(y + 1) {
                    for xx2 in (x - 1)...(x + 1) {
                        let k = Double(xx[xx2, yy2] + yy[xx2, yy2])
                        let strength = k * smoothstep(p.crestSlope.start, p.crestSlope.full, Double(flank[xx2, yy2]))
                        if strength > best { best = strength; bx = xx2; by = yy2 }
                    }
                }
                out.xx[x, y] = xx[bx, by]; out.yy[x, y] = yy[bx, by]; out.xy[x, y] = xy[bx, by]
                out.flank[x, y] = flank[bx, by]
            }
        }
        return out
    }

    /// The height a fine sample at coarse (cx, cy), world (px, py), gains from the crest
    /// sharpening and notches: the bicubic top, near a parabola of the crest's curvature k,
    /// raised toward the V of its flanks' tangents (slope s): at a point where the surface
    /// falls by u across the crest, (s² + u² − 2s√(u² + a²k²)) / 2k, a the tip's half-width.
    static func crestRelief(_ crests: Crests, cx: Double, cy: Double, gx: Double, gy: Double, px: Double, py: Double,
                            hardness: Grid?, params p: Params, axes: [(Double, Double)], seed: UInt64,
                            octaves: Int, rms: Double, fold: (mean: Double, rms: Double)) -> Double {
        let txx = Double(crests.xx.sample(x: cx, y: cy)), tyy = Double(crests.yy.sample(x: cx, y: cy))
        let txy = Double(crests.xy.sample(x: cx, y: cy))
        let k = (txx + tyy) / 2 + (((txx - tyy) / 2) * ((txx - tyy) / 2) + txy * txy).squareRoot()
        guard k > 1e-6 else { return 0 }
        let s = Double(crests.flank.sample(x: cx, y: cy))
        let steep = smoothstep(p.crestSlope.start, p.crestSlope.full, s)
        guard steep > 0 else { return 0 }
        let width = 2 * s / k
        let narrow = 1 - smoothstep(p.crestWidth.full, p.crestWidth.none, width)
        guard narrow > 0 else { return 0 }
        let theta = 0.5 * atan2(2 * txy, txx - tyy)
        let ex = cos(theta), ey = sin(theta)
        let u = abs(gx * ex + gy * ey)
        guard u < s else { return 0 }
        let a = p.crestTip
        let lift = Swift.max(0, (s * s + u * u - 2 * s * (u * u + a * a * k * k).squareRoot()) / (2 * k))
        let weight = steep * narrow
        var out = p.crestSharpen * Swift.min(lift, p.crestMax) * weight
        if p.notchAmplitude > 0 {
            // On the crest, fading down the flanks; noise stretched along the crest line, in the
            // fixed orientations nearest it.
            let onCrest = (1 - u / s) * (1 - u / s)
            let along = (-ey, ex)
            var sum = 0.0, weights = 0.0
            for (i, (ax, ay)) in axes.enumerated() {
                let cosine = ax * along.0 + ay * along.1
                var wt = Swift.max(0, 2 * cosine * cosine - 1)
                wt *= wt
                guard wt > 1e-3 else { continue }
                let l = px * ax + py * ay, across = py * ax - px * ay
                sum += wt * Noise.fbm(l / p.notchWavelength, across / (4 * p.notchWavelength), seed: seed &+ UInt64(i),
                                      octaves: octaves, gain: 0.55)
                weights += wt * wt
            }
            let n = weights > 0 ? sum / weights.squareRoot() : 0
            let notch = (fold.mean - abs(n / rms)) / fold.rms
            let hard = hardness.map { Double($0.sample(x: cx, y: cy)) }.map { 0.6 + 0.7 * smoothstep(0.7, 1.2, $0) } ?? 1
            out += p.notchAmplitude * hard * notch * onCrest * weight
        }
        return out
    }

    static func smoothstep(_ lo: Double, _ hi: Double, _ x: Double) -> Double {
        let t = Swift.min(Swift.max((x - lo) / (hi - lo), 0), 1)
        return t * t * (3 - 2 * t)
    }

    /// Mean and RMS deviation of |n| for `Noise.fbm` scaled to unit RMS, sampled once.
    static func folded(gain: Double, octaves: Int) -> (mean: Double, rms: Double) {
        let rms = fbmRMS(gain: gain, octaves: octaves)
        var sum = 0.0, squares = 0.0
        let n = 64
        for j in 0..<n {
            for i in 0..<n {
                let v = abs(Noise.fbm(Double(i) * 0.737 + 0.31, Double(j) * 0.737 + 0.17, seed: 0x464F_4C44, octaves: octaves, gain: gain)) / rms
                sum += v
                squares += v * v
            }
        }
        let mean = sum / Double(n * n)
        return (mean, (squares / Double(n * n) - mean * mean).squareRoot())
    }

    /// RMS of `Noise.fbm` (value noise, RMS about 0.46, summed over independent octaves and
    /// normalised by their weights), so `detail` is an RMS in metres.
    static func fbmRMS(gain: Double, octaves: Int) -> Double {
        var sum = 0.0, squares = 0.0, amp = 1.0
        for _ in 0..<octaves { sum += amp; squares += amp * amp; amp *= gain }
        return 0.458 * squares.squareRoot() / sum
    }
}
