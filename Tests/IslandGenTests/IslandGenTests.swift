import XCTest
@testable import IslandCore
@testable import IslandGen

final class IslandGenTests: XCTestCase {
    /// After filling, every land cell must have a strictly lower D8 neighbour or be an outlet.
    func testPriorityFloodLeavesNoPits() {
        var g = Grid(width: 32, height: 32, cellSize: 10, fill: 5)
        var rng = SplitMix64(seed: 3)
        for i in 0..<g.count where !g.isBoundary(i) { g.values[i] = Float(rng.uniform(1, 100)) }
        PriorityFlood.fill(&g, seaLevel: 0)
        for y in 1..<31 {
            for x in 1..<31 {
                let h = g[x, y]
                let lower = (0..<8).contains { k in g[x + D8.dx[k], y + D8.dy[k]] < h }
                XCTAssertTrue(lower, "pit at \(x),\(y)")
            }
        }
    }

    func testIslandIsDeterministic() {
        var p = Island.Params()
        p.seed = 11
        p.size = 96
        p.steps = 20
        let a = Island.generate(p).height
        let b = Island.generate(p).height
        XCTAssertEqual(a.values, b.values)
    }

    func testIslandHasLandAndSeaAndErodes() {
        var p = Island.Params()
        p.seed = 5
        p.size = 128
        p.steps = 0
        let before = Island.generate(p).height
        p.steps = 60
        let after = Island.generate(p).height

        let land = after.values.filter { $0 > 0 }.count
        XCTAssertGreaterThan(land, after.count / 20, "too little land")
        XCTAssertLessThan(land, after.count / 2, "island fills the domain")
        XCTAssertLessThan(after.range.max, before.range.max, "erosion should lower the summit")
    }

    func testDrainageAreaIsConserved() {
        var h = VolcanicBase.generate(seed: 9, size: 64, domainSize: 80_000).height
        let flow = StreamPower.step(&h, params: StreamPower.Params())
        // With uniform rain, total area at outlets equals the domain area.
        var outletArea = 0.0
        for i in 0..<h.count where Int(flow.receivers[i]) == i { outletArea += Double(flow.area.values[i]) }
        XCTAssertEqual(outletArea, Double(h.count) * h.cellArea, accuracy: Double(h.count) * h.cellArea * 1e-4)
    }

    func testWavesCutTheWindwardCoastFaster() {
        // A flat 100 m plateau with sea along its east (upwind of the default trade wind,
        // which blows towards the southwest) and west edges. Only wave attack is on.
        var h = Grid(width: 32, height: 32, cellSize: 100, fill: 100)
        for y in 0..<32 { for x in 0..<32 where x < 4 || x >= 28 { h[x, y] = -20 } }
        var p = StreamPower.Params()
        p.erodibility = 0
        p.diffusivity = 0
        p.deposition = 0
        p.waterfallRetreat = 0
        _ = StreamPower.step(&h, params: p)
        let windward = h[27, 16], leeward = h[4, 16], inland = h[16, 16]
        XCTAssertEqual(inland, 100, accuracy: 0.1, "waves only reach the shoreline (pit filling tilts the flat slightly)")
        XCTAssertLessThan(windward, leeward, "the windward cliff retreats faster")
        XCTAssertLessThan(leeward, 100, "swell still reaches the leeward coast")
    }

    func testFlexureTiltsTheCoastalFringe() {
        // Sea west of x = 8, a 10 m plain east of it, 100 m cells.
        var h = Grid(width: 32, height: 8, cellSize: 100, fill: 10)
        for y in 0..<8 { for x in 0..<8 { h[x, y] = -5 } }
        Island.flex(&h, seaLevel: 0, lift: 20, distance: 1000)
        XCTAssertEqual(h[4, 4], -5, "the sea is not lifted")
        XCTAssertEqual(h[8, 4], 12, accuracy: 0.01, "one cell inland gets a tenth of the lift")
        XCTAssertEqual(h[30, 4], 30, accuracy: 0.01, "full lift beyond the flexure distance")
    }

    /// A cone island ringed by a 3 km wave-cut platform just below sea level, as erosion
    /// leaves it, over a steep flank beyond. Shelving re-imposes a sea floor that deepens
    /// from the shore like Oahu's: shallow in the first few hundred metres, tens of metres
    /// at 2 km, and the original flank kept far out. Land is untouched.
    func testShelfDeepensTheWaveCutPlatform() {
        let n = 640, cell = 50.0
        var g = Grid(width: n, height: n, cellSize: cell)
        for y in 0..<n {
            for x in 0..<n {
                let r = (pow(Double(x - n / 2) + 0.5, 2) + pow(Double(y - n / 2) + 0.5, 2)).squareRoot() * cell
                let off = r - 4000
                g[x, y] = Float(off < 0 ? 300 * -off / 4000 : off < 3000 ? -0.3 : -0.3 - 0.2 * (off - 3000))
            }
        }
        let before = g
        Island.shelve(&g, seaLevel: 0, seed: 1)
        for i in 0..<g.count where before.values[i] > 0 { XCTAssertEqual(g.values[i], before.values[i]) }
        for i in 0..<g.count where before.values[i] <= 0 { XCTAssertLessThan(g.values[i], 0, "sea stays sea") }
        let shelf = ShelfProfile.measure(g, seaLevel: 0).all
        let median = { (d: Double) in shelf.depth[ShelfProfile.distances.firstIndex(of: d)!][1] }
        XCTAssertLessThan(median(100), 6, "shallows next to the shore")
        XCTAssertGreaterThan(median(100), 0.5)
        XCTAssertLessThan(median(500), 15)
        XCTAssertGreaterThan(median(1000), 8)
        XCTAssertGreaterThan(median(2000), 30, "no kilometres-wide flat at sea level")
        XCTAssertGreaterThan(median(3000), 70)
        XCTAssertLessThan(shelf.bandArea[0], 2, "almost no sea shallower than 1 m")
        // Far out, the original flank (deeper than the shelf) is kept.
        let far = n / 2 + Int(4000 / cell) + Int(10_500 / cell)
        XCTAssertEqual(g[far, n / 2], before[far, n / 2], accuracy: 1e-3)
        var again = before
        Island.shelve(&again, seaLevel: 0, seed: 1)
        XCTAssertEqual(again.values, g.values, "deterministic")
    }

    /// Refining with a separate sea floor: land and coastline come from the unshelved grid
    /// alone, so they are the same as without the shelf, and the water still deepens from
    /// nothing at the waterline (the surf's foam and swash need its first decimetres).
    func testRefineTakesTheSeaFloorFromTheShelf() {
        // Sea west of x = 8 on a 0.3 m platform, a plain rising 2 m per 100 m east of it.
        var coarse = Grid(width: 48, height: 16, cellSize: 78.125)
        for y in 0..<16 { for x in 0..<48 { coarse[x, y] = x < 8 ? -0.3 : Float(Double(x - 7) * 78.125 * 0.02) } }
        var shelved = coarse
        Island.shelve(&shelved, seaLevel: 0, seed: 3)
        let area = Realism.drainageArea(coarse, seaLevel: 0)
        var p = Refine.Params()
        p.factor = 8
        p.shoreSmoothing = 0  // reshapes the low shore (testRefineSmoothsTheCoastline)
        let plain = Refine.refine(coarse, drainageArea: area, seaLevel: 0, params: p)
        let fine = Refine.refine(coarse, drainageArea: area, seaLevel: 0, params: p, seaFloor: shelved)
        var shallow = 0, sea = 0
        for i in 0..<fine.count {
            if plain.values[i] > 0 {
                XCTAssertEqual(fine.values[i], plain.values[i], "land is unchanged")
            } else {
                XCTAssertLessThan(fine.values[i], 0)
                sea += 1
                if fine.values[i] > -0.4 { shallow += 1 }
            }
        }
        XCTAssertGreaterThan(shallow, 0, "the water deepens from the waterline, not in a step")
        // 300 m out the shelf's depth, not the platform's.
        let x = 8 * 8 - Int(300 / fine.cellSize), y = 8 * 8
        XCTAssertLessThan(fine[x, y], -4)
        XCTAssertGreaterThan(fine[x, y], -15)
    }

    /// A coast running at a slant across the 78 m grid: the bilinear waterline zigzags cell by
    /// cell (a sawtooth of 78 m teeth seen from above); the smoothed shore runs straight, keeps
    /// its place, and climbs out of the sea as a gentle beach.
    func testRefineSmoothsTheCoastline() {
        // Land east of a line 0.35 cells east per cell north, rising 2 m per 100 m; sea 20 m deep.
        let n = 48
        var coarse = Grid(width: n, height: n, cellSize: 78.125)
        for y in 0..<n {
            for x in 0..<n {
                let d = (Double(x) - 12 - 0.35 * Double(y)) * 78.125
                coarse[x, y] = d > 0 ? Float(1 + d * 0.02) : -20
            }
        }
        let area = Realism.drainageArea(coarse, seaLevel: 0)
        var p = Refine.Params()
        p.factor = 8
        p.detail = 0
        p.gentle = 0
        p.crestSharpen = 0
        p.shoreWander = 0
        var raw = p
        raw.shoreSmoothing = 0
        let jagged = Refine.refine(coarse, drainageArea: area, seaLevel: 0, params: raw, seaFloor: coarse)
        let smooth = Refine.refine(coarse, drainageArea: area, seaLevel: 0, params: p, seaFloor: coarse)
        // Waterline per fine row (first land cell from the west) against a fitted straight line,
        // away from the grid's edges.
        func waterline(_ g: Grid) -> (rms: Double, mean: Double) {
            var xs: [Double] = [], ys: [Double] = []
            for y in (8 * 8)..<(g.height - 8 * 8) {
                guard let x = (0..<g.width).first(where: { g[$0, y] > 0 }) else { continue }
                xs.append(Double(x)); ys.append(Double(y))
            }
            let m = Double(xs.count)
            let my = ys.reduce(0, +) / m, mx = xs.reduce(0, +) / m
            var sxy = 0.0, syy = 0.0
            for k in 0..<xs.count {
                sxy += (ys[k] - my) * (xs[k] - mx)
                syy += (ys[k] - my) * (ys[k] - my)
            }
            let slope = sxy / syy
            var squares = 0.0
            for k in 0..<xs.count {
                let e = xs[k] - (mx + slope * (ys[k] - my))
                squares += e * e
            }
            return ((squares / m).squareRoot() * g.cellSize, mx * g.cellSize)
        }
        let before = waterline(jagged), after = waterline(smooth)
        XCTAssertGreaterThan(before.rms, 8, "the bilinear coast zigzags")
        // (A straight line read off whole 9.8 m cells is itself 2.8 m RMS.)
        XCTAssertLessThan(after.rms, 0.5 * before.rms, "the smoothed coast runs straighter")
        XCTAssertEqual(after.mean, before.mean, accuracy: 30, "and stays where it was")
        // A flat beach the swash can run up: 50 m inland of the waterline about 0.6 m up (beachSlope 0.012).
        let y = n * 8 / 2
        let x0 = (0..<smooth.width).first(where: { smooth[$0, y] > 0 })!
        XCTAssertEqual(Double(smooth[x0 + Int(50 / smooth.cellSize), y]), 0.6, accuracy: 0.3)
        XCTAssertEqual(Realism.measure(smooth).pits, 0)
    }

    /// A beach's underwater step (Params.shorefaceSlope, shorefaceDepth): the floor drops steeply
    /// off the waterline and levels out at ~2.5 m, and the shore ramp's cap (shoreSlope, ~1.5%)
    /// that follows smoothShore doesn't raise it back to a 1:70 bed the waves spill across.
    func testRefineKeepsTheShorefaceStep() {
        let n = 48
        var coarse = Grid(width: n, height: n, cellSize: 78.125)
        for y in 0..<n {
            for x in 0..<n {
                let d = (Double(x) - 12) * 78.125
                coarse[x, y] = d > 0 ? Float(1 + d * 0.02) : -20
            }
        }
        let area = Realism.drainageArea(coarse, seaLevel: 0)
        var p = Refine.Params()
        p.factor = 8
        p.detail = 0
        p.gentle = 0
        p.crestSharpen = 0
        p.shoreWander = 0
        let fine = Refine.refine(coarse, drainageArea: area, seaLevel: 0, params: p, seaFloor: coarse)
        let y = n * 8 / 2
        let x0 = (0..<fine.width).first(where: { fine[$0, y] > 0 })!
        func depth(_ metres: Double) -> Double { -Double(fine[x0 - Int((metres / fine.cellSize).rounded()), y]) }
        // 2.5 (1 − e^(−0.08 d / 2.5)): ~0.7 m at 10 m, ~1.5 m at 30 m, ~2.1 m at 60 m.
        XCTAssertEqual(depth(30), 1.5, accuracy: 0.4, "steep off the waterline")
        XCTAssertEqual(depth(60), 2.1, accuracy: 0.4)
        XCTAssertEqual(Realism.measure(fine).pits, 0)
    }

    func testGeneratedIslandHasNoShallowPlatform() {
        var p = Island.Params()
        p.seed = 42
        p.size = 256
        p.steps = 200
        let h = Island.generate(p).height
        let shelf = ShelfProfile.measure(h, seaLevel: 0).all
        XCTAssertGreaterThan(shelf.depth[ShelfProfile.distances.firstIndex(of: 1000)!][1], 8)
        XCTAssertGreaterThan(shelf.depth[ShelfProfile.distances.firstIndex(of: 2000)!][1], 30)
        XCTAssertLessThan(shelf.bandArea[0], 40, "Oahu has 27 km² of sea shallower than 1 m")
        XCTAssertEqual(Realism.measure(h).pits, 0)
    }

    func testRefineAddsDetailWithoutPits() {
        var p = Island.Params()
        p.size = 64
        p.steps = 20
        let island = Island.generate(p)
        var rp = Refine.Params()
        rp.factor = 4
        let fine = Refine.refine(island.height, drainageArea: island.drainageArea, seaLevel: 0, params: rp)
        XCTAssertEqual(fine.width, 256)
        XCTAssertEqual(fine.cellSize, island.height.cellSize / 4, accuracy: 1e-9)
        XCTAssertEqual(Realism.measure(fine).pits, 0, "every refined land cell drains to the sea")
        // Same island: land area within a few percent, summit within the detail amplitude.
        let coarseLand = Double(island.height.values.filter { $0 > 0 }.count) * island.height.cellArea
        let fineLand = Double(fine.values.filter { $0 > 0 }.count) * fine.cellArea
        XCTAssertEqual(fineLand / coarseLand, 1, accuracy: 0.05)
        XCTAssertEqual(fine.range.max, island.height.range.max, accuracy: Float(rp.detail) + 20)
        XCTAssertEqual(Refine.refine(island.height, drainageArea: island.drainageArea, seaLevel: 0, params: rp), fine,
                       "refinement is deterministic")
    }

    /// Parallel ridges and valleys, 600 m apart and 120 m deep (walls up to 32°), rising
    /// inland from a coast at x = 0: a 78 m grid holds their shape but not knife-edge crests.
    private func ridgedFlank(size: Int = 64, cell: Double = 78.125) -> Grid {
        var h = Grid(width: size, height: size, cellSize: cell)
        for y in 0..<size {
            for x in 0..<size {
                let px = Double(x) * cell, py = Double(y) * cell
                let ridge = 60 * (1 - cos(2 * Double.pi * py / 600))
                h[x, y] = x < 2 ? -20 : Float(20 + 0.08 * px + ridge * Swift.min(1, px / 1000))
            }
        }
        return h
    }

    private func steepFraction(_ g: Grid, degrees: Double) -> Double {
        let limit = tan(degrees * Double.pi / 180)
        var steep = 0, land = 0
        for y in 1..<(g.height - 1) {
            for x in 1..<(g.width - 1) where g[x, y] > 0 {
                let gx = Double(g[x + 1, y] - g[x - 1, y]) / (2 * g.cellSize)
                let gy = Double(g[x, y + 1] - g[x, y - 1]) / (2 * g.cellSize)
                land += 1
                if (gx * gx + gy * gy).squareRoot() > limit { steep += 1 }
            }
        }
        return Double(steep) / Double(land)
    }

    func testRefineFlutesSteepWallsAndLeavesPlainsSmooth() {
        let coarse = ridgedFlank()
        let area = Realism.drainageArea(coarse, seaLevel: 0)
        var smooth = Refine.Params()
        smooth.factor = 8
        smooth.detail = 0
        var fluted = smooth
        fluted.detail = Refine.Params().detail
        let before = Refine.refine(coarse, drainageArea: area, seaLevel: 0, params: smooth)
        let after = Refine.refine(coarse, drainageArea: area, seaLevel: 0, params: fluted)
        XCTAssertLessThan(steepFraction(before, degrees: 40), 0.01, "the coarse walls are under 40°")
        // Smooth sinusoidal walls are barely dissected, so they get only light flutes.
        XCTAssertGreaterThan(steepFraction(after, degrees: 40), 0.02, "fluted walls have cliffs")
        XCTAssertEqual(after.range.max, before.range.max, accuracy: 4 * Float(fluted.detail), "crests keep their height")
        XCTAssertEqual(Realism.measure(after).pits, 0, "still drains to the sea")

        // A coastal plain rising 2 m per 100 m stays nearly as smooth as bicubic.
        var plain = Grid(width: 32, height: 32, cellSize: 78.125)
        for y in 0..<32 { for x in 0..<32 { plain[x, y] = x < 2 ? -5 : Float(Double(x) * 78.125 * 0.02) } }
        let plainArea = Realism.drainageArea(plain, seaLevel: 0)
        let flat = Refine.refine(plain, drainageArea: plainArea, seaLevel: 0, params: smooth)
        let rough = Refine.refine(plain, drainageArea: plainArea, seaLevel: 0, params: fluted)
        var squares = 0.0, count = 0.0
        for i in 0..<flat.count where flat.values[i] > 5 {
            squares += Double((rough.values[i] - flat.values[i]) * (rough.values[i] - flat.values[i]))
            count += 1
        }
        XCTAssertLessThan((squares / count).squareRoot(), 0.5, "plains get well under a metre of detail")
    }

    /// Refines a plane rising inland at `degrees` from a coast at x = 0 with and without
    /// detail, and returns the RMS of the added relief and of its slope (rise over run)
    /// over the upper half, away from the shore and the larger drainage areas.
    private func planeResidual(degrees: Double) -> (rms: Double, slopeRMS: Double, cliffs: Double) {
        let size = 48, cell = 78.125
        let rise = tan(degrees * Double.pi / 180)
        var h = Grid(width: size, height: size, cellSize: cell)
        for y in 0..<size { for x in 0..<size { h[x, y] = x < 2 ? -20 : Float(5 + rise * Double(x - 2) * cell) } }
        let area = Realism.drainageArea(h, seaLevel: 0)
        var smooth = Refine.Params()
        smooth.factor = 8
        smooth.detail = 0
        smooth.gentle = 0
        var detailed = Refine.Params()
        detailed.factor = 8
        let a = Refine.refine(h, drainageArea: area, seaLevel: 0, params: smooth)
        let b = Refine.refine(h, drainageArea: area, seaLevel: 0, params: detailed)
        var squares = 0.0, slopeSquares = 0.0, count = 0.0
        let limit = tan(40 * Double.pi / 180)
        var cliffs = 0.0
        for y in 8..<(a.height - 8) {
            for x in (a.width / 2)..<(a.width - 8) {
                let r = Double(b[x, y] - a[x, y])
                let gx = Double((b[x + 1, y] - a[x + 1, y]) - (b[x - 1, y] - a[x - 1, y])) / (2 * a.cellSize)
                let gy = Double((b[x, y + 1] - a[x, y + 1]) - (b[x, y - 1] - a[x, y - 1])) / (2 * a.cellSize)
                let sx = Double(b[x + 1, y] - b[x - 1, y]) / (2 * b.cellSize)
                let sy = Double(b[x, y + 1] - b[x, y - 1]) / (2 * b.cellSize)
                squares += r * r
                slopeSquares += gx * gx + gy * gy
                if (sx * sx + sy * sy).squareRoot() > limit { cliffs += 1 }
                count += 1
            }
        }
        return ((squares / count).squareRoot(), (slopeSquares / count).squareRoot(), cliffs / count)
    }

    func testRefineGivesFoothillsGentlerDetailThanWalls() {
        let foothill = planeResidual(degrees: 12)
        let wall = planeResidual(degrees: 40)
        XCTAssertGreaterThan(foothill.rms, 1, "foothills still get a metre or two of rounded relief")
        XCTAssertLessThan(foothill.rms, 0.7 * wall.rms, "foothills get less relief than walls")
        XCTAssertLessThan(foothill.slopeRMS, 0.4 * wall.slopeRMS, "foothill relief is rounded, wall relief is fluted")
        XCTAssertLessThan(foothill.cliffs, 0.03, "foothills have almost no cliffs")
        XCTAssertGreaterThan(wall.cliffs, 0.3, "walls are fluted into cliffs")
    }

    func testDrainageAreaOfAPlaneSumsEveryUphillCell() {
        var h = Grid(width: 8, height: 4, cellSize: 10)
        for y in 0..<4 { for x in 0..<8 { h[x, y] = x == 0 ? -1 : Float(x) } }
        let area = Realism.drainageArea(h, seaLevel: 0)
        XCTAssertEqual(area[1, 2], 7 * 100, accuracy: 1, "the shore cell drains its whole row")
        XCTAssertEqual(area[7, 2], 100, accuracy: 1, "the top cell drains only itself")
        XCTAssertEqual(area[0, 2], 0, "the sea drains nothing")
    }

    func testPondBuriesOnlyTheDeepestShareOfTheSaddle() {
        // A saddle surface at 200 m over eroded ground whose height rises 0..99 m by column.
        var h = Grid(width: 100, height: 4, cellSize: 100)
        var hardness = Grid(width: 100, height: 4, cellSize: 100, fill: 1)
        var surface = Grid(width: 100, height: 4, cellSize: 100, fill: 200)
        for y in 0..<4 { for x in 0..<100 { h[x, y] = Float(x) + 1 } }
        surface[0, 0] = -.infinity // outside the saddle
        var p = Island.Params()
        p.pondShare = 0.5
        Island.pond(&h, hardness: &hardness, surface: surface, p: p)
        XCTAssertEqual(h[0, 0], 1, "cells outside the saddle are untouched")
        XCTAssertEqual(h[90, 1], 91, "high ground stands above the lava")
        XCTAssertGreaterThan(h[10, 1], 11, "low ground is buried")
        XCTAssertEqual(hardness[10, 1], p.pondHardness, "ponded lava is harder")
        let buried = (0..<100).filter { h[$0, 2] > Float($0) + 1 }.count
        XCTAssertEqual(Double(buried), 50, accuracy: 2)
    }

    /// Milestone 1 acceptance: the same seed bakes a byte-identical bundle on two runs.
    func testSameSeedBakesAnIdenticalBundle() throws {
        func bake(_ url: URL) throws {
            var p = Island.Params()
            p.size = 64
            p.steps = 20
            let island = Island.generate(p)
            var rp = Refine.Params()
            rp.factor = 2
            rp.seed = p.seed
            let fine = Refine.refine(island.height, drainageArea: island.drainageArea, seaLevel: 0, params: rp)
            try IslandBundle.write([("height", fine), ("rain", island.rain), ("drainage", island.drainageArea)],
                                   seaLevel: 0, to: url, tileSize: 32)
        }
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("determinism-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let a = root.appendingPathComponent("a"), b = root.appendingPathComponent("b")
        try bake(a)
        try bake(b)
        let files = FileManager.default.enumerator(atPath: a.path)!.compactMap { $0 as? String }.sorted()
        let other = FileManager.default.enumerator(atPath: b.path)!.compactMap { $0 as? String }.sorted()
        XCTAssertEqual(files, other)
        XCTAssertGreaterThan(files.count, 10)
        for f in files {
            var isDir: ObjCBool = false
            guard FileManager.default.fileExists(atPath: a.appendingPathComponent(f).path, isDirectory: &isDir), !isDir.boolValue else { continue }
            XCTAssertEqual(try Data(contentsOf: a.appendingPathComponent(f)), try Data(contentsOf: b.appendingPathComponent(f)), f)
        }
    }

    func testPNGChecksumsMatchKnownValues() {
        XCTAssertEqual(PNG.crc32(Array("IEND".utf8)), 0xAE42_6082)
        XCTAssertEqual(PNG.adler32(Array("Wikipedia".utf8)), 0x11E6_0398)
    }

    func testGroundViewDrawsSkyAndTerrain() {
        let base = VolcanicBase.generate(seed: 2, size: 128, domainSize: 80_000).height
        var summit = 0
        for i in 0..<base.count where base.values[i] > base.values[summit] { summit = i }
        let x = (Double(summit % 128) + 0.5) * base.cellSize, y = (Double(summit / 128) + 0.5) * base.cellSize
        let cam = GroundView.Camera(x: x, y: y, z: Double(base.values[summit]) + 1.7, yaw: 0, pitch: -0.1)
        let img = GroundView.render(base, camera: cam, width: 64, height: 36)
        XCTAssertEqual(img.rgb.count, 64 * 36 * 3)
        XCTAssertNotEqual(img.rgb[0..<3], img.rgb[(img.rgb.count - 3)...], "top row (sky) and bottom row (ground) should differ")
    }

    func testRealismOfAConeIsland() {
        // A cone 1000 m high and 10 km across at 50 m cells: no pits, all land reaches the
        // coast, slopes near atan(1000/5000) ≈ 11°, and hypsometry falls from 1 to ~0.
        var g = Grid(width: 256, height: 256, cellSize: 50, fill: -1)
        for y in 0..<256 {
            for x in 0..<256 {
                let r = (pow(Double(x - 128), 2) + pow(Double(y - 128), 2)).squareRoot() * 50
                if r < 5000 { g[x, y] = Float(1000 * (1 - r / 5000)) }
            }
        }
        let m = Realism.measure(g)
        XCTAssertEqual(m.pits, 0)
        XCTAssertEqual(m.hypsometry[0], 1, accuracy: 1e-9)
        XCTAssertLessThan(m.hypsometry[10], 0.01)
        XCTAssertGreaterThan(m.slopeHistogram[2], 0.8, "most of a 11° cone falls in the 10–15° band")
        XCTAssertEqual(m.cliffFraction, 0)
        // Flow on a cone runs straight outward and never gathers into a 1 km² channel.
        XCTAssertEqual(m.drainageDensity, 0)
    }

    /// A north–south ridge under an easterly wind: the cloud sits on the windward (east)
    /// flank and crest, and the lee flank and the open sea upwind stay clear.
    func testCloudsSitOnWindwardSlopes() {
        var h = Grid(width: 160, height: 160, cellSize: 200, fill: -100)
        for y in 0..<160 {
            for x in 0..<160 {
                let d = Double(x - 80) * 200
                h[x, y] = Float(900 * exp(-d * d / (2 * 3000 * 3000)) - 100)
            }
        }
        var p = Clouds.Params()
        p.windDirection = Double.pi // blowing towards -x, so east is windward
        let c = Clouds.coverage(height: h, seaLevel: 0, params: p)
        func at(_ metresEast: Double) -> Float {
            let x = (16_000 + metresEast) / c.cellSize - 0.5
            return c.sample(x: x, y: Double(c.height) / 2)
        }
        XCTAssertGreaterThan(at(2_000), 0.3, "windward flank should be cloudy")
        XCTAssertGreaterThan(at(2_000), 3 * at(-4_000), "lee flank should be much clearer")
        XCTAssertLessThan(at(14_000), 0.01, "open sea upwind should be clear")

        let flat = Clouds.coverage(height: Grid(width: 64, height: 64, cellSize: 200, fill: -50), seaLevel: 0)
        XCTAssertEqual(flat.range.max, 0)
    }

    func testVegetationIsWetterUpwindAndSumsToOne() {
        // A 1,000 m cone: the trade wind blows towards the southwest, so the northeast
        // half is windward.
        var h = Grid(width: 128, height: 128, cellSize: 200)
        for y in 0..<128 {
            for x in 0..<128 {
                let r = (Double((x - 64) * (x - 64) + (y - 64) * (y - 64))).squareRoot() * 200
                h[x, y] = Float(1000 * (1 - r / 10_000)) - 50
            }
        }
        let rain = Climate.precipitation(height: h, seaLevel: 0)
        let clouds = Clouds.coverage(height: h, seaLevel: 0)
        let v = Vegetation.bake(height: h, rain: rain, clouds: clouds, seaLevel: 0)
        var wet = (up: 0.0, down: 0.0), dry = (up: 0.0, down: 0.0), count = (up: 0.0, down: 0.0)
        for i in 0..<h.count {
            let total = v.weights.reduce(Float(0)) { $0 + $1.values[i] }
            if h.values[i] <= 0 {
                XCTAssertEqual(total, 0)
                continue
            }
            XCTAssertEqual(total, 1, accuracy: 1e-3)
            let upwind = (i % 128) + (i / 128) > 128
            let w = Double(v.weight(.wetForest).values[i] + v.weight(.cloudShrubland).values[i] + v.weight(.montane).values[i])
            let d = Double(v.weight(.dryForest).values[i])
            if upwind { wet.up += w; dry.up += d; count.up += 1 } else { wet.down += w; dry.down += d; count.down += 1 }
        }
        XCTAssertGreaterThan(wet.up / count.up, wet.down / count.down)
        XCTAssertGreaterThan(dry.down / count.down, dry.up / count.up)
    }
}
