import XCTest
@testable import IslandCore
@testable import IslandGen

/// Pali crests (research/pali-rock.md): the refine's crest sharpening and notches (option B),
/// the knife-edge metric it was fitted with, and the bare-rock propensity channel (option A).
final class CrestTests: XCTestCase {
    /// A rounded coarse ridge running north–south: flanks of slope `s`, its top rounded over
    /// ~`a` metres, falling into the sea at the edges. 78 m cells as a generated island's; its
    /// crest line on a column of samples (`width / 2`).
    static func ridge(s: Double = 0.9, a: Double = 100, width: Int = 32, rows: Int = 24) -> Grid {
        var g = Grid(width: width, height: rows, cellSize: 78.125)
        let centre = Double(width / 2) * g.cellSize
        for y in 0..<rows {
            for x in 0..<width {
                let d = Double(x) * g.cellSize - centre
                g[x, y] = Float(650 - s * (d * d + a * a).squareRoot())
            }
        }
        return g
    }

    /// Refine params with no noise, so only the crest terms differ.
    static func quiet() -> Refine.Params {
        var p = Refine.Params()
        p.factor = 8
        p.detail = 0
        p.gentle = 0
        p.notchAmplitude = 0
        return p
    }

    func refine(_ g: Grid, _ p: Refine.Params) -> Grid {
        Refine.refine(g, drainageArea: Realism.drainageArea(g, seaLevel: 0), seaLevel: 0, params: p)
    }

    func testCrestSharpeningRaisesTheRoundedTopTowardAV() {
        let coarse = Self.ridge()
        var off = Self.quiet()
        off.crestSharpen = 0
        let plain = refine(coarse, off)
        let sharp = refine(coarse, Self.quiet())
        // The fine column over the coarse crest's.
        let cx = coarse.width / 2 * 8 + 4, y = plain.height / 2
        let lift = Double(sharp[cx, y] - plain[cx, y])
        XCTAssertGreaterThan(lift, 5, "the crest line rises")
        XCTAssertLessThanOrEqual(lift, Self.quiet().crestMax * Self.quiet().crestSharpen + 0.01)
        // The flanks 300 m out keep their slope and height.
        let out = Int(300 / plain.cellSize)
        for x in [cx - out - 20, cx - out, cx + out, cx + out + 20] {
            XCTAssertEqual(sharp[x, y], plain[x, y], accuracy: 0.5, "flank at \(x)")
        }
        // Sharper: within 40 m the ground falls off further.
        let r = Int(40 / plain.cellSize)
        let fallPlain = plain[cx, y] - Swift.max(plain[cx - r, y], plain[cx + r, y])
        let fallSharp = sharp[cx, y] - Swift.max(sharp[cx - r, y], sharp[cx + r, y])
        XCTAssertGreaterThan(fallSharp, fallPlain + 3)
    }

    func testCrestSharpeningLeavesPlanesAndBroadDomesAlone() {
        // A plane rising 0.5 per metre east into a plateau: no crest between steep flanks.
        var plane = Grid(width: 32, height: 24, cellSize: 78.125)
        for y in 0..<24 { for x in 0..<32 { plane[x, y] = Float(Double(x - 4) * 78.125 * 0.5) } }
        var off = Self.quiet()
        off.crestSharpen = 0
        let a = refine(plane, off), b = refine(plane, Self.quiet())
        for i in 0..<a.count { XCTAssertEqual(a.values[i], b.values[i], accuracy: 1e-3) }
        // A gentle broad dome (flanks of slope 0.1) isn't a pali crest either.
        let dome = Self.ridge(s: 0.1, a: 600)
        let c = refine(dome, off), d = refine(dome, Self.quiet())
        for i in 0..<c.count { XCTAssertEqual(c.values[i], d.values[i], accuracy: 1e-3) }
    }

    func testNotchesBreakTheCrestLineButNotTheFlanks() {
        let coarse = Self.ridge()
        let smooth = refine(coarse, Self.quiet())
        var p = Self.quiet()
        p.notchAmplitude = 8
        let notched = refine(coarse, p)
        let cx = coarse.width / 2 * 8 + 4
        var along = [Double]()
        for y in 16..<(smooth.height - 16) { along.append(Double(notched[cx, y] - smooth[cx, y])) }
        let mean = along.reduce(0, +) / Double(along.count)
        let rms = (along.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Double(along.count)).squareRoot()
        XCTAssertGreaterThan(rms, 1, "notches and pinnacles along the crest")
        let out = Int(400 / smooth.cellSize)
        for y in stride(from: 16, to: smooth.height - 16, by: 7) {
            XCTAssertEqual(notched[cx + out, y], smooth[cx + out, y], accuracy: 0.5)
        }
    }

    func testKnifeEdgeMetricCountsCrestsFallingSteeplyBothWays() {
        // 10 m cells: a straight knife-edge falling at 1.0 (45°) both ways, along x.
        var edge = Grid(width: 64, height: 64, cellSize: 10)
        for y in 0..<64 { for x in 0..<64 { edge[x, y] = Float(400 - 10 * Double(abs(y - 32))) } }
        let k = Realism.measure(edge).knife
        XCTAssertEqual(k.count, 3)
        for share in k { XCTAssertEqual(share, 1.0 / 64, accuracy: 0.004, "only the crest line") }
        // At 30° it is no knife-edge.
        var gentle = edge
        for y in 0..<64 { for x in 0..<64 { gentle[x, y] = Float(400 - 10 * 0.58 * Double(abs(y - 32))) } }
        XCTAssertEqual(Realism.measure(gentle).knife, [0, 0, 0])
    }

    func testRockPropensityChannelFollowsDrynessAndHardness() {
        let side = 8
        var weights = (0..<Vegetation.Community.allCases.count).map { _ in Grid(width: side, height: side, cellSize: 100) }
        weights[0].values = [Float](repeating: 1, count: side * side)
        var mai = Grid(width: side, height: side, cellSize: 100)
        let exposure = Grid(width: side, height: side, cellSize: 100)
        for y in 0..<side { for x in 0..<side { mai[x, y] = x < side / 2 ? 3000 : -800 } }
        let v = Vegetation.Result(weights: weights, mai: mai, exposure: exposure)
        let soft = Vegetation.rockPropensity(v, hardness: nil)
        XCTAssertLessThan(soft[1, 1], soft[6, 1], "dry ground is barer")
        let dikes = Vegetation.rockPropensity(v, hardness: Grid(width: 4, height: 4, cellSize: 200, fill: 1.25))
        XCTAssertGreaterThan(dikes[1, 1], soft[1, 1] + 0.2, "hard rock is barer")
        XCTAssertEqual(Double(soft[1, 1]), RockCover.propensity(mai: 3000, exposure: 0, hardness: nil), accuracy: 1e-5)
    }

    func testAddingAChannelKeepsTheOthers() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("crest-tests-\(UUID().uuidString).bundle")
        defer { try? FileManager.default.removeItem(at: url) }
        var height = Grid(width: 32, height: 32, cellSize: 10)
        for i in 0..<height.count { height.values[i] = Float(i % 32) }
        try IslandBundle.write([("height", height)], seaLevel: 0, to: url, tileSize: 16)
        let rock = Grid(width: 8, height: 8, cellSize: 40, fill: 0.25)
        var bundle = try IslandBundle(url: url).adding("rock", grid: rock)
        XCTAssertEqual(Set(bundle.manifest.channels.map(\.name)), ["height", "rock"])
        let back = try bundle.grid("height")
        for i in 0..<height.count { XCTAssertEqual(back.values[i], height.values[i], accuracy: 1e-3) }
        XCTAssertEqual(try bundle.grid("rock")[3, 3], 0.25, accuracy: 1e-4)
        // Again: replaced, not duplicated.
        bundle = try bundle.adding("rock", grid: Grid(width: 8, height: 8, cellSize: 40, fill: 0.75))
        XCTAssertEqual(bundle.manifest.channels.filter { $0.name == "rock" }.count, 1)
        XCTAssertEqual(try IslandBundle(url: url).grid("rock")[3, 3], 0.75, accuracy: 1e-4)
    }
}
