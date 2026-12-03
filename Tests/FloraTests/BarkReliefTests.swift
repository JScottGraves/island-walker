import XCTest
@testable import Flora

/// The bark textures' height channel (BarkRelief), which the near trunks' parallax marches.
final class BarkReliefTests: XCTestCase {
    static func heights(_ image: FloraTextures.Image, mip: Int = 0) -> [Float] {
        stride(from: 3, to: image.mips[mip].count, by: 4).map { Float(image.mips[mip][$0]) / 255 }
    }

    func testEveryBarkHasRelief() throws {
        let bark = try FloraTextures.load().bark
        for (image, name) in zip(bark, FloraMaterial.barkTextures) {
            let h = BarkReliefTests.heights(image).sorted()
            XCTAssertLessThan(h[h.count / 50], 0.2, name)
            XCTAssertGreaterThan(h[h.count * 49 / 50], 0.8, name)
        }
    }

    /// The height must wrap where the texture does: the steps across its edges are no larger
    /// than those inside (a seam down the trunk otherwise).
    func testReliefWraps() throws {
        for (image, name) in zip(try FloraTextures.load().bark, FloraMaterial.barkTextures) {
            let n = image.size, h = BarkReliefTests.heights(image)
            func stepAcross(column x: Int) -> Float {
                let x1: Int = (x + 1) % n
                var sum: Float = 0
                for y in 0..<n {
                    let a: Float = h[y * n + x]
                    let b: Float = h[y * n + x1]
                    sum += abs(a - b)
                }
                return sum / Float(n)
            }
            let inside = (0..<(n - 1)).map(stepAcross).sorted()
            XCTAssertLessThanOrEqual(stepAcross(column: n - 1), inside[inside.count - 1] * 1.1, name)
        }
    }

    /// ʻŌhiʻa and koa furrow along the trunk (texture v): height changes faster around it.
    func testFurrowsRunAlongTheTrunk() throws {
        let bark = try FloraTextures.load().bark
        for k in [0, 1] {
            let n = bark[k].size, h = BarkReliefTests.heights(bark[k])
            var around: Float = 0, along: Float = 0
            for y in 0..<n {
                for x in 0..<n {
                    let c: Float = h[y * n + x]
                    let r: Float = h[y * n + (x + 4) % n]
                    let u: Float = h[((y + 4) % n) * n + x]
                    around += abs(c - r)
                    along += abs(c - u)
                }
            }
            XCTAssertGreaterThan(around, 1.5 * along, FloraMaterial.barkTextures[k])
        }
    }

    /// Only tree bark has relief: no card, wool or figure.
    func testReliefDepths() {
        for m in FloraMaterial.table where m.card { XCTAssertEqual(m.relief, 0, m.name) }
        XCTAssertEqual(FloraMaterial.table[FloraMaterial.ID.figure.rawValue].relief, 0)
        XCTAssertGreaterThan(FloraMaterial.table[FloraMaterial.ID.ohiaBark.rawValue].relief, 0)
        XCTAssertGreaterThan(FloraMaterial.table[FloraMaterial.ID.koaBark.rawValue].relief, 0)
    }
}
