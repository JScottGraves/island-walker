import XCTest
import simd
@testable import Flora

/// The coastal strand's shrubs and mats modelled in Blender (models/strand_plants.py,
/// docs/flora.md §14).
final class StrandPlantTests: XCTestCase {
    let modelled: [Plant] = [.naio, .mao, .ilima, .pohuehue, .akulikuli]

    func testNamesAreHawaiian() {
        XCTAssertEqual(Plant.naio.species.name, "naio")
        XCTAssertEqual(Plant.mao.species.name, "maʻo")
        XCTAssertEqual(Plant.ilima.species.name, "ʻilima")
        XCTAssertEqual(Plant.pohuehue.species.name, "pōhuehue")
        XCTAssertEqual(Plant.akulikuli.species.name, "ʻākulikuli")
        XCTAssertEqual(Plant.mao.species.scientificName, "Gossypium tomentosum")
    }

    /// Every variant and LOD comes from the plant's .glb, in the materials made for it.
    func testMeshesComeFromTheBlenderModels() throws {
        for plant in modelled {
            let ids = Set(PlantModel.materials(plant))
            XCTAssertEqual(ids.count, 2, "\(plant)")
            for v in 0..<Flora.variants {
                for lod in 0..<Flora.lods {
                    let m = try PlantModel.mesh(plant, variant: v, lod: lod)
                    XCTAssertGreaterThan(m.triangleCount, 20, "\(plant) v\(v) lod\(lod)")
                    let used = Set(m.vertices.map { Int($0.material) })
                    XCTAssertTrue(used.isSubset(of: Set(ids.map(\.rawValue))), "\(plant): \(used)")
                    XCTAssertTrue(used.contains(PlantModel.materials(plant)[1].rawValue), "\(plant) has leaves")
                    XCTAssertEqual(m.vertices.filter { FloraMaterial.table[Int($0.material)].card }.allSatisfy { $0.flutter == 1 },
                                   true)
                }
            }
        }
    }

    /// Shrubs stand rounder than wide; the mats creep: several times wider than tall.
    func testShapes() throws {
        for plant in modelled {
            let (lo, hi) = try PlantModel.mesh(plant, variant: 0, lod: 0).bounds
            let width = Double(max(hi.x - lo.x, hi.y - lo.y)), height = Double(hi.z)
            switch plant {
            case .pohuehue, .akulikuli: XCTAssertGreaterThan(width, 5 * height, "\(plant)")
            default: XCTAssertGreaterThan(width, height, "\(plant)")
            }
        }
    }

    /// Mats hug the ground: their wind sway stays small.
    func testMatsBarelySway() throws {
        for plant in [Plant.pohuehue, .akulikuli] {
            let m = try PlantModel.mesh(plant, variant: 0, lod: 0)
            XCTAssertLessThanOrEqual(m.vertices.map(\.sway).max() ?? 1, 0.35, "\(plant)")
        }
    }

    /// The strand is no longer nearly all naupaka: it shares the shrub layer with the new
    /// shrubs and mats, and holds fewer naupaka per hectare than before (792).
    func testStrandHasLessNaupaka() {
        let strand = Communities.table[0]
        XCTAssertEqual(strand.channel, "biome-strand")
        let share = Dictionary(uniqueKeysWithValues: strand.shrubShares.map { ($0.plant, $0.share) })
        for plant in modelled { XCTAssertGreaterThan(share[plant] ?? 0, 0.04, "\(plant)") }
        let naupaka = strand.shrubs * (share[.naupaka] ?? 0)
        XCTAssertLessThan(naupaka, 0.55 * 792)
        XCTAssertLessThan(share[.naupaka] ?? 1, 0.35)
        let rocky = Communities.table[1]
        XCTAssertLessThan(rocky.shrubShares.first { $0.plant == .naupaka }?.share ?? 1, 0.6)
        XCTAssertTrue(rocky.shrubShares.contains { $0.plant == .akulikuli })
    }
}
