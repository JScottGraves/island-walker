import XCTest
@testable import IslandCore

final class LandmarkTests: XCTestCase {
    func pad(_ half: Double) -> StructureZone {
        StructureZone(name: "pad", halfLength: half, halfWidth: half, surface: .concrete, plants: .none, graded: true)
    }

    /// A small airfield and a wreck, laid out like the site planner's structures.json.
    lazy var site: [Structure] = [
        Structure(id: "airstrip-1", kind: "airstrip", x: 1000, y: 1000, heading: 40, elevation: 10, slope: 0,
                  zones: [StructureZone(name: "runway", halfLength: 550, halfWidth: 12, surface: .paved, plants: .none, graded: true)]),
        Structure(id: "apron-1", kind: "apron", x: 1200, y: 1200, heading: 40, elevation: 10, slope: 0, zones: [pad(60)]),
        Structure(id: "hangar-1", kind: "hangar", x: 1200, y: 1180, heading: 40, elevation: 10, slope: 0,
                  zones: [pad(20)], properties: ["model": "hangar"]),
        Structure(id: "cargo-1", kind: "cargo", x: 1230, y: 1230, heading: 40, elevation: 10, slope: 0,
                  zones: [], properties: ["model": "shipping-container", "piece": "cargo-container"]),
        Structure(id: "cargo-2", kind: "cargo", x: 1236, y: 1230, heading: 40, elevation: 10, slope: 0,
                  zones: [], properties: ["model": "cargo-crate", "piece": "cargo-crate-step"]),
        Structure(id: "control-tower-1", kind: "control-tower", x: 1250, y: 1150, heading: 220, elevation: 10, slope: 0,
                  zones: [pad(4.6)], properties: ["model": "control-tower"]),
        Structure(id: "shipwreck-1", kind: "shipwreck", x: 3000, y: 2000, heading: 230, elevation: 1, slope: 0,
                  zones: [StructureZone(name: "hold sand", halfLength: 20.5, halfWidth: 7.6, surface: .natural, plants: .none, graded: true)],
                  properties: ["model": "shipwreck"]),
    ]

    func testOneLandmarkPerStructureInTheSitePlannersOrder() {
        let names = Landmarks.list(site).map(\.name)
        XCTAssertEqual(names, ["Airstrip", "Apron", "Hangar", "Cargo yard", "Control tower", "Shipwreck"])
    }

    func testSmallPropsComeAfterThePlaces() {
        var structures = site
        structures.insert(Structure(id: "chocks-1", kind: "chocks", x: 1210, y: 1190, heading: 40, elevation: 10, slope: 0,
                                    zones: [], properties: ["model": "chocks-towbar"]), at: 3)
        let names = Landmarks.list(structures).map(\.name)
        XCTAssertEqual(names, ["Airstrip", "Apron", "Hangar", "Cargo yard", "Control tower", "Shipwreck", "Chocks"])
    }

    func testPiecesOfOneKindMakeOneLandmarkAtTheirMiddle() {
        let yard = Landmarks.list(site).first { $0.kind == "cargo" }
        XCTAssertEqual(yard?.members, ["cargo-1", "cargo-2"])
        XCTAssertEqual(yard?.x ?? 0, 1233, accuracy: 1e-9)
        XCTAssertEqual(yard?.y ?? 0, 1230, accuracy: 1e-9)
    }

    func testAKindTheListDoesNotKnowStillAppearsWithAReadableName() {
        var structures = site
        structures.append(Structure(id: "lighthouse-1", kind: "lighthouse", x: 500, y: 500, heading: 0, elevation: 5, slope: 0,
                                    zones: [pad(3)], properties: ["model": "lighthouse"]))
        structures.append(Structure(id: "water-tower-1", kind: "water-tower", x: 520, y: 500, heading: 0, elevation: 5, slope: 0,
                                    zones: [pad(3)]))
        let names = Landmarks.list(structures).map(\.name)
        XCTAssertEqual(Array(names.suffix(2)), ["Lighthouse", "Water tower"])
    }

    func testSeveralOfTheSameKindAreNumbered() {
        var structures = site
        var second = site[0]
        second.id = "airstrip-2"
        second.x = 5000
        structures.append(second)
        let names = Landmarks.list(structures).map(\.name)
        XCTAssertEqual(names.filter { $0.hasPrefix("Airstrip") }, ["Airstrip 1", "Airstrip 2"])
    }

    func testNoStructuresNoLandmarks() {
        XCTAssertTrue(Landmarks.list([]).isEmpty)
    }

    /// Land everywhere at 10 m.
    func flat(_ x: Double, _ y: Double) -> Double { 10 }

    func testABuildingIsApproachedFromOutsideFacingIt() {
        let tower = Landmarks.list(site).first { $0.kind == "control-tower" }!
        let spot = Landmarks.approach(to: tower, among: site, ground: flat)
        let d = ((spot.x - tower.x) * (spot.x - tower.x) + (spot.y - tower.y) * (spot.y - tower.y)).squareRoot()
        XCTAssertGreaterThan(d, tower.radius + 3)
        XCTAssertLessThan(d, tower.radius + 20)
        // Facing the tower: yaw is clockwise from north (x = sin, y = cos).
        let toward = atan2(tower.x - spot.x, tower.y - spot.y)
        XCTAssertEqual(remainder(spot.yaw - toward, 2 * Double.pi), 0, accuracy: 1e-6)
    }

    func testTheApproachKeepsOutOfOtherBuildings() {
        let tower = Landmarks.list(site).first { $0.kind == "control-tower" }!
        let spot = Landmarks.approach(to: tower, among: site, ground: flat)
        for s in site where s.properties["model"] != nil && s.kind != "control-tower" {
            let d = ((spot.x - s.x) * (spot.x - s.x) + (spot.y - s.y) * (spot.y - s.y)).squareRoot()
            XCTAssertGreaterThan(d, max(s.radius, 2), "standing in \(s.id)")
        }
    }

    func testAWreckOnTheShoreIsApproachedFromTheLandNotTheSea() {
        let wreck = Landmarks.list(site).first { $0.kind == "shipwreck" }!
        // The sea lies west of x = 3000 (heights below sea level), the beach rises to the east.
        let shore: (Double, Double) -> Double = { x, _ in (x - 3000) * 0.05 }
        let spot = Landmarks.approach(to: wreck, among: site, ground: shore)
        XCTAssertGreaterThan(shore(spot.x, spot.y), 0.2)
    }

    func testOpenGroundIsStoodOnAtItsMiddleLookingAlongIt() {
        let apron = Landmarks.list(site).first { $0.kind == "apron" }!
        let spot = Landmarks.approach(to: apron, among: site, ground: flat)
        XCTAssertEqual(spot.x, 1200, accuracy: 1e-9)
        XCTAssertEqual(spot.y, 1200, accuracy: 1e-9)
        XCTAssertEqual(spot.yaw, 40 * Double.pi / 180, accuracy: 1e-9)
    }
}
