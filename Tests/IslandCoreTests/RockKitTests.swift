import XCTest
import simd
@testable import IslandCore

/// The basalt kit (models/basalt_kit.py) and where its pieces stand (RockScatter, RockField).
final class RockKitTests: XCTestCase {
    func kit() throws -> RockKit { try RockKit.load() }

    func testKitHasItsPiecesWithCoarseCopiesAndColliders() throws {
        let k = try kit()
        XCTAssertGreaterThanOrEqual(k.pieces.count, 8)
        for p in k.pieces {
            XCTAssertGreaterThan(p.lod0.count, 300, p.name)
            XCTAssertLessThan(p.lod0.count, 1600 * 3, p.name)
            XCTAssertLessThan(p.lod1.count, p.lod0.count / 2, p.name)
            XCTAssertFalse(p.colliders.isEmpty, p.name)
            // Its base goes a metre under its ground line; it stands at least a metre over it.
            XCTAssertLessThan(p.lo.z, -0.8, p.name)
            XCTAssertGreaterThan(p.hi.z, 1.0, p.name)
            // Its footprint at the ground line lies inside its whole extent.
            XCTAssertLessThan(p.footprint.lo.x, p.footprint.hi.x, p.name)
            XCTAssertGreaterThanOrEqual(p.footprint.lo.x, p.lo.x - 1e-6, p.name)
            // The colliders reach the top of the rock over them.
            XCTAssertEqual(p.colliders.map(\.top).max()!, p.hi.z, accuracy: 0.6, p.name)
        }
        // Ledges overhang towards their front (−y): the top reaches further out than the footing.
        let ledge = try XCTUnwrap(k.pieces.first { $0.name == "ledge-c" })
        XCTAssertLessThan(ledge.lo.y, ledge.footprint.lo.y - 0.5)
    }

    /// Flat, sloping or rough ground of a constant rock cover.
    func ground(cover: Double, height: @escaping (Double, Double) -> Double) -> RockScatter.Ground {
        { x, y in
            let e = 0.5
            let g = SIMD2((height(x + e, y) - height(x - e, y)) / (2 * e), (height(x, y + e) - height(x, y - e)) / (2 * e))
            return RockScatter.Sample(height: height(x, y), gradient: g, cover: cover)
        }
    }

    func placements(_ k: RockKit, _ g: RockScatter.Ground, cells: Int = 40) -> [RockInstance] {
        var out: [RockInstance] = []
        for j in 0..<cells {
            for i in 0..<cells {
                if let r = RockScatter.place(cell: SIMD2(Int32(i + 300), Int32(j + 500)), seed: 7, kit: k, ground: g) { out.append(r) }
            }
        }
        return out
    }

    func testPlacementIsDeterministic() throws {
        let k = try kit()
        let g = ground(cover: 1) { x, y in 0.2 * x + 0.1 * y }
        XCTAssertEqual(placements(k, g), placements(k, g))
        XCTAssertFalse(placements(k, g).isEmpty)
    }

    func testNoRocksWhereTheGroundIsGreen() throws {
        XCTAssertTrue(placements(try kit(), ground(cover: 0.3) { _, _ in 100 }).isEmpty)
    }

    func testBareRockTakesAModestShareOfCells() throws {
        let share = Double(placements(try kit(), ground(cover: 1) { _, _ in 100 }).count) / 1600
        XCTAssertGreaterThan(share, 0.1)
        XCTAssertLessThan(share, 0.6)
    }

    func testFrontFacesDownTheFallLine() throws {
        let k = try kit()
        // Falling towards +x.
        let rocks = placements(k, ground(cover: 1) { x, _ in -0.4 * x })
        XCTAssertFalse(rocks.isEmpty)
        for r in rocks {
            let front = r.direction(SIMD3(0, -1, 0))
            XCTAssertGreaterThan(front.x, 0.9, "\(k.pieces[r.piece].name) faces \(front)")
        }
    }

    func testBaseIsBuriedEverywhereUnderTheFootprint() throws {
        let k = try kit()
        let h: (Double, Double) -> Double = { x, y in 3 * sin(x / 7) * cos(y / 5) + 0.3 * x + 0.5 * sin(y / 3) }
        let rocks = placements(k, ground(cover: 1, height: h))
        XCTAssertGreaterThan(rocks.count, 20)
        for r in rocks {
            let p = k.pieces[r.piece]
            let bottom = r.world(SIMD3(0, 0, p.lo.z)).z
            for a in stride(from: 0.0, through: 1.0, by: 0.25) {
                for b in stride(from: 0.0, through: 1.0, by: 0.25) {
                    let local = SIMD3(p.footprint.lo.x + a * (p.footprint.hi.x - p.footprint.lo.x),
                                      p.footprint.lo.y + b * (p.footprint.hi.y - p.footprint.lo.y), 0)
                    let w = r.world(local)
                    XCTAssertGreaterThan(h(w.x, w.y) - bottom, 0.2, "\(p.name) floats at \(local)")
                }
            }
            // And it isn't swallowed by the ground: its front stands clear.
            let front = r.world(SIMD3(0, p.footprint.lo.y, p.hi.z))
            XCTAssertGreaterThan(front.z - h(front.x, front.y), 0.5 * p.hi.z * r.scale, p.name)
        }
    }

    /// Bare rock is mostly cliff: ledges, columns and outcrops jut from the face there (their
    /// backs in it), pinnacles and boulders don't stand on it.
    func testLedgesJutFromCliffs() throws {
        let k = try kit()
        // A 65° face falling towards −y.
        let h: (Double, Double) -> Double = { _, y in 2.2 * y }
        let rocks = placements(k, ground(cover: 1, height: h))
        XCTAssertGreaterThan(rocks.count, 100)
        for r in rocks {
            let p = k.pieces[r.piece]
            XCTAssertFalse(p.name.hasPrefix("pinnacle") || p.name.hasPrefix("boulder") || p.name.hasPrefix("fin"), p.name)
            // Its top juts at least most of a metre out of the face.
            let top = r.world(SIMD3(0, p.footprint.lo.y, p.hi.z)), outward = r.direction(SIMD3(0, 0.8, 0)) * r.scale
            XCTAssertGreaterThan(top.z - h(top.x + outward.x, top.y + outward.y), 0, p.name)
            // Its base is buried under its front.
            let foot = r.world(SIMD3(0, p.footprint.lo.y, p.lo.z))
            XCTAssertLessThan(foot.z, h(foot.x, foot.y) - 0.3)
        }
        XCTAssertTrue(rocks.contains { k.pieces[$0.piece].name.hasPrefix("ledge") })
    }

    func testCollidersStandWhereThePieceDoes() throws {
        let k = try kit()
        let rocks = placements(k, ground(cover: 1) { x, y in 0.1 * x - 0.2 * y })
        for r in rocks {
            let p = k.pieces[r.piece]
            let boxes = r.colliders(k)
            XCTAssertEqual(boxes.count, p.colliders.count)
            let top = boxes.map(\.top).max()!
            XCTAssertEqual(top, r.position.z + p.colliders.map(\.top).max()! * r.scale, accuracy: 1e-6)
            // The boxes' axis is the piece's x, and their centres lie in its footprint's reach.
            for b in boxes {
                XCTAssertEqual(simd_dot(b.axis, SIMD2(cos(r.yaw), sin(r.yaw))), 1, accuracy: 1e-9)
                XCTAssertLessThan(simd_distance(b.centre, SIMD2(r.position.x, r.position.y)),
                                  simd_length(SIMD2(max(-p.lo.x, p.hi.x), max(-p.lo.y, p.hi.y))) * r.scale + 1e-6)
            }
        }
    }

    func testFieldHoldsTheCellsAroundTheCentreAndRebuildsOnlyWhenMoved() throws {
        let k = try kit()
        var field = RockField(kit: k, seed: 3, radius: 200)
        let g = ground(cover: 1) { _, _ in 50 }
        XCTAssertTrue(field.update(centre: SIMD2(1000, 1000), ground: g))
        XCTAssertFalse(field.instances.isEmpty)
        for r in field.instances {
            XCTAssertLessThan(simd_distance(SIMD2(r.position.x, r.position.y), SIMD2(1000, 1000)), 200 + RockScatter.cellSize * 1.5)
        }
        XCTAssertFalse(field.update(centre: SIMD2(1003, 1000), ground: g))
        XCTAssertTrue(field.update(centre: SIMD2(1300, 1000), ground: g))
        // The same cells give the same rocks however the field got there.
        var fresh = RockField(kit: k, seed: 3, radius: 200)
        _ = fresh.update(centre: SIMD2(1300, 1000), ground: g)
        XCTAssertEqual(Set(field.instances.map(\.position.x)), Set(fresh.instances.map(\.position.x)))
        // Colliders near a point: only those of rocks around it.
        let near = field.colliders(x: 1300, y: 1000, radius: 30)
        for b in near { XCTAssertLessThan(simd_distance(b.centre, SIMD2(1300, 1000)), 30 + 15) }
    }
}
