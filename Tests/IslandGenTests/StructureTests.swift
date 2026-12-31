import XCTest
@testable import IslandCore
@testable import IslandGen

final class StructureTests: XCTestCase {
    /// A 12 km round island: a gentle coastal apron rising to a 900 m peak, with some
    /// rolling bumps so the grading has something to cut.
    func island(size: Int, domain: Double = 12_000) -> Grid {
        var g = Grid(width: size, height: size, cellSize: domain / Double(size))
        let c = domain / 2
        for j in 0..<size {
            for i in 0..<size {
                let x = (Double(i) + 0.5) * g.cellSize, y = (Double(j) + 0.5) * g.cellSize
                let r = ((x - c) * (x - c) + (y - c) * (y - c)).squareRoot()
                var h = 900 * exp(-pow(r / 1800, 2)) + 40 * (1 - r / 4800) - 2
                h += 4 * sin(x / 300) * cos(y / 410)
                if r > 4800 { h = -20 }
                g[i, j] = Float(h)
            }
        }
        return g
    }

    func context() -> SiteContext {
        let coarse = island(size: 160)
        let fine = island(size: 640)
        return SiteContext(fine: fine, coarse: coarse, seaLevel: 0, drainage: nil, clouds: nil, communities: [],
                           windDirection: 5 * Double.pi / 4, seed: 1)
    }

    func testExactlyOneAirstripAndDeterministic() {
        var p = Airstrip.Params()
        p.spacing = 300
        p.refineCount = 8
        let a = SitePlanner.plan(context(), kinds: [Airstrip(params: p)], log: { _ in })
        let b = SitePlanner.plan(context(), kinds: [Airstrip(params: p)], log: { _ in })
        XCTAssertEqual(a.structures.filter { $0.kind == "airstrip" }.count, 1)
        XCTAssertEqual(a.structures, b.structures)
        XCTAssertEqual(a.height.values, b.height.values)
        let s = a.structures[0]
        XCTAssertEqual(s.kind, "airstrip")
        XCTAssertLessThanOrEqual(abs(s.slope), p.maxGrade + 1e-9)
        XCTAssertNotNil(s.properties["designators"])
    }

    func testGradedGroundFollowsTheGradeLine() {
        var p = Airstrip.Params()
        p.spacing = 300
        p.refineCount = 8
        let ctx = context()
        let (structures, graded) = SitePlanner.plan(ctx, kinds: [Airstrip(params: p)], log: { _ in })
        let s = structures[0]
        let map = StructureMap(structures)
        var checked = 0
        for j in 0..<graded.height {
            for i in 0..<graded.width {
                let x = (Double(i) + 0.5) * graded.cellSize, y = (Double(j) + 0.5) * graded.cellSize
                let sample = map.sample(x: x, y: y)
                guard let grade = sample.gradeHeight else { continue }
                XCTAssertEqual(Double(graded[i, j]), grade, accuracy: 1e-3)
                XCTAssertGreaterThan(grade, 2.9, "strip below the sea rule")
                checked += 1
            }
        }
        XCTAssertGreaterThan(checked, 100)
        // The runway centre is paved with nothing growing; the strip grows grass only.
        let centre = map.sample(x: s.x, y: s.y)
        XCTAssertEqual(centre.surface, .paved)
        XCTAssertEqual(centre.plants, .none)
        // (Clear of the taxiway, which crosses the strip at the middle or a quarter from an end.)
        let shoulder = s.world(u: 200, v: 30)
        XCTAssertEqual(map.sample(x: shoulder.x, y: shoulder.y).plants, .grassOnly)
        XCTAssertEqual(map.sample(x: 10, y: 10), .open)
    }

    /// A concrete apron beside the strip, joined to the runway by a taxiway across it, both on
    /// the runway's grade line: the runway, the taxiway and the apron meet without a step.
    func testApronBesideTheStripOnTheGradeLine() {
        var p = Airstrip.Params()
        p.spacing = 300
        p.refineCount = 8
        let (structures, graded) = SitePlanner.plan(context(), kinds: [Airstrip(params: p)], log: { _ in })
        let runway = structures.first { $0.kind == "airstrip" }!
        guard let apron = structures.first(where: { $0.kind == "apron" }),
              let taxiway = structures.first(where: { $0.kind == "taxiway" }) else { return XCTFail("no apron") }
        XCTAssertEqual(apron.id, "apron-1")
        XCTAssertEqual(apron.zones.first?.surface, .concrete)
        // Just past the strip, on one side.
        let a = runway.local(x: apron.x, y: apron.y)
        XCTAssertEqual(abs(a.v) - apron.zones[0].halfWidth, runway.gradedHalfWidth, accuracy: 1e-6)
        let map = StructureMap(structures)
        // Walking out along the taxiway from the runway's centreline to the apron's far side:
        // runway asphalt, then concrete all the way, on one grade line.
        let side: Double = a.v > 0 ? 1 : -1
        var surfaces: [StructureSurface] = []
        var v = 0.0
        while v < abs(a.v) + apron.zones[0].halfWidth - 1 {
            let (x, y) = runway.world(u: a.u, v: side * v)
            let s = map.sample(x: x, y: y)
            if surfaces.last != s.surface { surfaces.append(s.surface) }
            XCTAssertEqual(s.gradeHeight ?? -999, runway.gradeHeight(u: a.u), accuracy: 1e-6, "grade at v \(v)")
            v += 0.5
        }
        XCTAssertEqual(surfaces, [.paved, .concrete])
        XCTAssertEqual(taxiway.properties["edges"], "sides")
        // The graded heights follow the line on the apron, and the strip is still exact beside it.
        for (u, v) in [(a.u, a.v), (a.u + 50, a.v), (a.u + 100, side * 30)] {
            let (x, y) = runway.world(u: u, v: v)
            let i = Int(x / graded.cellSize), j = Int(y / graded.cellSize)
            let cx = (Double(i) + 0.5) * graded.cellSize, cy = (Double(j) + 0.5) * graded.cellSize
            guard let grade = map.sample(x: cx, y: cy).gradeHeight else { continue }
            XCTAssertEqual(Double(graded[i, j]), grade, accuracy: 1e-3)
        }
    }

    /// A hangar at the back of the apron, its door towards the runway, its floor concrete on
    /// the apron's grade line, and every bit of it on the apron.
    func testHangarAtTheBackOfTheApronFacingTheRunway() throws {
        var p = Airstrip.Params()
        p.spacing = 300
        p.refineCount = 8
        let (structures, _) = SitePlanner.plan(context(), kinds: [Airstrip(params: p)], log: { _ in })
        let runway = structures.first { $0.kind == "airstrip" }!
        let apron = try XCTUnwrap(structures.first { $0.kind == "apron" })
        let shed = try XCTUnwrap(structures.first { $0.kind == "hangar" })
        XCTAssertEqual(shed.id, "hangar-1")
        let hangar = try XCTUnwrap(Hangar(shed))
        // Every corner on the apron.
        for (u, v) in [(-1.0, -1.0), (-1, 1), (1, -1), (1, 1)] {
            let c = shed.world(u: u * hangar.span / 2, v: v * hangar.depth / 2)
            let q = apron.local(x: c.x, y: c.y)
            XCTAssertLessThan(abs(q.u), apron.zones[0].halfLength)
            XCTAssertLessThan(abs(q.v), apron.zones[0].halfWidth)
        }
        // The door's side is the one nearer the runway's centreline.
        let door = shed.world(u: 0, v: hangar.doorSide * hangar.depth / 2)
        let back = shed.world(u: 0, v: -hangar.doorSide * hangar.depth / 2)
        XCTAssertLessThan(abs(runway.local(x: door.x, y: door.y).v), abs(runway.local(x: back.x, y: back.y).v))
        // Its floor: concrete, nothing growing, on the runway's grade line.
        let map = StructureMap(structures)
        let floor = map.sample(x: shed.x, y: shed.y)
        XCTAssertEqual(floor.surface, .concrete)
        XCTAssertEqual(floor.plants, .none)
        XCTAssertEqual(floor.structure.map { structures[$0].kind }, "hangar")
        let along = runway.local(x: shed.x, y: shed.y).u
        XCTAssertEqual(floor.gradeHeight ?? -999, runway.gradeHeight(u: along), accuracy: 1e-6)
    }

    /// The hangar names its model (Params.hangarModel) and carries the model's shape (eaves,
    /// rise, door) for the shelter under its roof and the views; without one it's the
    /// procedural hangar with its own.
    func testHangarNamesItsModel() throws {
        var p = Airstrip.Params()
        p.spacing = 300
        p.refineCount = 8
        let (structures, _) = SitePlanner.plan(context(), kinds: [Airstrip(params: p)], log: { _ in })
        let shed = try XCTUnwrap(structures.first { $0.kind == "hangar" })
        XCTAssertEqual(shed.properties["model"], "hangar")
        let hangar = try XCTUnwrap(Hangar(shed))
        XCTAssertEqual(hangar.eaves, Hangar.modelShape.eaves, accuracy: 0.05)
        XCTAssertEqual(hangar.rise, Hangar.modelShape.rise, accuracy: 0.05)
        XCTAssertEqual(hangar.doorWidth, Hangar.modelShape.doorWidth, accuracy: 0.05)
        XCTAssertEqual(hangar.doorHeight, Hangar.modelShape.doorHeight, accuracy: 0.05)

        p.hangarModel = nil
        let (plain, _) = SitePlanner.plan(context(), kinds: [Airstrip(params: p)], log: { _ in })
        let old = try XCTUnwrap(plain.first { $0.kind == "hangar" })
        XCTAssertNil(old.properties["model"])
        XCTAssertEqual(Hangar(old)?.eaves, 4.8)
        XCTAssertEqual(Hangar(old)?.doorWidth, 25.6)
    }

    /// The avgas tank (a Blender model) beside the hangar at the back of the apron: on the
    /// apron, clear of the hangar, its dispenser towards the runway, on the grade line.
    func testFuelTankBesideTheHangar() throws {
        var p = Airstrip.Params()
        p.spacing = 300
        p.refineCount = 8
        let (structures, _) = SitePlanner.plan(context(), kinds: [Airstrip(params: p)], log: { _ in })
        let runway = structures.first { $0.kind == "airstrip" }!
        let apron = try XCTUnwrap(structures.first { $0.kind == "apron" })
        let shed = try XCTUnwrap(structures.first { $0.kind == "hangar" })
        let tank = try XCTUnwrap(structures.first { $0.kind == "fuel-tank" })
        XCTAssertEqual(tank.id, "fuel-tank-1")
        XCTAssertEqual(tank.properties["model"], "avgas-tank")
        let model = try XCTUnwrap(try StructureModel(tank))
        let hangar = try XCTUnwrap(Hangar(shed))
        // Every collider corner and every vertex on the apron and outside the hangar, with room
        // to walk between them.
        let corners = model.colliders.flatMap { [$0.lo, $0.hi, SIMD2($0.lo.x, $0.hi.y), SIMD2($0.hi.x, $0.lo.y)] }
        for c in corners + model.mesh.vertices.map({ SIMD2(Double($0.position.x), Double($0.position.y)) }) {
            let w = tank.world(u: c.x, v: c.y)
            let a = apron.local(x: w.x, y: w.y)
            XCTAssertLessThan(abs(a.u), apron.zones[0].halfLength - 2)
            XCTAssertLessThan(abs(a.v), apron.zones[0].halfWidth - 2)
            let h = shed.local(x: w.x, y: w.y)
            XCTAssertTrue(abs(h.u) > hangar.span / 2 + 4 || abs(h.v) > hangar.depth / 2 + 4, "tank \(c) by the hangar")
        }
        // Near the hangar, not across the apron.
        let gap = (tank.x - shed.x) * (tank.x - shed.x) + (tank.y - shed.y) * (tank.y - shed.y)
        XCTAssertLessThan(gap.squareRoot(), 40)
        // The model's front (+v, the dispenser) faces the runway.
        let front = tank.world(u: 0, v: 5), back = tank.world(u: 0, v: -5)
        XCTAssertLessThan(abs(runway.local(x: front.x, y: front.y).v), abs(runway.local(x: back.x, y: back.y).v))
        // Its pad: concrete, nothing growing, on the runway's grade line.
        let map = StructureMap(structures)
        let pad = map.sample(x: tank.x, y: tank.y)
        XCTAssertEqual(pad.surface, .concrete)
        XCTAssertEqual(pad.plants, .none)
        XCTAssertEqual(pad.structure.map { structures[$0].kind }, "fuel-tank")
        let along = runway.local(x: tank.x, y: tank.y).u
        XCTAssertEqual(tank.elevation, runway.gradeHeight(u: along), accuracy: 1e-6)
        for (u, v) in [(-4.0, -2.0), (4, 4)] {
            let w = tank.world(u: u, v: v)
            XCTAssertEqual(map.sample(x: w.x, y: w.y).gradeHeight ?? -999,
                           runway.gradeHeight(u: runway.local(x: w.x, y: w.y).u), accuracy: 1e-6)
        }
    }

    /// The apron floodlight (a Blender model): a pole at the apron's end beside the fuel tank,
    /// clear of it and the hangar, its lamps facing both the hangar's door and the tank.
    func testFloodlightAtTheApronsEnd() throws {
        var p = Airstrip.Params()
        p.spacing = 300
        p.refineCount = 8
        let (structures, _) = SitePlanner.plan(context(), kinds: [Airstrip(params: p)], log: { _ in })
        let runway = structures.first { $0.kind == "airstrip" }!
        let apron = try XCTUnwrap(structures.first { $0.kind == "apron" })
        let shed = try XCTUnwrap(structures.first { $0.kind == "hangar" })
        let tank = try XCTUnwrap(structures.first { $0.kind == "fuel-tank" })
        let pole = try XCTUnwrap(structures.first { $0.kind == "floodlight" })
        XCTAssertEqual(pole.id, "floodlight-1")
        XCTAssertEqual(pole.properties["model"], "floodlight-pole")
        XCTAssertEqual(pole.properties["lamp"], "hps")
        let model = try XCTUnwrap(try StructureModel(pole))
        XCTAssertEqual(model.lamps.count, 2)
        let hangar = try XCTUnwrap(Hangar(shed))
        // On the apron near its end, well clear of the hangar and the tank.
        let a = apron.local(x: pole.x, y: pole.y)
        XCTAssertLessThan(abs(a.u), apron.zones[0].halfLength - 1)
        XCTAssertGreaterThan(abs(a.u), apron.zones[0].halfLength - 6)
        XCTAssertLessThan(abs(a.v), apron.zones[0].halfWidth - 1)
        let h = shed.local(x: pole.x, y: pole.y)
        XCTAssertTrue(abs(h.u) > hangar.span / 2 + 6 || abs(h.v) > hangar.depth / 2 + 6)
        let t = tank.local(x: pole.x, y: pole.y)
        XCTAssertGreaterThan((t.u * t.u + t.v * t.v).squareRoot(), 10)
        // Each lamp looks down at the apron, and between them they face the door and the tank.
        let door = shed.world(u: 0, v: hangar.doorSide * hangar.depth / 2)
        func towards(_ x: Double, _ y: Double, _ d: SIMD3<Double>) -> Double {
            let e = pole.axis
            let east = d.x * e.x + d.y * e.y, north = d.x * e.y - d.y * e.x
            let dx = x - pole.x, dy = y - pole.y, r = (dx * dx + dy * dy).squareRoot()
            return (east * dx + north * dy) / (r * (east * east + north * north).squareRoot())
        }
        for lamp in model.lamps {
            XCTAssertLessThan(lamp.direction.z, -0.2)
            XCTAssertGreaterThan(lamp.position.z, 8)
        }
        XCTAssertGreaterThan(model.lamps.map { towards(door.x, door.y, $0.direction) }.max()!, 0.85)
        XCTAssertGreaterThan(model.lamps.map { towards(tank.x, tank.y, $0.direction) }.max()!, 0.85)
        // Standing on the apron's grade line.
        let along = runway.local(x: pole.x, y: pole.y).u
        XCTAssertEqual(pole.elevation, runway.gradeHeight(u: along), accuracy: 1e-6)
    }

    /// The pilot shack (a Blender model): beside the hangar on the side away from the fuel farm,
    /// its front near the hangar's door line, its door and lamp facing the runway, clear of the
    /// hangar, the tank and the floodlight.
    func testPilotShackBesideTheHangar() throws {
        var p = Airstrip.Params()
        p.spacing = 300
        p.refineCount = 8
        let (structures, _) = SitePlanner.plan(context(), kinds: [Airstrip(params: p)], log: { _ in })
        let runway = structures.first { $0.kind == "airstrip" }!
        let apron = try XCTUnwrap(structures.first { $0.kind == "apron" })
        let shed = try XCTUnwrap(structures.first { $0.kind == "hangar" })
        let tank = try XCTUnwrap(structures.first { $0.kind == "fuel-tank" })
        let pole = try XCTUnwrap(structures.first { $0.kind == "floodlight" })
        let shack = try XCTUnwrap(structures.first { $0.kind == "pilot-shack" })
        XCTAssertEqual(shack.id, "pilot-shack-1")
        XCTAssertEqual(shack.properties["model"], "pilot-shack")
        XCTAssertEqual(shack.properties["lamp"], "incandescent")
        let model = try XCTUnwrap(try StructureModel(shack))
        let hangar = try XCTUnwrap(Hangar(shed))
        let corners = model.colliders.flatMap { [$0.lo, $0.hi, SIMD2($0.lo.x, $0.hi.y), SIMD2($0.hi.x, $0.lo.y)] }
        for c in corners + model.mesh.vertices.map({ SIMD2(Double($0.position.x), Double($0.position.y)) }) {
            let w = shack.world(u: c.x, v: c.y)
            let a = apron.local(x: w.x, y: w.y)
            XCTAssertLessThan(abs(a.u), apron.zones[0].halfLength - 2)
            XCTAssertLessThan(abs(a.v), apron.zones[0].halfWidth - 2)
            // Room to walk round it: 3 m from the hangar, 8 m from the tank and the pole.
            let h = shed.local(x: w.x, y: w.y)
            XCTAssertTrue(abs(h.u) > hangar.span / 2 + 3 || abs(h.v) > hangar.depth / 2 + 3, "shack \(c) by the hangar")
            for other in [tank, pole] {
                let d = ((w.x - other.x) * (w.x - other.x) + (w.y - other.y) * (w.y - other.y)).squareRoot()
                XCTAssertGreaterThan(d, 8, "shack \(c) by the \(other.kind)")
            }
        }
        // Beside the hangar, on the other side from the tank.
        let s = shed.local(x: shack.x, y: shack.y), t = shed.local(x: tank.x, y: tank.y)
        XCTAssertLessThan(s.u * t.u, 0)
        XCTAssertLessThan(abs(s.u), hangar.span / 2 + 12)
        // Its front (+v: the door) faces the runway, a few metres back from the hangar's door line.
        let front = shack.world(u: 0, v: 5), back = shack.world(u: 0, v: -5)
        XCTAssertLessThan(abs(runway.local(x: front.x, y: front.y).v), abs(runway.local(x: back.x, y: back.y).v))
        let doorLine = abs(runway.local(x: shed.world(u: 0, v: hangar.doorSide * hangar.depth / 2).x,
                                        y: shed.world(u: 0, v: hangar.doorSide * hangar.depth / 2).y).v)
        let shackFront = shack.world(u: 0, v: 1.5)
        let frontV = abs(runway.local(x: shackFront.x, y: shackFront.y).v)
        XCTAssertGreaterThan(frontV, doorLine)
        XCTAssertLessThan(frontV, doorLine + 6)
        // Its pad: concrete, on the runway's grade line.
        let map = StructureMap(structures)
        let pad = map.sample(x: shack.x, y: shack.y)
        XCTAssertEqual(pad.surface, .concrete)
        XCTAssertEqual(pad.structure.map { structures[$0].kind }, "pilot-shack")
        XCTAssertEqual(shack.elevation, runway.gradeHeight(u: runway.local(x: shack.x, y: shack.y).u), accuracy: 1e-6)
    }

    /// The barracks (models/barracks.py, built from the building kit): beside the control tower
    /// along the apron's back edge, its back in line with the tower's, its front and doors
    /// facing the runway, a few metres clear of the tower and well clear of the cargo yard,
    /// on a concrete pad on the grade line.
    func testBarracksBesideTheControlTower() throws {
        var p = Airstrip.Params()
        p.spacing = 300
        p.refineCount = 8
        let (structures, _) = SitePlanner.plan(context(), kinds: [Airstrip(params: p)], log: { _ in })
        let runway = structures.first { $0.kind == "airstrip" }!
        let apron = try XCTUnwrap(structures.first { $0.kind == "apron" })
        let tower = try XCTUnwrap(structures.first { $0.kind == "control-tower" })
        let barracks = try XCTUnwrap(structures.first { $0.kind == "barracks" })
        XCTAssertEqual(barracks.id, "barracks-1")
        XCTAssertEqual(barracks.properties["model"], "barracks")
        let model = try XCTUnwrap(try StructureModel(barracks))
        let towerModel = try XCTUnwrap(try StructureModel(tower))
        func corners(_ m: StructureModel) -> [SIMD2<Double>] {
            m.colliders.flatMap { [$0.lo, $0.hi, SIMD2($0.lo.x, $0.hi.y), SIMD2($0.hi.x, $0.lo.y)] }
        }
        // The tower's reach round its middle (its catwalk), in the apron's frame.
        let t = apron.local(x: tower.x, y: tower.y)
        let towerReach = corners(towerModel).map { max(abs($0.x), abs($0.y)) }.max()!
        let b = apron.local(x: barracks.x, y: barracks.y)
        var backMost = 0.0
        for c in corners(model) + model.mesh.vertices.map({ SIMD2(Double($0.position.x), Double($0.position.y)) }) {
            let w = barracks.world(u: c.x, v: c.y)
            let a = apron.local(x: w.x, y: w.y)
            XCTAssertLessThan(abs(a.u), apron.zones[0].halfLength - 2)
            XCTAssertLessThan(abs(a.v), apron.zones[0].halfWidth - 2)
            // Clear of the tower's catwalk by 3 m or more, and on the tower's -u side.
            XCTAssertGreaterThan(t.u - a.u, towerReach + 3, "barracks \(c) by the tower")
            backMost = max(backMost, abs(a.v))
            for c in structures where c.kind == "cargo" {
                let d = ((w.x - c.x) * (w.x - c.x) + (w.y - c.y) * (w.y - c.y)).squareRoot()
                XCTAssertGreaterThan(d, 8, "barracks \(c) by the cargo yard")
            }
        }
        // Beside it: on the same side of the apron, within 25 m along, its back in line with the tower's.
        XCTAssertGreaterThan(b.v * t.v, 0)
        XCTAssertLessThan(t.u - b.u, 25)
        XCTAssertEqual(backMost, abs(t.v) + towerReach, accuracy: 1.0)
        // Its front (+v: the doors) faces the runway.
        let front = barracks.world(u: 0, v: 5), back = barracks.world(u: 0, v: -5)
        XCTAssertLessThan(abs(runway.local(x: front.x, y: front.y).v), abs(runway.local(x: back.x, y: back.y).v))
        // Its pad: concrete, on the runway's grade line.
        let map = StructureMap(structures)
        let pad = map.sample(x: barracks.x, y: barracks.y)
        XCTAssertEqual(pad.surface, .concrete)
        XCTAssertEqual(pad.structure.map { structures[$0].kind }, "barracks")
        XCTAssertEqual(barracks.elevation, runway.gradeHeight(u: runway.local(x: barracks.x, y: barracks.y).u), accuracy: 1e-6)
    }

    /// The cargo yard: the container, crates and pallets on the apron's open half, level on
    /// its grade line, the top crate of the stack on the one below, clear of the buildings.
    func testCargoYardOnTheApron() throws {
        var p = Airstrip.Params()
        p.spacing = 300
        p.refineCount = 8
        let (structures, _) = SitePlanner.plan(context(), kinds: [Airstrip(params: p)], log: { _ in })
        let runway = structures.first { $0.kind == "airstrip" }!
        let apron = try XCTUnwrap(structures.first { $0.kind == "apron" })
        let cargo = structures.filter { $0.kind == "cargo" }
        XCTAssertEqual(cargo.count, Airstrip.cargoLayout.count)
        func piece(_ id: String) throws -> Structure { try XCTUnwrap(cargo.first { $0.properties["piece"] == id }) }
        let container = try piece("cargo-container")
        XCTAssertEqual(container.properties["model"], "shipping-container")
        let lower = try piece("cargo-crate-stack-1"), upper = try piece("cargo-crate-stack-2")
        XCTAssertEqual(upper.elevation, lower.elevation + 1.2, accuracy: 1e-9)
        for c in cargo {
            let a = apron.local(x: c.x, y: c.y)
            XCTAssertLessThan(abs(a.u), apron.zones[0].halfLength - 5)
            XCTAssertLessThan(abs(a.v), apron.zones[0].halfWidth - 5)
            XCTAssertTrue(c.zones.isEmpty)
            if c.id != upper.id {
                XCTAssertEqual(c.elevation, runway.gradeHeight(u: runway.local(x: c.x, y: c.y).u), accuracy: 1e-6)
            }
            for other in structures where ["hangar", "fuel-tank", "floodlight", "pilot-shack", "chocks", "extinguisher-cart"].contains(other.kind) {
                let d = ((other.x - c.x) * (other.x - c.x) + (other.y - c.y) * (other.y - c.y)).squareRoot()
                XCTAssertGreaterThan(d, 20, other.kind)
            }
        }
    }

    /// The wheel chocks and tow bar: left on the apron a few metres out from the hangar's
    /// door, where a plane last stood, clear of the tank, the pole and the pilot shack.
    func testChocksInFrontOfTheHangarDoor() throws {
        var p = Airstrip.Params()
        p.spacing = 300
        p.refineCount = 8
        let (structures, _) = SitePlanner.plan(context(), kinds: [Airstrip(params: p)], log: { _ in })
        let runway = structures.first { $0.kind == "airstrip" }!
        let apron = try XCTUnwrap(structures.first { $0.kind == "apron" })
        let shed = try XCTUnwrap(structures.first { $0.kind == "hangar" })
        let tank = try XCTUnwrap(structures.first { $0.kind == "fuel-tank" })
        let pole = try XCTUnwrap(structures.first { $0.kind == "floodlight" })
        let shack = try XCTUnwrap(structures.first { $0.kind == "pilot-shack" })
        let chocks = try XCTUnwrap(structures.first { $0.kind == "chocks" })
        XCTAssertEqual(chocks.id, "chocks-1")
        XCTAssertEqual(chocks.properties["model"], "chocks-towbar")
        let hangar = try XCTUnwrap(Hangar(shed))
        // Out in front of the door, within its width, a few metres from it.
        let h = shed.local(x: chocks.x, y: chocks.y)
        let out = h.v * hangar.doorSide - hangar.depth / 2
        XCTAssertGreaterThan(out, 3)
        XCTAssertLessThan(out, 15)
        XCTAssertLessThan(abs(h.u), hangar.span / 2 - 2)
        // On the apron, well clear of the tank, the pole and the pilot shack.
        let a = apron.local(x: chocks.x, y: chocks.y)
        XCTAssertLessThan(abs(a.u), apron.zones[0].halfLength - 3)
        XCTAssertLessThan(abs(a.v), apron.zones[0].halfWidth - 3)
        for other in [tank, pole, shack] {
            let d = ((other.x - chocks.x) * (other.x - chocks.x) + (other.y - chocks.y) * (other.y - chocks.y)).squareRoot()
            XCTAssertGreaterThan(d, 8, other.kind)
        }
        // Lying on the apron's grade line, tilted with it along the runway.
        let along = runway.local(x: chocks.x, y: chocks.y).u
        XCTAssertEqual(chocks.elevation, runway.gradeHeight(u: along), accuracy: 1e-6)
        XCTAssertEqual(chocks.heading, runway.heading, accuracy: 1e-9)
        XCTAssertEqual(chocks.slope, runway.slope, accuracy: 1e-12)
        // The concrete under them stays the apron's: they add no pad of their own.
        XCTAssertTrue(chocks.zones.isEmpty)
        let map = StructureMap(structures)
        XCTAssertEqual(map.sample(x: chocks.x, y: chocks.y).surface, .concrete)
    }

    /// The wheeled fire extinguisher cart: on the apron's concrete a few metres out from the
    /// floodlight pole, in front of it (under its lamps), turned a little off the pole's line.
    func testExtinguisherCartBesideTheFloodlight() throws {
        var p = Airstrip.Params()
        p.spacing = 300
        p.refineCount = 8
        let (structures, _) = SitePlanner.plan(context(), kinds: [Airstrip(params: p)], log: { _ in })
        let runway = structures.first { $0.kind == "airstrip" }!
        let apron = try XCTUnwrap(structures.first { $0.kind == "apron" })
        let pole = try XCTUnwrap(structures.first { $0.kind == "floodlight" })
        let cart = try XCTUnwrap(structures.first { $0.kind == "extinguisher-cart" })
        XCTAssertEqual(cart.id, "extinguisher-cart-1")
        XCTAssertEqual(cart.properties["model"], "extinguisher-cart")
        XCTAssertEqual(cart.properties["condition"], apron.properties["condition"])
        // 2–3.5 m from the pole, in front of it (its lamps face +v), off its footing.
        let d = ((pole.x - cart.x) * (pole.x - cart.x) + (pole.y - cart.y) * (pole.y - cart.y)).squareRoot()
        XCTAssertGreaterThan(d, 2)
        XCTAssertLessThan(d, 3.5)
        let l = pole.local(x: cart.x, y: cart.y)
        XCTAssertGreaterThan(l.v, 1.5)
        // On the apron's slab, clear of its edges.
        let a = apron.local(x: cart.x, y: cart.y)
        XCTAssertLessThan(abs(a.u), apron.zones[0].halfLength - 1)
        XCTAssertLessThan(abs(a.v), apron.zones[0].halfWidth - 1)
        // Turned a little off the pole's heading, not square to it.
        var turn = abs(cart.heading - pole.heading).truncatingRemainder(dividingBy: 360)
        turn = min(turn, 360 - turn)
        XCTAssertGreaterThan(turn, 10)
        XCTAssertLessThan(turn, 45)
        // Standing level on the apron's grade line; no pad of its own.
        XCTAssertEqual(cart.elevation, runway.gradeHeight(u: runway.local(x: cart.x, y: cart.y).u), accuracy: 1e-6)
        XCTAssertEqual(cart.slope, 0)
        XCTAssertTrue(cart.zones.isEmpty)
        XCTAssertEqual(StructureMap(structures).sample(x: cart.x, y: cart.y).surface, .concrete)
        // nil model: no cart.
        p.extinguisherCartModel = nil
        let none = SitePlanner.plan(context(), kinds: [Airstrip(params: p)], log: { _ in }).structures
        XCTAssertNil(none.first { $0.kind == "extinguisher-cart" })
    }

    func testRunwayRunsCloseToTheTradeWind() {
        var p = Airstrip.Params()
        p.spacing = 300
        p.refineCount = 8
        let s = SitePlanner.plan(context(), kinds: [Airstrip(params: p)], log: { _ in }).structures[0]
        // Trades from 045°: the runway should lie within 30° of the 045°–225° line.
        var delta = abs(s.heading - 45).truncatingRemainder(dividingBy: 180)
        delta = min(delta, 180 - delta)
        XCTAssertLessThan(delta, 30)
    }

    func testManifestRoundTrips() throws {
        let s = Structure(id: "airstrip-1", kind: "airstrip", x: 100, y: 200, heading: 50, elevation: 12, slope: 0.01,
                          zones: [StructureZone(name: "runway", halfLength: 750, halfWidth: 15, surface: .paved,
                                                plants: .none, graded: true)],
                          embankment: 20, properties: ["designators": "05/23"])
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("structures-\(UUID()).json")
        try StructureManifest(structures: [s]).write(to: url)
        XCTAssertEqual(try StructureManifest.read(from: url).structures, [s])
        // local and world invert each other.
        let p = s.world(u: 123, v: -45)
        let back = s.local(x: p.x, y: p.y)
        XCTAssertEqual(back.u, 123, accuracy: 1e-9)
        XCTAssertEqual(back.v, -45, accuracy: 1e-9)
    }

    /// A shallow cut's 1:3 slope is narrower than a 10 m cell; graded naively, a diagonal strip
    /// edge aliases into a sawtooth of cells at grade next to cells at natural height. The
    /// slope must ease out over a few cells instead, so the edge reads as a smooth bank.
    func testShallowCutEdgeHasNoStairSteps() {
        var g = Grid(width: 400, height: 400, cellSize: 10)
        for k in 0..<g.count { g.values[k] = 20 }
        var s = Structure(id: "airstrip-1", kind: "airstrip", x: 2000, y: 2000, heading: 33, elevation: 18.5, slope: 0,
                          zones: [StructureZone(name: "strip", halfLength: 810, halfWidth: 45, surface: .mownGrass,
                                                plants: .grassOnly, graded: true)])
        Grading.apply(&s, to: &g, seaLevel: 0)
        var worst = 0.0
        for j in 1..<(g.height - 1) {
            for i in 1..<(g.width - 1) {
                let lap = 4 * Double(g[i, j]) - Double(g[i - 1, j]) - Double(g[i + 1, j]) - Double(g[i, j - 1]) - Double(g[i, j + 1])
                worst = max(worst, abs(lap))
            }
        }
        // A 1.5 m bank spread over ≥ 2.5 cells bends by ~0.6 m per cell along an edge and about
        // twice that at the strip's corners, where two banks meet; a one-cell sawtooth bends by ~3.4 m.
        XCTAssertLessThan(worst, 1.5)
        XCTAssertEqual(Double(g[200, 200]), 18.5, accuracy: 1e-4)
        XCTAssertEqual(Double(g[5, 5]), 20, accuracy: 1e-4)
        // ...and the bank still meets the natural ground close by: a 1.5 m cut is back to
        // natural within a few tens of metres, not easing on for a hundred.
        XCTAssertLessThanOrEqual(s.embankment, 50)
        var shallow = s
        shallow.elevation = 19.6
        shallow.embankment = 0
        for k in 0..<g.count { g.values[k] = 20 }
        Grading.apply(&shallow, to: &g, seaLevel: 0)
        XCTAssertLessThanOrEqual(shallow.embankment, 50)
    }

    func testSoftMinIsContinuous() {
        var last = Grading.softMin(0, 5, knee: 1.5)
        for k in 1...1000 {
            let a = Double(k) * 0.01
            let v = Grading.softMin(a, 5, knee: 1.5)
            XCTAssertLessThan(abs(v - last), 0.011)
            XCTAssertLessThanOrEqual(v, 5 + 1e-12)
            last = v
        }
    }
}
