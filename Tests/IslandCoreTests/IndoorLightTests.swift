import XCTest
import simd
@testable import IslandCore

/// The light baked inside buildings (IndoorLight) and the eye's adaptation to it.
final class IndoorLightTests: XCTestCase {
    /// A closed room 6 × 6 × 3 m inside, 0.25 m walls, slab and roof, a door 1 m wide in
    /// its −u wall.
    static let room: BuildingMesh = {
        var m = BuildingMesh()
        let t = 0.25, h = 3.0
        ZFightTests.addBox(&m, lo: SIMD3(-3 - t, -3 - t, -t), hi: SIMD3(3 + t, 3 + t, 0))            // floor
        ZFightTests.addBox(&m, lo: SIMD3(-3 - t, -3 - t, h), hi: SIMD3(3 + t, 3 + t, h + t))        // roof
        ZFightTests.addBox(&m, lo: SIMD3(3, -3, 0), hi: SIMD3(3 + t, 3, h))                         // +u wall
        ZFightTests.addBox(&m, lo: SIMD3(-3 - t, -3 - t, 0), hi: SIMD3(3 + t, -3, h))               // −v wall
        ZFightTests.addBox(&m, lo: SIMD3(-3 - t, 3, 0), hi: SIMD3(3 + t, 3 + t, h))                 // +v wall
        ZFightTests.addBox(&m, lo: SIMD3(-3 - t, -3, 0), hi: SIMD3(-3, -0.5, h))                   // −u wall, door
        ZFightTests.addBox(&m, lo: SIMD3(-3 - t, 0.5, 0), hi: SIMD3(-3, 3, h))
        ZFightTests.addBox(&m, lo: SIMD3(-3 - t, -0.5, 2.1), hi: SIMD3(-3, 0.5, h))
        return m
    }()

    static let roomLight = IndoorLight(mesh: room)!
    /// The room with a bulb hanging 0.5 m under its ceiling near the back.
    static let litRoom = IndoorLight(mesh: room, lamps: [IndoorLight.Lamp(position: SIMD3(1.5, 0, 2.5), direction: SIMD3(0, 0, -1),
                                                                         cosInner: cos(1.0), cosOuter: cos(1.5))])!

    /// The lamp lights the floor under it most, the far floor less, the walls by bounce
    /// and straight; nothing outside the walls; the daylight share is the same as without.
    func testALampLightsItsRoom() {
        let l = Self.litRoom
        let up = SIMD3<Float>(0, 0, 1)
        let under = l.surfaceLamp(at: SIMD3(1.5, 0, 0), normal: up)
        let far = l.surfaceLamp(at: SIMD3(-2.4, 2.4, 0), normal: up)
        // Read 0.35 m off the floor: intensity / r² from 2.15 m, and a little bounced.
        let straight: Float = 1 / (2.15 * 2.15)
        XCTAssertGreaterThan(under, 0.95 * straight)
        XCTAssertLessThan(under, 1.5 * straight)
        XCTAssertGreaterThan(far, 0.005)
        XCTAssertLessThan(far, under / 3)
        // The ceiling over it: no straight light (it points down), only bounced.
        let ceiling = l.surfaceLamp(at: SIMD3(-1, 0, 3), normal: SIMD3(0, 0, -1))
        XCTAssertGreaterThan(ceiling, 0.001)
        XCTAssertLessThan(ceiling, far)
        // Outside the +u wall: dark.
        XCTAssertLessThan(l.surfaceLamp(at: SIMD3(3.25, 0, 1.5), normal: SIMD3(1, 0, 0)), 0.002)
        XCTAssertEqual(l.surface(at: SIMD3(0, 0, 0), normal: up), Self.roomLight.surface(at: SIMD3(0, 0, 0), normal: up),
                       accuracy: 1e-5)
        XCTAssertEqual(Self.roomLight.surfaceLamp(at: SIMD3(1.5, 0, 0), normal: up), 0)
    }

    /// Two closed rooms either side of a thin partition, a lamp in one: none of its light shows
    /// in the other, not even in the ceiling's, floor's and end walls' last few centimetres by the
    /// partition, where the nearest probes stand in the lit room.
    func testNoLightLeaksRoundAThinWall() throws {
        // The partition anywhere between the probes.
        for shift in stride(from: 0.0, to: 0.36, by: 0.06) {
            var m = BuildingMesh()
            let t = 0.25, h = 3.0, a = shift - 0.08, b = shift + 0.08
            ZFightTests.addBox(&m, lo: SIMD3(-3 - t, -3 - t, -t), hi: SIMD3(3 + t, 3 + t, 0))
            ZFightTests.addBox(&m, lo: SIMD3(-3 - t, -3 - t, h), hi: SIMD3(3 + t, 3 + t, h + t))
            ZFightTests.addBox(&m, lo: SIMD3(-3 - t, -3, 0), hi: SIMD3(-3, 3, h))
            ZFightTests.addBox(&m, lo: SIMD3(3, -3, 0), hi: SIMD3(3 + t, 3, h))
            ZFightTests.addBox(&m, lo: SIMD3(-3 - t, -3 - t, 0), hi: SIMD3(3 + t, -3, h))
            ZFightTests.addBox(&m, lo: SIMD3(-3 - t, 3, 0), hi: SIMD3(3 + t, 3 + t, h))
            ZFightTests.addBox(&m, lo: SIMD3(a, -3, 0), hi: SIMD3(b, 3, h))
            let l = try XCTUnwrap(IndoorLight(mesh: m, lamps: [.init(position: SIMD3(1.5, 0, 2.5), direction: SIMD3(0, 0, -1),
                                                                    cosInner: cos(1.0), cosOuter: cos(1.5))]))
            for off in [-0.002, 0.01, 0.05, 0.1, 0.2, 0.3] {
                let u = Float(a - off), v = Float(b + off)
                for (p, n) in [(SIMD3<Float>(u, 0.4, 3), SIMD3<Float>(0, 0, -1)), (SIMD3(u, 0.4, 0), SIMD3(0, 0, 1)),
                               (SIMD3(u, 3, 1.5), SIMD3(0, -1, 0)), (SIMD3(u, -3, 1.5), SIMD3(0, 1, 0))] {
                    XCTAssertLessThan(l.surfaceLamp(at: p, normal: n), 1e-3, "partition at \(shift), \(off) m off it, facing \(n)")
                    // The lit side stays lit to within 5 mm of it (nearer than a probe standing on
                    // its very face, there may be none that sees the point).
                    let lit = l.surfaceLamp(at: SIMD3(Swift.max(v, Float(b) + 0.005), p.y, p.z), normal: n)
                    XCTAssertGreaterThan(lit, 0.4 * l.surfaceLamp(at: SIMD3(v + 0.5, p.y, p.z), normal: n))
                }
            }
        }
    }

    /// A cupboard standing 1 cm off the outside wall: its back is dark, though a step off it is
    /// out through the wall.
    func testNoDaylightInACrevice() throws {
        var m = Self.room
        ZFightTests.addBox(&m, lo: SIMD3(1, 2, 0), hi: SIMD3(2, 2.99, 2))
        let l = try XCTUnwrap(IndoorLight(mesh: m))
        for z in stride(from: Float(0.3), through: 1.8, by: 0.3) {
            XCTAssertLessThan(l.surface(at: SIMD3(1.5, 2.99, z), normal: SIMD3(0, 1, 0)), 0.4, "z \(z)")
        }
    }

    /// The tower's dead second-floor room beside the lit one: no bright band along the partition.
    func testNoBandAlongTheTowersPartition() throws {
        let model = try StructureModel.named("control-tower")
        let l = try XCTUnwrap(IndoorLight(mesh: model.meshWithoutDoors, lamps: model.lamps.map(IndoorLight.Lamp.init)))
        for v in stride(from: Float(-3), through: 3, by: 0.5) {
            let by = l.surfaceLamp(at: SIMD3(-1.32, v, 8.9), normal: SIMD3(0, 0, -1))
            let away = l.surfaceLamp(at: SIMD3(-1.9, v, 8.9), normal: SIMD3(0, 0, -1))
            XCTAssertLessThan(by, 2 * away + 0.002, "ceiling at v \(v)")
        }
    }

    func testARoomIsDarkerAwayFromItsDoor() {
        let l = Self.roomLight
        let up = SIMD3<Float>(0, 0, 1)
        let byDoor = l.surface(at: SIMD3(-2.4, 0, 0), normal: up)
        let middle = l.surface(at: SIMD3(0, 0, 0), normal: up)
        let back = l.surface(at: SIMD3(2.4, 2.4, 0), normal: up)
        let outside = l.surface(at: SIMD3(-5, 0, 0), normal: up)
        XCTAssertGreaterThan(outside, 0.85)
        XCTAssertGreaterThan(byDoor, middle)
        XCTAssertGreaterThan(middle, back)
        XCTAssertLessThan(back, 0.25)
        XCTAssertGreaterThan(back, 0.02, "bounced light reaches the back")
        // The back wall faces the door: brighter than the side walls beside it.
        let backWall = l.surface(at: SIMD3(3, 0, 1.2), normal: SIMD3(-1, 0, 0))
        let sideWall = l.surface(at: SIMD3(2.4, 3, 1.2), normal: SIMD3(0, -1, 0))
        XCTAssertGreaterThan(backWall, sideWall)
    }

    /// The walls' outsides keep the open air's light: the probes read off them lie outside.
    func testTheOutsideStaysLit() {
        let l = Self.roomLight
        for (p, n) in [(SIMD3<Float>(3.25, 0, 1.5), SIMD3<Float>(1, 0, 0)), (SIMD3(0, -3.25, 1.5), SIMD3(0, -1, 0)),
                       (SIMD3(0, 0, 3.25), SIMD3(0, 0, 1))] {
            XCTAssertGreaterThan(l.surface(at: p, normal: n), 0.85, "\(p)")
        }
        // Inside the same walls: dark.
        XCTAssertLessThan(l.surface(at: SIMD3(3, 0, 1.5), normal: SIMD3(-1, 0, 0)), 0.4)
        XCTAssertLessThan(l.surface(at: SIMD3(0, 0, 3), normal: SIMD3(0, 0, -1)), 0.3)
    }

    func testCellsInWallsAreFound() {
        let l = Self.roomLight
        let g = (SIMD3<Float>(3.125, 0, 1.5) - l.origin) / l.cell
        let c = Int(g.x) + Int(l.size.x) * (Int(g.y) + Int(l.size.y) * Int(g.z))
        // The wall is thinner than a cell: a cell centred in it or not, none in the open.
        let inside = l.insideCells.filter { $0 }.count
        XCTAssertGreaterThan(inside, 0)
        XCTAssertLessThan(inside, l.cellCount / 4)
        XCTAssertTrue(c < l.cellCount)
    }

    /// The control tower: its rooms dim, the glass cab brighter, its walls' outsides lit, and
    /// the eye opens up inside and not out.
    func testTheControlTower() throws {
        let model = try StructureModel.named("control-tower")
        XCTAssertTrue(IndoorLight.wanted(model))
        XCTAssertEqual(model.lamps.count, 7, "the working bulbs")
        for lamp in model.lamps { XCTAssertLessThan(lamp.direction.z, -0.99, "\(lamp.name) hangs pointing down") }
        let start = Date()
        // As the game bakes it: the doorways open (its doors swing).
        let l = try XCTUnwrap(IndoorLight(mesh: model.meshWithoutDoors, lamps: model.lamps.map(IndoorLight.Lamp.init)))
        print("control tower: \(l.cellCount) probes, \(l.cell) m, in \(Date().timeIntervalSince(start)) s")
        let up = SIMD3<Float>(0, 0, 1)
        let ground = l.surface(at: SIMD3(-1.5, 0, 0.15), normal: up)
        let first = l.surface(at: SIMD3(-1.5, 0, 3.15), normal: up)
        let cab = l.surface(at: SIMD3(-1.5, 0, 9.15), normal: up)
        print("floors: ground \(ground), first \(first), cab \(cab)")
        XCTAssertLessThan(ground, 0.4)
        XCTAssertLessThan(first, 0.4)
        XCTAssertGreaterThan(cab, first)
        XCTAssertGreaterThan(ground, 0.03)
        // The office's bulb lights the floor under it, the dead back room's floor far less.
        let office = l.surfaceLamp(at: SIMD3(-1.4, 1.6, 0.15), normal: up)
        let back = l.surfaceLamp(at: SIMD3(-1.4, -2.0, 0.15), normal: up)
        print("lamp light: office \(office), back room \(back)")
        XCTAssertGreaterThan(office, 0.1)
        XCTAssertLessThan(back, office / 4)
        // Out of the front door, a pool of it on the apron, fading away from the door.
        let step = l.surfaceLamp(at: SIMD3(-1.6, 5.0, 0), normal: up)
        let away = l.surfaceLamp(at: SIMD3(-1.6, 6.5, 0), normal: up)
        print("spill: by the door \(step), 2.5 m out \(away)")
        XCTAssertGreaterThan(step, 0.01)
        XCTAssertLessThan(away, step)
        // The outside of a windowless stretch of wall, none.
        XCTAssertLessThan(l.surfaceLamp(at: SIMD3(-4, 0.25, 1.5), normal: SIMD3(-1, 0, 0)), 0.01)
        for n in [SIMD3<Float>(1, 0, 0), SIMD3(-1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, -1, 0)] {
            XCTAssertGreaterThan(l.surface(at: n * 4 + SIMD3(0, 0, 5), normal: n), 0.7, "outside facing \(n)")
        }
        let inside = l.eye(at: SIMD3(-1.5, 0, 4.7), looking: SIMD3(1, 0, 0))
        let outside = l.eye(at: SIMD3(-7, 0, 1.6), looking: SIMD3(1, 0, 0))
        XCTAssertGreaterThan(EyeAdaptation.target(light: Double(inside)), 1.8)
        XCTAssertLessThan(EyeAdaptation.target(light: Double(outside)), 1.1)
    }

    /// Placed in the world: the structure's frame turned and moved.
    func testPlacedInTheWorld() {
        let s = Structure(id: "room", kind: "building", x: 1000, y: 2000, heading: 90, elevation: 30, slope: 0, zones: [])
        var placed = IndoorLights()
        placed.placed = [.init(light: Self.roomLight, x: 1000, y: 2000, elevation: 30, axis: s.axis)]
        // Heading 90°: +u is east (+x), +v south (−y).
        let up = SIMD3<Double>(0, 0, 1)
        XCTAssertEqual(placed.surface(at: SIMD3(1002.4, 2002.4, 30), normal: up),
                       Double(Self.roomLight.surface(at: SIMD3(2.4, -2.4, 0), normal: SIMD3(0, 0, 1))), accuracy: 1e-5)
        XCTAssertEqual(placed.surface(at: SIMD3(900, 2000, 30), normal: up), 1)
        XCTAssertGreaterThan(placed.eye(at: SIMD3(1000, 2000, 31.6), looking: SIMD3(0, 1, 0)), 0)
        XCTAssertEqual(placed.eye(at: SIMD3(1000, 1900, 31.6), looking: SIMD3(0, 1, 0)), 1)
    }

    func testEyesAdaptSlowlyToTheDarkAndQuicklyToTheLight() {
        var eye = EyeAdaptation()
        XCTAssertEqual(eye.gain, 1)
        var t = 0.0
        while eye.gain < 0.9 * EyeAdaptation.target(light: 0.1) { eye.update(light: 0.1, dt: 1.0 / 60); t += 1.0 / 60 }
        let intoDark = t
        t = 0
        while eye.gain > 1.1 { eye.update(light: 1, dt: 1.0 / 60); t += 1.0 / 60 }
        XCTAssertGreaterThan(intoDark, 2 * t)
        XCTAssertLessThan(intoDark, 4)
        eye.settle(light: 0.001)
        XCTAssertEqual(eye.gain, EyeAdaptation.maxGain)
        eye.settle(light: 1)
        XCTAssertEqual(eye.gain, 1)
    }
}
