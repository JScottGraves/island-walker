import XCTest
import simd
@testable import IslandCore

/// Which rooms of a building a view can see (RoomPlan): through its portals, from inside and out.
final class RoomPlanTests: XCTestCase {
    typealias Box = RoomPlan.Box

    /// Three rooms in a row along u, 4 m each: a door from a to b and from b to c (off to one
    /// side, v 1.3…1.9), a window from a out through its v = −2 wall.
    static func row() -> RoomPlan {
        RoomPlan(rooms: [("a", [Box(SIMD3(0, -2, 0), SIMD3(4, 2, 3))]), ("b", [Box(SIMD3(4.2, -2, 0), SIMD3(8, 2, 3))]),
                         ("c", [Box(SIMD3(8.2, -2, 0), SIMD3(12, 2, 3))])],
                 portals: [("ab", Box(SIMD3(4, -0.5, 0), SIMD3(4.2, 0.5, 2))), ("bc", Box(SIMD3(8, 1.3, 0), SIMD3(8.2, 1.9, 2))),
                           ("window", Box(SIMD3(1, -2.2, 1), SIMD3(2, -2, 2)))])
    }

    /// A view from `eye` towards `at`, 60° high and 16:9, as the renderer's: local → clip.
    static func clip(_ eye: SIMD3<Double>, at: SIMD3<Double>) -> simd_double4x4 {
        let f = simd_normalize(at - eye)
        let s = simd_normalize(simd_cross(f, SIMD3(0, 0, 1))), up = simd_cross(s, f)
        let y = 1 / tan(Double.pi / 6), x = y * 9 / 16
        let rows = [SIMD4(s * x, -simd_dot(s * x, eye)), SIMD4(up * y, -simd_dot(up * y, eye)),
                    SIMD4(f, -simd_dot(f, eye) - 0.3), SIMD4(f, -simd_dot(f, eye))]
        return simd_double4x4(rows: rows)
    }

    static func see(_ plan: RoomPlan, _ eye: SIMD3<Double>, _ at: SIMD3<Double>) -> RoomPlan.View {
        plan.view(from: eye, clip: clip(eye, at: at))
    }

    static func names(_ plan: RoomPlan, _ v: RoomPlan.View) -> Set<String> {
        Set(plan.rooms.indices.filter { v.cells & RoomPlan.bit($0) != 0 }.map { plan.rooms[$0].name }
            + (v.cells & RoomPlan.outside != 0 ? ["outside"] : []))
    }

    func testPortalsJoinTheRoomsEitherSide() {
        let plan = Self.row()
        XCTAssertEqual(plan.problems, [])
        XCTAssertEqual(plan.portals.map { [$0.low, $0.high] }, [[0, 1], [1, 2], [nil, 0]])
    }

    func testAPortalJoiningNothingIsAProblem() {
        let plan = RoomPlan(rooms: [("a", [Box(SIMD3(0, 0, 0), SIMD3(4, 4, 3))])],
                            portals: [("lost", Box(SIMD3(9, 1, 0), SIMD3(9.2, 2, 2)))])
        XCTAssertEqual(plan.problems.count, 1)
    }

    func testSeesOnlyThroughPortalsInView() {
        let plan = Self.row()
        // Towards the door into b: b, but not c (its door is out of line) nor the window behind.
        XCTAssertEqual(Self.names(plan, Self.see(plan, SIMD3(0.5, 0, 1.6), SIMD3(4, 0, 1.6))), ["a", "b"])
        // Away from every opening: only the room itself.
        let blind = Self.see(plan, SIMD3(3, 0, 1.6), SIMD3(0, 0.8, 1.6))
        XCTAssertEqual(Self.names(plan, blind), ["a"])
        XCTAssertNil(blind.outdoors)
        // At the window: outdoors, only in the window's part of the picture.
        let out = Self.see(plan, SIMD3(1.5, 1, 1.5), SIMD3(1.5, -2, 1.5))
        XCTAssertEqual(Self.names(plan, out), ["a", "outside"])
        let r = out.outdoors!
        XCTAssertGreaterThan(r.lo.x, -0.4)
        XCTAssertLessThan(r.hi.x, 0.4)
        XCTAssertLessThan(r.lo.x, -0.1)
        // Lined up through both doors: all three.
        XCTAssertEqual(Self.names(plan, Self.see(plan, SIMD3(2.5, -0.9, 1.2), SIMD3(8.1, 1.5, 1.2))), ["a", "b", "c"])
    }

    func testFromOutsideSeesInThroughTheWindow() {
        let plan = Self.row()
        XCTAssertEqual(Self.names(plan, Self.see(plan, SIMD3(1.5, -8, 1.6), SIMD3(1.5, 0, 1.6))), ["outside", "a"])
        // From the far side its window faces away: nothing inside.
        let behind = Self.see(plan, SIMD3(1.5, 9, 1.6), SIMD3(1.5, 0, 1.6))
        XCTAssertEqual(Self.names(plan, behind), ["outside"])
        XCTAssertEqual(behind.outdoors, .full)
        // A kilometre off the window is under a pixel or two.
        let far = SIMD3(1.5, -1000, 1.6)
        XCTAssertEqual(plan.view(from: far, clip: Self.clip(far, at: .zero), smallest: SIMD2(2 * 2 / 2560, 2 * 2 / 1440)).cells,
                       RoomPlan.outside)
    }

    func testInADoorwayBothRoomsAreSeen() {
        let plan = Self.row()
        XCTAssertTrue(Self.names(plan, Self.see(plan, SIMD3(4.1, 0, 1.6), SIMD3(9, 0, 1.6))).isSuperset(of: ["a", "b"]))
        // Close to a wall the near plane reaches through it: the room behind it is drawn too.
        XCTAssertTrue(Self.names(plan, Self.see(plan, SIMD3(3.8, 1.5, 1.6), SIMD3(9, 1.5, 1.6))).contains("b"))
    }

    func testTrianglesBelongToTheRoomsTheyTouch() {
        let plan = Self.row()
        func mask(_ p: [SIMD3<Double>]) -> UInt64 { plan.cells(touching: Box(around: p)) }
        XCTAssertEqual(mask([SIMD3(1, 0, 0), SIMD3(2, 0, 0), SIMD3(1, 1, 0)]), RoomPlan.bit(0))
        XCTAssertEqual(mask([SIMD3(-3, 0, 0), SIMD3(-2, 0, 0), SIMD3(-3, 1, 0)]), RoomPlan.outside)
        // A floor across the wall between two rooms, and the wall's own part between them.
        XCTAssertEqual(mask([SIMD3(1, 0, 0), SIMD3(6, 0, 0), SIMD3(1, 1, 0)]), RoomPlan.bit(0) | RoomPlan.bit(1) | RoomPlan.outside)
    }

    func testRoomsAndPortalsAreReadAndNeverDrawn() throws {
        for name in ["control-tower", "shipwreck"] + KitBuildings.names {
            let model = try StructureModel.named(name)
            let plan = try XCTUnwrap(model.plan, name)
            XCTAssertEqual(plan.problems, [], name)
            XCTAssertFalse(model.parts.contains { $0.name.hasPrefix("ROOM_") || $0.name.hasPrefix("PORTAL_") }, name)
        }
        XCTAssertEqual(Set(try StructureModel.named("control-tower").plan!.rooms.map(\.name)),
                       ["office", "back", "stairwell", "radio", "west", "east", "cab"])
        XCTAssertEqual(try StructureModel.named("pilot-shack").plan?.rooms.map(\.name), ["shack"])
        XCTAssertEqual(Set(try StructureModel.named("barracks").plan!.rooms.map(\.name)), ["dorm", "nco"])
    }

    /// Nothing that can be seen is culled: rays through the picture from eyes all over each
    /// building, inside and round it (its doors away, every doorway open), hit first only
    /// triangles of cells the view draws, and leave the building only through the part of the
    /// picture it says shows outdoors.
    func testNothingSeenIsCulledInTheRealBuildings() throws {
        for name in ["control-tower", "shipwreck"] + KitBuildings.names {
            let model = try StructureModel.named(name)
            let plan = try XCTUnwrap(model.plan)
            let mesh = model.meshWithoutDoors
            var tris: [Triangles.Triangle] = [], cells: [UInt64] = []
            for t in stride(from: 0, to: mesh.indices.count - 2, by: 3) {
                let v = (0..<3).map { mesh.vertices[Int(mesh.indices[t + $0])] }
                tris.append(.init(v[0].position, v[1].position, v[2].position, normal: v[0].normal))
                cells.append(plan.cells(touching: Box(around: v.map { SIMD3<Double>($0.position) })))
            }
            let scene = Triangles(tris)
            var rng = SeededRandom(seed: 7)
            var stack = [Int32](repeating: 0, count: 128)
            var wrong: [String: Int] = [:], rays = 0, culled = 0, views = 0
            // Eyes: in each room, over the whole of it but close to its walls (the wreck's box
            // reaches 0.2 m into them, and the near plane mustn't into the sealed hull behind);
            // and round the building.
            // The kit buildings' rooms (the shack's, the barracks') are a box to the ring beam and
            // strips stepping up under the roof's slopes, each too shallow to keep the near plane
            // off its walls on its own: their eyes are kept off the whole room's walls instead.
            let stepped = KitBuildings.names.contains(name)
            let clear = name == "shipwreck" ? 0.7 : stepped ? 0.5 : 0.4
            var eyes: [(String, SIMD3<Double>)] = []
            for room in plan.rooms {
                if stepped {
                    let all = room.boxes.dropFirst().reduce(room.boxes[0]) { $0.union($1) }
                    while eyes.count < 12 {
                        let eye = SIMD3((0..<3).map { rng.next(all.lo[$0] + clear, all.hi[$0] - clear) })
                        if room.boxes.contains(where: { $0.contains(eye) && eye.z < $0.hi.z - clear }) {
                            eyes.append((room.name, eye))
                        }
                    }
                    continue
                }
                for box in room.boxes {
                    let lo = box.lo + clear, hi = box.hi - clear
                    for _ in 0..<12 { eyes.append((room.name, SIMD3((0..<3).map { rng.next(lo[$0], hi[$0]) }))) }
                }
            }
            let inRooms = eyes.count
            // (ISLAND_ROOM_SAMPLES=20: that many times the eyes, to look harder.)
            let times = ProcessInfo.processInfo.environment["ISLAND_ROOM_SAMPLES"].flatMap(Int.init) ?? 1
            while eyes.count < (plan.rooms.count * 12 + 24) * times {
                if eyes.count % 3 > 0, times > 1 {
                    let room = plan.rooms[eyes.count % plan.rooms.count], box = room.boxes[0]
                    eyes.append((room.name, SIMD3((0..<3).map { rng.next(box.lo[$0] + clear, box.hi[$0] - clear) })))
                    continue
                }
                let a = rng.next(0, 2 * .pi), r = rng.next(6, 40)
                let eye = SIMD3(cos(a) * r, sin(a) * r, rng.next(1, 14))
                // Not inside the wreck's sealed hull and deckhouse: over its deck or clear of its sides.
                if name == "shipwreck", abs(eye.x) < 18, abs(eye.y) < 5, eye.z < (eye.x < -6 ? 10 : 4.8) { continue }
                eyes.append(("outside", eye))
            }
            for (from, eye) in eyes {
                let yaw = rng.next(0, 2 * .pi), pitch = rng.next(-0.7, 0.7)
                var f = SIMD3(cos(yaw) * cos(pitch), sin(yaw) * cos(pitch), sin(pitch))
                if from == "outside" { f = simd_normalize(SIMD3(rng.next(-3, 3), rng.next(-3, 3), rng.next(1, 9)) - eye) }
                let clip = Self.clip(eye, at: eye + f)
                let view = plan.view(from: eye, clip: clip)
                views += 1
                if view.cells != ~0, plan.rooms.indices.contains(where: { view.cells & RoomPlan.bit($0) == 0 }) { culled += 1 }
                let s = simd_normalize(simd_cross(f, SIMD3(0, 0, 1))), up = simd_cross(s, f)
                for _ in 0..<150 {
                    let x = rng.next(-1, 1), y = rng.next(-1, 1), t = tan(Double.pi / 6)
                    let d = simd_normalize(f + s * (x * t * 16 / 9) + up * (y * t))
                    // From the near plane on, as drawn.
                    let near = 0.3 / simd_dot(d, f)
                    let p = SIMD3<Float>(eye + d * near)
                    rays += 1
                    if let hit = scene.nearest(p, SIMD3<Float>(d), &stack) {
                        if cells[hit.index] & view.cells == 0 {
                            wrong["\(from): hit in \(String(cells[hit.index], radix: 2)) at \(p + SIMD3<Float>(d) * hit.t), drawn \(String(view.cells, radix: 2))", default: 0] += 1
                        }
                    } else if !(view.outdoors.map { $0.lo.x <= x && x <= $0.hi.x && $0.lo.y <= y && y <= $0.hi.y } ?? false) {
                        wrong["\(from): sees out from \(eye) towards \(d)", default: 0] += 1
                    }
                }
            }
            XCTAssertEqual(wrong.values.reduce(0, +), 0, "\(name): of \(rays) rays; \(wrong.keys.sorted().prefix(12).joined(separator: "\n"))")
            print("\(name): \(culled) of \(views) views leave a room out")
            // (One room is drawn from inside it whatever: the shack culls only seen from outside,
            // and its one room has the door and windows on three sides: from round it the room is
            // nearly always in view through one, and it's left out only now and then, from
            // behind the blank side. The barracks' two rooms each have windows on three sides:
            // from round it both are nearly always in view, and it leaves one out only from
            // inside.)
            // (How much a building can cull is down to its windows: a new kit building, until
            // it's judged, is only checked for culling nothing it shows.)
            guard let share = ["barracks": 5, "pilot-shack": 16, "control-tower": 3, "shipwreck": 3][name] else { continue }
            XCTAssertGreaterThan(culled, (plan.rooms.count > 1 ? views : views - inRooms) / share, "\(name) hardly culls")
        }
    }
}

/// A small fixed generator, so the sampled views are the same every run.
struct SeededRandom {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next(_ lo: Double, _ hi: Double) -> Double {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return lo + (hi - lo) * Double(state >> 33) / Double(1 << 31)
    }
}
