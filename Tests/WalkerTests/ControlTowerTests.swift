import XCTest
import simd
import IslandCore
@testable import Walker

/// The airfield's control tower (models/control_tower.py) as the game builds its colliders:
/// in at the front door, up the stairwell's three flights floor by floor to the cab, and out
/// onto the catwalk; never falling through a floor, never out of a window.
final class ControlTowerTests: XCTestCase {
    /// Stood at the origin turned so the world's x and y are Blender's (heading 90°: +u east).
    static let structure = Structure(id: "control-tower", kind: "control-tower", x: 0, y: 0, heading: 90,
                                     elevation: 0, slope: 0, zones: [], properties: ["model": "control-tower"])

    static func world() throws -> WalkerWorld {
        let model = try StructureModel.named("control-tower")
        let found = WalkerWorld.colliders(of: model, at: structure)
        return WalkerWorld(terrain: { _, _ in 0 }, boxes: found.boxes, ramps: found.ramps)
    }

    func testItsCollidersAreFloorsWallsAndRamps() throws {
        let model = try StructureModel.named("control-tower")
        let ramps = model.boxes.filter { $0.kind == .ramp }
        XCTAssertEqual(ramps.count, 3)
        for r in ramps {
            // 3 m over 4.76 m: rise 0.63 a metre, along the tower's axis (Blender's y).
            XCTAssertEqual(abs(r.rise.y), 3 / 4.76, accuracy: 0.01)
            XCTAssertEqual(r.rise.x, 0)
            XCTAssertEqual(r.top - r.bottom, 3, accuracy: 0.01)
        }
        XCTAssertGreaterThan(model.boxes.filter { $0.kind == .floor }.count, 8)
        XCTAssertGreaterThan(model.boxes.filter { $0.kind == .wall }.count, 20)
        // Floors keep their boxes: none raised to the roof by what stands on them.
        for f in model.boxes where f.kind == .floor { XCTAssertLessThan(f.top - f.bottom, 0.6) }
    }

    /// Drawn from the photo-scanned kit surfaces (KitSurfaces), not the old flat materials:
    /// whitewash outside, plaster inside, concrete floors, rusty frames.
    func testItsSurfacesArePhotoScanned() throws {
        let model = try StructureModel.named("control-tower")
        // (The Meshy furniture, lamps and doors draw from their own maps.)
        let kit = model.mesh.vertices.filter { $0.textureSet < 0 }
        let surface = kit.filter { $0.material == .surface }
        XCTAssertGreaterThan(Double(surface.count) / Double(kit.count), 0.8)
        XCTAssertGreaterThan(model.mesh.vertices.count - kit.count, 0, "no Meshy props")
        let used = Set(surface.map(\.surfaceLayer))
        for name in ["outside", "plaster", "concrete", "rust"] {
            let layer = try XCTUnwrap(KitSurfaces.layers.firstIndex(of: name))
            XCTAssertTrue(used.contains(layer), "no \(name)")
            XCTAssertNotNil(KitSurfaces.urls(name), "\(name)'s images")
        }
        XCTAssertNotNil(KitSurfaces.urls("peeling"))
        XCTAssertEqual(KitSurfaces.layer(named: "surface_paint_green.001"), KitSurfaces.layers.firstIndex(of: "paint"))
        XCTAssertNil(KitSurfaces.layer(named: "paint_green"))
    }

    /// The Meshy furniture's corners are shaded by the faces round them: no corner's normal
    /// is bent far off its own triangle's (decimated and smooth shaded all over, a console's
    /// flat panels took the 45° normals of their edges, and its corners lit up or went dark
    /// in wedges, and lamp rays leaving along them leaked under the desk's lip).
    func testItsFurnitureIsShadedByItsOwnFaces() throws {
        let model = try StructureModel.named("control-tower")
        let m = model.mesh
        // (The mesh's frame is mirrored from Blender's, so its triangles wind the other way.)
        let wind: Double = -1
        for name in ["console", "cabinet", "desk", "bench", "radio"] {
            guard let set = model.textureSets.firstIndex(where: { $0.name.hasSuffix("tower-\(name)") }) else {
                XCTFail("no \(name)"); continue
            }
            var corners = 0, bent = 0, worst = 0.0
            for t in stride(from: 0, to: m.indices.count - 2, by: 3) where m.vertices[Int(m.indices[t])].textureSet == set {
                let v = (0..<3).map { m.vertices[Int(m.indices[t + $0])] }
                let p = v.map { SIMD3<Double>(Double($0.position.x), Double($0.position.y), Double($0.position.z)) }
                let c = simd_cross(p[1] - p[0], p[2] - p[0])
                guard simd_length(c) / 2 > 1e-4 else { continue }
                let n = wind * simd_normalize(c)
                for x in v {
                    let a = acos(min(1, max(-1, simd_dot(n, simd_normalize(SIMD3<Double>(x.normal))))))
                    corners += 1
                    worst = max(worst, a)
                    if a > 40 * .pi / 180 { bent += 1 }
                }
            }
            XCTAssertGreaterThan(corners, 300, name)
            XCTAssertLessThan(Double(bent) / Double(corners), 0.01,
                              "\(name): \(bent) of \(corners) corners shaded over 40° off their face (worst \(Int(worst * 180 / .pi))°)")
        }
    }

    /// Steered from waypoint to waypoint (Blender's x, y; the floor it should be on there).
    func testWalksInAndUpEveryFloorToTheCatwalk() throws {
        let w = try Self.world()
        let route: [(x: Double, y: Double, floor: Double?)] = [
            (-1.6, -3.0, 0.15),     // in at the front door, the front office
            (0.4, -3.05, 0.15),
            (1.8, -3.05, 0.15),     // through the stairwell's door onto the front landing
            (3.1, -3.05, 0.15),
            (3.1, 3.05, 3.15),      // up flight one to the first floor's back landing
            (1.8, 3.05, 3.15),
            (1.8, -3.05, 6.15),     // up flight two to the second floor's front landing
            (3.1, -3.05, 6.15),
            (3.1, 3.05, 9.15),      // up flight three into the cab
            (0.0, 2.0, 9.15),
            (-3.0, 0.0, 9.15),
            (-4.6, 0.0, 9.15),      // out of its west door onto the catwalk
            (-4.6, -4.6, 9.15),
            (4.6, -4.6, 9.15),
        ]
        var b = Body(x: -1.6, y: -7, world: w)
        b.heading = 0
        var lowestDrop = 0.0, last = b.position.z
        for (k, p) in route.enumerated() {
            var t = 0
            while hypot(p.x - b.position.x, p.y - b.position.y) > 0.25 && t < 60 * 20 {
                let d = SIMD2(p.x - b.position.x, p.y - b.position.y)
                b.update(move: d / (d * d).sum().squareRoot(), running: false, faceTravel: true, yaw: 0, dt: 1 / 60, world: w)
                lowestDrop = Swift.min(lowestDrop, b.position.z - last)
                last = b.position.z
                t += 1
            }
            XCTAssertLessThan(hypot(p.x - b.position.x, p.y - b.position.y), 0.3,
                              "waypoint \(k) (\(p.x), \(p.y)) not reached: at \(b.position)")
            if let f = p.floor { XCTAssertEqual(b.position.z, f, accuracy: 0.05, "waypoint \(k)") }
            if hypot(p.x - b.position.x, p.y - b.position.y) > 0.3 { return }
        }
        // Never dropped through anything on the way.
        XCTAssertGreaterThan(lowestDrop, -0.2)
    }

    /// The chase camera following the walk up the tower, the view turned by hand now and then:
    /// never inside a wall, floor or ceiling (by the near plane's reach), and no jumps.
    func testTheCameraFollowsSmoothlyIndoors() throws {
        let w = try Self.world()
        let route: [(Double, Double)] = [(-1.6, -3.0), (0.4, -3.05), (1.8, -3.05), (3.1, -3.05), (3.1, 3.05),
                                         (1.8, 3.05), (1.8, -3.05), (3.1, -3.05), (3.1, 3.05), (0.0, 2.0),
                                         (-3.0, 0.0), (-4.6, 0.0), (-4.6, -4.6), (4.6, -4.6)]
        var b = Body(x: -1.6, y: -7, world: w)
        b.heading = 0
        var camera = ChaseCamera(yaw: 0, pitch: -0.25)
        var last: SIMD3<Double>?
        var frame = 0, jumps = 0, worst = 0.0, inside = 0, ghost = 0, cramped = 0, switches = 0
        var wasCramped = false
        for p in route {
            var t = 0
            while hypot(p.0 - b.position.x, p.1 - b.position.y) > 0.25 && t < 60 * 20 {
                let d = SIMD2(p.0 - b.position.x, p.1 - b.position.y)
                let before = b.position
                b.update(move: d / (d * d).sum().squareRoot(), running: false, faceTravel: true, yaw: camera.yaw, dt: 1 / 60, world: w)
                // The player swings the view round behind the body as it turns.
                let behind = ChaseCamera.wrapped(b.heading - camera.yaw)
                camera.look(yaw: Swift.max(-0.03, Swift.min(0.03, behind * 0.05)), pitch: 0)
                let view = camera.update(body: b, world: w, running: false, dt: 1 / 60)
                // (In first person the eye is in the head, as with V.)
                if !camera.cramped && !camera.clear(view.eye, world: w, clearance: 0.46) { inside += 1 }
                // The body see-through: neither drawn nor gone (first person).
                if view.bodyOpacity > 0.02 && view.bodyOpacity < 0.95 { ghost += 1 }
                if camera.cramped { cramped += 1 }
                if camera.cramped != wasCramped { switches += 1; wasCramped = camera.cramped }
                if let l = last {
                    // How far the eye moved beyond the body's own step.
                    let jump = simd_length((view.eye - l) - (b.position - before))
                    worst = Swift.max(worst, jump)
                    if jump > 0.25 { jumps += 1 }
                }
                last = view.eye
                frame += 1
                t += 1
            }
        }
        print(String(format: "camera up the tower: %d frames, %d jumps over 25 cm, worst %.3f m, %d inside, %d see-through, %d first person, %d switches",
                     frame, jumps, worst, inside, ghost, cramped, switches))
        XCTAssertEqual(inside, 0)
        // Never 25 cm in a frame beyond the body's own step (76 such frames before this
        // camera, worst 3 m).
        XCTAssertLessThanOrEqual(jumps, 2)
        XCTAssertLessThan(worst, 0.3)
        // See-through only while it blends into or out of first person.
        XCTAssertLessThan(ghost, frame / 8)
        XCTAssertGreaterThan(cramped, 0)
        // Into and out of first person only where the way changes (doorways, flights), not
        // flickering back and forth.
        XCTAssertLessThan(switches, 24)
    }

    /// Round the catwalk (1.1 m between the cab and the railing, under the roof's eaves): third
    /// person all the way, out over the railing, never flicking into first person.
    func testTheCameraStaysThirdPersonOnTheCatwalk() throws {
        let w = try Self.world()
        let loop: [(Double, Double)] = [(-4.6, 4.6), (4.6, 4.6), (4.6, -4.6), (-4.6, -4.6), (-4.6, 4.6)]
        var b = Body(x: -4.6, y: -4.6, world: w)
        b.position.z = 9.15
        var camera = ChaseCamera(yaw: 0, pitch: -0.25)
        var frames = 0, firstPerson = 0, ghost = 0, inside = 0
        for p in loop {
            var t = 0
            while hypot(p.0 - b.position.x, p.1 - b.position.y) > 0.25 && t < 60 * 20 {
                // As a player does: the mouse turns the view towards where it's going (up to
                // 3 rad/s) and W walks the way the view faces.
                let d = SIMD2(p.0 - b.position.x, p.1 - b.position.y)
                let towards = ChaseCamera.wrapped(atan2(d.x, d.y) - camera.yaw)
                camera.look(yaw: Swift.max(-0.05, Swift.min(0.05, towards)), pitch: 0)
                let move = abs(towards) < 0.3 ? SIMD2(sin(camera.yaw), cos(camera.yaw)) : SIMD2<Double>(0, 0)
                b.update(move: move, running: false, faceTravel: true, yaw: camera.yaw, dt: 1 / 60, world: w)
                let view = camera.update(body: b, world: w, running: false, dt: 1 / 60)
                if camera.cramped { firstPerson += 1 }
                if view.bodyOpacity > 0.02 && view.bodyOpacity < 0.95 { ghost += 1 }
                if !camera.cramped && !camera.clear(view.eye, world: w, clearance: 0.46) { inside += 1 }
                frames += 1
                t += 1
            }
            XCTAssertEqual(b.position.z, 9.15, accuracy: 0.05)
        }
        print("catwalk: \(frames) frames, \(firstPerson) first person, \(ghost) see-through, \(inside) inside")
        XCTAssertEqual(inside, 0)
        // Outdoors: never first person on its own; see-through only where a corner pulls it in.
        XCTAssertEqual(firstPerson, 0)
        XCTAssertLessThan(ghost, frames / 8)
    }

    /// Standing on the catwalk beside the cab, facing out over the railing (the cab's wall
    /// right behind): the camera looks down past the head, the body drawn whole.
    func testFacingTheRailingTheBodyStaysSolid() throws {
        let w = try Self.world()
        for (x, y, yaw) in [(-4.55, 1.8, -Double.pi / 2), (4.55, -1.0, Double.pi / 2), (0.5, 4.55, 0.0), (-2.0, -4.55, Double.pi)] {
            var b = Body(x: x, y: y, world: w)
            b.position.z = 9.15
            var camera = ChaseCamera(yaw: yaw, pitch: -0.1)
            var ghost = 0, inside = 0
            for _ in 0..<(60 * 3) {
                b.update(move: .zero, running: false, faceTravel: true, yaw: yaw, dt: 1 / 60, world: w)
                let view = camera.update(body: b, world: w, running: false, dt: 1 / 60)
                if view.bodyOpacity > 0.02 && view.bodyOpacity < 0.95 { ghost += 1 }
                if !camera.cramped && !camera.clear(view.eye, world: w, clearance: 0.46) { inside += 1 }
            }
            XCTAssertEqual(b.position.z, 9.15, accuracy: 0.05)
            XCTAssertLessThan(ghost, 20, "see-through at (\(x), \(y))")
            XCTAssertEqual(inside, 0, "(\(x), \(y))")
            XCTAssertFalse(camera.cramped)
        }
    }

    /// Pushed at the railings, the cab's windows and the stairwell's holes from every floor:
    /// it stays on the floor it is on.
    func testRailingsAndWindowsKeepItIn() throws {
        let w = try Self.world()
        let tries: [(from: (Double, Double), towards: (Double, Double), floor: Double)] = [
            ((3.1, -3.0), (0, 1), 3.15),       // first floor, over flight one's foot: the railing
            ((1.8, 3.1), (0, -1), 6.15),       // second floor, behind flight two: the railing
            ((3.1, -3.1), (0, 1), 9.15),       // the cab, over flight three's foot
            ((0, -2.5), (0, -1), 9.15),        // the cab's front windows (over the console)
            ((-2, 2), (1, 0), 9.15),           // the cab, west of the stair opening: the spine's parapet
            ((-4.6, 2), (-1, 0), 9.15),        // the catwalk's railing
            ((0, 4.6), (0, 1), 9.15),
            ((-2.0, 2.0), (0, 1), 3.15),       // a first-floor window
        ]
        for (k, c) in tries.enumerated() {
            var b = Body(x: c.from.0, y: c.from.1, world: w)
            b.position.z = c.floor
            b.heading = atan2(c.towards.0, c.towards.1)
            var lowest = b.position.z
            for _ in 0..<(60 * 5) {
                b.update(move: SIMD2(c.towards.0, c.towards.1), running: true, faceTravel: true, yaw: 0, dt: 1 / 60, world: w)
                lowest = Swift.min(lowest, b.position.z)
            }
            XCTAssertGreaterThan(lowest, c.floor - 0.05, "try \(k): fell from \(c.from) at \(b.position)")
        }
    }
}
