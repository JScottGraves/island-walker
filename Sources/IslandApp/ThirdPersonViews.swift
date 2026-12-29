#if os(macOS)
import Foundation
import simd
import Engine
import IslandCore
import IslandGen
import Walker

/// `--third-person` snapshots: the walker's body stood on the ground at each view's camera,
/// facing its way, and the chase camera settled behind it; plus test views found on the
/// island for the body's cases (`views`).
enum ThirdPerson {
    static var enabled: Bool { CommandLine.arguments.contains("--third-person") }
    /// `--orbit DEG`: the chase camera that far clockwise round the body from behind it (90:
    /// from its left side, to see its gait); `--chase M` stands it M metres back.
    static var orbit: Double { (Snapshots.option("--orbit").flatMap(Double.init) ?? 0) * .pi / 180 }
    static var chase: Double? { Snapshots.option("--chase").flatMap(Double.init) }
    /// `--drop M`: a sequence starts with the body M metres up, falling.
    static var drop: Double { Snapshots.option("--drop").flatMap(Double.init) ?? 0 }
    /// `--stand A,B`: in a sequence Q is held from A to B seconds (standing up).
    static var stand: ClosedRange<Double>? {
        guard let v = Snapshots.option("--stand")?.split(separator: ",").compactMap({ Double($0) }), v.count == 2, v[0] <= v[1]
        else { return nil }
        return v[0]...v[1]
    }

    typealias View = (name: String, camera: GroundView.Camera, eye: Double?)

    /// The body on the ground at the view's camera facing its yaw, and the camera behind it
    /// after it has settled: the eye, where it looks and the body's pose.
    /// Views that start the body on an upper floor of a building: its height over the ground (m).
    static var floors: [String: Double] = [:]

    static func shot(_ c: GroundView.Camera, scene: WalkerScene, floor: Double? = nil)
        -> (eye: SIMD3<Double>, forward: SIMD3<Float>, pose: WalkerBodyPose, body: Body, camera: ChaseCamera) {
        let world = scene.world(near: c.x, c.y)
        var body = Body(x: c.x, y: c.y, world: world)
        // On the floor nearest that height (a catwalk, a building's upper floor).
        if let floor {
            let want = world.terrain(c.x, c.y) + floor
            if let top = world.boxes.filter({ !$0.wall && $0.contains(c.x, c.y) && abs($0.top - want) < 1.5 })
                .min(by: { abs($0.top - want) < abs($1.top - want) })?.top {
                body.position.z = top
            }
        }
        // On top of a collider when the view stands inside one standing on the ground
        // (`tp-climb-down`): not on a building's walls or its upper floors over the ground floor.
        let feet = body.position.z
        if floor == nil, let top = world.boxes.filter({ !$0.wall && $0.bottom <= feet + 0.3 && $0.contains(c.x, c.y) }).map(\.top).max(),
           top > body.position.z {
            body.position.z = top
        }
        body.heading = c.yaw
        // One still step: settles the body's state, slope and depth where it stands.
        body.update(move: .zero, running: false, faceTravel: true, yaw: c.yaw, dt: 1.0 / 60, world: world)
        body.heading = c.yaw
        var camera = ChaseCamera(yaw: c.yaw + orbit, pitch: Swift.min(c.pitch, 0.1) - 0.12)
        if let chase { camera.distance = chase }
        var view = camera.update(body: body, world: world, running: false, dt: 1.0 / 60)
        for _ in 0..<180 { view = camera.update(body: body, world: world, running: false, dt: 1.0 / 60) }
        let f = view.forward
        // Its feet set down and settled where it stands.
        var animator = BodyAnimator()
        var pose = animator.pose(body, world: world, opacity: view.bodyOpacity, dt: 0)
        for _ in 0..<30 { pose = animator.pose(body, world: world, opacity: view.bodyOpacity, dt: 1.0 / 60) }
        return (view.eye, SIMD3(Float(f.x), Float(f.y), Float(f.z)), pose, body, camera)
    }

    /// For a sequence (`--sequence` with `--walk V`): the body walks (or runs, over 2 m/s) the
    /// view's way from the shot, the camera following; seconds since the start → the frame.
    static func rig(from start: (body: Body, camera: ChaseCamera), yaw: Double, speed: Double, scene: WalkerScene)
        -> (Double) -> (eye: SIMD3<Double>, forward: SIMD3<Float>, body: WalkerBodyPose?) {
        var body = start.body, camera = start.camera
        body.position.z += drop
        var animator = BodyAnimator()
        var pose: WalkerBodyPose?
        var simulated = 0.0
        let move = speed > 0 ? SIMD2(sin(yaw), cos(yaw)) : SIMD2<Double>(0, 0)
        return { t in
            let world = scene.world(near: body.position.x, body.position.y)
            var view = camera.update(body: body, world: world, running: speed > 2 && orbit == 0, dt: 0)
            if pose == nil { pose = animator.pose(body, world: world, opacity: view.bodyOpacity, dt: 0) }
            while simulated < t - 1e-9 {
                let dt = Swift.min(1.0 / 60, t - simulated)
                body.update(move: move, running: speed > 2, standing: stand?.contains(simulated) ?? false, faceTravel: true,
                            yaw: camera.yaw, dt: dt, world: world)
                // Orbiting, the camera stays at its angle (running would swing it behind).
                view = camera.update(body: body, world: world, running: speed > 2 && orbit == 0, dt: dt)
                pose = animator.pose(body, world: world, opacity: view.bodyOpacity, dt: dt)
                simulated += dt
            }
            let f = view.forward
            pose?.opacity = view.bodyOpacity
            return (view.eye, SIMD3(Float(f.x), Float(f.y), Float(f.z)), pose)
        }
    }

    /// Test views for the body, found on this island: `tp-lawn` on the airstrip's grass,
    /// `tp-beach` 60 cm deep off a gentle beach, `tp-pali` on a ~60° slope below the cliffs,
    /// `tp-slope` facing up a ~25° slope near it, `tp-slide` on ~67° ground near it (it slides back down: render a sequence), `tp-hangar-door` in the hangar's doorway looking in, `tp-forest` among trunks and
    /// `tp-apron` on the apron (render it at 21:00 for the lamps).
    static func views(renderer: TerrainRenderer, scene: WalkerScene, overview: Grid,
                      named: [View]) -> [View] {
        var out: [View] = []
        func cam(_ name: String, _ x: Double, _ y: Double, yaw: Double, pitch: Double = -0.05) {
            out.append((name, GroundView.Camera(x: x, y: y, z: 0, yaw: yaw, pitch: pitch), nil))
        }
        let ground = { (x: Double, y: Double) in renderer.groundHeight(x: x, y: y) }
        let sea = Double(renderer.seaLevel)
        let bundle = IslandSource.bundle()
        let airstrip = bundle?.structures().first { $0.kind == "airstrip" }
        if let s = airstrip, let runway = s.zones.first(where: { $0.surface == .paved }) {
            let p = s.world(u: -runway.halfLength + 250, v: s.gradedHalfWidth - 7)
            cam("tp-lawn", p.x, p.y, yaw: (s.heading - 35) * .pi / 180)
        }

        // A gentle beach: along rays out from the domain's middle, where the sea floor reaches
        // 40 cm deep; the gentlest of them.
        let domain = Double(overview.width) * overview.cellSize
        var beach: (x: Double, y: Double, yaw: Double, slope: Double)?
        for k in 0..<72 {
            let a = Double(k) * 2 * .pi / 72
            let d = SIMD2(sin(a), cos(a))
            var r = 0.0, last = ground(domain / 2, domain / 2)
            while r < domain / 2 {
                r += 10
                let q = SIMD2(domain / 2, domain / 2) + d * r
                let h = ground(q.x, q.y)
                if last > sea - 0.4 && h <= sea - 0.4 {
                    let slope = abs(ground(q.x - d.x * 15, q.y - d.y * 15) - ground(q.x + d.x * 15, q.y + d.y * 15)) / 30
                    if slope < (beach?.slope ?? .infinity) { beach = (q.x, q.y, a, slope) }
                    break
                }
                last = h
            }
        }
        if let b = beach {
            renderer.prepareGround(x: b.x, y: b.y)
            // Fine: back up the ray to where the detailed floor is 60 cm under the sea.
            let d = SIMD2(sin(b.yaw), cos(b.yaw))
            var q = SIMD2(b.x, b.y) - d * 12
            for _ in 0..<600 where sea - ground(q.x, q.y) < 0.6 { q += d * 0.15 }
            cam("tp-beach", q.x, q.y, yaw: b.yaw)
        }

        // The pali: from its viewpoint along the view to where the ground turns steep, then
        // the spot nearest 60° over a metre round there.
        if let pali = named.first(where: { $0.name == "pali" })?.camera {
            let d = SIMD2(sin(pali.yaw), cos(pali.yaw))
            var q = SIMD2(pali.x, pali.y)
            for _ in 0..<400 {
                let a = ground(q.x, q.y), b = ground(q.x + d.x * 20, q.y + d.y * 20)
                if (b - a) / 20 > tan(30 * Double.pi / 180) { break }
                q += d * 10
            }
            renderer.prepareGround(x: q.x, y: q.y)
            // Clear of trees (a crown over the slope would fill the chase camera's view).
            let trees = renderer.trunks(x: q.x, y: q.y, radius: 40)
            var best: (x: Double, y: Double, error: Double, uphill: Double)?
            var moderate: (x: Double, y: Double, error: Double, uphill: Double)?
            var sheer: (x: Double, y: Double, error: Double, uphill: Double)?
            for j in -40...40 {
                for i in -40...40 {
                    let x = q.x + Double(i) * 0.75, y = q.y + Double(j) * 0.75
                    let gx = ground(x + 0.5, y) - ground(x - 0.5, y), gy = ground(x, y + 0.5) - ground(x, y - 0.5)
                    let slope = atan((gx * gx + gy * gy).squareRoot()) * 180 / .pi
                    let error = abs(slope - 60)
                    if error < (best?.error ?? .infinity), ground(x, y) > sea + 1,
                       !trees.contains(where: { hypot($0.x - x, $0.y - y) < 7 }) {
                        best = (x, y, error, atan2(gx, gy))
                    }
                    // Ground near 67°, too steep to stand on, for sliding back down.
                    if abs(slope - 67) < (sheer?.error ?? .infinity), ground(x, y) > sea + 1,
                       !trees.contains(where: { hypot($0.x - x, $0.y - y) < 7 }) {
                        sheer = (x, y, abs(slope - 67), atan2(gx, gy))
                    }
                    // A walkable slope near 25° for the gait.
                    let gentle = abs(slope - 25)
                    if gentle < (moderate?.error ?? .infinity), ground(x, y) > sea + 1,
                       !trees.contains(where: { hypot($0.x - x, $0.y - y) < 7 }) {
                        moderate = (x, y, gentle, atan2(gx, gy))
                    }
                }
            }
            if let b = best { cam("tp-pali", b.x, b.y, yaw: b.uphill, pitch: 0.15) }
            if let b = moderate { cam("tp-slope", b.x, b.y, yaw: b.uphill, pitch: 0.1) }
            // Ground too steep to stand on (65–69°), for sliding back down: there, or further
            // up the face.
            func slopeAt(_ x: Double, _ y: Double) -> Double {
                let gx = ground(x + 0.5, y) - ground(x - 0.5, y), gy = ground(x, y + 0.5) - ground(x, y - 0.5)
                return atan((gx * gx + gy * gy).squareRoot()) * 180 / .pi
            }
            // (Measured again with the fine ground loaded there: it's gentler than the coarse.)
            if let b = sheer { renderer.prepareGround(x: b.x, y: b.y) }
            if sheer.map({ slopeAt($0.x, $0.y) < 59.5 }) ?? true {
                sheer = nil
                // The island's steepest overview cells, steepest first, searched round on the
                // fine ground.
                var cells: [(i: Int, slope: Double)] = []
                let w = overview.width, c = overview.cellSize
                for j in 1..<(overview.height - 1) {
                    for i in 1..<(w - 1) where Double(overview.values[j * w + i]) > sea + 5 {
                        let gx = Double(overview.values[j * w + i + 1] - overview.values[j * w + i - 1]) / (2 * c)
                        let gy = Double(overview.values[(j + 1) * w + i] - overview.values[(j - 1) * w + i]) / (2 * c)
                        cells.append((j * w + i, gx * gx + gy * gy))
                    }
                }
                cells.sort { $0.slope > $1.slope }
                search: for cell in cells.prefix(12) {
                    let cx = (Double(cell.i % w) + 0.5) * c, cy = (Double(cell.i / w) + 0.5) * c
                    renderer.prepareGround(x: cx, y: cy)
                    for j in -10...10 {
                        for i in -10...10 {
                            let x = cx + Double(i), y = cy + Double(j)
                            if slopeAt(x, y) >= 60, ground(x, y) > sea + 1,
                               !renderer.trunks(x: x, y: y, radius: 6).contains(where: { hypot($0.x - x, $0.y - y) < 6 }) {
                                let gx = ground(x + 0.5, y) - ground(x - 0.5, y), gy = ground(x, y + 0.5) - ground(x, y - 0.5)
                                sheer = (x, y, 0, atan2(gx, gy))
                                break search
                            }
                        }
                    }
                }
            }
            if let b = sheer { cam("tp-slide", b.x, b.y, yaw: b.uphill, pitch: 0.1) }

        }

        // The hangar's doorway: where the door leaves leave the widest gap, just inside the
        // door's line, looking in.
        if let s = bundle?.structures().first(where: { $0.kind == "hangar" }), let shed = Hangar(s) {
            let door = shed.doorSide, half = shed.depth / 2
            var best: (u: Double, clear: Double)?
            for k in 0...Int(shed.doorWidth / 0.25) {
                let u = -shed.doorWidth / 2 + Double(k) * 0.25
                var clear = Double.infinity
                for v in stride(from: half - 1.2, through: half + 0.2, by: 0.2) {
                    let p = s.world(u: u, v: door * v)
                    for w in scene.walls {
                        clear = Swift.min(clear, simd_distance(w.closest(SIMD2(p.x, p.y)), SIMD2(p.x, p.y)) - w.halfThickness)
                    }
                    // A hangar from a model is walled by its colliders (box footprints).
                    for b in scene.boxes {
                        let d = SIMD2(p.x, p.y) - b.centre
                        let q = SIMD2(abs(d.x * b.axis.x + d.y * b.axis.y), abs(d.y * b.axis.x - d.x * b.axis.y)) - b.half
                        clear = Swift.min(clear, simd_length(simd_max(q, .zero)) + Swift.min(Swift.max(q.x, q.y), 0))
                    }
                }
                if clear > (best?.clear ?? -1) { best = (u, clear) }
            }
            if let b = best {
                let p = s.world(u: b.u, v: door * (half - 0.2)), inside = s.world(u: b.u, v: 0)
                cam("tp-hangar-door", p.x, p.y, yaw: atan2(inside.x - p.x, inside.y - p.y), pitch: 0.05)
            }
        }

        // Among trunks: of points scattered over the land, the one with the most trunks within
        // 8 m but none within 1.2 m.
        var rng = SplitMix64(seed: 42)
        var forest: (x: Double, y: Double, count: Int, yaw: Double)?
        for _ in 0..<600 {
            let x = Double(rng.next() % 1_000_000) / 1_000_000 * domain
            let y = Double(rng.next() % 1_000_000) / 1_000_000 * domain
            let h = ground(x, y)
            guard h > sea + 20 else { continue }
            let trunks = renderer.trunks(x: x, y: y, radius: 8)
            guard trunks.allSatisfy({ hypot($0.x - x, $0.y - y) > 1.2 + $0.radius }) else { continue }
            let big = trunks.filter { $0.height > 5 }
            if big.count > (forest?.count ?? 3) {
                // Facing the nearest big trunk.
                let n = big.min { hypot($0.x - x, $0.y - y) < hypot($1.x - x, $1.y - y) }!
                forest = (x, y, big.count, atan2(n.x - x, n.y - y) + 0.4)
            }
        }
        if let f = forest { cam("tp-forest", f.x, f.y, yaw: f.yaw) }

        // A hop: 2.5 m short of the nearest structure collider it can hop onto (its top 0.5–1 m
        // up, wide enough to land on), walking straight at it (`--walk 1.6 --sequence`).
        var hop: (box: ColliderBox, rise: Double, distance: Double)?
        let anchor = out.first { $0.name == "tp-lawn" }?.camera
        for b in scene.boxes {
            let rise = b.top - ground(b.centre.x, b.centre.y)
            guard rise > 0.5, rise < 0.95, b.half.x > 0.6, b.half.y > 0.6 else { continue }
            let d = anchor.map { hypot(b.centre.x - $0.x, b.centre.y - $0.y) } ?? 0
            if d < (hop?.distance ?? .infinity) { hop = (b, rise, d) }
        }
        if let h = hop {
            let b = h.box
            let side = SIMD2(b.axis.y, -b.axis.x)
            let p = b.centre - side * (b.half.y + 2.5)
            print(String(format: "  tp-hop: a %.2f m rise, %.1f × %.1f m", h.rise, 2 * b.half.x, 2 * b.half.y))
            cam("tp-hop", p.x, p.y, yaw: atan2(side.x, side.y), pitch: 0)
        }

        // The cargo on the apron (Airstrip's cargo yard): `tp-climb-crate` 2.5 m from the step
        // crate's side and `tp-climb-container` from the container's, walking at them
        // (`--walk 1.6 --sequence`); `tp-climb-down` on the container's top, walking off its
        // end beside the pallets; `tp-climb-across` from the crate beside it up onto it.
        if let structures = bundle?.structures() {
            func box(of s: Structure) -> ColliderBox? {
                scene.boxes.min { hypot($0.centre.x - s.x, $0.centre.y - s.y) < hypot($1.centre.x - s.x, $1.centre.y - s.y) }
            }
            for (id, name) in [("cargo-crate-step", "tp-climb-crate"), ("cargo-container", "tp-climb-container")] {
                guard let s = structures.first(where: { $0.properties["piece"] == id }), let b = box(of: s) else { continue }
                let side = SIMD2(b.axis.y, -b.axis.x)
                // From the side away from the container's long face for the crate (its −v side).
                let p = b.centre - side * (b.half.y + 2.5)
                cam(name, p.x, p.y, yaw: atan2(side.x, side.y), pitch: 0)
            }
            if let s = structures.first(where: { $0.properties["piece"] == "cargo-container" }), let b = box(of: s) {
                let p = b.centre - b.axis * (b.half.x - 1.5)
                cam("tp-climb-down", p.x, p.y, yaw: atan2(-b.axis.x, -b.axis.y), pitch: -0.1)
                // `tp-climb-across` on the crate beside the container, facing it across the gap.
                if let c = structures.first(where: { $0.properties["piece"] == "cargo-crate-side" }), let crate = box(of: c) {
                    let side = SIMD2(b.axis.y, -b.axis.x)
                    let toward = ((b.centre - crate.centre) * side).sum() > 0 ? side : -side
                    cam("tp-climb-across", crate.centre.x, crate.centre.y, yaw: atan2(toward.x, toward.y), pitch: -0.1)
                }
            }
            // The control tower (u, v: Blender's x and -y): `tp-tower` 4 m out from its front door, walking in at it;
            // `tp-tower-stairs` at the foot of the first flight, up it.
            if let s = structures.first(where: { $0.kind == "control-tower" }) {
                for (name, from, at) in [("tp-tower", (-1.6, 8.0), (-1.6, 0.0)), ("tp-tower-stairs", (3.1, 3.2), (3.1, 0.0))] {
                    let a = s.world(u: from.0, v: from.1), b = s.world(u: at.0, v: at.1)
                    cam(name, a.x, a.y, yaw: atan2(b.x - a.x, b.y - a.y), pitch: 0)
                }
                // Up top: `tp-tower-catwalk` on the catwalk's west side walking along it under
                // the roof's eaves; `tp-tower-cab` in the cab walking to its catwalk door.
                for (name, from, at, floor) in [("tp-tower-catwalk", (-4.6, -3.0), (-4.6, 3.0), 10.0),
                                                ("tp-tower-cab", (1.5, 0.0), (-3.0, 0.0), 10.0)] {
                    let a = s.world(u: from.0, v: from.1), b = s.world(u: at.0, v: at.1)
                    cam(name, a.x, a.y, yaw: atan2(b.x - a.x, b.y - a.y), pitch: 0)
                    floors[name] = floor
                }
            }
            // The shipwreck (u, v: Blender's x and -y): `tp-wreck` on the sand at the plate's foot,
            // walking up it into the breach; `tp-wreck-stair` on the landing over the coaming,
            // up the flight across the beam; `tp-wreck-walkway` along the boat deck to the
            // wheelhouse door.
            if let s = structures.first(where: { $0.kind == "shipwreck" }) {
                for (name, from, at, floor) in [("tp-wreck", (0.0, -10.5), (0.0, -3.0), nil),
                                                ("tp-wreck-stair", (-7.2, 3.1), (-7.2, -2.0), 4.08),
                                                ("tp-wreck-walkway", (-7.5, -2.9), (-12.4, -2.7), 5.37)] as [(String, (Double, Double), (Double, Double), Double?)] {
                    let a = s.world(u: from.0, v: -from.1), b = s.world(u: at.0, v: -at.1)
                    cam(name, a.x, a.y, yaw: atan2(b.x - a.x, b.y - a.y), pitch: 0)
                    if let f = floor { floors[name] = f }
                }
            }
            // The pilot shack's roof: `tp-climb-shack` 2.5 m out from its back wall (the low
            // eaves) and `tp-climb-shack-front` from its front (the high ones), walking at it.
            if let s = structures.first(where: { $0.kind == "pilot-shack" }) {
                for (name, v) in [("tp-climb-shack", -1.0), ("tp-climb-shack-front", 1.0)] {
                    let from = s.world(u: 0.3, v: v * 4.3), at = s.world(u: 0.3, v: 0)
                    cam(name, from.x, from.y, yaw: atan2(at.x - from.x, at.y - from.y), pitch: 0)
                }
            }
        }

        // In the floodlight's pool when there is one (at night the body is lit and casts its shadow).
        if let apron = (named.first(where: { $0.name == "floodlight-apron" }) ?? named.first(where: { $0.name == "airstrip-apron" }))?.camera {
            cam("tp-apron", apron.x, apron.y, yaw: apron.yaw)
        }
        return out
    }
}
#endif
