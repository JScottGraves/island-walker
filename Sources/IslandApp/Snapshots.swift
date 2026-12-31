#if os(macOS)
import Foundation
import Metal
import simd
import Engine
import IslandCore
import IslandGen
import Walker

/// Headless mode: renders the app's own Metal view of the automatic viewpoints to PNGs,
/// so what the app draws can be checked without a window or screen-recording permission.
///
/// `--time 7,10.5,16` renders each viewpoint at those local solar times (app-NAME-HHMM.png;
/// times between whole minutes add the seconds, app-NAME-HHMM+SS.Ss.png)
/// on `--day N` (default mid-October); without it, at the fixed reference sun older
/// renders used (app-NAME.png). `--shadows horizon` uses the baked horizon map instead
/// of ray-traced shadows. `--size 2560x1440` sets the resolution (default 1280x720).
/// `--detail off` draws only the bundle's own grid, without the generated fine detail;
/// `--pitch DEG` looks that far below the horizon from every viewpoint (ground close-ups).
/// `--parallax off` draws the ground textures and the bark flat, `--bark-parallax off` only the bark.
/// `--flora off` draws no trees (for A/B timing); `--cover off` no grasses and sedges,
/// `--cover-range M` and `--cover-density X` tune them. `--eye H` stands the camera H metres
/// above the ground instead of 1.7 (over the canopy, for distant views). `--camera X,Y,YAW,PITCH` (metres,
/// degrees; yaw clockwise from north, pitch up) adds a view named camN, or NAME=X,Y,YAW,PITCH
/// one named NAME; repeat it for more. A fifth value stands that view's camera that many metres
/// above the ground instead (a lookout platform above the trees). `--views a,b` renders only the views
/// named. `--ocean-views` adds the sea test views of the real Oahu import (`oceanViews`).
/// `--warm S` runs the sea for S seconds before each frame (the whitecaps' foam builds up and
/// fades as in the running app). `--sequence N,STEP` renders N frames STEP seconds apart from
/// each time, history kept as the app keeps it (app-NAME-HHMM-fNNN.png; for motion and flicker).
/// `--walk V` walks the camera along its view at V m/s through a sequence (for popping).
/// `--third-person` stands the walker's body at each view's camera and renders the chase
/// camera behind it (camera yaw = view yaw; with `--walk V` the body walks), and adds the
/// third-person test views (ThirdPerson.views: tp-lawn, tp-slope, tp-slide, tp-beach, tp-pali, tp-hangar-door,
/// tp-forest, tp-apron). `--body off` keeps those cameras but leaves the body out (A/B timing).
/// In a sequence `--drop M` starts the body M metres up (falling) and `--stand A,B` holds Q from
/// A to B seconds (standing up). `--cirrus C` sets the high cirrus sheet's cover (0 for none).
/// `--reflections off` leaves the sea mirroring only the sky environment, not the last frame.
/// Each view's GPU frame time, and its passes timed one by one, are printed and written to timings.csv.
enum Snapshots {
    static func option(_ name: String) -> String? {
        let args = CommandLine.arguments
        guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
        return args[i + 1]
    }

    /// Every value given for an option that may repeat.
    static func options(_ name: String) -> [String] {
        let args = CommandLine.arguments
        return args.indices.filter { args[$0] == name && $0 + 1 < args.count }.map { args[$0 + 1] }
    }

    /// Views given with `--camera [NAME=]X,Y,YAW,PITCH[,EYE]`, or `--camera airstrip` (and the
    /// other structureViews by name), or by a structure's own model coordinates:
    /// `--camera [NAME=]STRUCTURE:FROMX,FROMY,ATX,ATY,PITCH[,EYE]` (STRUCTURE its id or kind, the
    /// points Blender's x and y in its model: standing at one, looking at the other).
    static func cameras() -> [(name: String, camera: GroundView.Camera, eye: Double?)] {
        options("--camera").enumerated().compactMap { k, value in
            if !value.contains(","), let view = structureViews().first(where: { $0.name == value }) { return view }
            var name = "cam\(k + 1)", spec = Substring(value)
            if let eq = value.firstIndex(of: "=") {
                name = String(value[..<eq])
                spec = value[value.index(after: eq)...]
            }
            if let colon = spec.firstIndex(of: ":") {
                let id = String(spec[..<colon]), v = spec[spec.index(after: colon)...].split(separator: ",").compactMap { Double($0) }
                guard v.count == 5 || v.count == 6,
                      let s = IslandSource.bundle()?.structures().first(where: { $0.id == id || $0.kind == id }) else {
                    print("ignoring --camera \(value): expected STRUCTURE:FROMX,FROMY,ATX,ATY,PITCH[,EYE] for a structure on the island")
                    return nil
                }
                let c = s.look(from: (v[0], v[1]), at: (v[2], v[3]))
                return (name, GroundView.Camera(x: c.x, y: c.y, z: 0, yaw: c.yaw, pitch: v[4] * .pi / 180), v.count == 6 ? v[5] : nil)
            }
            let v = spec.split(separator: ",").compactMap { Double($0) }
            guard v.count == 4 || v.count == 5 else {
                print("ignoring --camera \(value): expected X,Y,YAW,PITCH[,EYE]")
                return nil
            }
            return (name, GroundView.Camera(x: v[0], y: v[1], z: 0, yaw: v[2] * .pi / 180, pitch: v[3] * .pi / 180),
                    v.count == 5 ? v[4] : nil)
        }
    }

    /// Sea test views on the real Oahu bundle (islandgen --import of the 8192² DEM centred at
    /// 21.47 N, 157.97 W): X, Y metres in its domain, yaw and pitch in degrees, eye above ground.
    static let oceanViews: [(name: String, x: Double, y: Double, yaw: Double, pitch: Double, eye: Double)] = [
        // Nuʻuanu Pali lookout (21.367 N, 157.793 W), over the forest, north over Kāneʻohe Bay.
        ("pali-lookout", 58352, 28596, 12, -4, 32),
        // Makapuʻu Point's summit (198 m), north along the windward coast.
        ("makapuu", 72871, 22129, 345, -7, 1.7),
        // Windward Koʻolau above Kahaluʻu (~505 m), out to sea over the bay.
        ("koolau-slope", 51923, 35571, 55, -6, 32),
        // Lanikai beach at eye height near the water's edge, towards the Mokulua islets.
        ("lanikai", 66480, 31367, 75, -1, 1.7),
        // A rocky Waiʻanae-coast shore, west into the afternoon sun.
        ("waianae-shore", 13037, 41993, 265, -2, 1.7),
        // From a boat 4 km off Lanikai, out over open water (~100 m deep), across the trades.
        ("offshore-east", 70500, 32500, 150, -3, 2.5),
        // The same boat looking back at the Mokulua islets and the Koʻolau.
        ("offshore-back", 70500, 32500, 250, -2, 2.5),
    ]

    /// Views of the island's airstrip, when it has one: `airstrip` at eye height on the
    /// centreline 25 m short of the runway's first end, looking down it; `airstrip-aerial`
    /// 300 m up, behind and to the left, looking at its middle; `airstrip-side` standing at
    /// the grass strip's edge 250 m in, looking along the runway; `airstrip-asphalt` standing
    /// on the runway by the first aiming bar, looking 30° down at the paving; `airstrip-apron`
    /// standing on the apron's far side, looking across it and down the taxiway to the runway;
    /// `hangar`, `hangar-inside`, `hangar-wall` and the close-ups `hangar-leaf`, `hangar-gable`
    /// and `hangar-roof` at the apron's hangar; `fuel-tank`, `fuel-tank-close`,
    /// `fuel-dispenser` and `fuel-farm` at the fuel tank beside it; `floodlight…` at the floodlight pole;
    /// `pilot-shack…` at the pilot shack; `chocks…` at the chocks; `extinguisher-cart…` at the
    /// extinguisher cart by the floodlight; `cargo…` at the cargo yard the walker climbs;
    /// `control-tower…` at the control tower and inside it; `barracks…` at the barracks beside it.
    static func structureViews() -> [(name: String, camera: GroundView.Camera, eye: Double?)] {
        airstripViews() + shipwreckViews()
    }

    /// Views of the beached shipwreck (models/shipwreck.py; u its x, the bow, v minus its y, the
    /// breached starboard side), when the island has one: `shipwreck` up the beach from its
    /// starboard quarter, the breach and the plate; `shipwreck-bow` from the sand off its bow;
    /// `shipwreck-breach` at the foot of the plate, up it into the hold; and at eye height on
    /// each level: `-hold` (forward, aft to the stair and the superstructure), `-stair` (up the
    /// flight along the hold's starboard side), `-walkway` (aft along the boat deck past the
    /// wheelhouse), `-wheelhouse` (over the wheel out of its front windows) and `-door` (from
    /// beside the funnel at the wheelhouse's hinged door in its aft wall).
    static func shipwreckViews() -> [(name: String, camera: GroundView.Camera, eye: Double?)] {
        guard let wreck = IslandSource.bundle()?.structures().first(where: { $0.kind == "shipwreck" }) else { return [] }
        let radians = Double.pi / 180
        func look(_ name: String, from: (x: Double, y: Double), at: (x: Double, y: Double), pitch: Double,
                  floor: Double? = nil) -> (name: String, camera: GroundView.Camera, eye: Double?) {
            let c = wreck.look(from: from, at: at)
            return (name, GroundView.Camera(x: c.x, y: c.y, z: 0, yaw: c.yaw, pitch: pitch * radians), floor.map { $0 + 1.6 })
        }
        return [
            look("shipwreck", from: (16, -30), at: (-2, 0), pitch: 6),
            look("shipwreck-bow", from: (36, -12), at: (0, 0), pitch: 6),
            look("shipwreck-breach", from: (0.2, -11.5), at: (0, -3), pitch: 8),
            look("shipwreck-hold", from: (4.8, 1.0), at: (-6, -1.0), pitch: 6, floor: 1.95),
            look("shipwreck-stair", from: (-1.8, -2.3), at: (-8.3, -2.3), pitch: 16, floor: 1.95),
            look("shipwreck-walkway", from: (-9.8, -2.6), at: (-13.5, -1.6), pitch: -2, floor: 5.15),
            look("shipwreck-wheelhouse", from: (-11.6, -0.9), at: (-9.0, 0.4), pitch: -4, floor: 5.18),
            look("shipwreck-door", from: (-13.0, -1.6), at: (-11.9, 0.2), pitch: -6, floor: 5.15),
        ]
    }

    static func airstripViews() -> [(name: String, camera: GroundView.Camera, eye: Double?)] {
        // From the bundle even with `--structures off`, so the same spots can be compared.
        guard let s = IslandSource.bundle()?.structures().first(where: { $0.kind == "airstrip" }),
              let runway = s.zones.first(where: { $0.surface == .paved }) else { return [] }
        let radians = Double.pi / 180
        func view(_ name: String, u: Double, v: Double, yaw: Double, pitch: Double, eye: Double?)
            -> (name: String, camera: GroundView.Camera, eye: Double?) {
            let p = s.world(u: u, v: v)
            return (name, GroundView.Camera(x: p.x, y: p.y, z: 0, yaw: yaw * radians, pitch: pitch * radians), eye)
        }
        let L = runway.halfLength
        let aerial = s.world(u: -L - 700, v: -800)
        let dx = s.x - aerial.x, dy = s.y - aerial.y
        var views = [
            view("airstrip", u: -L - 25, v: 0, yaw: s.heading, pitch: -1.5, eye: nil),
            view("airstrip-aerial", u: -L - 700, v: -800, yaw: atan2(dx, dy) / radians,
                 pitch: -atan(300 / (dx * dx + dy * dy).squareRoot()) / radians, eye: 300),
            view("airstrip-side", u: -L + 250, v: s.gradedHalfWidth - 1, yaw: s.heading - 8, pitch: -2, eye: nil),
            view("airstrip-asphalt", u: -L + 290, v: 5, yaw: s.heading + 10, pitch: -30, eye: nil),
        ]
        if let apron = IslandSource.bundle()?.structures().first(where: { $0.kind == "apron" }),
           let slab = apron.zones.first {
            // The apron's side away from the runway, and the runway's centreline beside it.
            let side: Double = s.local(x: apron.x, y: apron.y).v > 0 ? 1 : -1
            let along = s.local(x: apron.x, y: apron.y).u
            let stand = apron.world(u: -0.3 * slab.halfLength, v: side * (slab.halfWidth - 12))
            let target = s.world(u: along, v: 0)
            let dx = target.x - stand.x, dy = target.y - stand.y
            views.append(("airstrip-apron", GroundView.Camera(x: stand.x, y: stand.y, z: 0, yaw: atan2(dx, dy),
                                                              pitch: -3 * radians), nil))
        }
        if let hangar = IslandSource.bundle()?.structures().first(where: { $0.kind == "hangar" }),
           let shed = Hangar(hangar) {
            // `hangar` out on the apron 45 m from the door, a little to one side, looking at
            // it; `hangar-inside` near the back wall looking out through the door, up a little
            // into the roof.
            func look(_ name: String, from: (u: Double, v: Double), at: (u: Double, v: Double), pitch: Double)
                -> (name: String, camera: GroundView.Camera, eye: Double?) {
                let a = hangar.world(u: from.u, v: from.v), b = hangar.world(u: at.u, v: at.v)
                return (name, GroundView.Camera(x: a.x, y: a.y, z: 0, yaw: atan2(b.x - a.x, b.y - a.y),
                                                pitch: pitch * radians), nil)
            }
            let door = shed.doorSide, half = shed.depth / 2
            views.append(look("hangar", from: (12, door * (half + 45)), at: (0, 0), pitch: 4))
            views.append(look("hangar-inside", from: (-5, -door * (half - 4)), at: (2, door * half), pitch: 7))
            // `hangar-wall` 2 m out from the side wall by the shack, along the blockwork at a glance.
            let side = shed.span / 2
            views.append(look("hangar-wall", from: (side + 2, door * (half - 3)), at: (side - 3, door * (half - 14)), pitch: 2))
            // Close-ups for the maps' sharpness: `hangar-leaf` 3 m in front of a rusty door leaf;
            // `hangar-gable` out on the apron, up at the gable over the door; `hangar-roof` inside,
            // up at the roof's underside.
            views.append(look("hangar-leaf", from: (10, door * (half + 3)), at: (10, door * half), pitch: 8))
            views.append(look("hangar-gable", from: (-3, door * (half + 14)), at: (0, door * half), pitch: 24))
            views.append(look("hangar-roof", from: (4, door * 2), at: (4, door * 8), pitch: 55))
        }
        if let tank = IslandSource.bundle()?.structures().first(where: { $0.kind == "fuel-tank" }) {
            // `fuel-tank` out on the apron 14 m in front of it, off to one side; `fuel-tank-close`
            // by the dispenser; `fuel-dispenser` 2.2 m in front of the dispenser's face, down at
            // its meter and label (texture sharpness); `fuel-farm` back across the apron at the
            // tank and the hangar.
            func look(_ name: String, from: (u: Double, v: Double), at: (u: Double, v: Double), pitch: Double)
                -> (name: String, camera: GroundView.Camera, eye: Double?) {
                let a = tank.world(u: from.u, v: from.v), b = tank.world(u: at.u, v: at.v)
                return (name, GroundView.Camera(x: a.x, y: a.y, z: 0, yaw: atan2(b.x - a.x, b.y - a.y),
                                                pitch: pitch * radians), nil)
            }
            views.append(look("fuel-tank", from: (-7, 15), at: (0, 0), pitch: 2))
            views.append(look("fuel-tank-close", from: (6.5, 7.5), at: (1.5, 1), pitch: -6))
            views.append(look("fuel-dispenser", from: (2.3, 6.25), at: (2.3, 4.05), pitch: -14))
            views.append(look("fuel-farm", from: (10, 45), at: (-12, 0), pitch: 3))
        }
        if let pole = IslandSource.bundle()?.structures().first(where: { $0.kind == "floodlight" }) {
            // `floodlight` out on the apron in its beam, looking back at the pole and the hangar;
            // `floodlight-pole` close under it, up at the lamps and the panel; `floodlight-apron`
            // from beside it, along its beam over the apron to the hangar and the tank.
            func look(_ name: String, from: (u: Double, v: Double), at: (u: Double, v: Double), pitch: Double)
                -> (name: String, camera: GroundView.Camera, eye: Double?) {
                let a = pole.world(u: from.u, v: from.v), b = pole.world(u: at.u, v: at.v)
                return (name, GroundView.Camera(x: a.x, y: a.y, z: 0, yaw: atan2(b.x - a.x, b.y - a.y),
                                                pitch: pitch * radians), nil)
            }
            views.append(look("floodlight-pole", from: (-4, 6), at: (0, 0), pitch: 40))
            views.append(look("floodlight-apron", from: (-3, -4), at: (0, 30), pitch: -4))
            if let apron = IslandSource.bundle()?.structures().first(where: { $0.kind == "apron" }) {
                // `floodlight` from the apron's runway side, back at the pole, the hangar's door
                // and the tank (the hangar stands on the apron's far side from the runway).
                let side: Double = (IslandSource.bundle()?.structures().first { $0.kind == "hangar" })
                    .map { apron.local(x: $0.x, y: $0.y).v > 0 ? 1 : -1 } ?? 1
                let a = apron.world(u: -35, v: -32 * side)
                views.append(("floodlight", GroundView.Camera(x: a.x, y: a.y, z: 0, yaw: atan2(pole.x - a.x, pole.y - a.y),
                                                              pitch: 5 * radians), nil))
            }
        }
        if let shack = IslandSource.bundle()?.structures().first(where: { $0.kind == "pilot-shack" }) {
            // `pilot-shack` out on the apron 14 m in front of it, off to the door's side, the
            // mast and the hangar beside it in view; `pilot-shack-door` 4 m out from the door,
            // up a little at the lamp; `pilot-shack-apron` back across the apron from the
            // runway side, the shack's door light and the floodlight both in view.
            func look(_ name: String, from: (u: Double, v: Double), at: (u: Double, v: Double), pitch: Double,
                      eye: Double? = nil) -> (name: String, camera: GroundView.Camera, eye: Double?) {
                let a = shack.world(u: from.u, v: from.v), b = shack.world(u: at.u, v: at.v)
                return (name, GroundView.Camera(x: a.x, y: a.y, z: 0, yaw: atan2(b.x - a.x, b.y - a.y),
                                                pitch: pitch * radians), eye)
            }
            views.append(look("pilot-shack", from: (8, 15), at: (-1, 0), pitch: 8))
            views.append(look("pilot-shack-door", from: (2.8, 5.5), at: (1.5, 1.6), pitch: 6))
            // `pilot-shack-wall` off the front's window end, along the blockwork past the window.
            views.append(look("pilot-shack-wall", from: (-3.8, 3.0), at: (0.5, 1.6), pitch: 0))
            // Inside, at eye height on its floor (0.3 m up): `pilot-shack-inside` just in the
            // door, at the desk and the radio; `pilot-shack-out` from by the radio out of the door.
            views.append(look("pilot-shack-inside", from: (1.6, 1.0), at: (-0.2, -1.3), pitch: -12, eye: 2.0))
            views.append(look("pilot-shack-out", from: (-1.9, -0.7), at: (1.5, 1.6), pitch: -6, eye: 2.0))
            // The hangar's side of the shack (it stands on either, as the apron is turned).
            let toward: Double = (IslandSource.bundle()?.structures().first { $0.kind == "hangar" })
                .map { shack.local(x: $0.x, y: $0.y).u < 0 ? 1 : -1 } ?? 1
            views.append(look("pilot-shack-apron", from: (-8 * toward, 38), at: (-25 * toward, 0), pitch: 3))
        }
        if let tower = IslandSource.bundle()?.structures().first(where: { $0.kind == "control-tower" }) {
            // The control tower (models/control_tower.py; u its x, v its front, minus its y):
            // `control-tower` out on the apron, up at it; `control-tower-door` at its front door;
            // inside at eye height on each floor: `-office` (ground floor), `-stairs` (the foot
            // of the first flight, up it), `-radio` (first floor), `-cab` (out over the console
            // to the runway), `-console` (along the cab's console from a crouch, its joints) and
            // `-catwalk` (along its west side).
            func look(_ name: String, from: (u: Double, v: Double), at: (u: Double, v: Double), pitch: Double,
                      floor: Double? = nil) -> (name: String, camera: GroundView.Camera, eye: Double?) {
                let a = tower.world(u: from.u, v: from.v), b = tower.world(u: at.u, v: at.v)
                return (name, GroundView.Camera(x: a.x, y: a.y, z: 0, yaw: atan2(b.x - a.x, b.y - a.y),
                                                pitch: pitch * radians), floor.map { $0 + 1.6 })
            }
            views.append(look("control-tower", from: (14, 26), at: (0, 0), pitch: 14))
            views.append(look("control-tower-door", from: (-1.6, 8), at: (-1.6, 0), pitch: 4))
            views.append(look("control-tower-office", from: (-0.5, 3.0), at: (-3, -1), pitch: -5, floor: 0.15))
            views.append(look("control-tower-stairs", from: (3.1, 3.3), at: (3.1, -2), pitch: 22, floor: 0.15))
            views.append(look("control-tower-radio", from: (0.5, 2.5), at: (-2, -3.3), pitch: -8, floor: 3.15))
            views.append(look("control-tower-cab", from: (0.5, -2.5), at: (0, 6), pitch: -6, floor: 9.15))
            views.append(look("control-tower-console", from: (-0.8, 2.6), at: (0.75, 4), pitch: -10, floor: 8.65))
            views.append(look("control-tower-catwalk", from: (-4.6, -3.5), at: (-4.6, 6), pitch: -4, floor: 9.15))
        }
        if let barracks = IslandSource.bundle()?.structures().first(where: { $0.kind == "barracks" }) {
            // The barracks (models/barracks.py, from the building kit; u its x, v its front,
            // minus its y): `barracks` out on the apron in front of it; `barracks-tower` further
            // off, the control tower beside it; `barracks-door` at its front door; inside at eye
            // height on its floor: `-dorm` along the bunks to the west end, `-roof` up at the
            // roof's underside, `-nco` from the dormitory through the partition's door.
            func look(_ name: String, from: (u: Double, v: Double), at: (u: Double, v: Double), pitch: Double,
                      floor: Double? = nil) -> (name: String, camera: GroundView.Camera, eye: Double?) {
                let a = barracks.world(u: from.u, v: from.v), b = barracks.world(u: at.u, v: at.v)
                return (name, GroundView.Camera(x: a.x, y: a.y, z: 0, yaw: atan2(b.x - a.x, b.y - a.y),
                                                pitch: pitch * radians), floor.map { $0 + 1.6 })
            }
            views.append(look("barracks", from: (7, 16), at: (0, 0), pitch: 7))
            views.append(look("barracks-tower", from: (-6, 30), at: (10, 0), pitch: 6))
            views.append(look("barracks-door", from: (-1.5, 7.5), at: (-1.5, 0), pitch: 3))
            views.append(look("barracks-dorm", from: (0.5, 0.5), at: (-5, 0.3), pitch: -8, floor: 0.3))
            views.append(look("barracks-roof", from: (1.5, 0.2), at: (-4, 0), pitch: 28, floor: 0.3))
            views.append(look("barracks-nco", from: (1.4, 1.8), at: (5, 0.5), pitch: -6, floor: 0.3))
        }
        if let chocks = IslandSource.bundle()?.structures().first(where: { $0.kind == "chocks" }),
           let hangar = IslandSource.bundle()?.structures().first(where: { $0.kind == "hangar" }),
           let shed = Hangar(hangar) {
            // `chocks` standing over them, looking down; `chocks-door` further out on the apron,
            // the chocks and tow bar in front of the hangar's door.
            let at = hangar.local(x: chocks.x, y: chocks.y), door = shed.doorSide
            func look(_ name: String, out: Double, side: Double, pitch: Double)
                -> (name: String, camera: GroundView.Camera, eye: Double?) {
                let a = hangar.world(u: at.u + side, v: at.v + door * out)
                return (name, GroundView.Camera(x: a.x, y: a.y, z: 0, yaw: atan2(chocks.x - a.x, chocks.y - a.y),
                                                pitch: pitch * radians), nil)
            }
            views.append(look("chocks", out: 2.6, side: 1.2, pitch: -32))
            views.append(look("chocks-door", out: 11, side: 3, pitch: -4))
        }
        if let cart = IslandSource.bundle()?.structures().first(where: { $0.kind == "extinguisher-cart" }) {
            // `extinguisher-cart` a few metres in front of it, down a little at its label and
            // hose, the floodlight pole behind; `extinguisher-cart-wide` out on the apron, the
            // cart at the pole's foot and the whole pole.
            func look(_ name: String, from: (u: Double, v: Double), at: (u: Double, v: Double), pitch: Double)
                -> (name: String, camera: GroundView.Camera, eye: Double?) {
                let a = cart.world(u: from.u, v: from.v), b = cart.world(u: at.u, v: at.v)
                return (name, GroundView.Camera(x: a.x, y: a.y, z: 0, yaw: atan2(b.x - a.x, b.y - a.y),
                                                pitch: pitch * radians), nil)
            }
            views.append(look("extinguisher-cart", from: (1.1, 3.0), at: (0, 0), pitch: -14))
            views.append(look("extinguisher-cart-wide", from: (5, 16), at: (-0.5, 0), pitch: 9))
        }
        if let yard = IslandSource.bundle()?.structures().first(where: { $0.properties["piece"] == "cargo-container" }) {
            // `cargo` out on the apron, the container with the crates and pallets off its end;
            // `cargo-close` nearer, along the row of crates.
            func look(_ name: String, from: (u: Double, v: Double), at: (u: Double, v: Double), pitch: Double)
                -> (name: String, camera: GroundView.Camera, eye: Double?) {
                let a = yard.world(u: from.u, v: from.v), b = yard.world(u: at.u, v: at.v)
                return (name, GroundView.Camera(x: a.x, y: a.y, z: 0, yaw: atan2(b.x - a.x, b.y - a.y),
                                                pitch: pitch * radians), nil)
            }
            views.append(look("cargo", from: (10, -14), at: (2, 0), pitch: 2))
            views.append(look("cargo-close", from: (8.5, -4.5), at: (4.5, 0), pitch: -2))
        }
        // Every kit building on the island (KitBuildings): `NAME-front` and `NAME-in`.
        for s in IslandSource.bundle()?.structures() ?? [] where KitBuildings.names.contains(s.kind) {
            for v in KitBuildings.views {
                let c = s.look(from: v.from, at: v.at)
                views.append(("\(s.kind)-\(v.suffix)", GroundView.Camera(x: c.x, y: c.y, z: 0, yaw: c.yaw, pitch: v.pitch * radians),
                              v.eye))
            }
        }
        return views
    }

    /// `--lamps off|hps|lps`: keep the lamps dark, or light the sodium ones with that type
    /// (the pilot shack's incandescent door bulb stays as it is). `--headlamps off`: the
    /// walker's eyes give no light (Headlamps); `--headlamp-shadows off`: plants and the ground cast
    /// none in it; `--floodlight-shadows off`: nor in the floodlight's. `--rooms off`: every building drawn whole, and
    /// everything outdoors from inside one, to compare (BuildingCulling).
    static func configure(_ renderer: TerrainRenderer) {
        if option("--headlamps") == "off" { renderer.headlamps = false }
        if option("--headlamp-shadows") == "off" { renderer.beamShadows = false }
        if option("--floodlight-shadows") == "off" { renderer.floodShadows = false }
        if option("--rooms") == "off" { renderer.roomCulling = false }
        switch option("--lamps") {
        case "off": renderer.lampsOff = true
        case let name?: renderer.lampType = SodiumLamp(rawValue: name)
        case nil: break
        }
    }

    /// The automatic viewpoints (summit, ridge, coast, pali…) picked on `height`.
    static func viewpoints(_ height: Grid) -> [Viewpoints.Named] {
        // Viewpoint picking needs drainage area; one routing step on a copy gives it.
        var copy = height
        var params = StreamPower.Params()
        params.randomRouting = false
        params.erodibility = 0
        params.diffusivity = 0
        let area = StreamPower.step(&copy, params: params).area

        // islandgen writes the flank collapse's scarp next to height.r32.
        var scarp: FlankCollapse.Scarp?
        if let dir = IslandSource.inputDirectory {
            let url = dir.appendingPathComponent("scarp.json")
            if let data = try? Data(contentsOf: url),
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: Double],
               let x = json["x"], let y = json["y"], let direction = json["direction"] {
                scarp = FlankCollapse.Scarp(x: x, y: y, direction: direction)
                scarp?.halfLength = json["halfLength"] ?? 9000
            }
        }
        return Viewpoints.automatic(height: height, drainageArea: area, scarp: scarp)
    }

    /// `--aa off` draws without antialiasing; `--aa taa` (the default) with our temporal
    /// antialiasing; `--scale X` at X of the output size, upscaled by MetalFX.
    /// Most pixels a frame is drawn at before it is upscaled to the output: `--pixel-budget 2560x1440`
    /// (or a pixel count), or `--pixel-budget off` for the output's own size.
    static func pixelBudget(default fallback: Int?) -> Int? {
        guard let value = option("--pixel-budget") else { return fallback }
        if value == "off" { return nil }
        let dims = value.split(separator: "x").compactMap { Int($0) }
        if dims.count == 2 { return dims[0] * dims[1] }
        if let count = Int(value) { return count }
        print("ignoring --pixel-budget \(value): expected WxH, a pixel count or off")
        return fallback
    }

    static func antialiasing() -> TerrainRenderer.Antialiasing {
        if let scale = option("--scale").flatMap(Double.init) { return .upscaled(Swift.min(Swift.max(scale, 0.5), 1)) }
        return option("--aa") == "off" ? .off : .temporal
    }

    static func run(outDir: String) {
        let out = URL(fileURLWithPath: outDir, isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
            guard let device = MTLCreateSystemDefaultDevice() else { throw RendererError.setup("no Metal device") }
            let (tiles, clouds) = IslandSource.terrain()
            let requested: TerrainRenderer.Shadows = option("--shadows") == "horizon" ? .horizonMap : .rayTraced
            let renderer = try TerrainRenderer(device: device, colorFormat: .bgra8Unorm_srgb,
                                               depthFormat: .depth32Float, terrain: tiles,
                                               shadows: requested, clouds: clouds,
                                               detailMaps: IslandSource.detailMaps(),
                                               fineDetail: option("--detail") != "off",
                                               flora: IslandSource.floraMaps(),
                                               groundCover: GroundCoverSettings(arguments: CommandLine.arguments),
                                               antialiasing: antialiasing(),
                                           structures: IslandSource.structures(),
                                           structureUpkeep: Snapshots.option("--upkeep").flatMap(Float.init) ?? 0)
            renderer.jitterSign = option("--jitter-sign").flatMap(Float.init) ?? 1
            // Snapshots draw at --size unless a budget is given, to time the upscaled path.
            renderer.maxDrawnPixels = pixelBudget(default: nil)
            renderer.walkSpeed = option("--walk").flatMap(Double.init) ?? 0
            if option("--parallax") == "off" { renderer.parallax.x = 0 }
            if option("--bark-parallax") == "off" { renderer.barkParallax.x = 0 }
            if let cover = option("--cirrus").flatMap(Double.init) { renderer.cirrusCoverage = cover }
            if option("--reflections") == "off" { renderer.seaReflections = false }
            Snapshots.configure(renderer)
            print("shadows: \(renderer.shadows.rawValue); antialiasing: \(renderer.antialiasing)")
            // Viewpoints are picked on the overview; the camera then stands on the full-detail ground.
            let height = try tiles.grid(level: tiles.overviewLevel())
            let dims = option("--size")?.split(separator: "x").compactMap { Int($0) } ?? []
            let (width, rows) = dims.count == 2 ? (dims[0], dims[1]) : (1280, 720)
            var timings = "view,time,gpu_ms,depth_ms,clouds_ms,shade_ms,nodes,tiles,trees,tree_tris,rays_ms,lamps_ms,surfaces_ms,post_ms\n"
            let day = option("--day").flatMap { Int($0) } ?? SunPath.defaultDay
            let hours = option("--time")?.split(separator: ",").compactMap { Double($0) } ?? []
            let only = option("--views")?.split(separator: ",").map(String.init)
            let sea = CommandLine.arguments.contains("--ocean-views") ? oceanViews.map {
                (name: $0.name, camera: GroundView.Camera(x: $0.x, y: $0.y, z: 0, yaw: $0.yaw * .pi / 180, pitch: $0.pitch * .pi / 180),
                 eye: Optional($0.eye))
            } : []
            var views = viewpoints(height).map { (name: $0.name, camera: $0.camera, eye: Double?.none) } + structureViews()
                + cameras() + sea
            let scene = ThirdPerson.enabled ? WalkerScene(renderer: renderer, structures: IslandSource.structures()) : nil
            if let scene {
                views += ThirdPerson.views(renderer: renderer, scene: scene, overview: height, named: views)
                for v in views where v.name.hasPrefix("tp-") {
                    print(String(format: "  third-person view %@ at %.1f, %.1f yaw %.0f°", v.name, v.camera.x, v.camera.y,
                                 v.camera.yaw * 180 / .pi))
                }
            }
            for view in views where only?.contains(view.name) ?? true {
                var c = view.camera
                renderer.prepareGround(x: c.x, y: c.y)
                // On a structure's graded ground the walker must stand on its grade line: how far
                // the ground it reads (the fine detail) strays from it within 150 m of the camera.
                let structures = IslandSource.structures()
                if !structures.isEmpty {
                    let map = StructureMap(structures)
                    var worst = 0.0, count = 0
                    for j in -30...30 {
                        for i in -30...30 {
                            let x = c.x + Double(i) * 5, y = c.y + Double(j) * 5
                            guard let grade = map.sample(x: x, y: y).gradeHeight else { continue }
                            worst = Swift.max(worst, abs(renderer.groundHeight(x: x, y: y) - grade))
                            count += 1
                        }
                    }
                    if count > 0 { print(String(format: "  %@: walker ground vs grade line at %d graded points: worst %.4f m", view.name, count, worst)) }
                }
                // Over the sea, the eye height is above the water (a boat), not the floor.
                c.z = Swift.max(renderer.groundHeight(x: c.x, y: c.y), Double(renderer.seaLevel)) + (view.eye ?? option("--eye").flatMap(Double.init) ?? 1.7)
                // Clear of a steep wall beside the eye, as the walker keeps it.
                c.z = Swift.max(c.z, Walker(x: c.x, y: c.y, ground: renderer.groundHeight).eyeZ(ground: renderer.groundHeight))
                if let degrees = option("--pitch").flatMap(Double.init) { c.pitch = -degrees * .pi / 180 }
                var forward = SIMD3<Float>(Float(sin(c.yaw) * cos(c.pitch)), Float(cos(c.yaw) * cos(c.pitch)), Float(sin(c.pitch)))
                renderer.walkerPose = nil
                renderer.rig = nil
                if let scene {
                    // The body on the ground at the camera, the chase camera behind it.
                    let shot = ThirdPerson.shot(c, scene: scene, floor: ThirdPerson.floors[view.name])
                    c.x = shot.eye.x
                    c.y = shot.eye.y
                    c.z = shot.eye.z
                    forward = shot.forward
                    // `--body off`: the same camera without the body (for timing what it costs).
                    renderer.walkerPose = option("--body") == "off" ? nil : shot.pose
                    if renderer.walkSpeed != 0 || ThirdPerson.drop > 0 || ThirdPerson.stand != nil {
                        renderer.rig = ThirdPerson.rig(from: (shot.body, shot.camera), yaw: view.camera.yaw,
                                                       speed: renderer.walkSpeed, scene: scene)
                    }
                    print(String(format: "  %@: body at %.1f, %.1f, %.2f (%@, slope %.0f°, depth %.2f m), camera %.1f m back",
                                 view.name, shot.body.position.x, shot.body.position.y, shot.body.position.z,
                                 shot.body.state.rawValue, shot.body.slope, shot.body.depth,
                                 simd_distance(shot.eye, shot.body.position + SIMD3(0, 0, ChaseCamera.pivotHeight))))
                }
                // nil: the reference sun.
                for hour in hours.isEmpty ? [nil] : hours.map(Optional.some) {
                    var name = "app-\(view.name)"
                    if let hour {
                        renderer.light = SunPath.light(hour: hour, day: day)
                        renderer.hour = hour
                        renderer.day = day
                        // The same wind state for every viewpoint at a given hour.
                        renderer.clock = hour * 3600
                        let minutes = Int((hour * 60).rounded())
                        name += String(format: "-%02d%02d", minutes / 60, minutes % 60)
                        // Frames seconds apart (a sequence of the surf) get the seconds too.
                        let seconds = hour * 3600 - Double(minutes * 60)
                        if abs(seconds) > 0.01 { name += String(format: "%+06.1fs", seconds) }
                    } else {
                        renderer.light = .reference
                    }
                    let warm = option("--warm").flatMap(Double.init) ?? 0
                    let sequence = option("--sequence")?.split(separator: ",").compactMap { Double($0) } ?? []
                    if sequence.count == 2, hour != nil {
                        let frames = try renderer.snapshotSequence(width: width, height: rows, eye: SIMD3(c.x, c.y, c.z),
                                                                   forward: forward, count: Int(sequence[0]),
                                                                   step: sequence[1], warmup: warm)
                        for (k, rgb) in frames.enumerated() {
                            let url = out.appendingPathComponent(name + String(format: "-f%03d.png", k))
                            try Data(PNG.encode(rgb: rgb, width: width, height: rows)).write(to: url)
                            print("wrote \(url.path)")
                        }
                        continue
                    }
                    let rgb = try renderer.snapshot(width: width, height: rows, eye: SIMD3(c.x, c.y, c.z), forward: forward,
                                                    warmup: warm)
                    let url = out.appendingPathComponent(name + ".png")
                    try Data(PNG.encode(rgb: rgb, width: width, height: rows)).write(to: url)
                    let s = renderer.stats
                    // Depth, clouds, then the shading: sun rays, lamps, surfaces and the resolve.
                    let p = s.passMilliseconds.count == 6 ? s.passMilliseconds : Array(repeating: 0, count: 6)
                    let shading = p[2...].reduce(0, +)
                    print(String(format: "wrote %@ (GPU %.1f ms: depth %.1f, clouds %.1f, shading %.1f = rays %.1f + lamps %.1f + surfaces %.1f + resolve %.1f; %d nodes, %d tiles, %d trees, %.1fM tree tris; shadow casters %@)",
                                 url.path, s.gpuMilliseconds, p[0], p[1], shading, p[2], p[3], p[4], p[5], s.nodes, s.residentTiles,
                                 s.floraInstances, Double(s.floraTriangles) / 1e6,
                                 s.shadowCasters.map { String(format: "%d/%.1fM", $0.instances, Double($0.triangles) / 1e6) }
                                     .joined(separator: " ")))
                    if s.coverBlades != (0, 0) { print("  cover blades \(s.coverBlades.0) + \(s.coverBlades.1), clusters \(s.coverClusters)") }
                    print("  ocean nodes \(s.oceanNodes), building triangles \(s.buildingTriangles)")
                    timings += String(format: "%@,%@,%.2f,%.2f,%.2f,%.2f,%d,%d,%d,%d,%.2f,%.2f,%.2f,%.2f\n", view.name,
                                      hour.map { String($0) } ?? "reference",
                                      s.gpuMilliseconds, p[0], p[1], shading, s.nodes, s.residentTiles,
                                      s.floraInstances, s.floraTriangles, p[2], p[3], p[4], p[5])
                }
            }
            try timings.write(to: out.appendingPathComponent("timings.csv"), atomically: true, encoding: .utf8)
        } catch {
            print("snapshot failed: \(error)")
            exit(1)
        }
    }
}
#endif
