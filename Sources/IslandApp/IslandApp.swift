#if os(macOS)
import AppKit
import MetalKit
import SwiftUI
import simd
import Engine
import IslandCore
import IslandGen
import Walker

// Launch with `swift run -c release IslandApp [path/to/island.bundle | path/to/height.r32]`.
// With a bundle or .r32 from islandgen it shows that island; otherwise it bakes a quick 512² one.
// `--snapshot DIR` renders the automatic viewpoints offscreen to DIR/app-*.png and exits.
// Controls (third person, the default): the mouse is captured and turns the chase camera; WASD
// walk (relative to the camera; the body turns to face its travel), Shift runs (4.5 m/s), Shift
// tapped twice and held sprints (6.3 m/s, a scaled-up macaque's flat-out gallop, on ground up
// to 25°, turning wider), the scroll
// wheel sets the camera's distance (1.5–8 m). Slopes over 40° are scrambled (half speed, down
// to under a third at 55°), over 55° block (up or down); on ground over 58° the body slides
// back down, scrabbling, until under 50°; steps up to 0.4 m are climbed, ledges, drops and
// gaps up to 1 m hopped (not up a face steeper than 55° over 2 m);
// the sea is waded up to 0.9 m deep. V toggles first person (eye in the head, the body
// following the mouse). Holding the left button looks freely: the camera orbits while WASD keep
// the heading they had at the press; let go and it swings back behind the body in half a second.
// Esc releases the mouse, a click captures it again (that click only captures; dragging looks
// while released). G shows the body's state, slope, water depth and speed in the title bar.
// F toggles fly mode, a debug camera (Space/C up/down, Shift faster); leaving it drops the
// body from up to 3 m onto the ground under the camera. Ledges and gaps up to 1 m are hopped
// (a crouch, the hind legs pushing off, hands landing first); falls land absorbed, a hard one
// (over about 2 m) pausing it for a moment. Holding Q stands it up on its hind legs (0.8 s): it
// stands, looking about, or shuffles at up to 0.5 m/s, the camera rising with it; letting go
// (or Shift, or ground over 30°, or water over 0.5 m deep) puts it back down on all fours. [ and ] move the time of day, T lets time run (an hour every 20 s). `--time 16.5` starts at
// 16:30 local solar time, `--day N` picks the day of year, `--shadows horizon` skips ray tracing,
// `--view coast` starts at that snapshot viewpoint (summit, ridge, coast, pali), `--camera X,Y,YAW,PITCH`
// (metres, degrees) at that spot, and `--flora off` draws no trees. `--cover off` draws no grasses and
// sedges; `--cover-range M` (default 50) and `--cover-density X` (default 1) tune them.
// `--parallax off` draws the ground textures, the near trunks' bark and the block walls' joints flat; P toggles that live (ISLAND_PARALLAX
// and ISLAND_BARK_PARALLAX tune them). `--bark-parallax off` flattens only the bark.
// R puts the body on the airstrip, on the centreline short of the runway looking down it (on foot).
// L opens the landmark selector: every structure the site planner placed (the airstrip, apron,
// hangar, control tower, cargo yard, shipwreck…, read from the bundle's structures.json), each
// a teleport on foot; arrows and Return or 1–9 pick one, Esc or L closes it.
// From dusk to dawn the walker's eyes are headlamps lighting the way (Headlamps); H switches
// them off and on, `--headlamps off` starts with them off.
// `--view airstrip` (or `--camera airstrip`) starts at the runway's threshold looking down it; `--structures off`
// draws the island as if it had none (its heights stay graded), `--models off` without the Blender models they name; `--lamps off|hps|lps` keeps the
// apron floodlight dark or swaps its sodium lamps (high or low pressure); `--upkeep 1` keeps structures whose bundle doesn't say
// maintained (default 0: abandoned, cracked and overgrown).
// Frames are drawn at no more than 2560×1440 pixels and upscaled to the window, so a Retina screen
// costs what 1440p does: `--pixel-budget 1920x1080` (or `off`) changes that. `--screen N` opens the
// window filling screen N (0 is the built-in one on a laptop), and `--frame-log` prints the
// drawable's size, its scale factor and the mean GPU time every two seconds.

@main
struct IslandApp: App {
    init() {
        if let i = CommandLine.arguments.firstIndex(of: "--snapshot"), i + 1 < CommandLine.arguments.count {
            Snapshots.run(outDir: CommandLine.arguments[i + 1])
            exit(0)
        }
        // Line by line, so the log can be followed in a file.
        if CommandLine.arguments.contains("--frame-log") { setlinebuf(stdout) }
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    var body: some Scene {
        WindowGroup("Island Walker") {
            GameView()
                .frame(minWidth: 960, minHeight: 600)
        }
    }
}

/// The island with the landmark selector (L) over it.
struct GameView: View {
    @StateObject private var picker = LandmarkPicker()

    var body: some View {
        ZStack(alignment: .topLeading) {
            TerrainView(picker: picker)
            LandmarkMenu(picker: picker)
        }
    }
}

struct TerrainView: NSViewRepresentable {
    let picker: LandmarkPicker

    func makeCoordinator() -> Coordinator { Coordinator(picker: picker) }

    func makeNSView(context: Context) -> InputMTKView {
        let view = InputMTKView(frame: .zero, device: MTLCreateSystemDefaultDevice())
        view.colorPixelFormat = .bgra8Unorm_srgb
        // The renderer keeps its own depth buffer: the cloud pass reads it.
        view.depthStencilPixelFormat = .invalid
        view.clearColor = TerrainRenderer.skyClearColor
        view.preferredFramesPerSecond = 120
        context.coordinator.attach(view)
        return view
    }

    func updateNSView(_ nsView: InputMTKView, context: Context) {}
}

/// MTKView that records keyboard and mouse state for the walker.
final class InputMTKView: MTKView {
    var keys = Set<UInt16>()
    var shift = false
    var lookDelta = SIMD2<Double>(0, 0)
    /// Scroll since the last frame (points; positive: towards the user, pulling the camera in).
    var scroll = 0.0
    /// The mouse is hidden and held still while it turns the camera; Esc lets it go.
    private(set) var captured = false
    /// The left button held while captured: free look (the first click after Esc only captures).
    private(set) var leftDown = false
    /// Sees key and mouse-down events first (the landmark selector while it is open); true
    /// takes the event.
    var intercept: ((NSEvent) -> Bool)?

    override var acceptsFirstResponder: Bool { true }

    func capture() {
        guard !captured, window?.isKeyWindow == true else { return }
        captured = true
        NSCursor.hide()
        CGAssociateMouseAndMouseCursorPosition(0)
    }

    func release() {
        guard captured else { return }
        captured = false
        leftDown = false
        CGAssociateMouseAndMouseCursorPosition(1)
        NSCursor.unhide()
    }

    @objc func windowResigned(_ note: Notification) { release() }

    override func viewDidMoveToWindow() {
        window?.makeFirstResponder(self)
        window?.acceptsMouseMovedEvents = true
        if let window {
            NotificationCenter.default.addObserver(self, selector: #selector(windowResigned),
                                                   name: NSWindow.didResignKeyNotification, object: window)
            // Captured from the start, once the window is in front.
            DispatchQueue.main.async { [weak self] in self?.capture() }
        }
        // `--screen N`: fill that screen's visible area, for comparing displays.
        if let window, let n = Snapshots.option("--screen").flatMap(Int.init), NSScreen.screens.indices.contains(n) {
            DispatchQueue.main.async { window.setFrame(NSScreen.screens[n].visibleFrame, display: true) }
        }
    }
    override func keyDown(with event: NSEvent) {
        if intercept?(event) == true { return }
        if event.keyCode == 53 { release(); return }  // Esc
        keys.insert(event.keyCode)
    }
    override func keyUp(with event: NSEvent) { keys.remove(event.keyCode) }
    override func flagsChanged(with event: NSEvent) { shift = event.modifierFlags.contains(.shift) }
    override func mouseDown(with event: NSEvent) {
        if intercept?(event) == true { return }
        if captured { leftDown = true } else { capture() }
    }
    override func mouseUp(with event: NSEvent) { leftDown = false }
    override func mouseMoved(with event: NSEvent) {
        if captured { lookDelta += SIMD2(Double(event.deltaX), Double(event.deltaY)) }
    }
    override func mouseDragged(with event: NSEvent) {
        lookDelta += SIMD2(Double(event.deltaX), Double(event.deltaY))
    }
    override func scrollWheel(with event: NSEvent) {
        // Trackpads report points, wheels lines.
        scroll += Double(event.scrollingDeltaY) * (event.hasPreciseScrollingDeltas ? 1 : 10)
    }
}

final class Coordinator: NSObject, MTKViewDelegate {
    var renderer: TerrainRenderer?
    /// The fly camera (F), and before the body is placed where it starts.
    var walker: Walker?
    /// The walker's body and the camera that follows it (third person, or first with V).
    var body: Body?
    var camera = ChaseCamera(yaw: 0, pitch: -0.12)
    var scene: WalkerScene?
    var animator = BodyAnimator()
    var debugOverlay = false
    var vWasDown = false
    var gWasDown = false
    var hWasDown = false
    var flying = false
    var flyHeight = 0.0
    /// The chase camera's eye last frame (where F starts flying from).
    var lastEye: SIMD3<Double>?
    var lastTime = CACurrentMediaTime()
    /// Shift double-tapped and held: the sprint.
    var sprintKey = SprintTrigger()
    var sprinting = false
    var fWasDown = false
    var tWasDown = false
    var pWasDown = false
    var rWasDown = false
    /// Where R puts the walker: the `airstrip` snapshot view, read from the bundle once.
    lazy var airstripView = Snapshots.structureViews().first { $0.name == "airstrip" }
    /// The landmark selector (L) and the island's landmarks, read from the bundle once.
    let picker: LandmarkPicker
    lazy var landmarks = Landmarks.list(IslandSource.structures())
    weak var inputView: InputMTKView?
    var savedParallax: Float = 1
    /// Local solar time of day and day of year; the sun follows them.
    var hour = 9.5
    var day = SunPath.defaultDay
    var timeRuns = false
    var shownMinute = -1
    var shownTick = -1
    var litHour = -1.0
    /// `--frame-log`: GPU times since the last line printed.
    let frameLog = CommandLine.arguments.contains("--frame-log")
    var loggedMs: [Double] = []
    var lastLog = CACurrentMediaTime()

    // macOS virtual key codes
    let kW: UInt16 = 13, kA: UInt16 = 0, kS: UInt16 = 1, kD: UInt16 = 2
    let kF: UInt16 = 3, kSpace: UInt16 = 49, kC: UInt16 = 8
    let kP: UInt16 = 35, kR: UInt16 = 15, kV: UInt16 = 9, kG: UInt16 = 5
    let kT: UInt16 = 17, kLeftBracket: UInt16 = 33, kRightBracket: UInt16 = 30, kQ: UInt16 = 12
    let kL: UInt16 = 37, kH: UInt16 = 4

    init(picker: LandmarkPicker) {
        self.picker = picker
        super.init()
        picker.onPick = { [weak self] i in self?.go(toLandmark: i) }
        picker.onClose = { [weak self] in
            guard let view = self?.inputView else { return }
            view.window?.makeFirstResponder(view)
            view.capture()
        }
    }

    /// The stance for the debug overlay.
    static func describe(_ s: Body.Stance) -> String {
        switch s {
        case .fours: return "on all fours"
        case .rising(let p): return String(format: "rising %.0f%%", p * 100)
        case .upright: return "upright"
        case .lowering(let p): return String(format: "lowering %.0f%%", p * 100)
        }
    }

    func attach(_ view: InputMTKView) {
        view.delegate = self
        inputView = view
        view.intercept = { [weak self, weak view] event in
            guard let self, let view else { return false }
            if self.picker.open {
                if event.type == .keyDown {
                    self.picker.handle(keyCode: event.keyCode, characters: event.charactersIgnoringModifiers)
                } else {
                    // A click beside the menu closes it.
                    self.picker.close()
                }
                return true
            }
            guard event.type == .keyDown, event.keyCode == self.kL, !event.isARepeat else { return false }
            // L: the selector; the walker stops and the mouse is let go to click in it.
            view.keys.removeAll()
            view.release()
            self.picker.show(self.landmarks.map(\.name))
            return true
        }
        guard let device = view.device else { return }
        let (tiles, clouds) = IslandSource.terrain()
        let requested: TerrainRenderer.Shadows = Snapshots.option("--shadows") == "horizon" ? .horizonMap : .rayTraced
        do {
            renderer = try TerrainRenderer(device: device, colorFormat: view.colorPixelFormat,
                                           depthFormat: .depth32Float, terrain: tiles,
                                           shadows: requested, clouds: clouds,
                                           detailMaps: IslandSource.detailMaps(),
                                           fineDetail: Snapshots.option("--detail") != "off",
                                           flora: IslandSource.floraMaps(),
                                           groundCover: GroundCoverSettings(arguments: CommandLine.arguments),
                                           antialiasing: Snapshots.antialiasing(),
                                           structures: IslandSource.structures(),
                                           structureUpkeep: Snapshots.option("--upkeep").flatMap(Float.init) ?? 0)
            renderer?.jitterSign = Snapshots.option("--jitter-sign").flatMap(Float.init) ?? 1
            renderer?.maxDrawnPixels = Snapshots.pixelBudget(default: TerrainRenderer.defaultPixelBudget)
            if Snapshots.option("--parallax") == "off" { renderer?.parallax.x = 0 }
            if Snapshots.option("--bark-parallax") == "off" { renderer?.barkParallax.x = 0 }
            if let renderer { Snapshots.configure(renderer) }
        } catch {
            print("renderer failed: \(error)")
            return
        }
        if let renderer { scene = WalkerScene(renderer: renderer, structures: IslandSource.structures()) }
        hour = Snapshots.option("--time").flatMap { Double($0) } ?? hour
        day = Snapshots.option("--day").flatMap { Int($0) } ?? day
        guard let overview = try? tiles.grid(level: tiles.overviewLevel()) else { return }
        // `--camera X,Y,YAW,PITCH[,EYE]` or `--view coast` (or summit, ridge, pali…) starts there,
        // facing that way (with EYE over 3 m, flying that high); `--view airstrip` (or `--camera airstrip`; also airstrip-aerial,
        // airstrip-side) at the island's runway; otherwise at the highest point so the whole island is in view.
        let named = Snapshots.option("--view").flatMap { name in
            Snapshots.viewpoints(overview).first { $0.name == name }.map { (name: $0.name, camera: $0.camera, eye: Double?.none) }
                ?? Snapshots.structureViews().first { $0.name == name }
        }
        if let view = Snapshots.cameras().first ?? named {
            renderer?.prepareGround(x: view.camera.x, y: view.camera.y)
            var w = Walker(x: view.camera.x, y: view.camera.y, ground: ground)
            w.yaw = view.camera.yaw
            w.pitch = view.camera.pitch
            // A fifth value over a few metres (an eye that far above the ground) starts flying there.
            if let eye = view.eye, eye > 3 {
                flying = true
                flyHeight = w.z + eye - w.eyeHeight
                w.z = flyHeight
            }
            walker = w
            if !flying { place(x: w.x, y: w.y, yaw: w.yaw, pitch: w.pitch) }
            return
        }
        var best = 0
        for i in 0..<overview.count where overview.values[i] > overview.values[best] { best = i }
        let sx = (Double(best % overview.width) + 0.5) * overview.cellSize
        let sy = (Double(best / overview.width) + 0.5) * overview.cellSize
        renderer?.prepareGround(x: sx, y: sy)
        walker = Walker(x: sx, y: sy, ground: ground)
        place(x: sx, y: sy, yaw: 0, pitch: -0.12)
    }

    /// Stands the body on the ground at x, y facing yaw, the camera behind it.
    /// Puts the body down at (x, y); `drop` (m) above the ground it falls from (leaving fly mode).
    func place(x: Double, y: Double, yaw: Double, pitch: Double, drop: Double = 0) {
        guard let scene else { return }
        let world = scene.world(near: x, y)
        var b = Body(x: x, y: y, world: world)
        b.heading = yaw
        b.position.z += drop
        body = b
        let firstPerson = camera.firstPerson
        camera = ChaseCamera(yaw: yaw, pitch: Swift.min(pitch, 0.1) - 0.12)
        camera.firstPerson = firstPerson
    }

    func ground(_ x: Double, _ y: Double) -> Double {
        renderer?.groundHeight(x: x, y: y) ?? 0
    }

    /// Puts the walker on foot at (x, y) facing yaw, wherever it was (flying included).
    func teleport(x: Double, y: Double, yaw: Double, pitch: Double) {
        renderer?.prepareGround(x: x, y: y)
        var moved = Walker(x: x, y: y, ground: ground)
        moved.yaw = yaw
        moved.pitch = pitch
        walker = moved
        flying = false
        place(x: x, y: y, yaw: yaw, pitch: pitch)
    }

    /// Snapshot views made by hand for a kind of structure, where the selector lands rather
    /// than the generic approach (the kind's own name unless listed here).
    static let landmarkViews = ["apron": "airstrip-apron"]

    /// Teleports to the selector's row `i`: the kind's hand-made snapshot view at ground level
    /// when there is one (for the first of the kind, the one it was made for), otherwise
    /// a few metres outside it facing it (or in the middle of open ground).
    func go(toLandmark i: Int) {
        guard landmarks.indices.contains(i) else { return }
        let landmark = landmarks[i]
        let structures = IslandSource.structures()
        let first = structures.first { $0.kind == landmark.kind }?.id
        // The kind's own view, else a kit building's generic `NAME-front` (KitBuildings).
        let names = [Self.landmarkViews[landmark.kind] ?? landmark.kind, "\(landmark.kind)-front"]
        let views = Snapshots.structureViews().filter { $0.eye == nil }
        if landmark.members.first == first,
           let view = names.lazy.compactMap({ n in views.first { $0.name == n } }).first {
            teleport(x: view.camera.x, y: view.camera.y, yaw: view.camera.yaw, pitch: view.camera.pitch)
        } else {
            let spot = Landmarks.approach(to: landmark, among: structures, ground: { [weak self] x, y in
                self?.renderer?.groundHeight(x: x, y: y) ?? 0
            })
            teleport(x: spot.x, y: spot.y, yaw: spot.yaw, pitch: 0.05)
        }
        print("teleported to \(landmark.name)")
    }


    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        guard frameLog else { return }
        print(String(format: "drawable %.0fx%.0f on %@ (scale %.1f)", size.width, size.height,
                     view.window?.screen?.localizedName ?? "?", view.window?.backingScaleFactor ?? 0))
    }

    func draw(in view: MTKView) {
        guard let view = view as? InputMTKView, let renderer, var w = walker else { return }
        let now = CACurrentMediaTime()
        let dt = Swift.min(now - lastTime, 0.1)
        lastTime = now

        if flying {
            w.yaw += view.lookDelta.x * 0.003
            w.pitch = Swift.max(-1.4, Swift.min(1.4, w.pitch - view.lookDelta.y * 0.003))
        } else {
            // Left button: free look while held, swinging back behind on release.
            if view.leftDown && !camera.freeLooking { camera.beginFreeLook() }
            if !view.leftDown && camera.freeLooking { camera.endFreeLook() }
            camera.look(yaw: view.lookDelta.x * 0.003, pitch: -view.lookDelta.y * 0.003)
        }
        view.lookDelta = .zero
        if !flying && view.scroll != 0 { camera.zoom(by: -view.scroll * 0.02) }
        view.scroll = 0

        // F: the fly camera (debug), from where the camera is, 50 m up; back on foot, the body
        // drops to the ground under it.
        let fDown = view.keys.contains(kF)
        if fDown && !fWasDown {
            flying.toggle()
            if flying {
                let eye = lastEye ?? SIMD3(w.x, w.y, w.z)
                w.x = eye.x
                w.y = eye.y
                w.yaw = camera.yaw
                w.pitch = camera.pitch
                flyHeight = eye.z + 50
            } else {
                renderer.prepareGround(x: w.x, y: w.y)
                // Dropped from up to 3 m (it lands, absorbing the fall).
                place(x: w.x, y: w.y, yaw: w.yaw, pitch: w.pitch, drop: Swift.min(3, Swift.max(flyHeight - ground(w.x, w.y) - 2, 0)))
            }
        }
        fWasDown = fDown

        // V: first person (eye in the head) and back, blended over 0.3 s.
        let vDown = view.keys.contains(kV)
        if vDown && !vWasDown && !flying { camera.firstPerson.toggle() }
        vWasDown = vDown
        // G: the body's state in the title bar.
        let gDown = view.keys.contains(kG)
        if gDown && !gWasDown { debugOverlay.toggle(); shownTick = -1 }
        gWasDown = gDown
        // H: the headlamps (the eyes' lights at night) off and on.
        let hDown = view.keys.contains(kH)
        if hDown && !hWasDown {
            renderer.headlamps.toggle()
            print("headlamps \(renderer.headlamps ? "on" : "off")")
        }
        hWasDown = hDown

        // P switches the ground textures' parallax off and back on, for comparing.
        let pDown = view.keys.contains(kP)
        if pDown && !pWasDown {
            if renderer.parallax.x > 0 { savedParallax = renderer.parallax.x; renderer.parallax.x = 0 } else { renderer.parallax.x = savedParallax }
            print("parallax \(renderer.parallax.x > 0 ? "on" : "off")")
        }
        pWasDown = pDown

        // R jumps to the airstrip and lands on foot.
        let rDown = view.keys.contains(kR)
        if rDown && !rWasDown {
            if let spot = airstripView {
                teleport(x: spot.camera.x, y: spot.camera.y, yaw: spot.camera.yaw, pitch: spot.camera.pitch)
                if let moved = walker { w = moved }
            } else {
                print("this island has no airstrip")
            }
        }
        rWasDown = rDown

        let tDown = view.keys.contains(kT)
        if tDown && !tWasDown { timeRuns.toggle() }
        tWasDown = tDown
        // Brackets scrub 1.5 hours a second; running time is an hour every 20 s.
        let scrub = (view.keys.contains(kRightBracket) ? 1.0 : 0) - (view.keys.contains(kLeftBracket) ? 1.0 : 0)
        let advance = scrub * 1.5 * dt + (timeRuns ? dt / 20 : 0)
        hour += advance
        // The wind keeps blowing in real time even while the sun stands still.
        renderer.clock += dt + Swift.max(advance, 0) * 3600
        renderer.hour = hour
        renderer.day = day
        hour = (hour + 24).truncatingRemainder(dividingBy: 24)
        // Rebuilding the sky takes a few milliseconds: only when the sun has moved ~0.1°.
        if abs(hour - litHour) > 1.0 / 120 {
            renderer.light = SunPath.light(hour: hour, day: day)
            litHour = hour
        }
        // Debug overlay in the title bar: time of day, GPU frame time, what's streamed in.
        if frameLog {
            loggedMs.append(renderer.stats.gpuMilliseconds)
            if now - lastLog > 2, let drawable = view.currentDrawable?.texture {
                let drawn = TerrainRenderer.internalSize(width: drawable.width, height: drawable.height, maxPixels: renderer.maxDrawnPixels)
                let sorted = loggedMs.sorted()
                print(String(format: "%@ ×%.1f drawable %dx%d drawn %dx%d: GPU mean %.1f ms, median %.1f, %.0f fps",
                             view.window?.screen?.localizedName ?? "?", view.window?.backingScaleFactor ?? 0,
                             drawable.width, drawable.height, drawn.width, drawn.height,
                             loggedMs.reduce(0, +) / Double(loggedMs.count), sorted[sorted.count / 2],
                             Double(loggedMs.count) / (now - lastLog)))
                loggedMs.removeAll()
                lastLog = now
            }
        }
        let minute = Int(hour * 60)
        let now10 = Int(now * 4)
        if minute != shownMinute || now10 != shownTick {
            shownMinute = minute
            shownTick = now10
            let s = renderer.stats
            if debugOverlay, let b = body {
                let speed = simd_length(b.velocity)
                view.window?.title = String(format: "%02d:%02d · %@%@ · slope %.0f° · depth %.2f m · %.1f m/s · camera %.1f m · GPU %.1f ms",
                                            minute / 60, minute % 60, b.stance == .fours ? b.state.rawValue : "\(b.state.rawValue), \(Self.describe(b.stance))",
                                            flying ? " (flying)" : sprinting && speed > Body.runSpeed + 0.05 ? " (sprint)" : "",
                                            b.slope, Swift.max(b.depth, 0), speed, camera.distance, s.gpuMilliseconds)
            } else {
                view.window?.title = String(format: "Island Walker · %02d:%02d · GPU %.1f ms · %d nodes · %d tiles (%d loading)",
                                            minute / 60, minute % 60, s.gpuMilliseconds, s.nodes, s.residentTiles, s.loadingTiles)
            }
        }

        let forward = (view.keys.contains(kW) ? 1.0 : 0) - (view.keys.contains(kS) ? 1.0 : 0)
        let strafe = (view.keys.contains(kD) ? 1.0 : 0) - (view.keys.contains(kA) ? 1.0 : 0)
        if flying {
            let speed = view.shift ? 400.0 : 60.0
            w.x += (sin(w.yaw) * forward + cos(w.yaw) * strafe) * speed * dt
            w.y += (cos(w.yaw) * forward - sin(w.yaw) * strafe) * speed * dt
            if view.keys.contains(kSpace) { flyHeight += speed * dt }
            if view.keys.contains(kC) { flyHeight -= speed * dt }
            flyHeight = Swift.max(flyHeight, ground(w.x, w.y) + 2)
            w.z = flyHeight
            walker = w
            let dir = SIMD3<Float>(Float(sin(w.yaw) * cos(w.pitch)), Float(cos(w.yaw) * cos(w.pitch)), Float(sin(w.pitch)))
            // The body stays where it was left, drawn.
            renderer.adaptEye(at: SIMD3(w.x, w.y, w.z), forward: dir, dt: dt)
            renderer.draw(in: view, eye: SIMD3(w.x, w.y, w.z), forward: dir)
            return
        }
        walker = w
        guard var b = body, let scene else { return }
        // Doors give way to the body before it moves.
        scene.pushDoors(b, dt: dt)
        let world = scene.world(near: b.position.x, b.position.y)
        // Keys move relative to the camera's heading (the one free look froze while it holds).
        let steer = camera.steeringYaw
        let ahead = SIMD2(sin(steer), cos(steer)), right = SIMD2(ahead.y, -ahead.x)
        var move = ahead * forward + right * strafe
        if simd_length(move) > 1 { move = simd_normalize(move) }
        sprinting = sprintKey.update(shift: view.shift, time: CACurrentMediaTime())
        // Q held: up on the hind legs.
        b.update(move: move, running: view.shift, sprinting: sprinting, standing: view.keys.contains(kQ),
                 faceTravel: !camera.firstPerson, yaw: steer, dt: dt, world: world)
        body = b
        let shot = camera.update(body: b, world: world, running: view.shift && simd_length(move) > 0, dt: dt,
                                 eye: animator.eye)
        renderer.walkerPose = animator.pose(b, world: world, opacity: shot.bodyOpacity, dt: dt)
        lastEye = shot.eye
        let f = shot.forward
        // Eyes adjust to the dark indoors, and back to the light outside.
        renderer.adaptEye(at: shot.eye, forward: SIMD3(Float(f.x), Float(f.y), Float(f.z)), dt: dt)
        renderer.draw(in: view, eye: shot.eye, forward: SIMD3(Float(f.x), Float(f.y), Float(f.z)))
    }
}
#else
@main
struct IslandApp {
    static func main() { print("IslandApp runs on macOS only.") }
}
#endif
