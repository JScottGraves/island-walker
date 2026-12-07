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
// Controls: WASD walk, Shift run, drag to look, F toggles fly mode, Space/C up/down in fly mode,
// [ and ] move the time of day, T lets time run (an hour every 20 s). `--time 16.5` starts at
// 16:30 local solar time, `--day N` picks the day of year, `--shadows horizon` skips ray tracing,
// `--view coast` starts at that snapshot viewpoint (summit, ridge, coast, pali), `--camera X,Y,YAW,PITCH`
// (metres, degrees) at that spot, and `--flora off` draws no trees. `--cover off` draws no grasses and
// sedges; `--cover-range M` (default 50) and `--cover-density X` (default 1) tune them.
// `--parallax off` draws the ground textures, the near trunks' bark and the block walls' joints flat; P toggles that live (ISLAND_PARALLAX
// and ISLAND_BARK_PARALLAX tune them). `--bark-parallax off` flattens only the bark.
// R puts the walker on the airstrip, on the centreline short of the runway looking down it (on foot).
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
            TerrainView()
                .frame(minWidth: 960, minHeight: 600)
        }
    }
}

struct TerrainView: NSViewRepresentable {
    func makeCoordinator() -> Coordinator { Coordinator() }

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

    override var acceptsFirstResponder: Bool { true }
    override func viewDidMoveToWindow() {
        window?.makeFirstResponder(self)
        // `--screen N`: fill that screen's visible area, for comparing displays.
        if let window, let n = Snapshots.option("--screen").flatMap(Int.init), NSScreen.screens.indices.contains(n) {
            DispatchQueue.main.async { window.setFrame(NSScreen.screens[n].visibleFrame, display: true) }
        }
    }
    override func keyDown(with event: NSEvent) { keys.insert(event.keyCode) }
    override func keyUp(with event: NSEvent) { keys.remove(event.keyCode) }
    override func flagsChanged(with event: NSEvent) { shift = event.modifierFlags.contains(.shift) }
    override func mouseDragged(with event: NSEvent) {
        lookDelta += SIMD2(Double(event.deltaX), Double(event.deltaY))
    }
}

final class Coordinator: NSObject, MTKViewDelegate {
    var renderer: TerrainRenderer?
    var walker: Walker?
    var flying = false
    var flyHeight = 0.0
    var lastTime = CACurrentMediaTime()
    var fWasDown = false
    var tWasDown = false
    var pWasDown = false
    var rWasDown = false
    /// Where R puts the walker: the `airstrip` snapshot view, read from the bundle once.
    lazy var airstripView = Snapshots.structureViews().first { $0.name == "airstrip" }
    /// The buildings' walls, which the walker can't walk through: the hangar's, and round the
    /// colliders of structures modelled in Blender.
    lazy var buildingWalls: [(structure: Structure, walls: [BuildingWall])] =
        IslandSource.structures().compactMap { s in
            if let hangar = Hangar(s) { return (s, hangar.walls()) }
            if let model = try? StructureModel(s) { return (s, model.walls()) }
            return nil
        }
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
    let kP: UInt16 = 35, kR: UInt16 = 15
    let kT: UInt16 = 17, kLeftBracket: UInt16 = 33, kRightBracket: UInt16 = 30

    func attach(_ view: InputMTKView) {
        view.delegate = self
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
            if let renderer { Snapshots.configureLamps(renderer) }
        } catch {
            print("renderer failed: \(error)")
            return
        }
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
            return
        }
        var best = 0
        for i in 0..<overview.count where overview.values[i] > overview.values[best] { best = i }
        let sx = (Double(best % overview.width) + 0.5) * overview.cellSize
        let sy = (Double(best / overview.width) + 0.5) * overview.cellSize
        renderer?.prepareGround(x: sx, y: sy)
        walker = Walker(x: sx, y: sy, ground: ground)
    }

    func ground(_ x: Double, _ y: Double) -> Double {
        renderer?.groundHeight(x: x, y: y) ?? 0
    }

    /// Within a body's half width (0.3 m) of a building's wall.
    func blocked(_ x: Double, _ y: Double) -> Bool {
        buildingWalls.contains { b in
            let q = b.structure.local(x: x, y: y)
            return b.walls.contains { $0.distance(u: q.u, v: q.v) < $0.halfThickness + 0.3 }
        }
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

        w.yaw += view.lookDelta.x * 0.003
        w.pitch = Swift.max(-1.4, Swift.min(1.4, w.pitch - view.lookDelta.y * 0.003))
        view.lookDelta = .zero

        let fDown = view.keys.contains(kF)
        if fDown && !fWasDown {
            flying.toggle()
            flyHeight = w.z + 50
        }
        fWasDown = fDown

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
                renderer.prepareGround(x: spot.camera.x, y: spot.camera.y)
                var moved = Walker(x: spot.camera.x, y: spot.camera.y, ground: ground)
                moved.yaw = spot.camera.yaw
                moved.pitch = spot.camera.pitch
                w = moved
                flying = false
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
            view.window?.title = String(format: "Island Walker · %02d:%02d · GPU %.1f ms · %d nodes · %d tiles (%d loading)",
                                        minute / 60, minute % 60, s.gpuMilliseconds, s.nodes, s.residentTiles, s.loadingTiles)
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
        } else {
            w.update(forward: forward, strafe: strafe, running: view.shift, dt: dt, ground: ground, blocked: blocked)
        }
        walker = w

        let dir = SIMD3<Float>(Float(sin(w.yaw) * cos(w.pitch)), Float(cos(w.yaw) * cos(w.pitch)), Float(sin(w.pitch)))
        let eye = SIMD3<Double>(w.x, w.y, flying ? w.z : w.eyeZ(ground: ground))
        renderer.draw(in: view, eye: eye, forward: dir)
    }
}
#else
@main
struct IslandApp {
    static func main() { print("IslandApp runs on macOS only.") }
}
#endif
