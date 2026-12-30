#if canImport(MetalKit)
import Foundation
import Metal
import simd
import IslandCore

/// The buildings' indoor light (IndoorLight) worked out on the GPU, and again whenever a door
/// swings or a lamp moves: the bounced light follows them as the traced light does. The work is
/// spread over frames (`budget`), only the rays that pass a door that moved are traced again, and
/// the light shown then fades to the new one. Nothing is done while nothing moves.
///
/// A round of it, for one building at a time (IndoorRelightShaders): how far each probe sees →
/// what its rays meet → the light straight from outside and from the lamps → the bounces → the
/// atlas the shaders read (IndoorLightVolumes). A door that goes on swinging starts another round
/// when this one ends.
final class IndoorRelight {
    /// Rays from each probe, every one noting what it meets for the bounces.
    static let rays = 128, raysAThread = 8
    /// How deep into a wall its probes take their neighbours' light (IndoorLight.fillInside).
    static let fillRings = 4
    /// How far (m) past its leaf's edges a door stops the bounced light's rays: the gaps round it.
    static let seal: Float = 0.04
    /// How long (s) the light shown takes to go 63% of the way to a new one, and until it is there.
    static let fade = 0.15, fadeEnd = 0.9

    /// What the probes' rays are traced against (BuildingRenderer).
    struct Rays {
        var accel: MTLAccelerationStructure
        /// The world point its positions are relative to.
        var origin: SIMD3<Float>
        /// The triangles' corners: packed positions, the drawn vertices (BuildingRenderer.Vertex)
        /// and three indices a triangle.
        var positions: MTLBuffer, vertices: MTLBuffer, indices: MTLBuffer
    }

    /// Volume in MSL.
    private struct Volume {
        var centre: SIMD4<Float>, axis: SIMD4<Float>, origin: SIMD4<Float>
        var size: SIMD4<UInt32>
        var weightA: SIMD4<Float>, weightB: SIMD4<Float>
        var work: SIMD4<UInt32>
    }

    /// A door's leaf, shut: its hinge, the way it points from it, and how far along, up and off that
    /// line it runs (world).
    struct Leaf {
        var hinge: SIMD2<Double>, along: SIMD2<Double>
        var run: ClosedRange<Float>, up: ClosedRange<Float>, off: Float

        /// From where its corners stand shut, `axis` its building's (doors hang square to it).
        init(hinge: SIMD2<Double>, axis: SIMD2<Double>, corners: [SIMD3<Double>]) {
            func span(_ d: SIMD2<Double>) -> ClosedRange<Double> {
                let s = corners.map { simd_dot(SIMD2($0.x, $0.y) - hinge, d) }
                return (s.min() ?? 0)...(s.max() ?? 0)
            }
            let side = SIMD2(-axis.y, axis.x), a = span(axis), b = span(side)
            let first = a.upperBound - a.lowerBound > b.upperBound - b.lowerBound
            let s = first ? a : b, off = first ? b : a
            self.hinge = hinge
            along = first ? axis : side
            // `off` is measured to the left of `along`: the axis lies to the right of its side.
            self.off = Float((off.lowerBound + off.upperBound) / 2) * (first ? 1 : -1)
            run = (Float(s.lowerBound) - IndoorRelight.seal)...(Float(s.upperBound) + IndoorRelight.seal)
            let z = corners.map { Float($0.z) }
            up = ((z.min() ?? 0) - IndoorRelight.seal)...((z.max() ?? 0) + IndoorRelight.seal)
        }

        /// As the shaders take it, turned to `angle`, relative to `origin`.
        func turned(_ angle: Float, origin: SIMD3<Float>) -> [SIMD4<Float>] {
            let c = Double(cos(angle)), s = Double(sin(angle)), o = SIMD3<Double>(origin)
            return [SIMD4(Float(hinge.x - o.x), Float(hinge.y - o.y), Float(c * along.x - s * along.y), Float(s * along.x + c * along.y)),
                    SIMD4(run.lowerBound, run.upperBound, up.lowerBound - origin.z, up.upperBound - origin.z), SIMD4(off, 0, 0, 0)]
        }
    }

    /// The stages of a round, in order.
    private enum Stage: Equatable { case reach, trace, direct, bounce(Int), finish }

    /// One building's probes.
    private final class Building {
        let count: Int
        let lampsAtRest: [IndoorLight.Lamp]
        /// Which lamps of all the buildings' are its own, and which doors, with where each may swing
        /// (its frame).
        let lampRange: Range<Int>
        let doors: [(index: Int, sweep: RoomPlan.Box, leaf: Leaf)]
        let firstSlice: Int
        let reach: MTLBuffer, rings: MTLBuffer, direct: MTLBuffer, target: MTLBuffer, shown: MTLBuffer
        var light: [MTLBuffer]
        /// What the rays met: kept while it may be needed again.
        var hits: MTLBuffer?
        /// Where the doors and lamps stood for the round under way, or the last.
        var doorAngles: [Float]
        var lamps: [IndoorLight.Lamp]
        var stage: Stage?
        /// The next probe of a stage that is spread out, and the boxes its rays are traced in (empty: all).
        var next = 0
        var boxes: [SIMD4<Float>] = []
        /// Seconds since the light shown began to go to `target`; nil once there.
        var fading: Double?
        /// A finished round's light on its way to the CPU: the next waits for it.
        var copying = false

        init(device: MTLDevice, placed: IndoorLights.Placed, lampRange: Range<Int>, doors: [(index: Int, sweep: RoomPlan.Box, leaf: Leaf)],
             angles: [Float], firstSlice: Int) throws {
            count = placed.light.cellCount
            lampsAtRest = placed.light.lamps
            lamps = placed.light.lamps
            self.lampRange = lampRange
            self.doors = doors
            self.firstSlice = firstSlice
            doorAngles = doors.map { angles[$0.index] }
            func buffer(_ bytes: Int, _ label: String, shared: Bool = false) throws -> MTLBuffer {
                guard let b = device.makeBuffer(length: bytes, options: shared ? .storageModeShared : .storageModePrivate)
                else { throw RendererError.setup("indoor light \(label)") }
                b.label = "indoor light \(label)"
                return b
            }
            let cube = 12 * 4 * count
            reach = try buffer(4 * count, "reach", shared: true)
            rings = try buffer(count, "rings")
            direct = try buffer(cube, "direct")
            light = [try buffer(cube, "bounce a"), try buffer(cube, "bounce b")]
            target = try buffer(cube, "target", shared: true)
            shown = try buffer(cube, "shown", shared: true)
        }
    }

    /// The buildings' light as the CPU knows it (the eye's adaptation), a frame or two behind.
    private(set) var lights: IndoorLights
    /// Whether nothing is moving, being worked out or fading.
    var idle: Bool { buildings.allSatisfy { $0.stage == nil && $0.fading == nil && !$0.copying } }
    /// The atlas (IndoorLightVolumes).
    let faces: MTLTexture, upDown: MTLTexture
    /// The atlas's daylight width (texels), and each building's first slice.
    let width: Int
    var firstSlices: [Int] { buildings.map(\.firstSlice) }

    private let device: MTLDevice
    private var buildings: [Building] = []
    private let directions: MTLBuffer
    private let weights: [Float]
    private let pipelines: [String: MTLComputePipelineState]
    /// Finished rounds' light, from the GPU's completion handler to the next update.
    private let lock = NSLock()
    private var arrived: [(building: Int, values: [Float], bounced: [Float], reach: [UInt32])] = []

    /// Works out all of `mesh.indoor`'s light, its doors where `rays` has them (each at its `open`),
    /// and waits for it.
    init(device: MTLDevice, queue: MTLCommandQueue, mesh: BuildingRenderer.Mesh, rays: Rays) throws {
        self.device = device
        var lights = mesh.indoor
        lights.placed = Array(lights.placed.prefix(IndoorLightVolumes.maxVolumes))
        self.lights = lights
        let library = try device.makeLibrary(source: indoorRelightShaderSource, options: nil)
        var pipelines: [String: MTLComputePipelineState] = [:]
        for name in ["relightReach", "relightTrace", "relightDirect", "relightFill", "relightBounce", "relightFinish", "relightShow"] {
            guard let f = library.makeFunction(name: name) else { throw RendererError.setup(name) }
            pipelines[name] = try device.makeComputePipelineState(function: f)
        }
        self.pipelines = pipelines
        let dirs = IndoorLight.directions(Self.rays)
        var weights = [Float](repeating: 0, count: 6)
        for d in dirs {
            let w = IndoorLight.weights(d)
            for (f, x) in [w.0, w.1, w.2, w.3, w.4, w.5].enumerated() { weights[f] += x }
        }
        self.weights = weights
        guard let db = device.makeBuffer(bytes: dirs.map { SIMD4($0, 0) }, length: dirs.count * 16, options: .storageModeShared)
        else { throw RendererError.setup("indoor light rays") }
        directions = db
        let sizes = lights.placed.map(\.light.size)
        width = Int(sizes.map(\.x).max() ?? 1)
        (faces, upDown) = try IndoorLightVolumes.textures(device: device, width: width, height: Int(sizes.map(\.y).max() ?? 1),
                                                          depth: Swift.max(1, sizes.reduce(0) { $0 + Int($1.z) }), written: true)
        var slice = 0, lamp = 0
        for p in lights.placed {
            guard p.light.cellCount < 0x1fffe else { throw RendererError.setup("too many indoor light probes") }
            let own = mesh.doors.enumerated().filter { $0.element.structure == p.id }.map { n, door in
                let corners = mesh.doorTargets.indices.filter { Int(mesh.doorRest[2 * $0].w) == n }.map { i -> SIMD3<Double> in
                    SIMD3(Double(mesh.doorRest[2 * i].x), Double(mesh.doorRest[2 * i].y), Double(mesh.doorRest[2 * i].z))
                }
                return (index: n, sweep: door.sweep, leaf: Leaf(hinge: door.hinge, axis: SIMD2(p.axis.x, p.axis.y), corners: corners))
            }
            buildings.append(try Building(device: device, placed: p, lampRange: lamp..<(lamp + p.light.lamps.count), doors: own,
                                          angles: mesh.doors.map(\.open), firstSlice: slice))
            slice += Int(p.light.size.z)
            lamp += p.light.lamps.count
        }
        for k in buildings.indices {
            guard let cmd = queue.makeCommandBuffer() else { throw RendererError.setup("indoor light") }
            buildings[k].stage = .reach
            advance(cmd, k, rays: rays, budget: .infinity)
            show(cmd, k, share: 1)
            buildings[k].fading = nil
            cmd.commit()
            cmd.waitUntilCompleted()
            if let error = cmd.error { throw error }
            // Kept only where a door may make it worth something again; a lamp moving makes it anew.
            if buildings[k].doors.isEmpty { buildings[k].hits = nil }
        }
        collect()
    }

    /// One frame's share of the work: `rays` as the doors stand now, at `doors` (by BuildingRenderer's
    /// order), and the lamps `lampOffsets` (world m) off their places, by their order through all the
    /// buildings. `settle` does all of it at once.
    func update(_ cmd: MTLCommandBuffer, rays: Rays, doors: [Float], lampOffsets: [Int: SIMD3<Float>], dt: Double, settle: Bool) {
        collect()
        var budget = settle ? Double.infinity : 1
        for (k, b) in buildings.enumerated() {
            if b.stage == nil, !b.copying { begin(k, doors: doors, lampOffsets: lampOffsets) }
            // One building's round at a time.
            if b.stage != nil, budget > 0 { budget = advance(cmd, k, rays: rays, budget: budget) }
            if let t = b.fading {
                let now = t + Swift.min(Swift.max(dt, 1.0 / 240), 0.1)
                let there = settle || now >= Self.fadeEnd
                show(cmd, k, share: there ? 1 : Float(1 - exp(-(now - t) / Self.fade)))
                b.fading = there ? nil : now
            }
        }
    }

    /// The light shown in building k now: 12 floats a probe (the last committed frame's).
    func shown(_ k: Int) -> [Float] {
        let b = buildings[k]
        return Array(UnsafeBufferPointer(start: b.shown.contents().assumingMemoryBound(to: Float.self), count: 12 * b.count))
    }

    /// Starts building k's round if a door or a lamp of its own has moved since the last.
    private func begin(_ k: Int, doors: [Float], lampOffsets: [Int: SIMD3<Float>]) {
        let b = buildings[k], placed = lights.placed[k]
        var lamps = b.lampsAtRest
        for (n, offset) in lampOffsets where b.lampRange.contains(n) {
            lamps[n - b.lampRange.lowerBound].position += placed.local(direction: SIMD3<Double>(offset))
        }
        let angles = b.doors.map { $0.index < doors.count ? doors[$0.index] : 0 }
        let moved = b.doors.indices.filter { angles[$0] != b.doorAngles[$0] }
        guard !moved.isEmpty || lamps != b.lamps else { return }
        b.lamps = lamps
        b.doorAngles = angles
        lights.placed[k].light.lamps = lamps
        // A ray that ends near the door may read its light at another probe now, so a little round it too.
        let near = 2 * placed.light.cell
        b.boxes = b.hits == nil ? [] : moved.flatMap { n -> [SIMD4<Float>] in
            [SIMD4(SIMD3<Float>(b.doors[n].sweep.lo) - near, 0), SIMD4(SIMD3<Float>(b.doors[n].sweep.hi) + near, 0)]
        }
        b.stage = moved.isEmpty && b.hits != nil ? .direct : .reach
        b.next = 0
    }

    /// Carries building k's round on for `budget` of a frame's work; what is left of it.
    @discardableResult
    private func advance(_ cmd: MTLCommandBuffer, _ k: Int, rays: Rays, budget: Double) -> Double {
        let b = buildings[k], placed = lights.placed[k], light = placed.light
        if b.hits == nil {
            b.hits = device.makeBuffer(length: 4 * Self.rays * b.count, options: .storageModePrivate)
            b.hits?.label = "indoor light hits"
        }
        guard let hits = b.hits, let enc = cmd.makeComputeCommandEncoder() else { return 0 }
        enc.label = "indoor light"
        let origin = SIMD3<Double>(rays.origin)
        var v = Volume(centre: SIMD4(Float(placed.x - origin.x), Float(placed.y - origin.y), Float(placed.elevation - origin.z), light.cell),
                       axis: SIMD4(Float(placed.axis.x), Float(placed.axis.y), Float(b.doors.count), 0), origin: SIMD4(light.origin, 0),
                       size: SIMD4(UInt32(light.size.x), UInt32(light.size.y), UInt32(light.size.z), UInt32(b.lamps.count)),
                       weightA: SIMD4(weights[0], weights[1], weights[2], weights[3]), weightB: SIMD4(weights[4], weights[5], 0, Float(width)),
                       work: SIMD4(0, UInt32(b.boxes.count / 2), 0, UInt32(b.firstSlice)))
        func run(_ name: String, _ buffers: [MTLBuffer?], count: Int, by threads: Int = 1) {
            guard let p = pipelines[name] else { return }
            enc.setComputePipelineState(p)
            enc.setBytes(&v, length: MemoryLayout<Volume>.stride, index: 0)
            for (n, buffer) in buffers.enumerated() where buffer != nil { enc.setBuffer(buffer, offset: 0, index: 1 + n) }
            enc.dispatchThreads(MTLSize(width: count, height: threads, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: Swift.min(p.maxTotalThreadsPerThreadgroup, 64), height: 1, depth: 1))
        }
        func fill(_ light: MTLBuffer) {
            for ring in 1...Self.fillRings {
                v.work.z = UInt32(ring)
                run("relightFill", [light, b.rings], count: b.count)
            }
        }
        /// Some of a spread-out stage's probes, in whole groups of 64; true once it has done them all.
        func some(of frames: Double, _ dispatch: (Int) -> Void) -> Bool {
            let count = (b.count + 63) / 64 * 64
            let share = left.isInfinite ? count : Swift.max(1024, Int(left * Double(count) / frames)) / 64 * 64
            let n = Swift.min(count - b.next, share)
            v.work.x = UInt32(b.next)
            dispatch(n)
            left -= Double(n) * frames / Double(count)
            b.next += n
            guard b.next == count else { return false }
            b.next = 0
            v.work.x = 0
            return true
        }
        var left = budget
        // The leaves as they stood when this round began.
        var leaves = zip(b.doors, b.doorAngles).flatMap { $0.leaf.turned($1, origin: rays.origin) }
        if leaves.isEmpty { leaves = [.zero, .zero, .zero] }
        func setLeaves(_ index: Int) { enc.setBytes(leaves, length: leaves.count * 16, index: index) }
        while let stage = b.stage, left > 0.02 {
            switch stage {
            case .reach:
                enc.setAccelerationStructure(rays.accel, bufferIndex: 2)
                setLeaves(3)
                if some(of: Self.reachFrames, { run("relightReach", [b.reach], count: $0) }) { b.stage = .trace }
            case .trace:
                enc.setAccelerationStructure(rays.accel, bufferIndex: 2)
                setLeaves(9)
                let boxes = b.boxes.isEmpty ? [SIMD4<Float>.zero] : b.boxes
                enc.setBytes(boxes, length: boxes.count * 16, index: 5)
                let frames = b.boxes.isEmpty ? Self.traceFrames : Self.retraceFrames
                if some(of: frames, { run("relightTrace", [b.reach, nil, directions, hits, nil, rays.positions, rays.vertices, rays.indices],
                                          count: $0, by: Self.rays / Self.raysAThread) }) { b.stage = .direct }
            case .direct:
                enc.setAccelerationStructure(rays.accel, bufferIndex: 2)
                setLeaves(8)
                let lamps = b.lamps.isEmpty ? [SIMD4<Float>.zero, .zero]
                    : b.lamps.flatMap { [SIMD4($0.position, $0.cosInner), SIMD4($0.direction, $0.cosOuter)] }
                enc.setBytes(lamps, length: lamps.count * 16, index: 5)
                if some(of: Self.directFrames, { run("relightDirect", [b.reach, nil, directions, hits, nil, b.direct, b.rings], count: $0) }) {
                    fill(b.direct)
                    b.stage = .bounce(0)
                }
            case .bounce(let n):
                let from = n == 0 ? b.direct : b.light[(n + 1) % 2], to = b.light[n % 2]
                if some(of: Self.bounceFrames, { run("relightBounce", [directions, hits, b.direct, from, to, b.rings], count: $0) }) {
                    fill(to)
                    b.stage = n + 1 < IndoorLight.bounces ? .bounce(n + 1) : .finish
                }
            case .finish:
                enc.setTexture(faces, index: 0)
                run("relightFinish", [b.reach, b.direct, b.light[(IndoorLight.bounces - 1) % 2], b.target], count: b.count)
                b.stage = nil
                b.fading = 0
                b.copying = true
                let count = b.count, target = b.target, reach = b.reach
                cmd.addCompletedHandler { [weak self] _ in
                    let t = target.contents().assumingMemoryBound(to: Float.self)
                    func half(_ from: Int) -> [Float] {
                        [Float](unsafeUninitializedCapacity: 6 * count) { out, n in
                            for c in 0..<count { for f in 0..<6 { out[6 * c + f] = t[12 * c + from + f] } }
                            n = 6 * count
                        }
                    }
                    let r = Array(UnsafeBufferPointer(start: reach.contents().assumingMemoryBound(to: UInt32.self), count: count))
                    self?.arrive((k, half(0), half(6), r))
                }
            }
        }
        enc.endEncoding()
        return left
    }

    /// How many frames' work each stage of a round is (about 1 ms a frame on an M3).
    static let reachFrames = 1.0, traceFrames = 40.0, retraceFrames = 7.0, directFrames = 3.0, bounceFrames = 1.0

    private func show(_ cmd: MTLCommandBuffer, _ k: Int, share: Float) {
        let b = buildings[k], light = lights.placed[k].light
        guard let p = pipelines["relightShow"], let enc = cmd.makeComputeCommandEncoder() else { return }
        enc.label = "indoor light fade"
        var v = Volume(centre: .zero, axis: .zero, origin: .zero,
                       size: SIMD4(UInt32(light.size.x), UInt32(light.size.y), UInt32(light.size.z), 0), weightA: .zero,
                       weightB: SIMD4(0, 0, share, Float(width)), work: SIMD4(0, 0, 0, UInt32(b.firstSlice)))
        enc.setComputePipelineState(p)
        enc.setBytes(&v, length: MemoryLayout<Volume>.stride, index: 0)
        enc.setBuffer(b.target, offset: 0, index: 1)
        enc.setBuffer(b.shown, offset: 0, index: 2)
        enc.setTexture(faces, index: 0)
        enc.setTexture(upDown, index: 1)
        enc.dispatchThreads(MTLSize(width: b.count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
    }

    private func arrive(_ light: (building: Int, values: [Float], bounced: [Float], reach: [UInt32])) {
        lock.lock()
        arrived.append(light)
        lock.unlock()
    }

    /// Takes up the finished rounds' light for the CPU.
    private func collect() {
        lock.lock()
        let new = arrived
        arrived = []
        lock.unlock()
        for n in new {
            lights.placed[n.building].light.values = n.values
            lights.placed[n.building].light.lampBounceValues = n.bounced
            lights.placed[n.building].light.reach = n.reach
            buildings[n.building].copying = false
        }
    }
}
#endif
