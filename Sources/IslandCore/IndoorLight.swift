import Dispatch
import Foundation
import simd

/// How much of the outdoor light reaches each point in and around a building, worked out from
/// its triangles at load (here; with ray tracing on the GPU, and again as doors and lamps move:
/// Engine's IndoorRelight, which mirrors this): a grid of light probes in the building's own frame (u, v, z as
/// BuildingMesh), each an ambient cube, the share of the light arriving from around ±u, ±v
/// and ±z (cosine-weighted) that comes from outside, straight through a window or a door, or
/// bounced in off the walls, floors and ceilings (`bounces` times, every surface taken to
/// reflect `albedo`). 1 in the open, near 0 deep in a closed room.
///
/// The shaders scale the sky and bounce light (litSurface's `occlusion`) by it, at a point a
/// little off each surface (`offset` along its normal), between the probes round it that no
/// wall stands in front of (`reach`): beside a partition the nearest ones are in the next room.
/// The eye adapts to it (EyeAdaptation).
/// The sun's own light is traced (BuildingRenderer) and isn't in it.
public struct IndoorLight: Sendable {
    /// The grid's first cell's corner (building frame, m), its cells' size and count.
    public var origin: SIMD3<Float>
    public var cell: Float
    public var size: SIMD3<Int32>
    /// Six values a cell (+u, −u, +v, −v, +z, −z), cells u fastest, then v, then z.
    public var values: [Float]
    /// The cells found inside walls (filled from their neighbours).
    var insideCells: [Bool] = []
    /// How far each probe sees along +u, −u, +v, −v, +z and −z, 5 bits each from the lowest, in
    /// `reachSteps` to a cell (31: two cells or more), and `insideBit` for one inside a wall. Empty:
    /// all see everything.
    public var reach: [UInt32] = []
    public static let reachSteps: Float = 15
    public static let insideBit: UInt32 = 1 << 30
    /// The least a probe that sees the point counts beside hidden ones, so a point level with the
    /// hidden ones still reads the others.
    static let least: Float = 0.01
    /// What a surface no probe round it sees (shut in close on all sides: a crevice) gets of the
    /// light there: the mean of the probes in the walls and furniture round it (they hold the
    /// darkest next to them, `fillInside`), else the darkest of the others.
    static let crevice: Float = 0.5

    /// Whether the eight probes from (i, j, k) up all see each other: a read between them needs no
    /// look at each one's reach.
    public func clear(_ i: Int, _ j: Int, _ k: Int) -> Bool {
        guard !reach.isEmpty else { return true }
        let sx = Int(size.x), sy = Int(size.y), sz = Int(size.z)
        for n in 0..<8 {
            let di = n & 1, dj = n >> 1 & 1, dk = n >> 2
            let r = reach[Swift.min(i + di, sx - 1) + sx * (Swift.min(j + dj, sy - 1) + sy * Swift.min(k + dk, sz - 1))]
            if !Self.sees(r, SIMD3(Float(1 - 2 * di), Float(1 - 2 * dj), Float(1 - 2 * dk))) { return false }
        }
        return true
    }

    /// Whether nothing stands between a probe of this reach and a point `d` cells from it, along
    /// each axis on its own (walls are square to them).
    @inline(__always)
    static func sees(_ reach: UInt32, _ d: SIMD3<Float>) -> Bool {
        if reach & insideBit != 0 { return false }
        for a in 0..<3 {
            let steps = Float(reach >> UInt32(10 * a + (d[a] >= 0 ? 0 : 5)) & 31)
            // (A step and a half's slack: the reach is rounded down, and surfaces are read on them.)
            if steps < 31 && abs(d[a]) * reachSteps > steps + 1.5 { return false }
        }
        return true
    }
    /// The building's lamps (its frame), and their light: six values a cell as `values`, the
    /// irradiance (renderer units) from lamps of intensity 1 (irradiance 1 at 1 m on the
    /// axis), straight and bounced. Empty without lamps.
    public var lamps: [Lamp] = []
    public var lampValues: [Float] = []
    /// Only what of it bounces (the same layout): what the renderer draws, lighting surfaces
    /// straight from each bulb itself with ray-traced shadows (Floodlights), which this grid is
    /// far too coarse for (a shade's shadow on the ceiling).
    public var lampBounceValues: [Float] = []

    /// A lamp: a spot light in the building's frame.
    public struct Lamp: Sendable, Equatable {
        public var position: SIMD3<Float>
        public var direction: SIMD3<Float>
        public var cosInner: Float, cosOuter: Float
        public init(position: SIMD3<Float>, direction: SIMD3<Float>, cosInner: Float, cosOuter: Float) {
            self.position = position
            self.direction = simd_normalize(direction)
            self.cosInner = cosInner
            self.cosOuter = cosOuter
        }
        public init(_ l: StructureModel.Lamp) {
            self.init(position: SIMD3<Float>(l.position), direction: SIMD3<Float>(l.direction),
                      cosInner: Float(cos(l.innerCone)), cosOuter: Float(cos(l.outerCone)))
        }
        /// Its irradiance (intensity 1) on a surface at p square on to it, which way it is
        /// and how far. Never nearer than `near` (a bulb isn't a point).
        func irradiance(at p: SIMD3<Float>) -> (light: Float, toward: SIMD3<Float>, distance: Float) {
            let d = position - p
            let r = simd_length(d)
            guard r > 1e-3 else { return (0, SIMD3(0, 0, 1), 0) }
            let to = d / r
            let c = simd_dot(-to, direction)
            let t = Swift.min(1, Swift.max(0, (c - cosOuter) / Swift.max(cosInner - cosOuter, 1e-4)))
            let spot = t * t * (3 - 2 * t)
            return (spot / Swift.max(r * r, Self.near * Self.near), to, r)
        }
        public static let near: Float = 0.3
    }

    /// How far off a surface the shaders read the probes (m). A little over a cell (the tower's
    /// is 0.36), so the ones read for the middle of a wall are all in front of it (`clear`,
    /// the quick read).
    public static let offset: Float = 0.38
    /// The finest cell (m).
    public static let finest: Float = 0.3
    /// Cells the grid may have; bigger buildings get coarser cells.
    public static let maxCells = 90_000
    /// Room round the building's triangles (m), across and up: the light fades to the open
    /// air's there. Wider across, for its lamps' light spilling out onto the ground.
    public static let margin = SIMD3<Float>(3, 3, 1)
    public static let albedo: Float = 0.4
    public static let bounces = 3
    /// The baked share is raised to this power: 2% of the daylight is drawn as 10%, 10% as 25%.
    public static let lift: Float = 0.6

    /// Whether a model gets probes: it has an inside to walk into (floors stood on above the
    /// ground: a storey, a landing).
    public static func wanted(_ model: StructureModel) -> Bool {
        model.boxes.contains { $0.kind == .floor }
    }

    public init(origin: SIMD3<Float>, cell: Float, size: SIMD3<Int32>, values: [Float]) {
        self.origin = origin
        self.cell = cell
        self.size = size
        self.values = values
    }

    /// The probes for a building's mesh (its traced triangles: what the sun's rays see), `rays` from
    /// each, every `bounceStep`th also noting what it hits for the bounces. Without `baked` only
    /// the grid, its light left to the GPU (IndoorRelight).
    public init?(mesh: BuildingMesh, lamps: [Lamp] = [], rays: Int = 128, bounceStep: Int = 4, baked: Bool = true) {
        var tris: [Triangles.Triangle] = []
        tris.reserveCapacity(mesh.triangleCount)
        for t in stride(from: 0, to: mesh.indices.count - 2, by: 3) {
            let a = mesh.vertices[Int(mesh.indices[t])], b = mesh.vertices[Int(mesh.indices[t + 1])],
                c = mesh.vertices[Int(mesh.indices[t + 2])]
            guard a.traced else { continue }
            tris.append(.init(a.position, b.position, c.position, normal: a.normal + b.normal + c.normal))
        }
        guard !tris.isEmpty else { return nil }
        let lo = tris.map(\.lo).reduce(SIMD3(repeating: .infinity)) { pointwiseMin($0, $1) } - Self.margin
        let hi = tris.map(\.hi).reduce(SIMD3(repeating: -.infinity)) { pointwiseMax($0, $1) } + Self.margin
        let extent = hi - lo
        let cell = Swift.max(Self.finest, Float(cbrt(Double(extent.x * extent.y * extent.z) / Double(Self.maxCells))))
        let size = SIMD3<Int32>(Int32((extent.x / cell).rounded(.up)), Int32((extent.y / cell).rounded(.up)),
                                Int32((extent.z / cell).rounded(.up)))
        self.init(origin: lo, cell: cell, size: size, values: [])
        self.lamps = lamps
        if baked { bake(Triangles(tris), rays: rays, bounceStep: bounceStep) }
    }

    public var cellCount: Int { Int(size.x) * Int(size.y) * Int(size.z) }

    /// The cell's centre (building frame).
    func centre(_ i: Int, _ j: Int, _ k: Int) -> SIMD3<Float> {
        origin + SIMD3(Float(i) + 0.5, Float(j) + 0.5, Float(k) + 0.5) * cell
    }

    /// Directions evenly over the sphere (a Fibonacci spiral), the same for every cell so
    /// neighbouring cells agree (no noise between them).
    public static func directions(_ n: Int) -> [SIMD3<Float>] {
        let golden = Float.pi * (3 - 5.0.squareRoot().float)
        return (0..<n).map { k in
            let z = 1 - (Float(k) + 0.5) / Float(n) * 2
            let r = (1 - z * z).squareRoot(), a = golden * Float(k)
            return SIMD3(r * cos(a), r * sin(a), z)
        }
    }

    /// The cosine weights of a direction for the six faces of the cube.
    @inline(__always)
    public static func weights(_ d: SIMD3<Float>) -> (Float, Float, Float, Float, Float, Float) {
        (Swift.max(d.x, 0), Swift.max(-d.x, 0), Swift.max(d.y, 0), Swift.max(-d.y, 0), Swift.max(d.z, 0), Swift.max(-d.z, 0))
    }

    private mutating func bake(_ scene: Triangles, rays: Int, bounceStep: Int) {
        let dirs = Self.directions(rays)
        let bounceDirs = stride(from: 0, to: rays, by: bounceStep).map { $0 }
        let nb = bounceDirs.count
        let count = cellCount
        let sx = Int(size.x), sy = Int(size.y), sz = Int(size.z)
        var direct = [Float](repeating: 0, count: count * 6)
        var inside = [Bool](repeating: false, count: count)
        reach = reaches(scene)
        let reach = self.reach
        // For each bounce ray: the cell (−1 escaped) the light leaves from, a little off the
        // surface it hit, and that surface's normal.
        var hitCell = [Int32](repeating: -1, count: count * nb)
        var hitNormal = [SIMD3<Float>](repeating: .zero, count: count * nb)
        var faceWeight: SIMD8<Float> = .zero   // the six faces' summed weights over all rays
        for d in dirs {
            let w = Self.weights(d)
            faceWeight += SIMD8(w.0, w.1, w.2, w.3, w.4, w.5, 0, 0)
        }
        var bounceWeight: SIMD8<Float> = .zero
        for k in bounceDirs {
            let w = Self.weights(dirs[k])
            bounceWeight += SIMD8(w.0, w.1, w.2, w.3, w.4, w.5, 0, 0)
        }
        let origin = self.origin, cell = self.cell
        direct.withUnsafeMutableBufferPointer { directOut in
            inside.withUnsafeMutableBufferPointer { insideOut in
                hitCell.withUnsafeMutableBufferPointer { cellOut in
                    hitNormal.withUnsafeMutableBufferPointer { normalOut in
                        let slabs = sy * sz
                        DispatchQueue.concurrentPerform(iterations: slabs) { row in
                            var stack = [Int32](repeating: 0, count: 64)
                            let j = row % sy, k = row / sy
                            for i in 0..<sx {
                                let c = i + sx * (j + sy * k)
                                let p = origin + SIMD3(Float(i) + 0.5, Float(j) + 0.5, Float(k) + 0.5) * cell
                                var open = SIMD8<Float>.zero
                                var back = 0
                                var b = 0
                                for (r, d) in dirs.enumerated() {
                                    let noted = r % bounceStep == 0
                                    // The rest only ask whether the ray gets out.
                                    if !noted {
                                        if !scene.blocked(p, d, &stack) {
                                            let w = Self.weights(d)
                                            open += SIMD8(w.0, w.1, w.2, w.3, w.4, w.5, 0, 0)
                                        }
                                        continue
                                    }
                                    let hit = scene.nearest(p, d, &stack)
                                    if let hit {
                                        // The light leaves the face the ray came to.
                                        let toward = simd_dot(hit.normal, d) > 0 ? -hit.normal : hit.normal
                                        if toward != hit.normal { back += 1 }
                                        let q = p + d * hit.t + toward * IndoorLight.offset
                                        let g = (q - origin) / cell
                                        if all(g .>= 0), g.x < Float(sx), g.y < Float(sy), g.z < Float(sz) {
                                            cellOut[c * nb + b] = Self.nearest(g, (p + d * hit.t - origin) / cell, reach, sx, sy, sz)
                                        }
                                        normalOut[c * nb + b] = toward
                                    } else {
                                        let w = Self.weights(d)
                                        open += SIMD8(w.0, w.1, w.2, w.3, w.4, w.5, 0, 0)
                                        cellOut[c * nb + b] = -2
                                    }
                                    b += 1
                                }
                                // A point inside a wall sees the backs of its faces.
                                insideOut[c] = back * 10 > nb * 6 || reach[c] & Self.insideBit != 0
                                for f in 0..<6 { directOut[c * 6 + f] = open[f] / faceWeight[f] }
                            }
                        }
                    }
                }
            }
        }
        for c in 0..<count where inside[c] { self.reach[c] |= Self.insideBit }
        Self.fillInside(&direct, inside, sx, sy, sz)
        // The bounces: each surface a bounce ray hits gives back `albedo` of what reaches it
        // (its cell's cube toward its normal), starting from the light straight from outside.
        let bounce = Bounce(hitCell: hitCell, hitNormal: hitNormal, directions: bounceDirs.map { dirs[$0] },
                            weight: bounceWeight, inside: inside, size: (sx, sy, sz))
        let total = bounce.run(direct, limit: 1)
        // The lamps' light: straight from each (shadowed by the building), then bounced the same way.
        if !lamps.isEmpty {
            var lampDirect = [Float](repeating: 0, count: count * 6)
            let lamps = self.lamps
            lampDirect.withUnsafeMutableBufferPointer { out in
                DispatchQueue.concurrentPerform(iterations: sy * sz) { row in
                    var stack = [Int32](repeating: 0, count: 64)
                    let j = row % sy, k = row / sy
                    for i in 0..<sx {
                        let c = i + sx * (j + sy * k)
                        let p = origin + SIMD3(Float(i) + 0.5, Float(j) + 0.5, Float(k) + 0.5) * cell
                        for lamp in lamps {
                            let e = lamp.irradiance(at: p)
                            guard e.light > 0 else { continue }
                            let to = e.toward
                            if scene.blocked(p, to, &stack, within: e.distance - 0.02) { continue }
                            let w = Self.weights(to)
                            out[c * 6] += w.0 * e.light
                            out[c * 6 + 1] += w.1 * e.light
                            out[c * 6 + 2] += w.2 * e.light
                            out[c * 6 + 3] += w.3 * e.light
                            out[c * 6 + 4] += w.4 * e.light
                            out[c * 6 + 5] += w.5 * e.light
                        }
                    }
                }
            }
            Self.fillInside(&lampDirect, inside, sx, sy, sz)
            lampValues = bounce.run(lampDirect, limit: .infinity)
            lampBounceValues = zip(lampValues, lampDirect).map { Swift.max($0 - $1, 0) }
        }
        // Drawn as the eye takes it in: a room's few percent of the daylight lifted (the eye
        // also adapts, EyeAdaptation), so a lit room reads dim, not black.
        values = total.map { pow(Swift.max($0, 0), Self.lift) }
        insideCells = inside
    }

    /// How far each probe sees along the axes (`reach`; of the inside ones only those on a wall's face are
    /// marked yet).
    private func reaches(_ scene: Triangles) -> [UInt32] {
        let sx = Int(size.x), sy = Int(size.y), sz = Int(size.z), cell = self.cell
        var out = [UInt32](repeating: 0, count: cellCount)
        out.withUnsafeMutableBufferPointer { out in
            DispatchQueue.concurrentPerform(iterations: sy * sz) { row in
                var stack = [Int32](repeating: 0, count: 64)
                let j = row % sy, k = row / sy
                for i in 0..<sx {
                    let p = centre(i, j, k)
                    var bits: UInt32 = 0
                    for f in 0..<6 {
                        // (A hair off the axis: a ray along a box's own diagonal edge may slip by it.)
                        var d = SIMD3<Float>(1e-4, 1.7e-4, 2.3e-4)
                        d[f / 2] = f % 2 == 0 ? 1 : -1
                        // From a little behind, to meet a face the probe stands on: it would see
                        // both sides of it, so it counts as in the wall.
                        let t = (scene.nearest(p - d * 0.002, d, &stack)?.t ?? .infinity) - 0.002
                        if t < 0.001 { bits |= Self.insideBit; continue }
                        let steps = UInt32(Swift.min(t / cell * Self.reachSteps, 31))
                        bits |= steps << UInt32(5 * f)
                    }
                    out[i + sx * (j + sy * k)] = bits
                }
            }
        }
        return out
    }

    /// The probe standing for the light at g (in cells) off a surface at s: of the eight round it
    /// the nearest that sees the surface.
    private static func nearest(_ g: SIMD3<Float>, _ s: SIMD3<Float>, _ reach: [UInt32], _ sx: Int, _ sy: Int, _ sz: Int) -> Int32 {
        let own = Int(g.x) + sx * (Int(g.y) + sy * Int(g.z))
        if sees(reach[own], s - (g.rounded(.down) + 0.5)) { return Int32(own) }
        var best = own, least = Float.infinity
        let low = (g - 0.5).rounded(.down)
        for n in 0..<8 {
            let at = low + SIMD3(Float(n & 1), Float(n >> 1 & 1), Float(n >> 2))
            guard all(at .>= 0), at.x < Float(sx), at.y < Float(sy), at.z < Float(sz) else { continue }
            let c = Int(at.x) + sx * (Int(at.y) + sy * Int(at.z)), d = g - at - 0.5
            let away = simd_length_squared(d)
            if away < least, sees(reach[c], s - at - 0.5) { best = c; least = away }
        }
        return Int32(best)
    }

    /// The bounces: each surface a bounce ray hits gives back `albedo` of the light reaching
    /// it (its cell's cube toward its normal), starting from the light reaching it directly.
    struct Bounce {
        var hitCell: [Int32]
        var hitNormal: [SIMD3<Float>]
        var directions: [SIMD3<Float>]
        var weight: SIMD8<Float>
        var inside: [Bool]
        var size: (Int, Int, Int)

        func run(_ direct: [Float], limit: Float) -> [Float] {
            let nb = directions.count, count = inside.count
            var total = direct
            for _ in 0..<IndoorLight.bounces {
                var next = direct
                let previous = total
                next.withUnsafeMutableBufferPointer { out in
                    previous.withUnsafeBufferPointer { prev in
                        Parallel.forRanges(count) { range in
                            for c in range where !inside[c] {
                                var got = SIMD8<Float>.zero
                                for b in 0..<nb {
                                    let h = hitCell[c * nb + b]
                                    guard h >= 0 else { continue }
                                    let e = IndoorLight.cube(prev, Int(h), hitNormal[c * nb + b])
                                    let w = IndoorLight.weights(directions[b])
                                    got += SIMD8(w.0, w.1, w.2, w.3, w.4, w.5, 0, 0) * (IndoorLight.albedo * e)
                                }
                                for f in 0..<6 { out[c * 6 + f] = Swift.min(limit, out[c * 6 + f] + got[f] / weight[f]) }
                            }
                        }
                    }
                }
                IndoorLight.fillInside(&next, inside, size.0, size.1, size.2)
                total = next
            }
            return total
        }
    }

    /// Cells inside walls take the darkest of their neighbours outside them (so a read that
    /// strays into a wall doesn't bring the open air's light indoors).
    static func fillInside(_ v: inout [Float], _ inside: [Bool], _ sx: Int, _ sy: Int, _ sz: Int) {
        var done = inside.map { !$0 }
        for _ in 0..<4 {
            var changed = false
            var next = done
            for k in 0..<sz { for j in 0..<sy { for i in 0..<sx {
                let c = i + sx * (j + sy * k)
                guard !done[c] else { continue }
                var best = [Float](repeating: 2, count: 6)
                var found = false
                for (di, dj, dk) in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
                    let a = i + di, b = j + dj, e = k + dk
                    guard a >= 0, b >= 0, e >= 0, a < sx, b < sy, e < sz else { continue }
                    let n = a + sx * (b + sy * e)
                    guard done[n] else { continue }
                    found = true
                    for f in 0..<6 { best[f] = Swift.min(best[f], v[n * 6 + f]) }
                }
                if found {
                    for f in 0..<6 { v[c * 6 + f] = best[f] }
                    next[c] = true
                    changed = true
                }
            }}}
            done = next
            if !changed { break }
        }
        for c in done.indices where !done[c] { for f in 0..<6 { v[c * 6 + f] = 0 } }
    }

    /// A cube's value toward a normal: its faces weighted by the normal's squared parts.
    @inline(__always)
    static func cube(_ v: UnsafeBufferPointer<Float>, _ c: Int, _ n: SIMD3<Float>) -> Float {
        let n2 = n * n
        return n2.x * v[c * 6 + (n.x >= 0 ? 0 : 1)] + n2.y * v[c * 6 + (n.y >= 0 ? 2 : 3)] + n2.z * v[c * 6 + (n.z >= 0 ? 4 : 5)]
    }

    /// The share of the outdoor light reaching a surface facing `n` at `p` (building frame;
    /// read `offset` off the surface along n), between the probes; 1 outside the grid, and
    /// fading to 1 over its outermost metre.
    public func light(at p: SIMD3<Float>, normal n: SIMD3<Float>) -> Float {
        read(values, at: p, of: p, normal: n, outside: 1)
    }

    /// The lamps' irradiance (intensity 1) on a surface facing n at p, as `light`; 0 outside.
    public func lamp(at p: SIMD3<Float>, normal n: SIMD3<Float>) -> Float {
        lampValues.isEmpty ? 0 : read(lampValues, at: p, of: p, normal: n, outside: 0)
    }

    /// Between the probes round p that see the surface at `surface` it is read for: p itself may
    /// be through a wall that faces it closely.
    func read(_ values: [Float], at p: SIMD3<Float>, of surface: SIMD3<Float>, normal n: SIMD3<Float>, outside: Float) -> Float {
        let g = (p - origin) / cell
        let s = SIMD3<Float>(Float(size.x), Float(size.y), Float(size.z))
        if g.x < 0 || g.y < 0 || g.z < 0 || g.x > s.x || g.y > s.y || g.z > s.z { return outside }
        let edge = Swift.min(Swift.min(Swift.min(g.x, s.x - g.x), Swift.min(g.y, s.y - g.y)), Swift.min(g.z, s.z - g.z)) * cell
        let fade = Swift.min(1, Swift.max(0, edge - 0.25) / 0.75)
        // Trilinear between the centres that see the point, clamped to the grid.
        let t = SIMD3<Float>(Swift.min(Swift.max(g.x - 0.5, 0), s.x - 1), Swift.min(Swift.max(g.y - 0.5, 0), s.y - 1),
                             Swift.min(Swift.max(g.z - 0.5, 0), s.z - 1))
        let i0 = Int(t.x), j0 = Int(t.y), k0 = Int(t.z)
        let fx = t.x - Float(i0), fy = t.y - Float(j0), fz = t.z - Float(k0)
        let sx = Int(size.x), sy = Int(size.y), sz = Int(size.z)
        var sum: Float = 0, weight: Float = 0, darkest = Float.infinity, within: Float = 0, walls: Float = 0
        func share(_ d: Int, _ f: Float) -> Float { d == 0 ? 1 - f : f }
        // (The surface from the low corner's probe, in cells.)
        let from = (surface - origin) / cell - 0.5 - SIMD3(Float(i0), Float(j0), Float(k0))
        let hides = !reach.isEmpty && !(clear(i0, j0, k0) && Self.sees(reach[i0 + sx * (j0 + sy * k0)], from))
        let least = hides ? Self.least : 0
        values.withUnsafeBufferPointer { v in
            for dk in 0...1 { for dj in 0...1 { for di in 0...1 {
                let i = Swift.min(i0 + di, sx - 1), j = Swift.min(j0 + dj, sy - 1), k = Swift.min(k0 + dk, sz - 1)
                let w = Swift.max(share(di, fx), least) * Swift.max(share(dj, fy), least) * Swift.max(share(dk, fz), least)
                let c = i + sx * (j + sy * k)
                if hides, !Self.sees(reach[c], from - SIMD3(Float(di), Float(dj), Float(dk))) {
                    // (Whichever way: the way it faces may be the open air's on the far side of a wall.)
                    var least = Float.infinity
                    for f in 0..<6 { least = Swift.min(least, v[c * 6 + f]) }
                    if reach[c] & Self.insideBit != 0 { within += least; walls += 1 } else { darkest = Swift.min(darkest, least) }
                    continue
                }
                weight += w
                sum += w * Self.cube(v, c, n)
            }}}
        }
        sum = weight > 0 ? sum / weight : (walls > 0 ? within / walls : darkest) * Self.crevice
        return outside + (sum - outside) * fade
    }

    /// The light a surface facing n at a point on it gets (read `offset` off it).
    public func surface(at p: SIMD3<Float>, normal n: SIMD3<Float>) -> Float {
        read(values, at: p + n * Self.offset, of: p, normal: n, outside: 1)
    }

    /// The lamps' irradiance (intensity 1) on a surface facing n at a point on it.
    public func surfaceLamp(at p: SIMD3<Float>, normal n: SIMD3<Float>) -> Float {
        lampValues.isEmpty ? 0 : read(lampValues, at: p + n * Self.offset, of: p, normal: n, outside: 0)
    }

    /// The light around an eye at p looking along `forward` (building frame): half what it
    /// sees ahead, half the average all round.
    public func eye(at p: SIMD3<Float>, looking forward: SIMD3<Float>) -> Float {
        var around: Float = 0
        for n in [SIMD3<Float>(1, 0, 0), SIMD3(-1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, -1, 0), SIMD3(0, 0, 1), SIMD3(0, 0, -1)] {
            around += light(at: p, normal: n)
        }
        // Looking along forward, the light comes from ahead: the cube faces facing back at it.
        let ahead = light(at: p, normal: -simd_normalize(forward))
        return 0.5 * ahead + 0.5 * around / 6
    }
}

private extension Double {
    var float: Float { Float(self) }
}

/// A building's triangles in a bounding volume hierarchy, for the probes' rays.
struct Triangles {
    struct Triangle {
        var a: SIMD3<Float>, e1: SIMD3<Float>, e2: SIMD3<Float>
        /// Facing out (the vertex normals', whichever way the corners wind).
        var normal: SIMD3<Float>
        init(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, normal: SIMD3<Float>) {
            self.a = a
            e1 = b - a
            e2 = c - a
            var n = simd_cross(e1, e2)
            let l = simd_length(n)
            n = l > 0 ? n / l : SIMD3(0, 0, 1)
            self.normal = simd_dot(n, normal) < 0 ? -n : n
        }
        var lo: SIMD3<Float> { pointwiseMin(pointwiseMin(a, a + e1), a + e2) }
        var hi: SIMD3<Float> { pointwiseMax(pointwiseMax(a, a + e1), a + e2) }
        var centre: SIMD3<Float> { a + (e1 + e2) / 3 }
    }
    struct Node {
        var lo: SIMD3<Float>, hi: SIMD3<Float>
        /// A leaf's first triangle and count; an inner node's first child (the second follows it) and 0.
        var first: Int32, count: Int32
    }
    var tris: [Triangle]
    /// Each one's place in the list the hierarchy was made from.
    var source: [Int32] = []
    var nodes: [Node] = []
    var lo: SIMD3<Float> { nodes[0].lo }
    var hi: SIMD3<Float> { nodes[0].hi }

    init(_ triangles: [Triangle]) {
        tris = triangles
        let centres = tris.map(\.centre)
        var order = Array(0..<tris.count)
        nodes.reserveCapacity(2 * tris.count / 2 + 1)
        nodes.append(Node(lo: .zero, hi: .zero, first: 0, count: 0))
        var work: [(node: Int, range: Range<Int>)] = [(0, 0..<tris.count)]
        while let (n, range) = work.popLast() {
            var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
            var clo = lo, chi = hi
            for k in range {
                lo = pointwiseMin(lo, tris[order[k]].lo)
                hi = pointwiseMax(hi, tris[order[k]].hi)
                clo = pointwiseMin(clo, centres[order[k]])
                chi = pointwiseMax(chi, centres[order[k]])
            }
            nodes[n].lo = lo
            nodes[n].hi = hi
            let span = chi - clo
            let axis = span.x >= span.y && span.x >= span.z ? 0 : (span.y >= span.z ? 1 : 2)
            if range.count <= 4 || span[axis] <= 0 {
                nodes[n].first = Int32(range.lowerBound)
                nodes[n].count = Int32(range.count)
                continue
            }
            // Split at the middle of the centres' span (falling back to the median).
            let mid = clo[axis] + span[axis] / 2
            var split = range.lowerBound
            for k in range where centres[order[k]][axis] < mid {
                order.swapAt(k, split)
                split += 1
            }
            if split == range.lowerBound || split == range.upperBound {
                order[range].sort { centres[$0][axis] < centres[$1][axis] }
                split = (range.lowerBound + range.upperBound) / 2
            }
            let left = nodes.count
            nodes.append(Node(lo: .zero, hi: .zero, first: 0, count: 0))
            nodes.append(Node(lo: .zero, hi: .zero, first: 0, count: 0))
            nodes[n].first = Int32(left)
            work.append((left, range.lowerBound..<split))
            work.append((left + 1, split..<range.upperBound))
        }
        tris = order.map { tris[$0] }
        source = order.map(Int32.init)
    }

    /// Whether a ray from p hits any triangle.
    func blocked(_ p: SIMD3<Float>, _ d: SIMD3<Float>, _ stack: inout [Int32], within reach: Float = .infinity) -> Bool {
        let inv = SIMD3<Float>(1 / d.x, 1 / d.y, 1 / d.z)
        var top = 1
        stack[0] = 0
        return nodes.withUnsafeBufferPointer { nodes in
            tris.withUnsafeBufferPointer { tris in
                while top > 0 {
                    top -= 1
                    let node = nodes[Int(stack[top])]
                    let t0 = (node.lo - p) * inv, t1 = (node.hi - p) * inv
                    let tmin = pointwiseMin(t0, t1), tmax = pointwiseMax(t0, t1)
                    let enter = Swift.max(Swift.max(tmin.x, tmin.y), Swift.max(tmin.z, 0))
                    let exit = Swift.min(Swift.min(tmax.x, tmax.y), Swift.min(tmax.z, reach))
                    guard enter <= exit else { continue }
                    if node.count > 0 {
                        for k in Int(node.first)..<Int(node.first + node.count) {
                            if let t = Self.hit(tris[k], p, d), t < reach { return true }
                        }
                    } else {
                        if top + 2 > stack.count { stack.append(contentsOf: [0, 0]) }
                        stack[top] = node.first
                        stack[top + 1] = node.first + 1
                        top += 2
                    }
                }
                return false
            }
        }
    }

    /// Where a ray from p meets a triangle (either face), if it does.
    @inline(__always)
    static func hit(_ tri: Triangle, _ p: SIMD3<Float>, _ d: SIMD3<Float>) -> Float? {
        let h = simd_cross(d, tri.e2)
        let det = simd_dot(tri.e1, h)
        if Swift.abs(det) < 1e-12 { return nil }
        let f = 1 / det
        let s = p - tri.a
        let u = f * simd_dot(s, h)
        if u < 0 || u > 1 { return nil }
        let q = simd_cross(s, tri.e1)
        let v = f * simd_dot(d, q)
        if v < 0 || u + v > 1 { return nil }
        let t = f * simd_dot(tri.e2, q)
        return t > 1e-4 ? t : nil
    }

    /// The nearest triangle along a ray from p (either face): its distance, normal and place in
    /// the list the hierarchy was made from.
    func nearest(_ p: SIMD3<Float>, _ d: SIMD3<Float>, _ stack: inout [Int32]) -> (t: Float, normal: SIMD3<Float>, index: Int)? {
        let inv = SIMD3<Float>(1 / d.x, 1 / d.y, 1 / d.z)
        var best = Float.infinity
        var bestTriangle = 0
        var top = 1
        stack[0] = 0
        return nodes.withUnsafeBufferPointer { nodes in
            tris.withUnsafeBufferPointer { tris in
                while top > 0 {
                    top -= 1
                    let node = nodes[Int(stack[top])]
                    let t0 = (node.lo - p) * inv, t1 = (node.hi - p) * inv
                    let tmin = pointwiseMin(t0, t1), tmax = pointwiseMax(t0, t1)
                    let enter = Swift.max(Swift.max(tmin.x, tmin.y), Swift.max(tmin.z, 0))
                    let exit = Swift.min(Swift.min(tmax.x, tmax.y), Swift.min(tmax.z, best))
                    guard enter <= exit else { continue }
                    if node.count > 0 {
                        for k in Int(node.first)..<Int(node.first + node.count) {
                            if let t = Self.hit(tris[k], p, d), t < best {
                                best = t
                                bestTriangle = k
                            }
                        }
                    } else {
                        if top + 2 > stack.count { stack.append(contentsOf: [0, 0]) }
                        stack[top] = node.first
                        stack[top + 1] = node.first + 1
                        top += 2
                    }
                }
                return best < .infinity ? (best, tris[bestTriangle].normal, Int(source[bestTriangle])) : nil
            }
        }
    }
}

/// The eye's adjustment to the dark indoors: how much brighter than the outdoor exposure the
/// picture is drawn, from the indoor light around the eye (IndoorLight.eye). Into the dark
/// it adapts over a second or two, back into the light faster.
public struct EyeAdaptation: Sendable {
    /// The most the eye opens up indoors (on top of the time of day's exposure).
    public static let maxGain: Double = 4
    /// Gain = light^−strength: a room with a tenth of the outdoor light is drawn 2.5× brighter.
    public static let strength: Double = 0.4
    public static let darkening: Double = 1.2   // time constant into the dark (s)
    public static let brightening: Double = 0.4 // back into the light (s)

    public private(set) var gain: Double = 1

    public init() {}

    public static func target(light: Double) -> Double {
        Swift.min(maxGain, Swift.max(1, pow(Swift.max(light, 1e-3), -strength)))
    }

    /// Eases toward the gain for this light over dt seconds (in log space, as the eye does).
    public mutating func update(light: Double, dt: Double) {
        let want = Self.target(light: light)
        let tau = want > gain ? Self.darkening : Self.brightening
        let k = 1 - exp(-Swift.max(dt, 0) / tau)
        gain = exp(log(gain) + (log(want) - log(gain)) * k)
    }

    /// Settled at this light (a still frame, a jump).
    public mutating func settle(light: Double) { gain = Self.target(light: light) }
}

/// The buildings' indoor light where they stand: each wanted model's probes (IndoorLight),
/// baked once a model however many structures stand from it, placed in the world.
public struct IndoorLights: Sendable {
    public struct Placed: Sendable {
        public var light: IndoorLight
        /// The structure's centre and floor height (world m) and its axis (+u).
        public var x: Double, y: Double, elevation: Double
        public var axis: (x: Double, y: Double)
        /// Its lamps' type and intensity (renderer irradiance at 1 m on the axis): the
        /// structure's "lamp" and "lampIntensity" properties, or a bare bulb.
        public var lamp: LampType = .incandescent
        public var intensity: Float = IndoorLights.bulbIntensity
        /// The structure's.
        public var id = ""
        /// World → the building's frame.
        public func local(_ p: SIMD3<Double>) -> SIMD3<Float> {
            let dx = p.x - x, dy = p.y - y
            return SIMD3(Float(dx * axis.x + dy * axis.y), Float(dx * axis.y - dy * axis.x), Float(p.z - elevation))
        }
        public func local(direction n: SIMD3<Double>) -> SIMD3<Float> {
            SIMD3(Float(n.x * axis.x + n.y * axis.y), Float(n.x * axis.y - n.y * axis.x), Float(n.z))
        }
        func contains(_ q: SIMD3<Float>) -> Bool {
            let g = (q - light.origin) / light.cell
            return g.x >= 0 && g.y >= 0 && g.z >= 0 && g.x <= Float(light.size.x) && g.y <= Float(light.size.y)
                && g.z <= Float(light.size.z)
        }
    }

    public var placed: [Placed] = []
    /// A bare bulb's intensity (renderer units: a floodlight's is 40, Floodlights.intensity).
    public static let bulbIntensity: Float = 0.25

    public init() {}

    /// Each building's lamps' colour times their output and intensity at `hour` on `day`
    /// (renderer irradiance at 1 m), zero while the photocell holds them off (or `off`).
    public func lampLight(hour: Double, day: Int, off: Bool = false) -> [SIMD3<Float>] {
        guard !off, let minutes = Photocell.minutesOn(hour: hour, day: day) else {
            return placed.map { _ in .zero }
        }
        return placed.map { p in
            guard !p.light.lamps.isEmpty else { return .zero }
            let state = p.lamp.state(minutesOn: minutes)
            return SIMD3<Float>(state.colour) * Float(state.output) * p.intensity
        }
    }

    /// The lamps' irradiance (per unit of intensity) on a surface facing n at world point p.
    public func lamp(at p: SIMD3<Double>, normal n: SIMD3<Double>) -> Double {
        let q = p + n * Double(IndoorLight.offset)
        for v in placed {
            let l = v.local(q)
            if v.contains(l) { return Double(v.light.surfaceLamp(at: v.local(p), normal: v.local(direction: n))) }
        }
        return 0
    }

    /// From the structures and the models they stand from (in their frame: BuildingRenderer's).
    /// Without `baked` the probes' places only, their light left to the GPU (IndoorRelight).
    public init(_ models: [(structure: Structure, model: StructureModel)], baked bakes: Bool = true) {
        var baked: [String: IndoorLight?] = [:]
        for (s, model) in models {
            guard IndoorLight.wanted(model) else { continue }
            let name = s.properties["model"] ?? s.id
            let light: IndoorLight?
            if let done = baked[name] { light = done } else {
                let start = DispatchTime.now().uptimeNanoseconds
                light = IndoorLight(mesh: model.meshWithoutDoors, lamps: model.bulbs.map(IndoorLight.Lamp.init), baked: bakes)
                baked[name] = light
                let seconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
                if bakes { print("indoor light: \(name), \(light?.cellCount ?? 0) probes, \(model.bulbs.count) lamps in \(String(format: "%.2f", seconds)) s") }
            }
            guard let light else { continue }
            var placed = Placed(light: light, x: s.x, y: s.y, elevation: s.elevation, axis: s.axis)
            placed.id = s.id
            if let type = s.properties["lamp"].flatMap(LampType.init(property:)) { placed.lamp = type }
            if let i = s.properties["lampIntensity"].flatMap(Float.init) { placed.intensity = i }
            self.placed.append(placed)
        }
    }

    /// The share of the outdoor light reaching a surface facing n at world point p (read
    /// IndoorLight.offset off it, as the shaders do).
    public func surface(at p: SIMD3<Double>, normal n: SIMD3<Double>) -> Double {
        let q = p + n * Double(IndoorLight.offset)
        for v in placed {
            let l = v.local(q)
            if v.contains(l) { return Double(v.light.surface(at: v.local(p), normal: v.local(direction: n))) }
        }
        return 1
    }

    /// The light around an eye at p looking along forward (IndoorLight.eye); 1 outdoors.
    public func eye(at p: SIMD3<Double>, looking forward: SIMD3<Double>) -> Double {
        for v in placed {
            let l = v.local(p)
            if v.contains(l) { return Double(v.light.eye(at: l, looking: v.local(direction: forward))) }
        }
        return 1
    }
}

/// Lines of sight through a building's traced triangles, in its frame (u, v, up): which of its
/// bulbs the eye could see the light of (Floodlights.nearest).
public struct BuildingSight: Sendable {
    let scene: Triangles

    public init?(mesh: BuildingMesh) {
        var tris: [Triangles.Triangle] = []
        tris.reserveCapacity(mesh.triangleCount)
        for t in stride(from: 0, to: mesh.indices.count - 2, by: 3) {
            let a = mesh.vertices[Int(mesh.indices[t])], b = mesh.vertices[Int(mesh.indices[t + 1])],
                c = mesh.vertices[Int(mesh.indices[t + 2])]
            guard a.traced else { continue }
            tris.append(.init(a.position, b.position, c.position, normal: a.normal + b.normal + c.normal))
        }
        guard !tris.isEmpty else { return nil }
        scene = Triangles(tris)
    }

    /// Whether nothing of the building stands between a and b (stopping `margin` short of b).
    public func clear(_ a: SIMD3<Float>, _ b: SIMD3<Float>, margin: Float = 0.1) -> Bool {
        let d = b - a
        let length = simd_length(d)
        guard length > margin else { return true }
        var stack = [Int32](repeating: 0, count: 64)
        return !scene.blocked(a, d / length, &stack, within: length - margin)
    }
}
