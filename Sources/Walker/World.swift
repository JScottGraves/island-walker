import Foundation
import IslandCore

/// What the walker's body and the chase camera bump into, in world metres (x east, y north,
/// z up): the ground, the sea, building walls, structure colliders and tree trunks.
/// Pure data and closures, so the controller runs (and is tested) without a renderer.
public struct WalkerWorld {
    /// Ground height under a point (the renderer's fine detail in the app).
    public var terrain: (Double, Double) -> Double
    /// The sea's surface height (0 m): water deeper than `Body.deepestWading` stops the body.
    public var seaLevel: Double
    /// Walls that block at any height (a hangar's walls, its door leaves).
    public var walls: [WallSegment]
    /// Structure colliders: stood on or hopped onto when low, walls when tall (and a
    /// building's walls, `ColliderBox.wall`, at any height).
    public var boxes: [ColliderBox]
    /// A building's ramps and stairs: walked up and down like the ground.
    public var ramps: [Ramp]
    /// Tree trunks near the body.
    public var trunks: [Trunk]

    public init(terrain: @escaping (Double, Double) -> Double, seaLevel: Double = 0,
                walls: [WallSegment] = [], boxes: [ColliderBox] = [], ramps: [Ramp] = [], trunks: [Trunk] = []) {
        self.terrain = terrain
        self.seaLevel = seaLevel
        self.walls = walls
        self.boxes = boxes
        self.ramps = ramps
        self.trunks = trunks
    }

    /// The surface the body stands on at (x, y) for a body whose feet are at `feet`: the
    /// terrain, or the top of a collider or a ramp there low enough to step or hop onto
    /// (within `reach` of the feet; a taller one is a wall, `blocking`). A floor overhead
    /// (a storey above) is out of reach, so each storey stands on its own floor.
    public func ground(_ x: Double, _ y: Double, feet: Double, reach: Double = Body.highestHop) -> Double {
        var h = terrain(x, y)
        for b in boxes where !b.wall && b.contains(x, y) && b.top <= feet + reach + 1e-6 && b.top > h {
            h = b.top
        }
        for r in ramps where r.box.contains(x, y) {
            let s = r.surface(x, y)
            if s <= feet + reach + 1e-6, s > h { h = s }
        }
        return h
    }

    /// What a hand or foot rests on at (x, y): `ground`, but on a collider what's drawn of its
    /// top (`ColliderBox.relief`), which can lie a few centimetres under the box's.
    public func footing(_ x: Double, _ y: Double, feet: Double) -> Double {
        let h = ground(x, y, feet: feet)
        var under = Double.infinity
        for b in boxes where b.relief != nil && abs(b.top - h) < 1e-9 && b.contains(x, y) { under = Swift.min(under, b.sunk(x, y)) }
        return under < .infinity ? h - under : h
    }

    /// Whether a collider is a wall for a body with feet at `feet`: its top beyond a hop, and
    /// its bottom below the body's back.
    public func blocks(_ b: ColliderBox, feet: Double, height: Double = Body.height) -> Bool {
        b.top > feet + (b.wall ? 0.02 : Body.highestHop + 1e-6) && b.bottom < feet + height
    }

    /// Water depth over the ground at (x, y) (≤ 0 on dry land).
    public func depth(_ x: Double, _ y: Double) -> Double { seaLevel - terrain(x, y) }
}

extension WalkerWorld {
    /// A model's colliders as the walker meets them where structure `s` stands: COL_ and
    /// FLOOR_ boxes, WALL_ boxes (`ColliderBox.wall`), and RAMP_ wedges as ramps.
    public static func colliders(of model: StructureModel, at s: Structure) -> (boxes: [ColliderBox], ramps: [Ramp]) {
        let axis = SIMD2(s.axis.x, s.axis.y)
        var boxes: [ColliderBox] = [], ramps: [Ramp] = []
        for (c, relief) in zip(model.boxes, model.reliefs()) {
            let mid = (c.lo + c.hi) / 2
            let centre = s.world(u: mid.x, v: mid.y)
            let box = ColliderBox(centre: SIMD2(centre.x, centre.y), axis: axis,
                                  half: SIMD2((c.hi.x - c.lo.x) / 2, (c.hi.y - c.lo.y) / 2),
                                  bottom: s.elevation + c.bottom, top: s.elevation + c.top, relief: relief,
                                  wall: c.kind == .wall)
            // (u, v) is the box's own frame: along its axis and across it.
            if c.kind == .ramp { ramps.append(Ramp(box: box, rise: c.rise)) } else { boxes.append(box) }
        }
        return (boxes, ramps)
    }
}

/// A wall's centre line and half thickness, world xy.
public struct WallSegment: Sendable, Equatable {
    public var a: SIMD2<Double>
    public var b: SIMD2<Double>
    public var halfThickness: Double
    /// Its top (m above the sea); walls are taller than anything the body climbs.
    public var top: Double

    public init(a: SIMD2<Double>, b: SIMD2<Double>, halfThickness: Double, top: Double = .infinity) {
        self.a = a
        self.b = b
        self.halfThickness = halfThickness
        self.top = top
    }

    /// The nearest point of the centre line to p.
    public func closest(_ p: SIMD2<Double>) -> SIMD2<Double> {
        let d = b - a
        let t = Swift.min(Swift.max(((p - a) * d).sum() / Swift.max((d * d).sum(), 1e-12), 0), 1)
        return a + d * t
    }
}

/// A structure collider: an upright box turned about z, world coordinates.
public struct ColliderBox: Sendable, Equatable {
    public var centre: SIMD2<Double>
    /// Unit vector along the box's first axis (its structure's axis).
    public var axis: SIMD2<Double>
    /// Half extents along `axis` and across it.
    public var half: SIMD2<Double>
    public var bottom: Double
    public var top: Double
    /// What's drawn of its top, where that isn't flat (nil: as flat as the box).
    public var relief: SurfaceRelief?
    /// A building's wall (or railing): fends the body off at any height, never stood on,
    /// hopped onto or climbed.
    public var wall: Bool

    public init(centre: SIMD2<Double>, axis: SIMD2<Double>, half: SIMD2<Double>, bottom: Double, top: Double,
                relief: SurfaceRelief? = nil, wall: Bool = false) {
        self.centre = centre
        self.axis = axis
        self.half = half
        self.bottom = bottom
        self.top = top
        self.relief = relief
        self.wall = wall
    }

    /// How far under its top a palm or a sole comes to rest at (x, y) (m).
    func sunk(_ x: Double, _ y: Double) -> Double { at(x, y) { $0.resting($1, $2) } }
    /// How far under its top what's drawn is.
    func deep(_ x: Double, _ y: Double) -> Double { at(x, y) { $0.depth($1, $2) } }
    private func at(_ x: Double, _ y: Double, _ read: (SurfaceRelief, Double, Double) -> Double) -> Double {
        guard let relief else { return 0 }
        let q = local(SIMD2(x, y))
        return read(relief, q.x, q.y)
    }

    /// p in the box's frame (along the axis, across it).
    func local(_ p: SIMD2<Double>) -> SIMD2<Double> {
        let d = p - centre
        return SIMD2((d * axis).sum(), d.x * axis.y - d.y * axis.x)
    }

    func world(_ q: SIMD2<Double>) -> SIMD2<Double> {
        centre + axis * q.x + SIMD2(axis.y, -axis.x) * q.y
    }

    public func contains(_ x: Double, _ y: Double) -> Bool {
        let q = local(SIMD2(x, y))
        return abs(q.x) <= half.x && abs(q.y) <= half.y
    }

    /// The side something inside the footprint at `p`, going along `d`, goes out through: which
    /// half extent, how far off it is and its outward normal.
    func side(from p: SIMD2<Double>, along d: SIMD2<Double>) -> (index: Int, distance: Double, outward: SIMD2<Double>)? {
        let q = local(p), dl = SIMD2((d * axis).sum(), d.x * axis.y - d.y * axis.x)
        var index = -1, leave = Double.infinity
        for i in 0..<2 where abs(dl[i]) > 1e-9 {
            let t = ((dl[i] > 0 ? half[i] : -half[i]) - q[i]) / dl[i]
            if t < leave { leave = t; index = i }
        }
        guard index >= 0 else { return nil }
        var n = SIMD2<Double>(0, 0)
        n[index] = dl[index] > 0 ? 1 : -1
        return (index, half[index] - q[index] * n[index], axis * n.x + SIMD2(axis.y, -axis.x) * n.y)
    }

    /// The nearest point of the box (its footprint, filled) to p.
    public func closest(_ p: SIMD2<Double>) -> SIMD2<Double> {
        let q = local(p)
        return world(SIMD2(Swift.min(Swift.max(q.x, -half.x), half.x), Swift.min(Swift.max(q.y, -half.y), half.y)))
    }
}

/// A ramp or a flight of stairs: a solid wedge under a top that rises along one of its box's
/// axes to `box.top` at its high end. Walked like the ground; the body is fended off its
/// sides only where its top is more than a hop over the feet.
public struct Ramp: Sendable, Equatable {
    public var box: ColliderBox
    /// Rise per metre along the box's axis and across it (one of them zero).
    public var rise: SIMD2<Double>

    public init(box: ColliderBox, rise: SIMD2<Double>) {
        self.box = box
        self.rise = rise
    }

    /// The top's height over (x, y) (clamped to the box's footprint).
    public func surface(_ x: Double, _ y: Double) -> Double {
        let q = box.local(SIMD2(x, y))
        var drop = 0.0
        for i in 0..<2 where rise[i] != 0 {
            let c = Swift.min(Swift.max(q[i], -box.half[i]), box.half[i])
            drop += abs(rise[i]) * (box.half[i] - (rise[i] > 0 ? c : -c))
        }
        return box.top - drop
    }
}

/// A tree trunk at its base: centre and radius (m).
public struct Trunk: Sendable, Equatable {
    public var x: Double
    public var y: Double
    public var radius: Double

    public init(x: Double, y: Double, radius: Double) {
        self.x = x
        self.y = y
        self.radius = radius
    }
}
