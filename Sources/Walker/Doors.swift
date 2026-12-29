import Foundation
import IslandCore

/// A hinged door where it stands in the world (a model's DOOR_ node, StructureModel.Door):
/// its leaf turns about a vertical hinge line. The walker pushes it open by walking into it,
/// and it stays where it was left (stiff, rusty hinges: it coasts a little and stops).
public struct SwingingDoor: Sendable, Equatable {
    /// The hinge line, world xy.
    public var hinge: SIMD2<Double>
    /// The leaf's bearing shut: the angle (counter-clockwise from +x) of its frame's first axis.
    public var shut: Double
    /// The leaf's extent in its frame from the hinge: along it (`along`) and across it to its
    /// left (`across`), as modelled shut.
    public var along: ClosedRange<Double>
    public var across: ClosedRange<Double>
    public var bottom: Double
    public var top: Double
    /// How far it turns each way from shut (radians, counter-clockwise positive).
    public var swing: ClosedRange<Double>
    /// Where it stands now, and how fast it turns (radians a second).
    public var angle: Double
    public var rate = 0.0

    public init(hinge: SIMD2<Double>, shut: Double, along: ClosedRange<Double>, across: ClosedRange<Double>,
                bottom: Double, top: Double, swing: ClosedRange<Double>, angle: Double = 0) {
        self.hinge = hinge
        self.shut = shut
        self.along = along
        self.across = across
        self.bottom = bottom
        self.top = top
        self.swing = swing
        self.angle = Swift.min(Swift.max(angle, swing.lowerBound), swing.upperBound)
    }

    /// Unit vector along the leaf at `angle`.
    func direction(_ angle: Double) -> SIMD2<Double> { SIMD2(cos(shut + angle), sin(shut + angle)) }

    /// p in the leaf's frame at `angle`: along it from the hinge, and to its left.
    func local(_ p: SIMD2<Double>, _ angle: Double) -> SIMD2<Double> {
        let d = direction(angle), q = p - hinge
        return SIMD2((q * d).sum(), d.x * q.y - d.y * q.x)
    }

    /// How far p is from the leaf at `angle` (0 inside it).
    func distance(_ p: SIMD2<Double>, _ angle: Double) -> Double {
        let q = local(p, angle)
        let dx = Swift.max(along.lowerBound - q.x, 0, q.x - along.upperBound)
        let dy = Swift.max(across.lowerBound - q.y, 0, q.y - across.upperBound)
        return (dx * dx + dy * dy).squareRoot()
    }

    /// The leaf as a collider: a wall to the body and the camera.
    public var box: ColliderBox {
        let d = direction(angle), left = SIMD2(-d.y, d.x)
        let mid = hinge + d * ((along.lowerBound + along.upperBound) / 2) + left * ((across.lowerBound + across.upperBound) / 2)
        // ColliderBox's second axis is to the right of its first.
        return ColliderBox(centre: mid, axis: d,
                           half: SIMD2((along.upperBound - along.lowerBound) / 2, (across.upperBound - across.lowerBound) / 2),
                           bottom: bottom, top: top, wall: true)
    }
}

/// Every door on the island, pushed by the body (`update`) before it moves.
public struct Doors: Sendable, Equatable {
    public var doors: [SwingingDoor]

    /// How close the body's footprint comes before the door gives way: more than it walks in
    /// a frame at a sprint, so it pushes the leaf and never stops against it.
    public static let reach = 0.14
    /// The fastest a push turns a door (radians a second), and how quickly it stops once let
    /// go (per second): rusty hinges.
    public static let fastest = 4.0
    public static let friction = 6.0
    /// No push within this of the hinge: the body brushing past the jamb.
    public static let hingeClear = 0.15

    public init(_ doors: [SwingingDoor] = []) { self.doors = doors }

    /// The doors' leaves as colliders.
    public var boxes: [ColliderBox] { doors.map(\.box) }
    /// Each door's angle from shut, in order (the renderer's).
    public var angles: [Float] { doors.map { Float($0.angle) } }

    /// Pushes the doors the body's footprint (circles of `Body.radius` round `footprint`, feet
    /// at `feet`) comes within `reach` of, away from it, and lets the rest coast to a stop.
    public mutating func update(footprint: [SIMD2<Double>], feet: Double, dt: Double) {
        guard dt > 0 else { return }
        let r = Body.radius + Doors.reach
        for i in doors.indices {
            var door = doors[i]
            let level = feet < door.top && feet + Body.height > door.bottom
            let before = door.angle
            var pushed = false
            if level {
                for c in footprint {
                    guard door.distance(c, door.angle) < r else { continue }
                    let q = door.local(c, door.angle)
                    guard q.x > door.along.lowerBound + Doors.hingeClear else { continue }
                    // On the leaf's left the door turns clockwise, away from it.
                    let away = q.y > (door.across.lowerBound + door.across.upperBound) / 2 ? -1.0 : 1.0
                    let limit = away > 0 ? door.swing.upperBound : door.swing.lowerBound
                    let most = Doors.fastest * dt
                    var a = door.angle
                    let step = 0.5 * Double.pi / 180
                    var turned = 0.0
                    while door.distance(c, a) < r, turned < most, (limit - a) * away > 0 {
                        a = away > 0 ? Swift.min(a + step, limit) : Swift.max(a - step, limit)
                        turned += step
                    }
                    if a != door.angle {
                        door.angle = a
                        pushed = true
                    }
                }
            }
            if pushed {
                door.rate = (door.angle - before) / dt
            } else if door.rate != 0 {
                // Coasting: slows, stops at either end and short of the body.
                var a = door.angle + door.rate * dt
                a = Swift.min(Swift.max(a, door.swing.lowerBound), door.swing.upperBound)
                if level, footprint.contains(where: { door.distance($0, a) < Body.radius }) { a = door.angle }
                door.rate = a == door.angle ? 0 : door.rate * exp(-Doors.friction * dt)
                if abs(door.rate) < 0.02 { door.rate = 0 }
                door.angle = a
            }
            doors[i] = door
        }
    }
}

extension WalkerWorld {
    /// A model's doors where structure `s` stands, each at the angle it was modelled to stand
    /// open at.
    public static func doors(of model: StructureModel, at s: Structure) -> [SwingingDoor] {
        model.doors.compactMap { d in
            let h = s.world(u: d.hinge.x, v: d.hinge.y)
            let hinge = SIMD2(h.x, h.y)
            let points = d.vertices.map { i -> SIMD3<Double> in
                let p = model.mesh.vertices[i].position
                let w = s.world(u: Double(p.x), v: Double(p.y))
                return SIMD3(w.x, w.y, s.elevation + Double(p.z))
            }
            guard !points.isEmpty else { return nil }
            // The leaf runs from the hinge towards its far edge: the mean of its corners.
            var mean = SIMD2<Double>(0, 0)
            for p in points { mean += SIMD2(p.x, p.y) - hinge }
            mean /= Double(points.count)
            let shut = atan2(mean.y, mean.x)
            var lo = SIMD2(Double.infinity, .infinity), hi = -lo, bottom = Double.infinity, top = -bottom
            let probe = SwingingDoor(hinge: hinge, shut: shut, along: 0...0, across: 0...0, bottom: 0, top: 0, swing: 0...0)
            for p in points {
                let q = probe.local(SIMD2(p.x, p.y), 0)
                lo = pointwiseMin(lo, q)
                hi = pointwiseMax(hi, q)
                bottom = Swift.min(bottom, p.z)
                top = Swift.max(top, p.z)
            }
            return SwingingDoor(hinge: hinge, shut: shut, along: lo.x...hi.x, across: lo.y...hi.y,
                                bottom: bottom, top: top, swing: d.swing, angle: d.open)
        }
    }
}
