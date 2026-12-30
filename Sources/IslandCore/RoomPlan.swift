import Foundation
import simd

/// A building's rooms and the openings between them, for drawing only what a view can see of
/// it: from inside a room, the rooms seen through its doorways and the outdoors through its
/// windows; from outside, the outside and the rooms its openings look into.
///
/// Modelled in Blender as boxes that are never drawn (docs/models.md): ROOM_name fills a
/// room to a few centimetres into its walls (more boxes ROOM_name.001… make up a room that
/// isn't one box), PORTAL_name fills an opening through the thickness of its wall or slab.
/// A portal joins the rooms its two sides open onto, or a room and the outside.
///
/// What is drawn belongs to `cells`: a bit for each room it touches, and `outside` for what
/// no room wholly holds (the walls' outsides, a floor's edges).
public struct RoomPlan: Sendable {
    /// A box in the structure's (u, v, up) frame.
    public struct Box: Sendable, Equatable {
        public var lo: SIMD3<Double>
        public var hi: SIMD3<Double>
        public init(_ lo: SIMD3<Double>, _ hi: SIMD3<Double>) {
            self.lo = lo
            self.hi = hi
        }
        public init(around points: [SIMD3<Double>]) {
            lo = SIMD3(repeating: .infinity)
            hi = SIMD3(repeating: -.infinity)
            for p in points {
                lo = pointwiseMin(lo, p)
                hi = pointwiseMax(hi, p)
            }
        }
        public func grown(_ m: Double) -> Box { Box(lo - m, hi + m) }
        public func union(_ b: Box) -> Box { Box(pointwiseMin(lo, b.lo), pointwiseMax(hi, b.hi)) }
        public func contains(_ p: SIMD3<Double>) -> Bool { all(p .>= lo) && all(p .<= hi) }
        public func contains(_ b: Box) -> Bool { all(b.lo .>= lo) && all(b.hi .<= hi) }
        public func touches(_ b: Box) -> Bool { all(b.lo .<= hi) && all(b.hi .>= lo) }
    }

    public struct Room: Sendable, Equatable {
        public var name: String
        public var boxes: [Box]
    }

    /// An opening across `axis`, the room on its low side and the one on its high side (nil: outside).
    public struct Portal: Sendable, Equatable {
        public var name: String
        public var box: Box
        public var axis: Int
        public var low: Int?
        public var high: Int?
    }

    /// Part of the picture, in clip space's −1…1 (x right, y up).
    public struct Rect: Sendable, Equatable {
        public var lo: SIMD2<Double>
        public var hi: SIMD2<Double>
        public init(_ lo: SIMD2<Double>, _ hi: SIMD2<Double>) {
            self.lo = lo
            self.hi = hi
        }
        public static let full = Rect(SIMD2(-1, -1), SIMD2(1, 1))
        public func union(_ r: Rect) -> Rect { Rect(pointwiseMin(lo, r.lo), pointwiseMax(hi, r.hi)) }
        public func intersection(_ r: Rect) -> Rect? {
            let a = pointwiseMax(lo, r.lo), b = pointwiseMin(hi, r.hi)
            return a.x < b.x && a.y < b.y ? Rect(a, b) : nil
        }
        public func contains(_ r: Rect) -> Bool { all(r.lo .>= lo) && all(r.hi .<= hi) }
    }

    /// What a view sees: the cells to draw, and the part of the picture the outdoors shows in
    /// (nil: none of it).
    public struct View: Sendable, Equatable {
        public var cells: UInt64
        public var outdoors: Rect?
    }

    /// The cell of everything outside the rooms, and room k's.
    public static let outside: UInt64 = 1
    public static func bit(_ room: Int) -> UInt64 { 2 << UInt64(room) }
    static let maxRooms = 63

    /// How far past a room its triangles may lie and still be its own (rounding).
    static let slack = 0.002
    /// How far from a room the eye still draws it: the camera's near plane (0.3 m, its corners
    /// 0.46 m from the eye) can reach into the wall between, and shows the wall's far face.
    static let nearReach = 0.7
    /// Added round each portal in the picture: a pixel or two, for the frame's jitter.
    public static let pad = 0.004

    public let rooms: [Room]
    public let portals: [Portal]
    /// Portals that don't join two different places, too many rooms: a plan with any isn't
    /// used (the building is drawn whole).
    public let problems: [String]

    public init(rooms named: [(name: String, boxes: [Box])], portals openings: [(name: String, box: Box)]) {
        var problems: [String] = []
        let rooms = named.map { Room(name: $0.name, boxes: $0.boxes) }
        if rooms.count > Self.maxRooms { problems.append("\(rooms.count) rooms, more than \(Self.maxRooms)") }
        func room(at p: SIMD3<Double>) -> Int? { rooms.firstIndex { $0.boxes.contains { $0.grown(0.01).contains(p) } } }
        portals = openings.map { name, box in
            let size = box.hi - box.lo
            let axis = size.x <= size.y && size.x <= size.z ? 0 : (size.y <= size.z ? 1 : 2)
            var a = (box.lo + box.hi) / 2, b = a
            a[axis] = box.lo[axis] - 0.05
            b[axis] = box.hi[axis] + 0.05
            let p = Portal(name: name, box: box, axis: axis, low: room(at: a), high: room(at: b))
            if p.low == p.high { problems.append("portal \(name) has \(p.low.map { rooms[$0].name } ?? "the outside") on both sides") }
            return p
        }
        self.rooms = rooms
        self.problems = problems
    }

    /// The cells something within `box` may be seen from: every room it touches, both sides of
    /// an opening it stands in, and the outside unless one room's box holds all of it.
    public func cells(touching box: Box) -> UInt64 {
        var mask: UInt64 = 0, held = false
        for (k, room) in rooms.enumerated() {
            for b in room.boxes {
                let g = b.grown(Self.slack)
                if g.touches(box) { mask |= Self.bit(k) }
                if g.contains(box) { held = true }
            }
        }
        for p in portals where p.box.touches(box) {
            mask |= (p.low.map(Self.bit) ?? Self.outside) | (p.high.map(Self.bit) ?? Self.outside)
        }
        return held ? mask : mask | Self.outside
    }

    /// Whether the eye is in a room (or a doorway between two), not outside.
    public func holds(_ eye: SIMD3<Double>) -> Bool {
        rooms.contains { $0.boxes.contains { $0.contains(eye) } }
            || portals.contains { $0.low != nil && $0.high != nil && $0.box.contains(eye) }
    }

    /// What a view from `eye` (the structure's frame) with `clip` (that frame → clip space)
    /// sees. `within`: the part of the picture the building may show in when the eye is outside
    /// it. Openings seen from outside smaller than `smallest` (in the picture, −1…1) either
    /// way are taken as shut.
    public func view(from eye: SIMD3<Double>, clip: simd_double4x4, within: Rect = .full, smallest: SIMD2<Double> = .zero) -> View {
        // Where the eye is: its room (or the outside), and any it is close enough to for the
        // near plane to reach into; standing in an opening, both its sides.
        var start = Set<Int?>()
        let inside = holds(eye)
        for (k, room) in rooms.enumerated() where room.boxes.contains(where: { $0.grown(Self.nearReach).contains(eye) }) {
            start.insert(k)
        }
        for p in portals where p.box.grown(Self.nearReach).contains(eye) {
            start.formUnion([p.low, p.high])
        }
        if !inside { start.insert(nil) }

        // Each cell's part of the picture, growing as more ways to it are found.
        var seen = [Rect?](repeating: nil, count: rooms.count + 1)
        var work: [(cell: Int?, rect: Rect)] = start.map { ($0, inside ? .full : within) }
        while let (cell, rect) = work.popLast() {
            let slot = cell.map { $0 + 1 } ?? 0
            if let had = seen[slot], had.contains(rect) { continue }
            let reach = seen[slot].map { $0.union(rect) } ?? rect
            seen[slot] = reach
            for p in portals {
                // Through it only away from the eye.
                let next: Int?
                if p.low == cell && eye[p.axis] < p.box.hi[p.axis] { next = p.high }
                else if p.high == cell && eye[p.axis] > p.box.lo[p.axis] { next = p.low }
                else { continue }
                guard let shown = Self.bounds(p.box, clip) else { continue }
                if cell == nil && (shown.hi.x - shown.lo.x < smallest.x || shown.hi.y - shown.lo.y < smallest.y) { continue }
                if let r = Rect(shown.lo - Self.pad, shown.hi + Self.pad).intersection(reach) { work.append((next, r)) }
            }
        }
        var cells: UInt64 = 0
        for (slot, r) in seen.enumerated() where r != nil { cells |= 1 << UInt64(slot) }
        return View(cells: cells, outdoors: seen[0])
    }

    /// The part of the clip plane a box covers, however far past the picture's edges; nil when
    /// all of it is behind the eye.
    public static func bounds(_ box: Box, _ clip: simd_double4x4) -> Rect? {
        let corners = (0..<8).map { k in
            clip * SIMD4(k & 1 == 0 ? box.lo.x : box.hi.x, k & 2 == 0 ? box.lo.y : box.hi.y, k & 4 == 0 ? box.lo.z : box.hi.z, 1)
        }
        let front = 0.01
        var out: Rect?
        func add(_ p: SIMD4<Double>) {
            let q = SIMD2(p.x, p.y) / p.w
            out = out?.union(Rect(q, q)) ?? Rect(q, q)
        }
        for k in 0..<8 {
            let a = corners[k]
            if a.w >= front { add(a) }
            // Its edges, cut where they pass the eye.
            for axis in [1, 2, 4] where k & axis == 0 {
                let b = corners[k | axis]
                if (a.w < front) != (b.w < front) { add(a + (b - a) * ((front - a.w) / (b.w - a.w))) }
            }
        }
        return out
    }
}
