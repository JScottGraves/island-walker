import simd
import IslandCore

/// What a view draws of the buildings: those in the picture and big enough to show, and of the
/// ones with a RoomPlan only the rooms it can see into. From inside a room it also tells what part
/// of the picture the outdoors shows in, so the ground, trees and sea outside it are left out too.
struct BuildingCulling {
    /// Triangles seen from the same cells of one building (RoomPlan.cells): their indices in
    /// BuildingRenderer.Mesh, opaque ones and those of cut-out (MASK) materials.
    struct Group: Equatable {
        var cells: UInt64
        var opaque: Range<Int>
        var masked: Range<Int>
    }

    struct Building {
        var structure: Structure
        /// Everything drawn of it, its doors wherever they may swing (structure's frame).
        var box: RoomPlan.Box
        var plan: RoomPlan?
        var groups: [Group]

        /// The structure's frame, seen from `eye` (camera-relative world space).
        func place(from eye: SIMD3<Double>) -> simd_double4x4 {
            let a = structure.axis
            return simd_double4x4(columns: (SIMD4(a.x, a.y, 0, 0), SIMD4(a.y, -a.x, 0, 0), SIMD4(0, 0, 1, 0),
                                            SIMD4(structure.x - eye.x, structure.y - eye.y, structure.elevation - eye.z, 1)))
        }

        func local(_ p: SIMD3<Double>) -> SIMD3<Double> {
            let q = structure.local(x: p.x, y: p.y)
            return SIMD3(q.u, q.v, p.z - structure.elevation)
        }
    }

    /// The index ranges to draw, neighbours joined, and the outdoors' part of the picture (nil:
    /// none of it; `.full` unless the eye is in a room).
    struct Visible: Equatable {
        var opaque: [Range<Int>] = []
        var masked: [Range<Int>] = []
        var outdoors: RoomPlan.Rect? = .full
        var triangles: Int { (opaque + masked).reduce(0) { $0 + $1.count } / 3 }
    }

    var buildings: [Building] = []

    /// Pixels a building must cover, across or up, to be drawn, and an opening both ways for the
    /// room behind it to be: less is lost in the antialiasing.
    static let smallestBuilding = 1.5, smallestOpening = 2.0

    /// Everything, for comparing (`--rooms off`).
    var everything: Visible {
        var out = Visible()
        for g in buildings.flatMap(\.groups) {
            Self.add(g.opaque, to: &out.opaque)
            Self.add(g.masked, to: &out.masked)
        }
        return out
    }

    /// `viewProjection`: camera-relative world space → clip space, unjittered; `size`: the
    /// picture's, in pixels.
    func visible(from eye: SIMD3<Double>, viewProjection: simd_float4x4, size: SIMD2<Double>) -> Visible {
        let v = viewProjection.columns
        let m = simd_double4x4(columns: (SIMD4<Double>(v.0), SIMD4<Double>(v.1), SIMD4<Double>(v.2), SIMD4<Double>(v.3)))
        let pixel = 2 / size
        let smallest = pixel * Self.smallestOpening
        // The building whose room the eye is in, if any: the rest are seen past its openings.
        var home: (index: Int, view: RoomPlan.View)?
        for (k, b) in buildings.enumerated() {
            guard let plan = b.plan else { continue }
            let p = b.local(eye)
            guard plan.holds(p) else { continue }
            home = (k, plan.view(from: p, clip: m * b.place(from: eye), smallest: smallest))
            break
        }
        let homeBox = home.map { Self.worldBox(buildings[$0.index]) }
        var out = Visible()
        out.outdoors = home.map(\.view.outdoors) ?? .full
        for (k, b) in buildings.enumerated() {
            var cells = RoomPlan.outside
            if let home, home.index == k {
                cells = home.view.cells
            } else {
                let clip = m * b.place(from: eye)
                // One standing in or against the eye's building may be in its room.
                let near = homeBox.map { $0.touches(Self.worldBox(b)) } ?? false
                guard let region = near ? .full : out.outdoors, let bounds = RoomPlan.bounds(b.box, clip) else { continue }
                let across = (bounds.hi - bounds.lo) / pixel
                guard max(across.x, across.y) >= Self.smallestBuilding,
                      RoomPlan.Rect(bounds.lo - RoomPlan.pad, bounds.hi + RoomPlan.pad).intersection(region) != nil else { continue }
                if let plan = b.plan { cells = plan.view(from: b.local(eye), clip: clip, within: region, smallest: smallest).cells }
            }
            for g in b.groups where g.cells & cells != 0 {
                Self.add(g.opaque, to: &out.opaque)
                Self.add(g.masked, to: &out.masked)
            }
        }
        return out
    }

    /// The part `rect` of the picture `m` projects, blown up to the whole of it: for culling
    /// against, not for drawing. The whole picture gives `m` back; none of it, a corner's sliver.
    static func crop(_ m: simd_float4x4, to rect: RoomPlan.Rect?) -> simd_float4x4 {
        if rect == .full { return m }
        let r = rect ?? RoomPlan.Rect(SIMD2(-1, -1), SIMD2(-0.999, -0.999))
        let middle = SIMD2<Float>((r.lo + r.hi) / 2), half = SIMD2<Float>((r.hi - r.lo) / 2)
        // x' = (x − middle·w) / half.
        return simd_float4x4(columns: (SIMD4(1 / half.x, 0, 0, 0), SIMD4(0, 1 / half.y, 0, 0), SIMD4(0, 0, 1, 0),
                                       SIMD4(-middle.x / half.x, -middle.y / half.y, 0, 1))) * m
    }

    /// Bounds in the world's axes.
    static func worldBox(_ b: Building) -> RoomPlan.Box {
        let place = b.place(from: .zero)
        return RoomPlan.Box(around: (0..<8).map { k in
            let p = place * SIMD4(k & 1 == 0 ? b.box.lo.x : b.box.hi.x, k & 2 == 0 ? b.box.lo.y : b.box.hi.y,
                                  k & 4 == 0 ? b.box.lo.z : b.box.hi.z, 1)
            return SIMD3(p.x, p.y, p.z)
        })
    }

    private static func add(_ r: Range<Int>, to ranges: inout [Range<Int>]) {
        guard !r.isEmpty else { return }
        if let last = ranges.last, last.upperBound == r.lowerBound {
            ranges[ranges.count - 1] = last.lowerBound..<r.upperBound
        } else {
            ranges.append(r)
        }
    }

    /// Where every point of a door may swing to: round its hinge as far as it reaches.
    static func sweep(of door: StructureModel.Door, _ mesh: BuildingMesh) -> RoomPlan.Box {
        let points = mesh.vertices[door.vertices].map { SIMD3<Double>($0.position) }
        let own = RoomPlan.Box(around: points)
        let reach = points.map { simd_distance(SIMD2($0.x, $0.y), door.hinge) }.max() ?? 0
        return RoomPlan.Box(SIMD3(door.hinge.x - reach, door.hinge.y - reach, own.lo.z),
                            SIMD3(door.hinge.x + reach, door.hinge.y + reach, own.hi.z))
    }
}
