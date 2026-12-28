import Foundation
import simd

/// How far what's drawn lies below the flat top of a collider: a container's ribbed roof, the
/// planks inside a crate's frame. The walker's body stands on the box; its hands and feet rest
/// on what's seen. A grid of depths (m, 0 at the top) over the box's footprint.
public struct SurfaceRelief: Sendable, Equatable {
    /// Between samples (m), and how far down something drawn is still the top's surface.
    public static let cell = 0.02
    static let deepest = 0.12
    /// Gaps up to about twice this wide are bridged by a palm or a sole (m).
    static let bridged = 0.08

    let lo: SIMD2<Double>
    let columns: Int, rows: Int
    let drawn: [Float], resting: [Float]

    /// How far down what's drawn is at (u, v), along and across the box from its
    /// middle.
    public func depth(_ u: Double, _ v: Double) -> Double { sample(drawn, u, v) }
    /// How far down something flat the size of a palm comes to rest there: on the ribs, not
    /// down between them.
    public func resting(_ u: Double, _ v: Double) -> Double { sample(resting, u, v) }

    private func sample(_ grid: [Float], _ u: Double, _ v: Double) -> Double {
        let x = Swift.min(Swift.max((u - lo.x) / Self.cell - 0.5, 0), Double(columns - 1))
        let y = Swift.min(Swift.max((v - lo.y) / Self.cell - 0.5, 0), Double(rows - 1))
        let i = Swift.min(Int(x), columns - 2), j = Swift.min(Int(y), rows - 2)
        let fx = x - Double(i), fy = y - Double(j)
        func at(_ a: Int, _ b: Int) -> Double { Double(grid[b * columns + a]) }
        let near = at(i, j) * (1 - fx) + at(i + 1, j) * fx
        let far = at(i, j + 1) * (1 - fx) + at(i + 1, j + 1) * fx
        return near * (1 - fy) + far * fy
    }

    /// The relief of `box`'s top as `mesh` draws it. Nil for one too narrow to stand on, or
    /// with little of it drawn near its top.
    init?(of box: StructureModel.Collider, mesh: BuildingMesh) {
        let size = SIMD2(box.hi.x - box.lo.x, box.hi.y - box.lo.y)
        guard size.min() >= 0.3, size.max() <= 40 else { return nil }
        lo = size / -2
        let corner = SIMD2(box.lo.x, box.lo.y)
        let columns = Int((size.x / Self.cell).rounded(.up)), rows = Int((size.y / Self.cell).rounded(.up))
        (self.columns, self.rows) = (columns, rows)
        let none = Float.infinity
        var grid = [Float](repeating: none, count: columns * rows)
        let vertices = mesh.vertices
        for t in stride(from: 0, to: vertices.count - 2, by: 3) {
            let a = SIMD3<Double>(vertices[t].position), b = SIMD3<Double>(vertices[t + 1].position), c = SIMD3<Double>(vertices[t + 2].position)
            let top = Swift.max(a.z, b.z, c.z), bottom = Swift.min(a.z, b.z, c.z)
            guard top >= box.top - Self.deepest, bottom <= box.top + 0.02 else { continue }
            let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
            guard abs(area) > 1e-10 else { continue }
            let x0 = Swift.min(a.x, b.x, c.x) - corner.x, x1 = Swift.max(a.x, b.x, c.x) - corner.x
            let y0 = Swift.min(a.y, b.y, c.y) - corner.y, y1 = Swift.max(a.y, b.y, c.y) - corner.y
            guard x1 >= 0, y1 >= 0, x0 <= size.x, y0 <= size.y else { continue }
            let i0 = Swift.max(Int(x0 / Self.cell - 0.5), 0), i1 = Swift.min(Int(x1 / Self.cell + 0.5), columns - 1)
            let j0 = Swift.max(Int(y0 / Self.cell - 0.5), 0), j1 = Swift.min(Int(y1 / Self.cell + 0.5), rows - 1)
            guard i0 <= i1, j0 <= j1 else { continue }
            for j in j0...j1 {
                for i in i0...i1 {
                    let x = corner.x + (Double(i) + 0.5) * Self.cell, y = corner.y + (Double(j) + 0.5) * Self.cell
                    let wb = ((x - a.x) * (c.y - a.y) - (y - a.y) * (c.x - a.x)) / area
                    let wc = ((b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x)) / area
                    guard wb >= -1e-9, wc >= -1e-9, wb + wc <= 1 + 1e-9 else { continue }
                    let deep = box.top - (a.z + (b.z - a.z) * wb + (c.z - a.z) * wc)
                    guard deep <= Self.deepest else { continue }
                    let k = j * columns + i
                    grid[k] = Swift.min(grid[k], Float(Swift.max(deep, 0)))
                }
            }
        }
        guard grid.lazy.filter({ $0 < none }).count * 2 > grid.count else { return nil }
        // Where nothing's drawn (a bevelled rim, a gap between planks), as beside it.
        while grid.contains(none) {
            let was = grid
            for j in 0..<rows {
                for i in 0..<columns where was[j * columns + i] == none {
                    var least = none
                    for (di, dj) in [(-1, 0), (1, 0), (0, -1), (0, 1)] where (0..<columns).contains(i + di) && (0..<rows).contains(j + dj) {
                        least = Swift.min(least, was[(j + dj) * columns + i + di])
                    }
                    grid[j * columns + i] = least
                }
            }
        }
        drawn = grid
        // Closed: the highest within reach, then back to the lowest of those.
        let reach = Int((Self.bridged / Self.cell).rounded())
        resting = Self.spread(Self.spread(grid, columns, rows, reach) { Swift.min($0, $1) }, columns, rows, reach) { Swift.max($0, $1) }
    }

    /// Each cell the `pick` of those within `reach` of it, both ways.
    private static func spread(_ grid: [Float], _ columns: Int, _ rows: Int, _ reach: Int, _ pick: (Float, Float) -> Float) -> [Float] {
        var across = grid, out = grid
        for j in 0..<rows {
            for i in 0..<columns {
                for q in Swift.max(i - reach, 0)...Swift.min(i + reach, columns - 1) {
                    across[j * columns + i] = pick(across[j * columns + i], grid[j * columns + q])
                }
            }
        }
        out = across
        for j in 0..<rows {
            for i in 0..<columns {
                for q in Swift.max(j - reach, 0)...Swift.min(j + reach, rows - 1) {
                    out[j * columns + i] = pick(out[j * columns + i], across[q * columns + i])
                }
            }
        }
        return out
    }
}

extension StructureModel {
    /// Each collider's relief (`boxes` order).
    public func reliefs() -> [SurfaceRelief?] {
        // A building's floors and ramps are drawn as flat as their boxes (and a storey's
        // floor is too big to sample): only COL_ boxes' tops have a relief.
        boxes.map { $0.kind == .solid ? SurfaceRelief(of: $0, mesh: mesh) : nil }
    }
}
