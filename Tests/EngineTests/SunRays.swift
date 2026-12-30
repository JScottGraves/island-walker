import Dispatch
import simd

/// The CPU reference for the walker's shadow, made fast: whether the ray from a ground point
/// towards the sun meets any of a mesh's triangles. Each triangle keeps the same
/// Möller–Trumbore terms WalkerShadowTests.hitsMesh works out, so the answers are the same,
/// but the work that depends only on the triangle and the sun is done once, a triangle is
/// skipped when the point falls outside its box seen from the sun, and grid rows run on
/// every core.
struct SunRays {
    private struct Triangle {
        var a, e1, e2, h: SIMD3<Double>
        var det: Double
        var lo, hi: SIMD2<Double>   // the corners' box in the plane facing the sun, a little wider
    }

    private let d: SIMD3<Double>
    private let across, up: SIMD3<Double>   // the plane facing the sun
    private let triangles: [Triangle]

    /// `corners` three per triangle, as hitsMesh takes them; `d` the direction to the sun.
    init(_ corners: [SIMD3<Double>], toward d: SIMD3<Double>) {
        self.d = d
        let n = simd_normalize(d)
        let helper = abs(n.z) < 0.9 ? SIMD3<Double>(0, 0, 1) : SIMD3<Double>(1, 0, 0)
        let across = simd_normalize(simd_cross(helper, n)), up = simd_cross(n, across)
        self.across = across
        self.up = up
        var out: [Triangle] = []
        out.reserveCapacity(corners.count / 3)
        var k = 0
        while k + 2 < corners.count {
            let a = corners[k], b = corners[k + 1], c = corners[k + 2]
            k += 3
            let e1 = b - a, e2 = c - a
            let h = simd_cross(d, e2)
            let det = simd_dot(e1, h)
            if abs(det) < 1e-12 { continue }   // hitsMesh skips these too
            let flat = [a, b, c].map { SIMD2(simd_dot($0, across), simd_dot($0, up)) }
            // A millimetre's margin: a point whose ray grazes an edge is never skipped here,
            // so the exact test below decides it as hitsMesh does.
            let margin = SIMD2<Double>(repeating: 1e-3)
            let lo = simd_min(simd_min(flat[0], flat[1]), flat[2]) - margin
            let hi = simd_max(simd_max(flat[0], flat[1]), flat[2]) + margin
            out.append(Triangle(a: a, e1: e1, e2: e2, h: h, det: det, lo: lo, hi: hi))
        }
        triangles = out
    }

    /// Whether the ray from p towards the sun passes through a triangle.
    func hits(_ p: SIMD3<Double>) -> Bool {
        let q2 = SIMD2(simd_dot(p, across), simd_dot(p, up))
        for t in triangles {
            if q2.x < t.lo.x || q2.x > t.hi.x || q2.y < t.lo.y || q2.y > t.hi.y { continue }
            let s = p - t.a
            let u = simd_dot(s, t.h) / t.det
            if u < 0 || u > 1 { continue }
            let q = simd_cross(s, t.e1)
            let v = simd_dot(d, q) / t.det
            if v < 0 || u + v > 1 { continue }
            if simd_dot(t.e2, q) / t.det > 0 { return true }
        }
        return false
    }

    /// hits for every cell of the probe's grid (WalkerShadowTests.cellPoint), row by row:
    /// index j * side + i.
    func grid(side: Int, cell: Double) -> [Bool] {
        var out = [Bool](repeating: false, count: side * side)
        out.withUnsafeMutableBufferPointer { buffer in
            let base = buffer.baseAddress!
            DispatchQueue.concurrentPerform(iterations: side) { j in
                for i in 0..<side {
                    base[j * side + i] = hits(WalkerShadowTests.cellPoint(i, j, side: side, cell: cell))
                }
            }
        }
        return out
    }
}
