import XCTest
import simd
@testable import IslandCore

/// Z-fighting in the models: two drawn surfaces in the same plane that overlap, so neither is
/// nearer and the GPU flips between them pixel by pixel (a flickering strip). Whichever way
/// they face (buildings are drawn from both sides), unless the overlap is hidden: inside some
/// solid on both sides of the plane (two boxes touching), or, facing the same way, inside a
/// solid in front of it.
///
/// models/zfight_check.py does the same in Blender, naming the objects.
final class ZFightTests: XCTestCase {
    /// Buildings put together from solid parts (the kit's), kept free of it. (Meshy's scanned
    /// meshes aren't closed solids, so the inside test can't judge them and their textured
    /// triangles are left out here; zfight_check.py judges them in Blender.)
    static let clean = ["control-tower", "shipwreck", "pilot-shack", "barracks"]

    func testBuildingsHaveNoZFighting() throws {
        for name in Self.clean {
            let found = try Self.fights(in: StructureModel.named(name).mesh)
            XCTAssertEqual(found.count, 0, "\(name): \(found.prefix(8).map { Self.describe($0) }.joined(separator: "; "))")
        }
    }

    /// Finds them: two triangles in planes nearer than 0.5 mm overlapping by over 1 cm².
    func testFindsAFlushSill() {
        // A wall block and a sill whose top is flush with it and overhangs its face.
        var mesh = BuildingMesh()
        Self.addBox(&mesh, lo: SIMD3(0, 0, 0), hi: SIMD3(2, 0.25, 1))
        Self.addBox(&mesh, lo: SIMD3(0.5, -0.05, 0.94), hi: SIMD3(1.5, 0.25, 1))
        XCTAssertFalse(Self.fights(in: mesh).isEmpty)
        // A centimetre proud: none.
        var proud = BuildingMesh()
        Self.addBox(&proud, lo: SIMD3(0, 0, 0), hi: SIMD3(2, 0.25, 1))
        Self.addBox(&proud, lo: SIMD3(0.5, -0.05, 0.94), hi: SIMD3(1.5, 0.26, 1.01))
        XCTAssertEqual(Self.fights(in: proud).count, 0)
        // Two boxes stacked, touching: none.
        var stacked = BuildingMesh()
        Self.addBox(&stacked, lo: SIMD3(0, 0, 0), hi: SIMD3(1, 1, 1))
        Self.addBox(&stacked, lo: SIMD3(0.2, 0.2, 1), hi: SIMD3(0.8, 0.8, 2))
        XCTAssertEqual(Self.fights(in: stacked).count, 0)
    }

    struct Fight { var at: SIMD3<Double>; var normal: SIMD3<Double>; var area: Double }

    static func describe(_ f: Fight) -> String {
        String(format: "%.0f cm² at (%.2f, %.2f, %.2f) facing (%.0f, %.0f, %.0f)", f.area * 1e4,
               f.at.x, f.at.y, f.at.z, f.normal.x, f.normal.y, f.normal.z)
    }

    struct Triangle { var p: [SIMD3<Double>]; var n: SIMD3<Double>; var d: Double }

    static func fights(in mesh: BuildingMesh, tolerance: Double = 0.0005, minArea: Double = 1e-4) -> [Fight] {
        var tris: [Triangle] = []
        for k in stride(from: 0, to: mesh.indices.count, by: 3) {
            if mesh.vertices[Int(mesh.indices[k])].textureSet >= 0 { continue }
            var p = (0..<3).map { SIMD3<Double>(mesh.vertices[Int(mesh.indices[k + $0])].position) }
            var c = simd_cross(p[1] - p[0], p[2] - p[0])
            let l = simd_length(c)
            if l < 1e-9 { continue }
            // Wound to face the way its normals do (the model frame's mirror turns the winding
            // round), so solids come out with outward faces for the winding number.
            let given = SIMD3<Double>(mesh.vertices[Int(mesh.indices[k])].normal)
            if simd_length(given) > 0.5, simd_dot(c, given) < 0 { p.swapAt(1, 2); c = -c }
            let n = c / l
            tris.append(Triangle(p: p, n: n, d: simd_dot(n, p[0])))
        }
        let parts = solids(tris)
        // Buckets by plane, either way round: the normal to ~0.5°, the offset to the tolerance.
        struct Key: Hashable { var n: SIMD3<Int>; var d: Int }
        func key(_ t: Triangle) -> (Key, Double) {
            var n = SIMD3<Int>(Int((t.n.x * 100).rounded()), Int((t.n.y * 100).rounded()), Int((t.n.z * 100).rounded()))
            var d = t.d
            if (n.x != 0 ? n.x : n.y != 0 ? n.y : n.z) < 0 { n = SIMD3(-n.x, -n.y, -n.z); d = -d }
            return (Key(n: n, d: Int((d / tolerance).rounded())), d)
        }
        var buckets: [Key: [Int]] = [:]
        for (i, t) in tris.enumerated() { buckets[key(t).0, default: []].append(i) }
        var found: [Fight] = []
        for (k, members) in buckets {
            var near = members
            for dd in [-1, 1] { near += buckets[Key(n: k.n, d: k.d + dd)] ?? [] }
            for i in members {
                for j in near where j > i || !members.contains(j) {
                    let a = tris[i], b = tris[j]
                    let dot = simd_dot(a.n, b.n)
                    guard abs(dot) > 0.9999, abs(a.d - (dot > 0 ? b.d : -b.d)) <= tolerance else { continue }
                    // In the plane's own axes.
                    let u = simd_normalize(simd_cross(a.n, abs(a.n.x) < 0.9 ? SIMD3(1, 0, 0) : SIMD3(0, 1, 0)))
                    let v = simd_cross(a.n, u)
                    let pa = a.p.map { SIMD2(simd_dot($0, u), simd_dot($0, v)) }
                    let pb = b.p.map { SIMD2(simd_dot($0, u), simd_dot($0, v)) }
                    let overlap = clip(pa, by: pb)
                    let area = polygonArea(overlap)
                    guard area > minArea else { continue }
                    let c = overlap.reduce(SIMD2<Double>(0, 0), +) / Double(overlap.count)
                    let at = u * c.x + v * c.y + a.n * a.d
                    let front = winding(at + a.n * 0.003, parts) > 0.5
                    let back = winding(at - a.n * 0.003, parts) > 0.5
                    // Facing the same way: hidden if something's in front. Facing each other:
                    // hidden only if solid on both sides (touching).
                    if dot > 0 ? front : (front && back) { continue }
                    found.append(Fight(at: at, normal: a.n, area: area))
                }
            }
        }
        return found
    }

    struct Solid { var lo: SIMD3<Double>; var hi: SIMD3<Double>; var tris: [Triangle] }

    /// The mesh's separate pieces (triangles joined by shared corners), each with its bounds:
    /// outside a closed piece's bounds its winding number is 0, so only those round q count.
    static func solids(_ tris: [Triangle]) -> [Solid] {
        var parent = Array(tris.indices)
        func find(_ i: Int) -> Int {
            var i = i
            while parent[i] != i { parent[i] = parent[parent[i]]; i = parent[i] }
            return i
        }
        var owner: [SIMD3<Int>: Int] = [:]
        for (i, t) in tris.enumerated() {
            for p in t.p {
                let k = SIMD3<Int>(Int((p.x * 1e4).rounded()), Int((p.y * 1e4).rounded()), Int((p.z * 1e4).rounded()))
                if let j = owner[k] { parent[find(i)] = find(j) } else { owner[k] = i }
            }
        }
        var groups: [Int: [Triangle]] = [:]
        for i in tris.indices { groups[find(i), default: []].append(tris[i]) }
        return groups.values.map { ts in
            var lo = SIMD3<Double>(repeating: .infinity), hi = SIMD3<Double>(repeating: -.infinity)
            for t in ts { for p in t.p { lo = pointwiseMin(lo, p); hi = pointwiseMax(hi, p) } }
            return Solid(lo: lo - 0.001, hi: hi + 0.001, tris: ts)
        }
    }

    /// The generalised winding number of the mesh round q (1 inside a closed solid, 0 outside;
    /// overlapping solids add up).
    static func winding(_ q: SIMD3<Double>, _ parts: [Solid]) -> Double {
        var w = 0.0
        for part in parts where all(q .>= part.lo) && all(q .<= part.hi) {
            w += winding(q, part.tris)
        }
        return w
    }

    static func winding(_ q: SIMD3<Double>, _ tris: [Triangle]) -> Double {
        var w = 0.0
        for t in tris {
            let a = t.p[0] - q, b = t.p[1] - q, c = t.p[2] - q
            let la = simd_length(a), lb = simd_length(b), lc = simd_length(c)
            let num = simd_dot(a, simd_cross(b, c))
            let den = la * lb * lc + simd_dot(a, b) * lc + simd_dot(b, c) * la + simd_dot(c, a) * lb
            w += 2 * atan2(num, den)
        }
        return w / (4 * .pi)
    }

    /// Convex polygon a clipped by convex polygon b (Sutherland–Hodgman).
    static func clip(_ a: [SIMD2<Double>], by b: [SIMD2<Double>]) -> [SIMD2<Double>] {
        var out = a
        let ccw = signedArea(b) > 0
        for i in b.indices {
            let e0 = b[i], e1 = b[(i + 1) % b.count]
            func inside(_ p: SIMD2<Double>) -> Bool {
                let s = (e1.x - e0.x) * (p.y - e0.y) - (e1.y - e0.y) * (p.x - e0.x)
                return ccw ? s >= 0 : s <= 0
            }
            let input = out
            out = []
            guard !input.isEmpty else { break }
            for k in input.indices {
                let p = input[k], q = input[(k + 1) % input.count]
                let ip = inside(p), iq = inside(q)
                if ip { out.append(p) }
                if ip != iq {
                    let d = q - p, e = e1 - e0
                    let den = d.x * e.y - d.y * e.x
                    if abs(den) > 1e-15 {
                        let t = ((e0.x - p.x) * e.y - (e0.y - p.y) * e.x) / den
                        out.append(p + d * t)
                    }
                }
            }
        }
        return out
    }

    static func signedArea(_ p: [SIMD2<Double>]) -> Double {
        guard p.count >= 3 else { return 0 }
        var s = 0.0
        for i in p.indices { let a = p[i], b = p[(i + 1) % p.count]; s += a.x * b.y - b.x * a.y }
        return s / 2
    }

    static func polygonArea(_ p: [SIMD2<Double>]) -> Double { abs(signedArea(p)) }

    /// An axis-aligned box, faces outward.
    static func addBox(_ mesh: inout BuildingMesh, lo: SIMD3<Double>, hi: SIMD3<Double>) {
        func corner(_ i: Int) -> SIMD3<Float> {
            SIMD3(Float(i & 1 == 0 ? lo.x : hi.x), Float(i & 2 == 0 ? lo.y : hi.y), Float(i & 4 == 0 ? lo.z : hi.z))
        }
        let base = UInt32(mesh.vertices.count)
        for i in 0..<8 {
            mesh.vertices.append(BuildingMesh.Vertex(position: corner(i), normal: .zero, uv: .zero, material: .concrete))
        }
        // Each face's corners counter-clockwise seen from outside.
        let faces: [[UInt32]] = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
        for f in faces {
            mesh.indices += [base + f[0], base + f[1], base + f[2], base + f[0], base + f[2], base + f[3]]
        }
    }
}
