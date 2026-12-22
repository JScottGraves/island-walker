import XCTest
@testable import IslandCore

final class ShadowCascadeTests: XCTestCase {
    let sun = ShadowCascades.normalized(SIMD3(0.4, -0.3, 0.6))
    let splits: [Double] = [25, 80, 220]

    func fit(eye: SIMD3<Double>, forward: SIMD3<Double>) -> [ShadowCascades.Cascade] {
        ShadowCascades.fit(eye: eye, forward: forward, sun: sun, splits: splits, tanHalfFovY: tan(Double.pi / 6),
                           aspect: 16.0 / 9.0, resolutions: [2048, 2048, 1024], casterReach: 300)
    }

    /// Every point of the view frustum nearer than a cascade's split (by distance from the
    /// camera, as the shaders pick cascades) lands inside its map.
    func testCascadesCoverTheFrustumUpToTheirSplit() {
        for forward in [ShadowCascades.normalized(SIMD3(0.3, 1, -0.07)), ShadowCascades.normalized(SIMD3(-1, 0.2, -1.5)),
                        ShadowCascades.normalized(SIMD3(0.1, -1, 0.4))] {
            let eye = SIMD3(41_234.6, 22_617.3, 612.8)
            let cascades = fit(eye: eye, forward: forward)
            XCTAssertEqual(cascades.count, 3)
            let s = ShadowCascades.normalized(ShadowCascades.cross(forward, SIMD3(0, 0, 1)))
            let u = ShadowCascades.cross(s, forward)
            let tanY = tan(Double.pi / 6), tanX = tanY * 16 / 9
            var rng = SplitMix64(seed: 3)
            for (i, c) in cascades.enumerated() {
                for k in 0..<4000 {
                    // Corners and edges of the frustum as well as its inside.
                    var a = Double.random(in: -1...1, using: &rng), b = Double.random(in: -1...1, using: &rng)
                    if k % 4 == 0 { a = a < 0 ? -1 : 1; b = b < 0 ? -1 : 1 }
                    let direction = ShadowCascades.normalized(forward + s * (a * tanX) + u * (b * tanY))
                    let distance = k % 3 == 0 ? splits[i] : Double.random(in: 0..<1, using: &rng) * splits[i]
                    let p = direction * distance
                    let q = c.project(p)
                    XCTAssert(q.x >= 0 && q.x <= 1 && q.y >= 0 && q.y <= 1, "cascade \(i) misses \(p): \(q)")
                    XCTAssert(q.z >= 0 && q.z <= 1, "cascade \(i) depth \(q.z)")
                    // A tree top up to 40 m above the point still falls inside the depth range.
                    XCTAssert(c.project(p + sun * (40 / sun.z)).z >= 0)
                }
            }
        }
    }

    /// The maps hold only what they must: a 16:9 frustum with a 60° vertical field of view
    /// fits in a sphere of radius 0.78 × the split.
    func testCascadesAreTight() {
        let c = fit(eye: SIMD3(0, 0, 0), forward: SIMD3(0, 1, 0))
        for i in 0..<3 { XCTAssertLessThan(c[i].radius, 0.78 * splits[i]) }
    }

    /// The maps stay the same size and on the same world texel grid as the camera moves, so
    /// shadow edges don't crawl while walking.
    func testCascadesSnapToAFixedTexelGrid() {
        let forward = ShadowCascades.normalized(SIMD3(1, 0.2, -0.05))
        let a = fit(eye: SIMD3(40_000, 30_000, 500), forward: forward)
        let b = fit(eye: SIMD3(40_003.37, 29_998.91, 500.4), forward: ShadowCascades.normalized(SIMD3(0.9, 0.35, -0.08)))
        let world = SIMD3(40_020.0, 30_011.0, 498.0)
        for i in 0..<3 {
            XCTAssertEqual(a[i].radius, b[i].radius)
            let side = i == 2 ? 1024.0 : 2048.0
            XCTAssertEqual(a[i].texel, 2 * a[i].radius / side, accuracy: 1e-12)
            // A fixed world point's position in texels differs by a whole number of texels.
            let qa = a[i].project(world - SIMD3(40_000, 30_000, 500))
            let qb = b[i].project(world - SIMD3(40_003.37, 29_998.91, 500.4))
            for d in [(qa.x - qb.x) * side, (qa.y - qb.y) * side] {
                XCTAssertEqual(d, d.rounded(), accuracy: 1e-6, "cascade \(i) shifted by \(d) texels")
            }
        }
    }

    func testDepthGrowsAwayFromTheSun() {
        let c = fit(eye: SIMD3(0, 0, 0), forward: SIMD3(0, 1, 0))[1]
        let p = SIMD3(0.0, 40, 0)
        XCTAssertLessThan(c.project(p + sun * 5).z, c.project(p).z)
        // Depth is linear in metres along the sun: range gives the scale.
        XCTAssertEqual((c.project(p).z - c.project(p + sun * 5).z) * c.depthRange, 5, accuracy: 1e-9)
    }

    /// A map drawn at one camera position still lands on the world when looked up from
    /// another, once its cascade is re-based (maps not redrawn every frame).
    func testRebasedCascadesKeepTheirWorldPlacement() {
        let old = SIMD3(40_000.0, 30_000, 500), new = SIMD3(40_003.1, 29_996.4, 501.2)
        let c = fit(eye: old, forward: SIMD3(0, 1, 0))
        let world = SIMD3(40_012.0, 30_040.0, 497.0)
        for i in 0..<3 {
            let moved = c[i].rebased(from: old, to: new)
            let a = c[i].project(world - old), b = moved.project(world - new)
            XCTAssertEqual(a.x, b.x, accuracy: 1e-9)
            XCTAssertEqual(a.y, b.y, accuracy: 1e-9)
            XCTAssertEqual(a.z, b.z, accuracy: 1e-9)
        }
    }

    /// The casters' dither is laid on the world's texel grid, not the map's: a ground point
    /// keeps its dither cell as the map follows the walker.
    func testCasterDitherStaysPutInTheWorld() {
        let sun = SIMD3<Double>(0.5, 0.3, 0.6), forward = SIMD3<Double>(0.2, 1, -0.1)
        func cell(_ point: SIMD3<Double>, eye: SIMD3<Double>) -> SIMD2<Double> {
            let c = ShadowCascades.fit(eye: eye, forward: forward, sun: sun, splits: [20], tanHalfFovY: 0.577, aspect: 1.78,
                                       resolutions: [1024], casterReach: 50)[0]
            let uv = c.project(point - eye), offset = c.ditherOffset(eye: eye)
            return SIMD2((uv.x * 1024 + offset.x).truncatingRemainder(dividingBy: 4096),
                         (uv.y * 1024 + offset.y).truncatingRemainder(dividingBy: 4096))
        }
        let point = SIMD3<Double>(32852, 43650, 3)
        let first = cell(point, eye: SIMD3(32852, 43633, 4))
        for k in 1...60 {
            let c = cell(point, eye: SIMD3(32852 + 0.003 * Double(k), 43633 + 0.011 * Double(k), 4))
            XCTAssertEqual(c.x, first.x, accuracy: 1e-3, "step \(k)")
            XCTAssertEqual(c.y, first.y, accuracy: 1e-3, "step \(k)")
        }
    }
}
