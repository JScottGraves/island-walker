import XCTest
import simd
import IslandCore
@testable import Walker

/// Hands and feet on what's drawn of the cargo's tops, which lie under their colliders': the
/// container's ribbed roof, the crate's planks.
final class ReliefTests: XCTestCase {
    static let skeleton = try! Skeleton.robotMacaque()
    static let vertices: [[SIMD3<Double>]] = {
        let model = try! StructureModel.named("robot-macaque")
        return model.parts.map { part in
            model.mesh.vertices[part.vertices].map { SIMD3(Double($0.position.x), -Double($0.position.y), Double($0.position.z)) }
        }
    }()

    /// The prop with its middle at the origin, on level ground.
    func box(_ name: String) throws -> ColliderBox {
        let model = try StructureModel.named(name), c = try XCTUnwrap(model.boxes.first)
        return ColliderBox(centre: SIMD2((c.lo.x + c.hi.x) / 2, (c.lo.y + c.hi.y) / 2), axis: SIMD2(1, 0),
                           half: SIMD2((c.hi.x - c.lo.x) / 2, (c.hi.y - c.lo.y) / 2), bottom: c.bottom, top: c.top,
                           relief: try XCTUnwrap(model.reliefs().first ?? nil))
    }

    func testReliefIsTheRoofAsDrawn() throws {
        let container = try box("shipping-container"), crate = try box("cargo-crate")
        let along = stride(from: -2.5, through: 2.5, by: 0.01).map { container.deep($0, 0.2) }
        XCTAssertEqual(along.min()!, 0.031, accuracy: 0.004, "the ribs")
        XCTAssertEqual(along.max()!, 0.053, accuracy: 0.004, "between them")
        // A palm lies across the ribs.
        for x in stride(from: -1.0, through: 1.0, by: 0.05) { XCTAssertEqual(container.sunk(x, 0.2), 0.032, accuracy: 0.008) }
        XCTAssertEqual(crate.sunk(0.2, 0), 0.031, accuracy: 0.004, "planks")
        XCTAssertEqual(crate.sunk(0.7, 0), 0.002, accuracy: 0.004, "frame")
    }

    /// Up onto each and over it: every planted hand and foot has digits on what's drawn, and
    /// none sinks into it.
    func testHandsAndFeetRestOnTheDrawnTop() throws {
        let s = Self.skeleton
        for (name, start, seconds) in [("shipping-container", SIMD2(-4.6, 0.0), 4.5), ("cargo-crate", SIMD2(-2.2, 0.0), 2.6)] {
            let box = try box(name), world = WalkerWorld(terrain: { _, _ in 0 }, boxes: [box])
            var body = Body(x: start.x, y: start.y, world: world)
            body.heading = .pi / 2
            var gait = Gait(skeleton: s, position: body.position, heading: body.heading, ground: { _, _ in 0 })
            var digits = Digits(skeleton: s)
            var planted = 0, resting = 0, deepest = 0.0, where_ = "", worst = 0.0
            for k in 0..<Int(seconds * 60) {
                body.update(move: SIMD2(1, 0), running: false, faceTravel: true, yaw: 0, dt: 1 / 60, world: world)
                let feet = body.position.z
                let pose = gait.update(dt: 1 / 60, position: body.position, heading: body.heading, velocity: body.velocity,
                                       ground: { world.footing($0, $1, feet: feet) }, air: body.air, climb: body.climb, leap: body.hop)
                let parts = digits.update(dt: 1 / 60, parts: pose.parts, holds: Digits.holds(pose), position: body.position,
                                          heading: body.heading, solid: world.solid())
                // Well up on it.
                guard feet > box.top - 0.01, body.climb == nil, body.hop == nil else { continue }
                let frame = Gait.Frame(position: body.position, heading: body.heading)
                for l in 0..<4 where pose.contact[l] {
                    let own = s.digits[l].flatMap(\.bones).map(\.part) + [s.limbs[l].end]
                    var gap = Double.infinity
                    for part in own {
                        for v in Self.vertices[part] {
                            let w = frame.world(Gait.apply(parts[part], v))
                            guard box.contains(w.x, w.y) else { continue }
                            gap = Swift.min(gap, w.z - (box.top - box.deep(w.x, w.y)))
                        }
                    }
                    guard gap < .infinity else { continue }
                    planted += 1
                    worst = Swift.max(worst, gap)
                    if gap < 0.006 { resting += 1 }
                    if -gap > deepest { deepest = -gap; where_ = "limb \(l) at \(Double(k) / 60) s" }
                }
            }
            print(String(format: "%@: %d of %d down on it, highest %.1f cm, deepest %.1f cm", name, resting, planted, worst * 100, deepest * 100), where_)
            XCTAssertGreaterThan(planted, 60, name)
            XCTAssertGreaterThan(Double(resting) / Double(planted), 0.95, name)
            XCTAssertLessThan(deepest, 0.025, "\(name): \(where_)")
        }
    }
}
