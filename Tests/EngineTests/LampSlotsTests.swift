import XCTest
@testable import Engine

/// Lamps fade in and out of the few lit slots rather than switching (LampSlots).
final class LampSlotsTests: XCTestCase {
    func testSnapLightsAtOnce() {
        var slots = LampSlots()
        let lit = slots.update(desired: [3, 5], dt: 1.0 / 60, snap: true)
        XCTAssertEqual(lit.map(\.lamp), [3, 5])
        XCTAssertEqual(lit.map(\.weight), [1, 1])
    }

    func testANewLampFadesIn() {
        var slots = LampSlots()
        _ = slots.update(desired: [3], dt: 1.0 / 60, snap: true)
        var lit = slots.update(desired: [3, 5], dt: 0.35, snap: false)
        let half = lit.first { $0.lamp == 5 }!.weight
        XCTAssertGreaterThan(half, 0.2)
        XCTAssertLessThan(half, 0.8)
        lit = slots.update(desired: [3, 5], dt: 0.4, snap: false)
        XCTAssertEqual(lit.first { $0.lamp == 5 }!.weight, 1)
    }

    func testALeavingLampFadesOutThenFreesItsSlot() {
        var slots = LampSlots()
        _ = slots.update(desired: [1, 2, 3, 4], dt: 1.0 / 60, snap: true)
        // 9 wants in, but every slot is taken: 4 fades out first, then 9 fades in.
        var lit = slots.update(desired: [1, 2, 3, 9], dt: 0.35, snap: false)
        XCTAssertEqual(lit.count, Floodlights.maxLamps)
        let four = lit.first { $0.lamp == 4 }!.weight
        XCTAssertGreaterThan(four, 0.2)
        XCTAssertLessThan(four, 0.8)
        XCTAssertNil(lit.first { $0.lamp == 9 })
        lit = slots.update(desired: [1, 2, 3, 9], dt: 0.4, snap: false)
        XCTAssertNil(lit.first { $0.lamp == 4 })
        lit = slots.update(desired: [1, 2, 3, 9], dt: 0.7, snap: false)
        XCTAssertEqual(lit.first { $0.lamp == 9 }?.weight, 1)
    }

    func testALampComingBackFadesUpFromWhereItWas() {
        var slots = LampSlots()
        _ = slots.update(desired: [1], dt: 1.0 / 60, snap: true)
        _ = slots.update(desired: [], dt: 0.35, snap: false)
        let lit = slots.update(desired: [1], dt: 1.0 / 60, snap: false)
        XCTAssertGreaterThan(lit.first { $0.lamp == 1 }!.weight, 0.4)
    }
}
