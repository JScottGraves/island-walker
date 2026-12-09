import XCTest
@testable import Engine

/// The slot pool behind the terrain's baked vertices (TerrainVertexCache): which nodes get a
/// slot, which are baked this frame, and when a detail clipmap's scroll leaves a node alone.
final class TerrainVertexCacheTests: XCTestCase {
    typealias Key = TerrainVertexCache.Key

    func key(_ i: Int, lod: Int = 0, half: Bool = false) -> Key {
        Key(x: Float(i) * 640, y: 0, lod: Int32(lod), half: half)
    }

    func testFirstFrameBakesEveryNodeInItsOwnSlot() {
        var cache = TerrainVertexCache(capacity: 8)
        let keys = (0..<5).map { key($0) }
        let plan = cache.plan(keys, budget: 2) { _ in false }
        XCTAssertEqual(Set(plan.slots).count, 5)
        // New nodes are baked whatever the budget: nothing else could draw them.
        XCTAssertEqual(Set(plan.bake), Set(0..<5))
        XCTAssertFalse(plan.grew)
    }

    func testCachedNodesKeepTheirSlotsAndAreNotRebaked() {
        var cache = TerrainVertexCache(capacity: 8)
        let keys = (0..<5).map { key($0) }
        let first = cache.plan(keys, budget: 32) { _ in false }
        let second = cache.plan(keys.reversed(), budget: 32) { _ in false }
        XCTAssertEqual(second.slots, first.slots.reversed())
        XCTAssertTrue(second.bake.isEmpty)
    }

    func testStaleNodesAreRebakedOldestFirstWithinTheBudget() {
        var cache = TerrainVertexCache(capacity: 8)
        let keys = (0..<5).map { key($0) }
        _ = cache.plan(Array(keys[0..<2]), budget: 32) { _ in false }   // frame 1: nodes 0, 1
        _ = cache.plan(keys, budget: 32) { _ in false }                 // frame 2: 2, 3, 4 new
        let plan = cache.plan(keys, budget: 3) { _ in true }            // all stale
        XCTAssertEqual(plan.bake.count, 3)
        // Nodes 0 and 1 were baked first, so they go first; then one of the frame-2 nodes.
        XCTAssertTrue(plan.bake.contains(0) && plan.bake.contains(1))
        // Those just baked are now the newest: next frame takes the other two.
        let next = cache.plan(keys, budget: 2) { _ in true }
        XCTAssertEqual(Set(next.bake), Set(0..<5).subtracting(plan.bake))
    }

    func testAFullPoolEvictsTheLeastRecentlyUsedSlotNotInThisFrame() {
        var cache = TerrainVertexCache(capacity: 4)
        let old = (0..<4).map { key($0) }
        let first = cache.plan(old, budget: 32) { _ in false }
        _ = cache.plan([old[0], old[2], old[3]], budget: 32) { _ in false }  // node 1 now the oldest
        let plan = cache.plan([old[0], key(9)], budget: 32) { _ in false }
        XCTAssertEqual(plan.slots[0], first.slots[0])
        XCTAssertEqual(plan.slots[1], first.slots[1], "takes node 1's slot, the least recently used")
        XCTAssertEqual(plan.bake, [1])
        // Node 1 lost its slot: it is baked again when it comes back.
        let back = cache.plan([old[1]], budget: 0) { _ in false }
        XCTAssertEqual(back.bake, [0])
    }

    func testAFrameNeedingMoreSlotsThanThePoolGrowsItAndBakesEverything() {
        var cache = TerrainVertexCache(capacity: 2)
        _ = cache.plan([key(0), key(1)], budget: 32) { _ in false }
        let plan = cache.plan((0..<5).map { key($0) }, budget: 1) { _ in false }
        XCTAssertTrue(plan.grew)
        XCTAssertGreaterThanOrEqual(cache.capacity, 5)
        XCTAssertEqual(Set(plan.slots).count, 5)
        XCTAssertEqual(Set(plan.bake), Set(0..<5))
    }

    func testHalfNodesAndLodsAreDifferentKeys() {
        var cache = TerrainVertexCache(capacity: 8)
        let plan = cache.plan([key(0), key(0, half: true), key(0, lod: 1)], budget: 32) { _ in false }
        XCTAssertEqual(Set(plan.slots).count, 3)
    }

    func testStaleSlotsAskedOnlyForNodesDrawnThisFrame() {
        var cache = TerrainVertexCache(capacity: 8)
        let first = cache.plan([key(0), key(1)], budget: 32) { _ in false }
        var asked: [Int] = []
        _ = cache.plan([key(1)], budget: 32) { asked.append($0); return false }
        XCTAssertEqual(asked, [first.slots[1]])
    }

    // MARK: Detail clipmap scrolls

    typealias Region = TerrainVertexCache.DetailRegion

    func testAScrollThatKeepsANodesSamplesLeavesItAlone() {
        // A level 768 samples wide; the node reads samples 300…420.
        let before = Region(origin: SIMD2(0, 0), valid: true)
        let after = Region(origin: SIMD2(4, 0), valid: true)
        XCTAssertTrue(TerrainVertexCache.detailUnchanged(lo: SIMD2(300, 300), hi: SIMD2(420, 420),
                                                         baked: before, now: after, size: 768))
    }

    func testAScrollThatMovesANodesSamplesInOrOutRebakesIt() {
        let before = Region(origin: SIMD2(0, 0), valid: true)
        let after = Region(origin: SIMD2(4, 0), valid: true)
        // Sample 2 left the level: those vertices fall back to the next level up now.
        XCTAssertFalse(TerrainVertexCache.detailUnchanged(lo: SIMD2(2, 300), hi: SIMD2(120, 420),
                                                          baked: before, now: after, size: 768))
        // Samples 760…770 were partly outside before: they hold detail now.
        XCTAssertFalse(TerrainVertexCache.detailUnchanged(lo: SIMD2(700, 300), hi: SIMD2(770, 420),
                                                          baked: before, now: after, size: 768))
    }

    func testALevelFillingForTheFirstTimeRebakesEvenUnmoved() {
        let empty = Region(origin: SIMD2(0, 0), valid: false)
        let filled = Region(origin: SIMD2(0, 0), valid: true)
        XCTAssertFalse(TerrainVertexCache.detailUnchanged(lo: SIMD2(300, 300), hi: SIMD2(420, 420),
                                                          baked: empty, now: filled, size: 768))
        XCTAssertTrue(TerrainVertexCache.detailUnchanged(lo: SIMD2(300, 300), hi: SIMD2(420, 420),
                                                         baked: filled, now: filled, size: 768))
        XCTAssertTrue(TerrainVertexCache.detailUnchanged(lo: SIMD2(300, 300), hi: SIMD2(420, 420),
                                                         baked: empty, now: empty, size: 768))
    }
}
