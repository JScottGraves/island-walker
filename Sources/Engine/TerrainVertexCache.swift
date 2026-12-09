/// The slots of the terrain's baked-vertex pool (TerrainRenderer.bakeTerrain): which CDLOD
/// node holds which slot, and which nodes to bake this frame. A node keeps its slot from
/// frame to frame while it is drawn, so its static geometry is derived once rather than in
/// the vertex shader twice a frame; the least recently drawn node gives up its slot when the
/// pool is full. Pure bookkeeping, no Metal, so it can be tested on its own.
struct TerrainVertexCache {
    /// A node as TerrainQuadtree selects it: its origin (m), level, and whether it is a
    /// quarter of a node drawn at its parent's level (a smaller grid).
    struct Key: Hashable {
        var x: Float, y: Float
        var lod: Int32
        var half: Bool
    }

    struct Plan {
        /// The slot of each node asked for, in order.
        var slots: [Int] = []
        /// Indices (into the nodes asked for) of the nodes to bake this frame.
        var bake: [Int] = []
        /// The pool grew: every slot is new, so the caller makes a new buffer and bakes all.
        var grew = false
    }

    /// Where a detail clipmap level stood (TerrainDetail.Level) when a node was baked.
    struct DetailRegion: Equatable {
        var origin: SIMD2<Int32>
        var valid: Bool
    }

    private(set) var capacity: Int
    private var keyOf: [Key?]
    private var slotOf: [Key: Int] = [:]
    private var lastUsed: [Int]
    private var bakedAt: [Int]
    private var frame = 0

    init(capacity: Int) {
        self.capacity = capacity
        keyOf = Array(repeating: nil, count: capacity)
        lastUsed = Array(repeating: -1, count: capacity)
        bakedAt = Array(repeating: -1, count: capacity)
    }

    /// Forgets every node: all are baked again when next drawn.
    mutating func reset() {
        keyOf = Array(repeating: nil, count: capacity)
        slotOf = [:]
        lastUsed = Array(repeating: -1, count: capacity)
        bakedAt = Array(repeating: -1, count: capacity)
    }

    /// Slots for this frame's nodes. A node without a slot takes a free one, else the least
    /// recently drawn one not in this frame, and is baked now whatever the budget (nothing
    /// else could draw it). Of the nodes that have one, those `isStale(slot)` says the data
    /// under them has changed are rebaked, oldest bake first, up to `budget` a frame; the
    /// rest draw their older bake until their turn. A frame with more nodes than the pool
    /// holds grows it (`grew`), and every node is baked.
    mutating func plan(_ keys: [Key], budget: Int, isStale: (Int) -> Bool) -> Plan {
        frame += 1
        var plan = Plan(slots: Array(repeating: -1, count: keys.count))
        let distinct = Set(keys).count
        if distinct > capacity {
            capacity = Swift.max(distinct, capacity + capacity / 2)
            reset()
            plan.grew = true
        }
        var missing: [Int] = []
        var stale: [(index: Int, baked: Int)] = []
        for (i, key) in keys.enumerated() {
            if let s = slotOf[key] {
                plan.slots[i] = s
                if lastUsed[s] == frame { continue }  // drawn twice: once is enough
                lastUsed[s] = frame
                if isStale(s) { stale.append((i, bakedAt[s])) }
            } else {
                missing.append(i)
            }
        }
        // Free slots first, then the least recently drawn.
        var free = (0..<capacity).filter { keyOf[$0] == nil }.reversed() as [Int]
        var evictable = (0..<capacity).filter { keyOf[$0] != nil && lastUsed[$0] < frame }
            .sorted { lastUsed[$0] > lastUsed[$1] }
        for i in missing {
            let key = keys[i]
            if let s = slotOf[key] {  // the same node twice in one frame
                plan.slots[i] = s
                continue
            }
            let s: Int
            if let f = free.popLast() {
                s = f
            } else {
                s = evictable.removeLast()
                if let old = keyOf[s] { slotOf[old] = nil }
            }
            keyOf[s] = key
            slotOf[key] = s
            lastUsed[s] = frame
            bakedAt[s] = frame
            plan.slots[i] = s
            plan.bake.append(i)
        }
        stale.sort { $0.baked < $1.baked }
        for entry in stale.prefix(Swift.max(budget, 0)) {
            plan.bake.append(entry.index)
            bakedAt[plan.slots[entry.index]] = frame
        }
        return plan
    }

    /// Whether a node baked while a detail level stood at `baked` reads the same samples now
    /// the level stands at `now`: the level is unmoved, or every sample the node reads
    /// (`lo`…`hi`, inclusive, in the level's sample indices) lies in the level both then and
    /// now. A sample both regions hold has the same height (the detail is a pure function of
    /// position), so only samples scrolling in or out change what the node's vertices read.
    static func detailUnchanged(lo: SIMD2<Int32>, hi: SIMD2<Int32>, baked: DetailRegion, now: DetailRegion,
                                size: Int32) -> Bool {
        if baked == now { return true }
        guard baked.valid && now.valid else { return false }
        func holds(_ r: DetailRegion) -> Bool { all(lo .>= r.origin) && all(hi .< r.origin &+ size) }
        return holds(baked) && holds(now)
    }
}
