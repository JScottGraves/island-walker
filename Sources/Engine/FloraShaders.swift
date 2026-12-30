import Flora
import IslandCore

/// Metal source for the native trees (docs/flora.md §4–5, FloraRenderer): the GPU scatter
/// that builds each frame's instances from a world-space hash grid and the biome weights,
/// and the tree passes. Spliced after terrainShaderSource, whose surface heights, lighting
/// tail (litSurface, finishSurface) and sun-shadow helpers it reuses.
let floraShaderSource = FloraMaterial.metalTable + """
// The scatter's settings, laid out as FloraRenderer.Params.
struct FloraParams {
    float4 planes[6];       // view frustum, camera-relative (a point is inside when dot ≥ 0)
    float4 cells;           // canopy cell, shrub cell (m), canopy range, shrub range (m)
    float4 lods;            // LOD0 distance, unused, sea level, domain size (m)
    float4 lods2;           // LOD1 distance (m), fade progress per frame (of 4095), frame number
    float4 origins;         // first canopy cell (xy), first shrub cell (zw)
    float4 counts;          // canopy cells per side, shrub cells per side, bucket capacity, seed
    float4 community[11];   // canopy stems/ha, shrub stems/ha
    float4 canopyShare[\(Communities.table.count * FloraRenderer.shareVectors)]; // per community, \(4 * FloraRenderer.shareVectors) cumulative shares in Plant order
    float4 shrubShare[\(Communities.table.count * FloraRenderer.shareVectors)];
    float4 plant[\(Plant.allCases.count)];        // shortest and tallest height (m), reference height (m), steepest slope (tan)
};

// One tree, as FloraRenderer.Instance.
struct FloraInstance {
    packed_float3 position; // trunk base, world metres
    float scale;            // of the reference-height mesh
    float2 rotation;        // cos, sin of the yaw
    float2 lean;            // horizontal shear per metre of height
    float fade;             // dithered cross-fade: > 0 drawn where noise < fade, < 0 where noise ≥ −fade, 0 always
    float tint;             // albedo multiplier, for stand variety
    float phase;            // wind phase
    float height;           // metres
};

struct FloraVertex {
    packed_float3 position;
    packed_float3 normal;
    float2 uv;
    float ao;
    float sway;
    float flutter;
    float material;
};

constant int kFloraPlants = \(Plant.allCases.count);
// Plants with baked impostors (FloraRenderer.impostorPlants): the ones modelled in Blender,
// all small and last in Plant order, end at their LOD1 (their range is less than the LOD1
// distance anyway), which keeps the impostor arrays within Metal's 2048 layers.
constant int kFloraImpostorPlants = \(FloraRenderer.impostorPlants);
// The creeping mats (pōhuehue, ʻākulikuli), last in Plant order: no shadow casters.
constant int kFloraFirstMat = \(Plant.pohuehue.rawValue);
constant float kFloraMatRange = 50.0;
constant int kFloraVariants = \(Flora.variants);
// Buckets per variant: the two mesh LODs, then the impostor (LOD2).
constant int kFloraLods = \(Flora.lods + 1);

uint floraHash(int2 cell, uint layer, uint seed) {
    uint h = uint(cell.x) * 0x8da6b343u ^ uint(cell.y) * 0xd8163841u ^ (layer + seed * 0x9e3779b9u) * 0xcb1ab31fu;
    h ^= h >> 16; h *= 0x7feb352du;
    h ^= h >> 15; h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

// The k-th uniform number in [0, 1) of a hash.
float floraRandom(uint h, uint k) {
    uint x = h ^ (k * 0x9e3779b9u);
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return float(x >> 8) * (1.0 / 16777216.0);
}

// Height of the terrain as drawn at a world position, `dist` from the camera: the CDLOD
// level that distance falls in, on that level's triangles (and the next level's, as far
// as it has morphed), so trunks meet the ground the terrain actually draws.
float floraGround(constant TerrainParams &t, constant DetailParams &d, texture2d_array<float, access::read> detail,
                  const device int *pages, texture2d_array<ushort, access::read> tiles, float2 xy, float dist,
                  thread float2 &gradient) {
    int lod = 0;
    while (lod + 1 < t.lodCount && dist > at(t.morphEnd, lod)) lod++;
    float ms = at(t.morphStart, lod), me = at(t.morphEnd, lod);
    float morph = saturate((dist - ms) / max(me - ms, 1.0));
    float h = 0.0;
    gradient = float2(0.0);
    for (int k = 0; k < 2; k++) {
        float w = k == 0 ? 1.0 - morph : morph;
        if (w <= 0.0) continue;
        float spacing = ldexp(t.cellMetres, lod - t.detailLods + k);
        float2 g = floor(xy / spacing);
        float2 f = xy / spacing - g;
        float2 o = g * spacing;
        float m = float(k);
        float a = surfaceHeight(t, d, detail, pages, tiles, lod, m, o);
        float b = surfaceHeight(t, d, detail, pages, tiles, lod, m, o + float2(spacing, 0.0));
        float c = surfaceHeight(t, d, detail, pages, tiles, lod, m, o + float2(0.0, spacing));
        float e = surfaceHeight(t, d, detail, pages, tiles, lod, m, o + float2(spacing, spacing));
        // The node grid's split: triangles (a, b, e) and (a, e, c).
        float2 slope = f.x > f.y ? float2(b - a, e - b) : float2(e - c, c - a);
        h += w * (a + slope.x * f.x + slope.y * f.y);
        gradient += w * slope / spacing;
    }
    return h;
}

// Canopy trees and stand cards leave no more than this share standing in half-bare rock;
// shrubs and the subcanopy root in its cracks.
constant float kCanopyCracks = \(RockCover.canopyCracks), kShrubCracks = \(RockCover.shrubCracks);

// Whether the ground at xy takes a plant on bare rock and the crest band (RockCover, on the
// smooth surface under the fine detail, of slope `slope`): a hash `r` picks which plants give
// way, all of them on bare rock and all but a few of them (kCanopyCracks, kShrubCracks)
// where it is half rock. Canopy trees and stand cards also give way to the crest band
// (RockCover.crestBand), where shrubs and the low cover grow instead. Six reads, so the
// scatter makes this test only on plants in view (floraCandidate leaves it to its callers).
// TerrainRenderer.trunks makes the same test on the CPU (TerrainHeights.baseSurface).
bool floraRockTakes(constant TerrainParams &t, const device int *pages, texture2d_array<ushort, access::read> tiles,
                    texture2d<float> rockMap, float2 xy, float slope, float r, bool canopy) {
    float2 m = rockMaps(t, rockMap, xy);
    float crest = crestKnife(t, pages, tiles, 0, xy, kCrestRadius);
    if (canopy && r < crestBand(crest, m.y)) return false;
    return !rockClears(rockCover(m.x, slope, crest), r, canopy ? kCanopyCracks : kShrubCracks);
}

// Whether the ground at xy takes a plant: above the sea and no steeper than `steepest` (tan).
// Read on the smooth surface under the fine detail (baseSurface), the same wherever the
// camera is. The drawn level's triangles changed with the plant's distance (finer close up,
// coarser and morphing further out), and plants on ground near their steepest slope came
// and went as the walker moved: whole trees popping in close by, mostly on the pali.
// Its slope through `slope`, for floraRockTakes.
bool floraGroundTakes(constant TerrainParams &t, const device int *pages, texture2d_array<ushort, access::read> tiles,
                      float2 xy, float seaLevel, float steepest, thread float &slope) {
    BaseSurface b = baseSurface(t, pages, tiles, xy);
    slope = length(b.gradient);
    return b.height >= seaLevel + 0.5 && slope <= steepest;
}


// Picks index i with probability weights[i] / sum, for a uniform r in [0, 1).
int floraPickCommunity(float4 w0, float4 w1, float4 w2, float r) {
    float w[11] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2.x, w2.y, w2.z };
    float sum = 0.0;
    for (int i = 0; i < 11; i++) sum += max(w[i], 0.0);
    if (sum < 1e-3) return -1;
    float target = r * sum;
    for (int i = 0; i < 11; i++) {
        target -= max(w[i], 0.0);
        if (target < 0.0) return i;
    }
    return 10;
}

int floraPickPlant(constant float4 *shares, int community, float r) {
    constexpr int vectors = \(FloraRenderer.shareVectors);
    for (int i = 0; i < kFloraPlants; i++) {
        if (r < shares[community * vectors + i / 4][i % 4]) return i;
    }
    return -1;
}

void floraAppend(device atomic_uint *counts, device FloraInstance *instances, uint capacity, int bucket, FloraInstance inst) {
    uint index = atomic_fetch_add_explicit(&counts[bucket], 1u, memory_order_relaxed);
    if (index < capacity) instances[uint(bucket) * capacity + index] = inst;
}

// The plant (if any) a hash-grid cell grows: layer 0 the canopy, layer 1 the shrubs and
// subcanopy. A tree always stands at the same place on revisits, and nothing is stored
// per tree. Fills everything in `inst` but the fade. Shared by the draw scatter and the
// shadow casters' scatter, so shadows stand exactly where the trees are drawn.
// Where a hash-grid cell's plant would stand, and the cell's hash.
float2 floraCellPosition(constant FloraParams &f, bool canopy, int2 cell, thread uint &h) {
    float cellSize = canopy ? f.cells.x : f.cells.y;
    h = floraHash(cell, canopy ? 0u : 1u, uint(f.counts.w));
    return (float2(cell) + float2(floraRandom(h, 0), floraRandom(h, 1))) * cellSize;
}

// The cell's pick before the ground has its say: whether a plant grows at xy, which, and how
// tall. TreeTrunks (the walker's trunk collisions) makes the same pick on the CPU: keep the
// two in step (TreeTrunkTests runs this against it).
bool floraPick(constant FloraParams &f, texture2d<float> biome0, texture2d<float> biome1, texture2d<float> biome2,
               const device uchar *structures, bool canopy, float2 xy, uint h,
               thread int &plantOut, thread float &heightOut) {
    float cellSize = canopy ? f.cells.x : f.cells.y;
    // Nothing woody on or over ground where only grass may grow (StructureMap); the crown
    // kept clear of it by about its radius once the height is known.
    float clearance = structureClearance(structures, xy);
    if (clearance < 0.5) return false;

    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    float2 uv = xy / f.lods.w;
    float4 w0 = biome0.sample(linear, uv, level(0)), w1 = biome1.sample(linear, uv, level(0)),
           w2 = biome2.sample(linear, uv, level(0));
    int community = floraPickCommunity(w0, w1, w2, floraRandom(h, 2));
    if (community < 0) return false;
    float density = canopy ? f.community[community].x : f.community[community].y;
    if (floraRandom(h, 3) >= density * cellSize * cellSize * 1e-4) return false;
    int plant = floraPickPlant(canopy ? f.canopyShare : f.shrubShare, community, floraRandom(h, 4));
    if (plant < 0) return false;
    float4 info = f.plant[plant];
    // Taller where wetter and sheltered (site, in biome2.w), with some spread.
    float site = w2.w;
    float height = mix(info.x, info.y, 0.2 + 0.8 * site) * (0.75 + 0.4 * floraRandom(h, 5));
    if (clearance < 0.3 * height) return false;
    plantOut = plant;
    heightOut = height;
    return true;
}

bool floraCandidate(constant Uniforms &u, constant FloraParams &f, constant TerrainParams &t,
                    constant DetailParams &d, const device int *pages, texture2d_array<ushort, access::read> tiles,
                    texture2d_array<float, access::read> detail, texture2d<float> biome0, texture2d<float> biome1,
                    texture2d<float> biome2, texture2d<float> rockMap, const device uchar *structures, bool canopy,
                    int2 cell, float range, thread FloraInstance &inst, thread int &plantOut, thread int &variantOut,
                    thread float2 &rockTest) {
    uint h;
    float2 xy = floraCellPosition(f, canopy, cell, h);
    float2 rel = xy - u.cameraPosition.xy;
    if (dot(rel, rel) > range * range) return false;
    int plant;
    float height;
    if (!floraPick(f, biome0, biome1, biome2, structures, canopy, xy, h, plant, height)) return false;
    float4 info = f.plant[plant];

    float slope;
    if (!floraGroundTakes(t, pages, tiles, xy, f.lods.z, info.w, slope)) return false;
    // The rock's test (floraRockTakes) is the caller's, once the plant is in view.
    rockTest = float2(slope, floraRandom(h, 12));
    float2 gradient;
    // Standing on the terrain level drawn at this distance: the CDLOD rings go by 3D distance
    // from the camera to the ground, so the height above it counts (a coarse level's height
    // stands in for the ground's). Using the camera's height above the sea instead put
    // trees on far rings' surfaces when the camera stood high, sunk or floating.
    float roughGround = levelHeight(t, pages, tiles, min(2, t.levels - 1), xy);
    float ground = floraGround(t, d, detail, pages, tiles, xy, length(float3(rel, u.cameraPosition.z - roughGround)), gradient);

    inst.position = packed_float3(xy.x, xy.y, ground);
    inst.scale = height / info.z;
    float yaw = floraRandom(h, 6) * 6.2831853;
    inst.rotation = float2(cos(yaw), sin(yaw));
    float leanAngle = floraRandom(h, 7) * 6.2831853;
    inst.lean = float2(cos(leanAngle), sin(leanAngle)) * (0.04 * floraRandom(h, 8));
    inst.fade = 0.0;
    inst.tint = 0.85 + 0.3 * floraRandom(h, 9);
    inst.phase = floraRandom(h, 10) * 6.2831853;
    inst.height = height;
    plantOut = plant;
    variantOut = int(floraRandom(h, 11) * float(kFloraVariants)) % kFloraVariants;
    return true;
}

// Each plant's LOD state across frames, so a plant crossing a LOD boundary fades between
// its two LODs over a fraction of a second, not over a band of distance: a fixed dither
// pattern, which a distance band leaves on every plant inside it at once, then shows only
// briefly on the few plants crossing. An open-addressed table keyed by the plant's grid
// cell (FloraRenderer.lodStates). Value: current LOD (bits 0–1; 3 = not drawn), the LOD it
// is fading from (2–3), fade progress (4–15, 0…4095) and the frame last seen (16–31).
constant uint kLodTableMask = \(FloraRenderer.lodStates - 1)u;
constant uint kLodProgressMax = 4095u;
// A plant switches LOD only once its distance is this far past the boundary, so standing
// still at a boundary doesn't make it flicker between the two.
constant float kLodHysteresis = 0.04;

uint floraLodKey(int2 cell, bool canopy) {
    uint h = uint(cell.x) * 0x9e3779b1u ^ uint(cell.y) * 0x85ebca77u ^ (canopy ? 0x5bd1e995u : 0u);
    h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12;
    return h | 1u;  // 0 marks an empty slot
}

// The slot holding `key`, claimed if absent (taking an empty slot or one unseen for a
// second), or -1 when the probe runs out.
int floraLodSlot(device atomic_uint *keys, device uint *values, uint key, uint frame) {
    for (uint i = 0u; i < 8u; i++) {
        uint slot = (key + i * 0x9e37u) & kLodTableMask;
        uint k = atomic_load_explicit(&keys[slot], memory_order_relaxed);
        if (k == key) return int(slot);
        bool stale = k == 0u || ((frame - (values[slot] >> 16)) & 0xffffu) > 60u;
        if (stale && atomic_compare_exchange_weak_explicit(&keys[slot], &k, key, memory_order_relaxed, memory_order_relaxed)) {
            values[slot] = 0u;  // frame 0: never seen
            return int(slot);
        }
    }
    return -1;
}

// ---- Occlusion culling ----
// Last frame's depth prepass (terrain and trees) as a pyramid of farthest depths
// (FloraRenderer.buildHzb), with the camera it was drawn from. A plant whose nearest point
// lies behind everything in its screen rectangle there is hidden. Plants outside that view
// count as visible, and the pyramid isn't used once the camera has moved or turned much.
struct FloraHzb {
    float4x4 viewProjection;    // camera-relative world → clip, as drawn
    float4 eye;                 // camera position (xyz), 1 if the pyramid may be used (w)
    float4 size;                // level 0 width, height (texels), levels, projection y scale
};

kernel void floraHzbFirst(depth2d<float, access::read> depth [[texture(0)]],
                          texture2d<float, access::write> out [[texture(1)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (any(gid >= uint2(out.get_width(), out.get_height()))) return;
    uint2 size = uint2(depth.get_width(), depth.get_height());
    uint2 p = gid * 2u;
    float d = 0.0;
    for (uint k = 0u; k < 4u; k++) d = max(d, depth.read(min(p + uint2(k & 1u, k >> 1u), size - 1u)));
    out.write(float4(d), gid);
}

kernel void floraHzbDown(texture2d<float, access::read> in [[texture(0)]],
                         texture2d<float, access::write> out [[texture(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (any(gid >= uint2(out.get_width(), out.get_height()))) return;
    uint2 size = uint2(in.get_width(), in.get_height());
    uint2 p = gid * 2u;
    float d = 0.0;
    for (uint k = 0u; k < 4u; k++) d = max(d, in.read(min(p + uint2(k & 1u, k >> 1u), size - 1u)).r);
    // An odd-sized level's last row and column cover one more texel of the level above.
    if ((size.x & 1u) != 0u && gid.x == out.get_width() - 1u) {
        for (uint y = 0u; y < 2u; y++) d = max(d, in.read(min(uint2(size.x - 1u, p.y + y), size - 1u)).r);
    }
    if ((size.y & 1u) != 0u && gid.y == out.get_height() - 1u) {
        for (uint x = 0u; x < 2u; x++) d = max(d, in.read(min(uint2(p.x + x, size.y - 1u), size - 1u)).r);
    }
    out.write(float4(d), gid);
}

bool floraOccluded(constant FloraHzb &h, texture2d<float> hzb, float3 centre, float radius) {
    if (h.eye.w == 0.0) return false;
    float3 rel = centre - h.eye.xyz;
    float4 clip = h.viewProjection * float4(rel, 1.0);
    if (clip.w < radius * 2.0 + 1.0) return false;  // around the camera
    float2 ndc = clip.xy / clip.w;
    float r = radius * h.size.w / clip.w;  // in NDC (y scale; x is narrower)
    if (any(abs(ndc) + r > 1.0)) return false;  // not wholly in last frame's view
    float2 lo = float2(ndc.x - r, -ndc.y - r) * 0.5 + 0.5, hi = float2(ndc.x + r, -ndc.y + r) * 0.5 + 0.5;
    float extent = max(hi.x - lo.x, hi.y - lo.y) * max(h.size.x, h.size.y);
    int level = clamp(int(ceil(log2(max(extent, 1.0)))), 0, int(h.size.z) - 1);
    uint2 n = uint2(max(uint(h.size.x) >> uint(level), 1u), max(uint(h.size.y) >> uint(level), 1u));
    uint2 a = min(uint2(lo * float2(n)), n - 1u), b = min(uint2(hi * float2(n)), n - 1u);
    float farthest = max(max(hzb.read(a, level).r, hzb.read(uint2(b.x, a.y), level).r),
                         max(hzb.read(uint2(a.x, b.y), level).r, hzb.read(b, level).r));
    float3 nearPoint = rel - normalize(rel) * radius;
    float4 c = h.viewProjection * float4(nearPoint, 1.0);
    return c.z / c.w > farthest;
}

// One candidate per hash-grid cell around the camera, culled to the view and sorted into
// its (plant, variant, LOD) bucket.
kernel void floraScatter(constant Uniforms &u [[buffer(0)]],
                         constant FloraParams &f [[buffer(1)]],
                         constant TerrainParams &t [[buffer(2)]],
                         constant DetailParams &d [[buffer(3)]],
                         const device int *pages [[buffer(4)]],
                         device atomic_uint *counts [[buffer(5)]],
                         device FloraInstance *instances [[buffer(6)]],
                         constant uint &layer [[buffer(7)]],
                         device atomic_uint *lodKeys [[buffer(10)]],
                         device uint *lodValues [[buffer(11)]],
                         constant FloraHzb &hzbInfo [[buffer(12)]],
                         const device uchar *structures [[buffer(20)]],
                         texture2d<float> hzb [[texture(5)]],
                         texture2d_array<ushort, access::read> tiles [[texture(0)]],
                         texture2d_array<float, access::read> detail [[texture(1)]],
                         texture2d<float> biome0 [[texture(2)]],
                         texture2d<float> biome1 [[texture(3)]],
                         texture2d<float> biome2 [[texture(4)]],
                         texture2d<float> rockMap [[texture(7)]],
                         uint2 gid [[thread_position_in_grid]]) {
    bool canopy = layer == 0;
    int side = int(canopy ? f.counts.x : f.counts.y);
    if (int(gid.x) >= side || int(gid.y) >= side) return;
    float range = canopy ? f.cells.z : f.cells.w;
    int2 cell = int2(canopy ? f.origins.xy : f.origins.zw) + int2(gid);
    FloraInstance inst;
    int plant, variant;
    // Looked at a little past the range, so plants leaving it can fade out.
    float reach = range * (1.0 + 2.0 * kLodHysteresis);
    float2 rockTest;
    if (!floraCandidate(u, f, t, d, pages, tiles, detail, biome0, biome1, biome2, rockMap, structures, canopy, cell, reach,
                        inst, plant, variant, rockTest)) return;
    float height = inst.height;

    // Frustum test on a sphere round the plant. Plants out of view keep their state
    // untouched: when they come back it is stale, and they take their LOD at once.
    float3 centre = float3(inst.position) + float3(0.0, 0.0, 0.55 * height) - u.cameraPosition;
    float radius = 0.65 * height + 1.0;
    for (int i = 0; i < 6; i++) {
        if (dot(f.planes[i].xyz, centre) + f.planes[i].w < -radius) return;
    }
    // Hidden behind nearer trees or terrain last frame: like out of view.
    if (floraOccluded(hzbInfo, hzb, centre + u.cameraPosition, radius)) return;
    if (!floraRockTakes(t, pages, tiles, rockMap, inst.position.xy, rockTest.x, rockTest.y, canopy)) return;
    // LOD boundaries by distance, pushed out for big plants (screen-size bias).
    float dist = length(centre);
    float bias = sqrt(clamp(height / 12.0, 0.4, 2.0));
    float edges[3] = { f.lods.x * bias, min(f.lods2.x * bias, range), range };
    if (plant >= kFloraImpostorPlants) edges[1] = range;
    // A mat a hand deep is a few pixels by 50 m; past that the ground's far tint stands in.
    if (plant >= kFloraFirstMat) { edges[2] = min(range, kFloraMatRange); edges[1] = edges[2]; edges[0] = min(edges[0], edges[2]); }

    uint frame = uint(f.lods2.z) & 0xffffu;
    uint key = floraLodKey(cell, canopy);
    int slot = floraLodSlot(lodKeys, lodValues, key, frame);
    uint state = slot >= 0 ? lodValues[slot] : 0u;
    bool seen = slot >= 0 && ((frame - (state >> 16)) & 0xffffu) <= 2u && (state >> 16) != 0u;
    uint current = state & 3u, from = (state >> 2) & 3u, progress = (state >> 4) & 0xfffu;
    uint target;
    if (seen) {
        // Step from the current LOD only past the boundary by the hysteresis margin.
        target = current;
        while (target < 3u && dist > edges[target] * (1.0 + kLodHysteresis)) target++;
        while (target > 0u && dist < edges[target - 1u] * (1.0 - kLodHysteresis)) target--;
    } else {
        target = dist < edges[0] ? 0u : (dist < edges[1] ? 1u : (dist < edges[2] ? 2u : 3u));
        current = target;
        from = target;
        progress = kLodProgressMax;
    }
    if (target != current) {
        // Mid-fade, a plant turning back fades from where it is.
        from = current;
        current = target;
        progress = 0u;
    } else {
        progress = min(progress + uint(f.lods2.y), kLodProgressMax);
    }
    if (slot >= 0) lodValues[slot] = current | (from << 2) | (progress << 4) | (max(frame, 1u) << 16);

    int bucket0 = (plant * kFloraVariants + variant) * kFloraLods;
    uint capacity = uint(f.counts.z);
    float p = float(progress) / float(kLodProgressMax);
    bool fading = progress < kLodProgressMax && from != current;
    // The fade's complementary dithers: the incoming LOD where noise < p, the outgoing where
    // noise ≥ p, so every pixel shows exactly one of the two.
    if (current < 3u) {
        inst.fade = fading ? max(p, 1e-3) : 0.0;
        floraAppend(counts, instances, capacity, bucket0 + int(current), inst);
    }
    if (fading && from < 3u) {
        inst.fade = -max(p, 1e-3);
        floraAppend(counts, instances, capacity, bucket0 + int(from), inst);
    }
}

// One thread per bucket: this frame's instance count into its indirect draw arguments.
struct FloraMesh {
    uint indexCount;
    uint indexStart;
    int baseVertex;
    uint pad;
};

// MTLDrawIndexedPrimitivesIndirectArguments.
struct FloraDrawArguments {
    uint indexCount;
    uint instanceCount;
    uint indexStart;
    int baseVertex;
    uint baseInstance;
};

kernel void floraArguments(constant FloraParams &f [[buffer(1)]],
                           const device uint *counts [[buffer(5)]],
                           constant FloraMesh *meshes [[buffer(8)]],
                           device FloraDrawArguments *args [[buffer(9)]],
                           uint bucket [[thread_position_in_grid]]) {
    if (bucket > uint(kFloraPlants * kFloraVariants * kFloraLods)) return;  // plants, then the scale figure
    uint capacity = uint(f.counts.z);
    FloraMesh m = meshes[bucket];
    args[bucket].indexCount = m.indexCount;
    args[bucket].instanceCount = min(counts[bucket], capacity);
    args[bucket].indexStart = m.indexStart;
    args[bucket].baseVertex = m.baseVertex;
    args[bucket].baseInstance = bucket * capacity;
}

// ---- Tree shadow casters ----
// Every plant near enough to shade what the camera sees (no view culling: trees behind the
// camera and off to the sides cast into the view) goes into each cascade whose map it
// overlaps, in a (cascade, plant, variant, LOD) bucket (FloraRenderer.renderShadows). The
// LOD goes by the tree's distance from the camera, never finer than the cascade's: LOD0
// within kCasterLod0 in the nearest cascade, LOD1 within kCasterLod1 short of the far
// cascade, impostors facing the sun beyond, cross-faded at both (floraCasterLods).
// A far tree casting into a near cascade (at low sun, long shadows reach the camera from 100 m away) stands well above what it shades,
// so its penumbra is wide and its mesh's detail would be lost anyway. The casters' cost is
// in their vertices, not their fill: on Oʻahu's ridge at 07:00, LOD0 to 35 m and LOD1 to
// 150 m took 2.4 and 1.6 ms for the near two maps, 20 and 60 m about half that. Same
// placement as floraScatter (the ground at its drawn LOD), so each tree meets its shadow.

// Where the caster scatter looks, laid out as FloraRenderer.renderShadows writes it.
struct FloraCasterParams {
    float4 origins;         // first canopy cell (xy), first shrub cell (zw)
    float4 extent;          // canopy cells per side, shrub cells per side, canopy reach, shrub reach (m)
    float4 redraw;          // per cascade: 1 if its map is drawn this frame
};

constant int kFloraPlantVariants = kFloraPlants * kFloraVariants;
constant float kCasterLod0 = 20.0, kCasterLod1 = 60.0;
// Each boundary's cross-fade: this share of its distance either side (15–25 m, 45–75 m).
constant float kCasterFadeBand = 0.25;

// The LODs a caster `dist` m away draws into `cascade`'s map, and the coarser one's share.
// Across a boundary both are drawn with complementary dithers, which the shadow lookup's
// filter averages, so a shadow never changes shape in one frame.
float floraCasterLods(float dist, int cascade, thread int &fine, thread int &coarse) {
    bool first = dist < 0.5 * (kCasterLod0 + kCasterLod1);
    float edge = first ? kCasterLod0 : kCasterLod1;
    float p = smoothstep(edge * (1.0 - kCasterFadeBand), edge * (1.0 + kCasterFadeBand), dist);
    int least = cascade == kTreeCascades - 1 ? 2 : cascade;
    fine = max(first ? 0 : 1, least);
    coarse = max(first ? 1 : 2, least);
    return p;
}

kernel void floraCasters(constant Uniforms &u [[buffer(0)]],
                         constant FloraParams &f [[buffer(1)]],
                         constant TerrainParams &t [[buffer(2)]],
                         constant DetailParams &d [[buffer(3)]],
                         const device int *pages [[buffer(4)]],
                         device atomic_uint *counts [[buffer(5)]],
                         device FloraInstance *instances [[buffer(6)]],
                         constant uint &layer [[buffer(7)]],
                         constant FloraCasterParams &s [[buffer(8)]],
                         constant TreeShadows &shadows [[buffer(9)]],
                         const device uchar *structures [[buffer(20)]],
                         texture2d_array<ushort, access::read> tiles [[texture(0)]],
                         texture2d_array<float, access::read> detail [[texture(1)]],
                         texture2d<float> biome0 [[texture(2)]],
                         texture2d<float> biome1 [[texture(3)]],
                         texture2d<float> biome2 [[texture(4)]],
                         texture2d<float> rockMap [[texture(7)]],
                         uint2 gid [[thread_position_in_grid]]) {
    bool canopy = layer == 0;
    int side = int(canopy ? s.extent.x : s.extent.y);
    if (int(gid.x) >= side || int(gid.y) >= side) return;
    int2 cell = int2(canopy ? s.origins.xy : s.origins.zw) + int2(gid);
    FloraInstance inst;
    int plant, variant;
    float2 rockTest;
    if (!floraCandidate(u, f, t, d, pages, tiles, detail, biome0, biome1, biome2, rockMap, structures, canopy, cell,
                        canopy ? s.extent.z : s.extent.w, inst, plant, variant, rockTest)) return;
    float3 centre = float3(inst.position) + float3(0.0, 0.0, 0.55 * inst.height) - u.cameraPosition;
    float radius = 0.65 * inst.height + 1.0;
    uint capacity = uint(f.counts.z);
    float dist = length(centre.xy);
    // Mats a hand deep cast next to nothing: not worth their leaf cards' fill in every map.
    if (plant >= kFloraFirstMat) return;
    int bucket0 = (plant * kFloraVariants + variant) * kFloraLods;
    for (int c = 0; c < kTreeCascades; c++) {
        if (s.redraw[c] == 0.0) continue;
        TreeCascade k = shadows.cascades[c];
        float across = radius / k.info.w;
        float x = dot(k.x.xyz, centre) + k.x.w, y = dot(k.y.xyz, centre) + k.y.w;
        float z = dot(k.z.xyz, centre) + k.z.w;
        float deep = radius / k.info.y;
        if (abs(x) > 1.0 + across || abs(y) > 1.0 + across || z < -deep || z > 1.0 + deep) continue;
        // The rock's test once the plant falls in some cascade.
        if (rockTest.y >= 0.0) {
            if (!floraRockTakes(t, pages, tiles, rockMap, inst.position.xy, rockTest.x, rockTest.y, canopy)) return;
            rockTest.y = -1.0;
        }
        int fine, coarse;
        float p = floraCasterLods(dist, c, fine, coarse);
        if (plant >= kFloraImpostorPlants) { fine = min(fine, 1); coarse = min(coarse, 1); }
        int bucket = c * kFloraPlantVariants * kFloraLods + bucket0;
        bool fading = fine != coarse && p > 0.0 && p < 1.0;
        // Drawn where noise < p (coarse) and where noise ≥ p (fine).
        float share = clamp(p, 1e-3, 1.0 - 1e-3);
        if (fine == coarse || p < 1.0) {
            inst.fade = fading ? -share : 0.0;
            floraAppend(counts, instances, capacity, bucket + fine, inst);
        }
        if (fine != coarse && p > 0.0) {
            inst.fade = fading ? share : 0.0;
            floraAppend(counts, instances, capacity, bucket + coarse, inst);
        }
    }
}

// ---- The headlamps' casters (HeadlampShadows) ----

// Whether a ball of `radius` round a camera-relative centre may cast in the map.
bool beamHolds(constant BeamShadow &b, float3 centre, float radius) {
    float3 q = centre - b.origin.xyz;
    float3 v = float3(dot(q, b.right.xyz), dot(q, b.up.xyz), dot(q, b.axis.xyz));
    float edge = radius * sqrt(1.0 + b.axis.w * b.axis.w);
    return v.z > -radius && v.z < b.range.y + radius && all(abs(v.xy) < b.axis.w * v.z + edge);
}

struct FloraBeamParams {
    float4 origins;         // first canopy cell (xy), first shrub cell (zw)
    float4 extent;          // canopy cells per side, shrub cells per side, how far from the camera (m)
};

// As floraCasters, for the one map: every plant standing in the beams, meshes only, by their
// distance from the lamps.
kernel void floraBeamCasters(constant Uniforms &u [[buffer(0)]],
                             constant FloraParams &f [[buffer(1)]],
                             constant TerrainParams &t [[buffer(2)]],
                             constant DetailParams &d [[buffer(3)]],
                             const device int *pages [[buffer(4)]],
                             device atomic_uint *counts [[buffer(5)]],
                             device FloraInstance *instances [[buffer(6)]],
                             constant uint &layer [[buffer(7)]],
                             constant FloraBeamParams &s [[buffer(8)]],
                             constant BeamShadow &beam [[buffer(9)]],
                             const device uchar *structures [[buffer(20)]],
                             texture2d_array<ushort, access::read> tiles [[texture(0)]],
                             texture2d_array<float, access::read> detail [[texture(1)]],
                             texture2d<float> biome0 [[texture(2)]],
                             texture2d<float> biome1 [[texture(3)]],
                             texture2d<float> biome2 [[texture(4)]],
                             texture2d<float> rockMap [[texture(7)]],
                             uint2 gid [[thread_position_in_grid]]) {
    bool canopy = layer == 0;
    int side = int(canopy ? s.extent.x : s.extent.y);
    if (int(gid.x) >= side || int(gid.y) >= side) return;
    int2 cell = int2(canopy ? s.origins.xy : s.origins.zw) + int2(gid);
    FloraInstance inst;
    int plant, variant;
    float2 rockTest;
    if (!floraCandidate(u, f, t, d, pages, tiles, detail, biome0, biome1, biome2, rockMap, structures, canopy, cell,
                        s.extent.z, inst, plant, variant, rockTest)) return;
    if (plant >= kFloraFirstMat) return;
    float3 centre = float3(inst.position) + float3(0.0, 0.0, 0.55 * inst.height) - u.cameraPosition;
    if (!beamHolds(beam, centre, 0.65 * inst.height + 1.0)) return;
    if (rockTest.y >= 0.0 && !floraRockTakes(t, pages, tiles, rockMap, inst.position.xy, rockTest.x, rockTest.y, canopy)) return;
    int fine, coarse;
    float p = floraCasterLods(length(centre.xy - beam.origin.xy), 0, fine, coarse);
    fine = min(fine, 1);
    coarse = min(coarse, 1);
    bool fading = fine != coarse && p > 0.0 && p < 1.0;
    float share = clamp(p, 1e-3, 1.0 - 1e-3);
    int bucket = (plant * kFloraVariants + variant) * kFloraLods;
    uint capacity = uint(f.counts.z);
    if (fine == coarse || p < 1.0) {
        inst.fade = fading ? -share : 0.0;
        floraAppend(counts, instances, capacity, bucket + fine, inst);
    }
    if (fine != coarse && p > 0.0) {
        inst.fade = fading ? share : 0.0;
        floraAppend(counts, instances, capacity, bucket + coarse, inst);
    }
}

// One thread per caster bucket: its count and mesh into the indirect arguments.
kernel void floraCasterArguments(constant FloraParams &f [[buffer(1)]],
                                 const device uint *counts [[buffer(5)]],
                                 constant FloraMesh *meshes [[buffer(8)]],
                                 device FloraDrawArguments *args [[buffer(9)]],
                                 uint bucket [[thread_position_in_grid]]) {
    uint perCascade = uint(kFloraPlantVariants * kFloraLods);
    if (bucket >= uint(kTreeCascades) * perCascade) return;
    uint capacity = uint(f.counts.z);
    FloraMesh m = meshes[bucket % perCascade];
    args[bucket].indexCount = m.indexCount;
    args[bucket].instanceCount = min(counts[bucket], capacity);
    args[bucket].indexStart = m.indexStart;
    args[bucket].baseVertex = m.baseVertex;
    args[bucket].baseInstance = bucket * capacity;
}

struct FloraOut {
    // Invariant: the prepass and the shading pass must produce identical depths.
    float4 position [[position, invariant]];
    float3 world;
    float3 relative;        // world − camera: fine enough for derivatives, which `world` isn't far from the origin
    float3 normal;
    float2 uv;
    float ao;
    float tint;
    float fade [[flat]];
    int material [[flat]];
};

// The same vertex code feeds the prepass and the shading pass. Wind: the whole plant
// sways along the trade wind, more at the tips; leaves flutter on their own.
vertex FloraOut floraVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                            constant Uniforms &u [[buffer(1)]],
                            const device FloraVertex *vertices [[buffer(2)]],
                            const device FloraInstance *instances [[buffer(3)]]) {
    FloraVertex v = vertices[vid];
    FloraInstance inst = instances[iid];
    float3 p = float3(v.position) * inst.scale;
    float2 r = inst.rotation;
    p.xy = float2(r.x * p.x - r.y * p.y, r.y * p.x + r.x * p.y);
    float3 n = float3(v.normal);
    n.xy = float2(r.x * n.x - r.y * n.y, r.y * n.x + r.x * n.y);
    p.xy += inst.lean * max(p.z, 0.0);

    float clock = u.cloudLayer.z;
    float2 wind = u.cloudWind.xy;
    float speed = length(wind);
    float2 along = speed > 1e-3 ? wind / speed : float2(1.0, 0.0);
    float gust = 0.6 + 0.4 * sin(clock * 0.37 + inst.phase + dot(float3(inst.position).xy, float2(0.013, 0.017)));
    float sway = v.sway * inst.height * 0.006 * (speed / 7.5) * (gust + 0.35 * sin(clock * 1.7 + inst.phase));
    p.xy += along * sway;
    p += n * (v.flutter * 0.025 * sin(clock * 7.0 + inst.phase * 3.0 + dot(p, float3(3.1, 2.3, 1.7))));

    FloraOut o;
    float3 world = float3(inst.position) + p;
    o.position = u.viewProjection * float4(world - u.cameraPosition, 1.0);
    o.world = world;
    o.relative = world - u.cameraPosition;
    o.normal = n;
    o.uv = float2(v.uv.x, 1.0 - v.uv.y);
    o.ao = v.ao;
    o.tint = inst.tint;
    o.fade = inst.fade;
    o.material = int(v.material);
    return o;
}

// Alpha test and LOD cross-fade, identical in both passes (same texture, same mip: the
// derivatives come from the same invariant positions). False: discard.
bool floraVisible(FloraOut in, texture2d_array<float> cards) {
    // The card first: its mip comes from derivatives, undefined after a branch on the noise.
    int2 layer = kFloraLayer[in.material];
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat);
    bool solid = layer.y == 0 || cards.sample(s, in.uv, uint(layer.x)).a >= \(FloraTextures.alphaCutoff);
    float noise = fract(52.9829189 * fract(dot(in.position.xy, float2(0.06711056, 0.00583715))));
    if (in.fade > 0.0 && noise >= in.fade) return false;
    if (in.fade < 0.0 && noise < -in.fade) return false;
    return solid;
}

// Prepass with ray-traced shadows: the surface for sunShadow, marked as a tree pixel.
fragment uint4 floraSurface(FloraOut in [[stage_in]], texture2d_array<float> cards [[texture(6)]]) {
    if (!floraVisible(in, cards)) discard_fragment();
    float3 n = normalize(in.normal);
    float3 p = in.world;
    return uint4(as_type<uint>(p.x), as_type<uint>(p.y), as_type<uint>(p.z), (pack_float_to_snorm2x16(octEncode(n)) & ~kImpostorSurface) | kTreeSurface);
}

// Prepass without ray tracing: depth only.
fragment void floraDepth(FloraOut in [[stage_in]], texture2d_array<float> cards [[texture(6)]]) {
    if (!floraVisible(in, cards)) discard_fragment();
}

// A shadow caster: the same, its dither laid on the world's texel grid (ShadowCascades'
// ditherOffset) rather than the map's, which moves with the camera.
fragment void floraCasterDepth(FloraOut in [[stage_in]], constant float2 &dither [[buffer(0)]],
                               texture2d_array<float> cards [[texture(6)]]) {
    in.position.xy += dither;
    if (!floraVisible(in, cards)) discard_fragment();
}

// ---- Bark relief (docs/flora.md §13) ----
// Parallax occlusion through the bark textures' height (BarkRelief, in their alpha) on
// trunks and branches near the camera, like the ground's (TerrainShaders: parallaxShift).
// Everything it changes, the furrows' depth, normals, shade and shadow, is scaled by one
// fade over distance, so at `end` bark is exactly as without it and no line shows.

// 1 near the camera, falling smoothly to 0 at `end` metres.
float barkFade(float dist, float end) { return 1.0 - smoothstep(0.4 * end, end, dist); }

// Twigs' furrows are too shallow to see, so they skip the search: none up to 2.5 cm
// radius, all from 7 cm.
float barkThickness(float radius) { return smoothstep(0.025, 0.07, radius); }

// How the texture lies on the surface: the world-space gradients of u and v (per metre),
// in the plane across the smooth normal, and the branch's radius (u goes once round it).
struct BarkFrame {
    float3 u, v;
    float radius;
};

// From the pixel's derivatives of position (dx, dy) and texture coordinates (ux, uy), so it
// holds for any trunk's scale, taper and lean, and across the wrap (u there runs to 1 in
// one triangle and starts from 0 in the next).
BarkFrame barkFrame(float3 n, float3 dx, float3 dy, float2 ux, float2 uy) {
    float3 facet = cross(dx, dy);
    float scale = 1.0 / max(dot(facet, facet), 1e-24);
    float3 a = cross(dy, facet) * scale, b = cross(facet, dx) * scale;
    BarkFrame f;
    f.u = a * ux.x + b * uy.x;
    f.v = a * ux.y + b * uy.y;
    f.radius = 1.0 / (2.0 * M_PI_F * max(length(f.u), 1e-3));
    f.u -= n * dot(n, f.u);
    f.v -= n * dot(n, f.v);
    return f;
}

// Longest shift per metre of depth: past it the flat-surface search would smear the bark
// along the trunk's edges, which curve away from the ray.
constant float kBarkReach = 2.5;

float2 barkDirection(BarkFrame f, float3 w, float3 n) {
    float wn = max(abs(dot(w, n)), 1e-3);
    float3 t = (w - n * dot(w, n)) / wn;
    t *= kBarkReach / sqrt(kBarkReach * kBarkReach + dot(t, t));
    return float2(dot(t, f.u), dot(t, f.v));
}

struct BarkPoint {
    float2 uv;              // where the view ray meets the bark
    float height;           // there, 0…1
    float3 normal;
    float sun;              // sun let through by the furrows' walls
    float lamp;             // the same for the strongest lamp's light
};

BarkPoint barkSurface(texture2d_array<float> bark, uint layer, BarkFrame f, float2 uv, float2 ux, float2 uy,
                      float3 n, float3 v, float3 l, float3 lampL, float relief, float fade, constant ParallaxParams &px,
                      float jitter) {
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat);
    gradient2d g(ux, uy);
    // Thin branches have shallow furrows.
    float depth = min(relief, 0.12 * f.radius) * px.depthScale * fade;
    float2 dir = barkDirection(f, v, n) * depth;
    // About a step per 1.5 pixels of shift, so fewer far off or looking straight at the
    // bark. The count varies smoothly (not in whole steps), so no line shows where it changes.
    float shiftPixels = length(dir) / max(max(length(ux), length(uy)), 1e-6);
    float dt = 1.0 / clamp(shiftPixels / 1.5, 3.0, px.steps);
    float t = dt * jitter, prevT = 0.0, prevGap = 0.0, gap = 1.0;
    for (int i = 0; i < 32; i++) {
        gap = (1.0 - bark.sample(s, uv + dir * t, layer, g).a) - t;
        if (gap <= 0.0 || t >= 1.0) break;
        prevT = t; prevGap = gap;
        t += dt;
    }
    if (gap <= 0.0) t = prevGap > 0.0 ? mix(prevT, t, prevGap / max(prevGap - gap, 1e-4)) : t;
    t = min(t, 1.0);

    BarkPoint o;
    o.uv = uv + dir * t;
    // The slope from the height's differences over a texel or a pixel, whichever is wider.
    float e = max(1.5 / float(bark.get_width()), 0.7 * max(length(ux), length(uy)));
    o.height = bark.sample(s, o.uv, layer, g).a;
    float2 slope = float2(bark.sample(s, o.uv + float2(e, 0.0), layer, g).a,
                          bark.sample(s, o.uv + float2(0.0, e), layer, g).a) - o.height;
    float3 tilt = (f.u * slope.x + f.v * slope.y) * (depth / e);
    // Steep walls eased off, so furrows don't turn to black lines.
    tilt *= 1.0 / sqrt(1.0 + dot(tilt, tilt) / 1.5);
    o.normal = normalize(n - tilt);

    // The furrows' walls shading their floors from the sun, and from the strongest lamp
    // (lampL: 0 without one).
    o.sun = 1.0;
    o.lamp = 1.0;
    for (int which = 0; which < 2; which++) {
        float3 towards = which == 0 ? l : lampL;
        float ln = dot(towards, n);
        if (px.shadow <= 0.0 || ln <= 0.0 || o.height >= 0.98) continue;
        float2 step = barkDirection(f, towards, n) * depth;
        float block = 0.0;
        for (int i = 0; i < 4; i++) {
            float k = (float(i) + 0.2 + 0.8 * jitter) * 0.25;
            float rise = (1.0 - o.height) * k;
            float h = bark.sample(s, o.uv + step * rise, layer, g).a;
            block = max(block, (h - o.height - rise) * 4.0 * (1.0 - 0.6 * k));
        }
        float through = 1.0 - px.shadow * fade * saturate(block);
        if (which == 0) o.sun = through; else o.lamp = through;
    }
    return o;
}

// Shading pass: depth `equal` against the prepass, with the test before the shader runs.
// Only the fragment that wrote a pixel's depth matches it (positions are invariant), so
// texels the prepass discarded (alpha test, cross-fade) fail here without testing again,
// and every visible tree pixel is shaded exactly once.
[[early_fragment_tests]]
fragment float4 floraFragment(FloraOut in [[stage_in]], constant Uniforms &u [[buffer(1)]],
                              constant ParallaxParams &relief [[buffer(5)]],
                              texture2d<float> skyView [[texture(0)]],
                              texture2d<float> clouds [[texture(2)]],
                              texture2d<float> cloudDistance [[texture(3)]],
                              texture2d<float> cloudShadows [[texture(4)]],
                              texture2d<float, access::read> tracedSun [[texture(5), function_constant(kRayTraced)]],
                              texture2d_array<float> cards [[texture(6)]],
                              texture2d_array<float> bark [[texture(7)]],
                              texture2d<float> skyVisibility [[texture(8)]],
                              texture2d_array<float, access::read> horizons [[texture(9)]],
                              texture2d<half, access::read> lampLit [[texture(21), function_constant(kRayTraced)]],
                                const device LampData *lampData [[buffer(28), function_constant(kRayTraced)]],
                                const device uint *lampTiles [[buffer(29), function_constant(kRayTraced)]]) {
    int2 layer = kFloraLayer[in.material];
    float4 tint = kFloraTint[in.material];
    bool card = layer.y != 0;
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(4));
    float3 n = normalize(in.normal);
    float3 l = normalize(u.sunDirection);
    float3 dx = dfdx(in.relative), dy = dfdy(in.relative);
    float2 ux = dfdx(in.uv), uy = dfdy(in.uv);
    float2 uv = in.uv;
    float3 nGeometric = n;
    // The lamps that light this pixel, and the strongest's direction for the furrows' shadow.
    LampsSeen lamps = noLamps();
    if (kRayTraced) lamps = lampsSeen(u, lampLit, lampData, lampTiles, in.position.xy, in.world, n, card);
    float ao = in.ao, furrowSun = 1.0, furrowLamp = 1.0;
    float3 shade = 1.0;
    float depth = kFloraRelief[in.material] * relief.depthScale;
    if (depth > 0.0) {
        float dist = length(in.relative);
        float fade = barkFade(dist, relief.end);
        BarkFrame frame = barkFrame(n, dx, dy, ux, uy);
        fade *= barkThickness(frame.radius);
        if (fade > 0.0) {
            // Interleaved gradient noise, stepped by the frame, as the ground's search has it.
            float2 q = in.position.xy + 5.588238 * fmod(u.frame.z, 64.0);
            float jitter = fract(52.9829189 * fract(0.06711056 * q.x + 0.00583715 * q.y));
            BarkPoint b = barkSurface(bark, uint(layer.x), frame, uv, ux, uy, n,
                                      in.relative / dist, l, lamps.toStrongest, kFloraRelief[in.material], fade, relief,
                                      jitter);
            uv = b.uv;
            n = b.normal;
            furrowSun = b.sun;
            furrowLamp = b.lamp;
            // Little sky reaches the furrows' floors, and they hold the darker, damp bark.
            ao *= mix(1.0, saturate(0.4 + 0.8 * b.height), fade);
            shade = mix(1.0, 0.65 + 0.5 * b.height, fade);
        }
    }
    float3 albedo = (card ? cards.sample(s, uv, uint(layer.x)).rgb
                          : bark.sample(s, uv, uint(layer.x), gradient2d(ux, uy)).rgb) * tint.rgb * in.tint * shade;

    float3 toEye = u.cameraPosition - in.world;
    // Cards: wrapped diffuse, so a crown's shadowed side isn't flat black; bark: Lambert.
    float nDotL = card ? saturate((dot(n, l) + 0.6) / 1.6) : saturate(dot(n, l));
    float cloudSun = cloudSunlight(u, cloudShadows, in.world);
    float sunVisibility = 0.0;
    if (l.z > -0.01 && cloudSun > 0.01) {
        if (kRayTraced) {
            sunVisibility = tracedSunAt(tracedSun, uint2(in.position.xy));
        } else {
            int side = int(horizons.get_width());
            uint2 cell = uint2(clamp(int2(in.world.xy / u.cloudLayer.w * float(side)), int2(0), int2(side - 1)));
            float2 bounds;
            float margin = horizonMargin(horizons.read(cell, 0) * M_PI_2_F, horizons.read(cell, 1) * M_PI_2_F,
                                         horizons.read(cell, 2) * M_PI_2_F, horizons.read(cell, 3) * M_PI_2_F, l, bounds);
            sunVisibility = smoothstep(0.0, 1.0, saturate((margin + 0.01) / 0.02));
        }
    }
    sunVisibility *= cloudSun * furrowSun;
    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    float sky = saturate(skyVisibility.sample(linear, in.world.xy / u.cloudLayer.w, level(0)).r);
    float3 color = litSurface(u, albedo, n, nDotL, sunVisibility, sky, ao, cloudSun);
    if (kRayTraced) color += lampAlbedo(u, albedo) * (lampsOn(u, lamps, in.world, n, nGeometric, card, furrowLamp) * ao);
    if (card) {
        // Sun through the leaves when looking towards it.
        float back = saturate(dot(normalize(-toEye), l));
        color += albedo * u.sunRadiance * (tint.a * sunVisibility * back * back * in.ao);
    }
    return finishSurface(u, skyView, clouds, cloudDistance, color, in.world, in.position.xy);
}

// ---- Impostors (LOD2) ----
// Each plant variant drawn once at start-up (floraBake*) from directions over the upper
// hemisphere into an albedo and a normal texture array, then drawn far away as a card
// facing the camera that blends the three baked views nearest the way it is seen.

// Per plant variant: half-width, lowest and highest z of the LOD0 mesh, bounding-sphere
// radius about the middle of its height (reference scale); per stand patch: half-width,
// crown cover, height, bounding-sphere radius.
struct FloraImpostor {
    float4 extent;
};

constant int kFloraImpostorGrid = \(FloraRenderer.impostorGrid);
constant int kFloraImpostorViews = \(FloraRenderer.impostorViews);

// Hemi-octahedral map of the upper hemisphere onto [−1, 1]²: the horizon on the square's
// edge, straight up in its middle. Below the horizon counts as on it.
float2 floraHemiOct(float3 d) {
    d.z = max(d.z, 0.0);
    float3 a = d / max(abs(d.x) + abs(d.y) + d.z, 1e-6);
    return float2(a.x + a.y, a.x - a.y);
}

// Baked view k's direction, from the plant towards its viewer, in the plant's frame: the
// grid point (k mod grid, k / grid) of the hemi-octahedral map.
float3 floraImpostorDirection(int k) {
    float2 e = float2(float(k % kFloraImpostorGrid), float(k / kFloraImpostorGrid)) / float(kFloraImpostorGrid - 1) * 2.0 - 1.0;
    float2 t = 0.5 * float2(e.x + e.y, e.x - e.y);
    return normalize(float3(t, max(1.0 - abs(t.x) - abs(t.y), 0.0)));
}

// A view's right and up (its image's x and y) for direction d: right level, up towards +z
// (straight down: right along +x).
void floraImpostorBasis(float3 d, thread float3 &right, thread float3 &up) {
    float3 r = float3(-d.y, d.x, 0.0);
    float len = length(r);
    right = len > 1e-4 ? r / len : float3(1.0, 0.0, 0.0);
    up = cross(d, right);
}

// World xy into a plant turned by `rotation` (cos, sin of its yaw), and back.
float3 floraToPlant(float3 v, float2 rotation) {
    return float3(rotation.x * v.x + rotation.y * v.y, -rotation.y * v.x + rotation.x * v.y, v.z);
}
float3 floraFromPlant(float3 v, float2 rotation) {
    return float3(rotation.x * v.x - rotation.y * v.y, rotation.y * v.x + rotation.x * v.y, v.z);
}

// The three baked views (layers of `object`'s run) around the way `look` (world, from the
// plant towards the eye) points, and their blend weights: the corners of the grid
// triangle it falls in, barycentric.
struct FloraImpostorViews {
    int3 layers;
    float3 weights;
};

FloraImpostorViews floraImpostorViews(float3 look, float2 rotation, int object) {
    float2 g = (floraHemiOct(floraToPlant(look, rotation)) * 0.5 + 0.5) * float(kFloraImpostorGrid - 1);
    float2 cell = clamp(floor(g), 0.0, float(kFloraImpostorGrid - 2));
    float2 f = saturate(g - cell);
    int2 c = int2(cell);
    int2 a, b, d;
    float3 w;
    if (f.x + f.y < 1.0) {
        a = c; b = c + int2(1, 0); d = c + int2(0, 1);
        w = float3(1.0 - f.x - f.y, f.x, f.y);
    } else {
        a = c + int2(1, 1); b = c + int2(0, 1); d = c + int2(1, 0);
        w = float3(f.x + f.y - 1.0, 1.0 - f.x, 1.0 - f.y);
    }
    FloraImpostorViews v;
    v.layers = object * kFloraImpostorViews + int3(a.x, b.x, d.x) + kFloraImpostorGrid * int3(a.y, b.y, d.y);
    v.weights = w;
    return v;
}

struct FloraBakeOut {
    float4 position [[position]];
    float3 normal;          // in the view's frame: right, up, towards the viewer
    float2 uv;
    float ao;
    int material [[flat]];
    float bark;             // under 0: bark this view leaves out
    uint layer [[render_target_array_index]];
};

// Orthographic view `view` (floraImpostorDirection) of a point of a plant's own frame,
// across the bounding sphere of `radius` centred `centre` above its foot. `rise`: how far up
// its tree the point is, 0…1. Views from steeply above leave out the lower trunks: a card is
// flat, so they would lie over the neighbours' crowns that hide them.
FloraBakeOut floraBakeView(float3 p, float3 n, float rise, FloraVertex v, float radius, float centre, int view) {
    float3 d = floraImpostorDirection(view), r, up;
    floraImpostorBasis(d, r, up);
    float3 o = p - float3(0.0, 0.0, centre);
    FloraBakeOut b;
    b.position = float4(dot(o, r) / radius, dot(o, up) / radius, 0.5 - 0.5 * dot(o, d) / radius, 1.0);
    b.normal = float3(dot(n, r), dot(n, up), dot(n, d));
    b.uv = float2(v.uv.x, 1.0 - v.uv.y);
    b.ao = v.ao;
    b.material = int(v.material);
    b.bark = rise - \(FloraRenderer.impostorBarkCut) * smoothstep(0.5, 0.8, d.z);
    b.layer = uint(view);
    return b;
}

// A variant's LOD0 mesh, instance k into view k. frame: sphere radius, centre height.
vertex FloraBakeOut floraBakeVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                    const device FloraVertex *vertices [[buffer(2)]],
                                    constant float4 &frame [[buffer(4)]]) {
    FloraVertex v = vertices[vid];
    return floraBakeView(float3(v.position), float3(v.normal), v.position[2] / (2.0 * frame.y), v, frame.x, frame.y, int(iid));
}

struct FloraBakeTargets {
    float4 albedo [[color(0)]];  // rgb: albedo (sRGB target), a: coverage
    float4 normal [[color(1)]];  // rg: view-space normal (octahedral, 0…1), b: AO, a: 1 on leaves
};

fragment FloraBakeTargets floraBakeFragment(FloraBakeOut in [[stage_in]],
                                            texture2d_array<float> cards [[texture(6)]],
                                            texture2d_array<float> bark [[texture(7)]]) {
    int2 layer = kFloraLayer[in.material];
    float4 tint = kFloraTint[in.material];
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat);
    float4 c = layer.y != 0 ? cards.sample(s, in.uv, uint(layer.x)) : float4(bark.sample(s, in.uv, uint(layer.x)).rgb, 1.0);
    if (c.a < \(FloraTextures.alphaCutoff)) discard_fragment();
    if (layer.y == 0 && in.bark < 0.0) discard_fragment();
    float3 view = normalize(in.normal);
    FloraBakeTargets o;
    o.albedo = float4(c.rgb * tint.rgb, 1.0);
    o.normal = float4(octEncode(view) * 0.5 + 0.5, in.ao, layer.y != 0 ? 1.0 : 0.0);
    return o;
}

struct FloraImpostorOut {
    float4 position [[position, invariant]];
    float3 world;
    float2 uv0 [[center_no_perspective]]; // the point in each blended view's image
    float2 uv1 [[center_no_perspective]];
    float2 uv2 [[center_no_perspective]];
    float3 facing [[flat]]; // the card's normal, towards the camera (world)
    float tint;
    float fade [[flat]];
    int layer0 [[flat]];    // texture layers of the three blended views
    int layer1 [[flat]];
    int layer2 [[flat]];
    float3 weights [[flat]];
    float2 rotation [[flat]];
};

// Where the card offset `o` (world, from the sphere's centre) shows in baked view `layer`.
float2 floraImpostorUV(float3 local, int layer, float radius) {
    float3 d = floraImpostorDirection(layer % kFloraImpostorViews), r, up;
    floraImpostorBasis(d, r, up);
    return float2(0.5 + 0.5 * dot(local, r) / radius, 0.5 - 0.5 * dot(local, up) / radius);
}

// Corner `corner` (0…1) of a card across the bounding sphere (`centre`, `radius`) of a
// plant turned by `rotation`, trimmed to its bounding cylinder as seen from there (`body`:
// half-width, half-height), square to `facing` (from the plant towards the viewer). Each
// view's image point is the corner's offset seen along that view, so the views line up on
// the card. `push` moves the card towards the viewer and `tilt` leans its top that much
// more per metre up it, both along the view rays, so it keeps its size and place on screen
// (the image points interpolate linearly there). Seen from above, the card then lies over
// the crowns rather than through them, clear of a slope, and its foot stays back where the
// trunk is instead of showing over the neighbours' crowns.
FloraImpostorOut floraImpostorCard(constant Uniforms &u, float2 corner, float3 centre, float radius, float2 body,
                                   float3 facing, float push, float tilt, float2 rotation, int object) {
    float3 right = float3(-facing.y, facing.x, 0.0);
    float len = length(right);
    right = len > 1e-4 ? right / len : float3(1.0, 0.0, 0.0);
    float3 up = cross(facing, right);
    float2 q = (corner * 2.0 - 1.0) * min(float2(body.x, body.y * len + body.x * abs(facing.z)) * 1.03, radius);
    float3 offset = right * q.x + up * q.y;
    FloraImpostorViews views = floraImpostorViews(facing, rotation, object);
    float3 local = floraToPlant(offset, rotation);
    float dist = length(u.cameraPosition - centre);
    float nearer = min(push + tilt * q.y, 0.5 * dist);
    float3 world = centre + facing * nearer + offset * (dist > 1e-3 ? (dist - nearer) / dist : 1.0);
    FloraImpostorOut o;
    o.position = u.viewProjection * float4(world - u.cameraPosition, 1.0);
    o.world = world;
    o.uv0 = floraImpostorUV(local, views.layers.x, radius);
    o.uv1 = floraImpostorUV(local, views.layers.y, radius);
    o.uv2 = floraImpostorUV(local, views.layers.z, radius);
    o.facing = facing;
    o.tint = 1.0;
    o.fade = 0.0;
    o.layer0 = views.layers.x;
    o.layer1 = views.layers.y;
    o.layer2 = views.layers.z;
    o.weights = views.weights;
    o.rotation = rotation;
    return o;
}

// A card facing the camera from a plant's bounding sphere, pushed towards it by the sphere's
// radius times how steeply it is seen from above (none from the side, as the side views'
// cards always stood on the trunk).
FloraImpostorOut floraImpostorFacing(constant Uniforms &u, float2 corner, float3 centre, float radius, float2 body,
                                     FloraInstance inst, int object) {
    float3 toEye = u.cameraPosition - centre;
    float dist = length(toEye);
    float3 facing = dist > 1e-3 ? toEye / dist : float3(0.0, 0.0, 1.0);
    // Upright as far as 45° down, then easing back to square on by straight down.
    float level = max(length(facing.xy), 1e-3), above = saturate(facing.z);
    float tilt = \(FloraRenderer.impostorTilt) * min(above / level, 2.0 * above * level);
    FloraImpostorOut o = floraImpostorCard(u, corner, centre, radius, body, facing, radius * saturate(facing.z), tilt,
                                           inst.rotation, object);
    o.tint = inst.tint;
    o.fade = inst.fade;
    return o;
}

vertex FloraImpostorOut floraImpostorVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                            constant Uniforms &u [[buffer(1)]],
                                            const device FloraVertex *vertices [[buffer(2)]],
                                            const device FloraInstance *instances [[buffer(3)]],
                                            constant FloraImpostor *impostors [[buffer(4)]],
                                            constant uint &capacity [[buffer(5)]]) {
    FloraVertex v = vertices[vid];
    FloraInstance inst = instances[iid];
    int variant = int(iid / capacity) / kFloraLods;  // baseInstance = bucket × capacity
    float4 e = impostors[variant].extent;
    float3 centre = float3(inst.position) + float3(0.0, 0.0, 0.5 * e.z * inst.scale);
    return floraImpostorFacing(u, float2(v.uv), centre, e.w * inst.scale, float2(e.x, 0.5 * e.z) * inst.scale, inst, variant);
}

// Coverage of the blended views, and their colour and normal-map texels weighted by it.
struct FloraImpostorSample {
    float alpha;
    float3 albedo;
    float3 normal;          // world
    float ao;
    float leaf;
};

float floraImpostorAlpha(FloraImpostorOut in, texture2d_array<float> albedo) {
    constexpr sampler s(filter::linear, mip_filter::linear, address::clamp_to_zero);
    float a = in.weights.x * albedo.sample(s, in.uv0, uint(in.layer0)).a;
    if (in.weights.y > 0.0) a += in.weights.y * albedo.sample(s, in.uv1, uint(in.layer1)).a;
    if (in.weights.z > 0.0) a += in.weights.z * albedo.sample(s, in.uv2, uint(in.layer2)).a;
    return a;
}

bool floraImpostorVisible(FloraImpostorOut in, texture2d_array<float> albedo) {
    // Sampled before the dither's branch, as in floraVisible (the weights are flat).
    float a = floraImpostorAlpha(in, albedo);
    float noise = fract(52.9829189 * fract(dot(in.position.xy, float2(0.06711056, 0.00583715))));
    if (in.fade > 0.0 && noise >= in.fade) return false;
    if (in.fade < 0.0 && noise < -in.fade) return false;
    return a >= \(FloraTextures.alphaCutoff);
}

fragment uint4 floraImpostorSurface(FloraImpostorOut in [[stage_in]], texture2d_array<float> albedo [[texture(10)]]) {
    if (!floraImpostorVisible(in, albedo)) discard_fragment();
    float3 p = in.world;
    return uint4(as_type<uint>(p.x), as_type<uint>(p.y), as_type<uint>(p.z),
                 pack_float_to_snorm2x16(octEncode(in.facing)) | kTreeSurface | kImpostorSurface);
}

// A caster for the far shadow cascade: the view nearest the sun on a card square to it
// through the middle of the crown, so the crown's shadow is its silhouette from the sun.
vertex FloraImpostorOut floraImpostorCasterVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                                  constant Uniforms &u [[buffer(1)]],
                                                  const device FloraVertex *vertices [[buffer(2)]],
                                                  const device FloraInstance *instances [[buffer(3)]],
                                                  constant FloraImpostor *impostors [[buffer(4)]],
                                                  constant uint &capacity [[buffer(5)]]) {
    FloraVertex v = vertices[vid];
    FloraInstance inst = instances[iid];
    int variant = (int(iid / capacity) / kFloraLods) % kFloraPlantVariants;  // baseInstance = bucket × capacity
    float4 e = impostors[variant].extent;
    float3 centre = float3(inst.position) + float3(0.0, 0.0, 0.5 * e.z * inst.scale);
    FloraImpostorOut o = floraImpostorCard(u, float2(v.uv), centre, e.w * inst.scale, float2(e.x, 0.5 * e.z) * inst.scale, normalize(u.sunDirection),
                                           0.0, 0.0, inst.rotation, variant);
    // One view: the nearest.
    float3 w = o.weights;
    if (w.y > w.x && w.y >= w.z) { o.layer0 = o.layer1; o.uv0 = o.uv1; }
    else if (w.z > w.x) { o.layer0 = o.layer2; o.uv0 = o.uv2; }
    o.weights = float3(1.0, 0.0, 0.0);
    o.tint = inst.tint;
    o.fade = inst.fade;
    return o;
}

fragment void floraImpostorDepth(FloraImpostorOut in [[stage_in]], texture2d_array<float> albedo [[texture(10)]]) {
    if (!floraImpostorVisible(in, albedo)) discard_fragment();
}

fragment void floraImpostorCasterDepth(FloraImpostorOut in [[stage_in]], constant float2 &dither [[buffer(0)]],
                                       texture2d_array<float> albedo [[texture(10)]]) {
    in.position.xy += dither;
    if (!floraImpostorVisible(in, albedo)) discard_fragment();
}

// One blended view's texels: colour and coverage, its normal out of the view's frame into
// the world, AO, leaf.
void floraImpostorAccumulate(thread FloraImpostorSample &acc, float weight, float2 uv, int layer, float2 rotation,
                             texture2d_array<float> albedoMap, texture2d_array<float> normalMap) {
    if (weight <= 0.0) return;
    constexpr sampler s(filter::linear, mip_filter::linear, address::clamp_to_zero);
    float4 c = albedoMap.sample(s, uv, uint(layer));
    float4 packed = normalMap.sample(s, uv, uint(layer));
    float3 nv = octDecode(packed.xy * 2.0 - 1.0);
    float3 d = floraImpostorDirection(layer % kFloraImpostorViews), r, up;
    floraImpostorBasis(d, r, up);
    float3 n = floraFromPlant(r * nv.x + up * nv.y + d * nv.z, rotation);
    float w = weight * c.a;
    acc.alpha += w;
    acc.albedo += w * c.rgb;
    acc.normal += w * n;
    acc.ao += w * packed.b;
    acc.leaf += w * packed.a;
}

// Lit like the meshes, with the blended views' normals.
[[early_fragment_tests]]
fragment float4 floraImpostorFragment(FloraImpostorOut in [[stage_in]], constant Uniforms &u [[buffer(1)]],
                                      texture2d<float> skyView [[texture(0)]],
                                      texture2d<float> clouds [[texture(2)]],
                                      texture2d<float> cloudDistance [[texture(3)]],
                                      texture2d<float> cloudShadows [[texture(4)]],
                                      texture2d<float, access::read> tracedSun [[texture(5), function_constant(kRayTraced)]],
                                      texture2d<float> skyVisibility [[texture(8)]],
                                      texture2d_array<float, access::read> horizons [[texture(9)]],
                                      texture2d_array<float> albedoMap [[texture(10)]],
                                      texture2d_array<float> normalMap [[texture(11)]],
                              texture2d<half, access::read> lampLit [[texture(21), function_constant(kRayTraced)]],
                                const device LampData *lampData [[buffer(28), function_constant(kRayTraced)]],
                                const device uint *lampTiles [[buffer(29), function_constant(kRayTraced)]]) {
    // Weighted by coverage too, so a view that is clear at this point lends it no colour.
    FloraImpostorSample acc = {0.0, float3(0.0), float3(0.0), 0.0, 0.0};
    floraImpostorAccumulate(acc, in.weights.x, in.uv0, in.layer0, in.rotation, albedoMap, normalMap);
    floraImpostorAccumulate(acc, in.weights.y, in.uv1, in.layer1, in.rotation, albedoMap, normalMap);
    floraImpostorAccumulate(acc, in.weights.z, in.uv2, in.layer2, in.rotation, albedoMap, normalMap);
    // Far off, a neighbour's card can match this one's depth: its clear texels must not
    // shade there (they came out black). Well under the prepass's cutoff, so rounding never
    // leaves a texel that passed there unshaded.
    if (acc.alpha < 0.5 * \(FloraTextures.alphaCutoff)) discard_fragment();
    float inv = 1.0 / max(acc.alpha, 1e-4);
    float3 albedo = acc.albedo * inv * in.tint;
    float3 n = length_squared(acc.normal) > 1e-8 ? normalize(acc.normal) : in.facing;
    float ao = acc.ao * inv;
    bool leaf = acc.leaf * inv > 0.5;
    float3 l = normalize(u.sunDirection);
    float nDotL = leaf ? saturate((dot(n, l) + 0.6) / 1.6) : saturate(dot(n, l));
    float cloudSun = cloudSunlight(u, cloudShadows, in.world);
    float sunVisibility = 0.0;
    if (l.z > -0.01 && cloudSun > 0.01) {
        if (kRayTraced) {
            sunVisibility = tracedSunAt(tracedSun, uint2(in.position.xy));
        } else {
            int side = int(horizons.get_width());
            uint2 cell = uint2(clamp(int2(in.world.xy / u.cloudLayer.w * float(side)), int2(0), int2(side - 1)));
            float2 bounds;
            float margin = horizonMargin(horizons.read(cell, 0) * M_PI_2_F, horizons.read(cell, 1) * M_PI_2_F,
                                         horizons.read(cell, 2) * M_PI_2_F, horizons.read(cell, 3) * M_PI_2_F, l, bounds);
            sunVisibility = smoothstep(0.0, 1.0, saturate((margin + 0.01) / 0.02));
        }
    }
    sunVisibility *= cloudSun;
    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    float sky = saturate(skyVisibility.sample(linear, in.world.xy / u.cloudLayer.w, level(0)).r);
    float3 color = litSurface(u, albedo, n, nDotL, sunVisibility, sky, ao, cloudSun);
    if (kRayTraced) {
        LampsSeen lamps = lampsSeen(u, lampLit, lampData, lampTiles, in.position.xy, in.world, n, leaf);
        color += lampAlbedo(u, albedo) * (lampsOn(u, lamps, in.world, n, n, leaf, 1.0) * ao);
    }
    if (leaf) {
        float back = saturate(dot(normalize(in.world - u.cameraPosition), l));
        color += albedo * u.sunRadiance * (0.25 * sunVisibility * back * back * ao);
    }
    return finishSurface(u, skyView, clouds, cloudDistance, color, in.world, in.position.xy);
}

// ---- Stand patches (docs/flora.md §11) ----
// Beyond the single trees, out to a few kilometres, each forested 12 m cell is one
// camera-facing card showing a patch of its community's stand, baked from LOD0 trees in
// the impostors' eight views (FloraRenderer.bakePatches). They give ridgelines and pali
// edges their broken silhouette. Same view selection, LOD fades and occlusion as the trees.


// A patch tree for the bake: floraVertex's placement without the wind, about the patch
// centre, seen as floraBakeView sees a plant. Instance: tree × views + view. frame: sphere
// radius, centre height, views.
vertex FloraBakeOut floraPatchBakeVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                         const device FloraVertex *vertices [[buffer(2)]],
                                         const device FloraInstance *instances [[buffer(3)]],
                                         constant float4 &frame [[buffer(4)]]) {
    FloraVertex v = vertices[vid];
    uint views = uint(frame.z);
    FloraInstance inst = instances[iid / views];
    float3 p = float3(v.position) * inst.scale;
    float2 r = inst.rotation;
    p.xy = float2(r.x * p.x - r.y * p.y, r.y * p.x + r.x * p.y);
    float3 n = float3(v.normal);
    n.xy = float2(r.x * n.x - r.y * n.y, r.y * n.x + r.x * n.y);
    p += float3(inst.position);
    return floraBakeView(p, n, (p.z - inst.position[2]) / max(inst.height, 0.1), v, frame.x, frame.y, int(iid % views));
}

// A coarser level's patch, baked from the level below's cards (FloraRenderer.bakeMerged):
// each child card square to the bake view, showing the child's own view from there (turned
// a whole number of quarter turns, so that is one of the baked views exactly). Instance:
// child × views + view.
struct FloraPatchChild {
    float4 place;           // x, y (m, about the patch centre), scale, quarter turns
    float4 card;            // card centre height, sphere radius (m, at scale 1), tint, unused
};

struct FloraMergeOut {
    float4 position [[position]];
    float2 uv;
    float tint [[flat]];
    int layer [[flat]];             // the child's view
    float4 basis [[flat]];          // the child view's right and up in this view's right/up
    uint target [[render_target_array_index]];
};

vertex FloraMergeOut floraPatchMergeVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                           const device FloraPatchChild *children [[buffer(3)]],
                                           constant float4 &frame [[buffer(4)]]) {
    uint views = uint(frame.z);
    FloraPatchChild c = children[iid / views];
    int view = int(iid % views);
    float3 d = floraImpostorDirection(view), r, up;
    floraImpostorBasis(d, r, up);
    float turn = c.place.w * M_PI_2_F;
    float2 rotation = float2(cos(turn), sin(turn));
    // The child's view along d, in its own frame: a quarter turn maps the grid onto itself.
    float2 g = (floraHemiOct(floraToPlant(d, rotation)) * 0.5 + 0.5) * float(kFloraImpostorGrid - 1);
    int2 k = clamp(int2(round(g)), int2(0), int2(kFloraImpostorGrid - 1));
    int layer = k.x + kFloraImpostorGrid * k.y;
    float3 cd = floraImpostorDirection(layer), cr, cu;
    floraImpostorBasis(cd, cr, cu);
    cr = floraFromPlant(cr, rotation);
    cu = floraFromPlant(cu, rotation);
    // Two triangles: corners 0 1 2, 2 1 3.
    uint corners[6] = {0u, 1u, 2u, 2u, 1u, 3u};
    uint q = corners[vid % 6u];
    float2 corner = float2(float(q & 1u), float(q >> 1)) * 2.0 - 1.0;
    float radius = c.card.y * c.place.z;
    float3 centre = float3(c.place.xy, c.card.x * c.place.z);
    float3 o = centre + radius * (corner.x * cr + corner.y * cu) - float3(0.0, 0.0, frame.y);
    FloraMergeOut out;
    out.position = float4(dot(o, r) / frame.x, dot(o, up) / frame.x, 0.5 - 0.5 * dot(o, d) / frame.x, 1.0);
    out.uv = float2(0.5 + 0.5 * corner.x, 0.5 - 0.5 * corner.y);
    out.tint = c.card.z;
    out.layer = layer;
    out.basis = float4(dot(cr, r), dot(cr, up), dot(cu, r), dot(cu, up));
    out.target = uint(view);
    return out;
}

fragment FloraBakeTargets floraPatchMergeFragment(FloraMergeOut in [[stage_in]],
                                                  texture2d_array<float> albedo [[texture(6)]],
                                                  texture2d_array<float> normal [[texture(7)]]) {
    constexpr sampler s(filter::linear, mip_filter::linear, address::clamp_to_zero);
    float4 c = albedo.sample(s, in.uv, uint(in.layer));
    if (c.a < 0.5) discard_fragment();
    // Clamped, not zeroed: past the image's edge a normal of zero means nothing.
    constexpr sampler edge(filter::linear, mip_filter::linear, address::clamp_to_edge);
    float4 packed = normal.sample(edge, in.uv, uint(in.layer));
    float3 n = octDecode(packed.xy * 2.0 - 1.0);
    // The child view's right and up are this view's but for a turn about the view axis
    // (straight down, where right is fixed): the normal turns with them.
    float2 xy = n.x * in.basis.xy + n.y * in.basis.zw;
    FloraBakeTargets o;
    o.albedo = float4(c.rgb * in.tint, 1.0);
    o.normal = float4(octEncode(normalize(float3(xy, n.z))) * 0.5 + 0.5, packed.b, packed.a > 0.5 ? 1.0 : 0.0);
    return o;
}

// Where the patch scatter looks, laid out as FloraRenderer.scatterPatches writes it.
struct FloraPatchParams {
    float4 grid;            // first cell (xy), cells per side, unused
    float4 range;           // nearest, farthest distance (m), bucket capacity, cell size (m)
    float4 level;           // level, 1 if the first, 1 if the last, unused
};

// Where a level's cell hands over to the next level's (FloraRenderer.patchLevels): as a
// share of the band at the end of the range, the same for the cell and for each of the
// level below's cells inside it, so a block of cells and the card that stands in for them
// swap at once, at a distance that varies from block to block.
float floraPatchHandover(int2 cell, int level, uint seed) {
    return floraRandom(floraHash(cell, 61u + uint(level), seed), 0);
}

kernel void floraPatches(constant Uniforms &u [[buffer(0)]],
                         constant FloraParams &f [[buffer(1)]],
                         constant TerrainParams &t [[buffer(2)]],
                         constant DetailParams &d [[buffer(3)]],
                         const device int *pages [[buffer(4)]],
                         device atomic_uint *counts [[buffer(5)]],
                         device FloraInstance *instances [[buffer(6)]],
                         constant FloraPatchParams &pp [[buffer(7)]],
                         constant FloraImpostor *patches [[buffer(8)]],
                         device atomic_uint *lodKeys [[buffer(10)]],
                         device uint *lodValues [[buffer(11)]],
                         constant FloraHzb &hzbInfo [[buffer(12)]],
                         const device uchar *structures [[buffer(20)]],
                         texture2d_array<ushort, access::read> tiles [[texture(0)]],
                         texture2d_array<float, access::read> detail [[texture(1)]],
                         texture2d<float> biome0 [[texture(2)]],
                         texture2d<float> biome1 [[texture(3)]],
                         texture2d<float> biome2 [[texture(4)]],
                         texture2d<float> rockMap [[texture(7)]],
                         texture2d<float> hzb [[texture(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    int side = int(pp.grid.z);
    if (int(gid.x) >= side || int(gid.y) >= side) return;
    int2 cell = int2(pp.grid.xy) + int2(gid);
    int tier = int(pp.level.x);
    bool first = pp.level.y > 0.0, last = pp.level.z > 0.0;
    float size = pp.range.w;
    uint seed = uint(f.counts.w);
    uint h = floraHash(cell, 7u + 16u * uint(tier), seed);
    // Well off the grid's centres, so neighbouring cards (one stand each) never line up in rows.
    float2 xy = (float2(cell) + 0.5 + 0.8 * (float2(floraRandom(h, 0), floraRandom(h, 1)) - 0.5)) * size;
    float2 rel = xy - u.cameraPosition.xy;
    float nearest = pp.range.x, farthest = pp.range.y;
    // Where this level hands over: past the last, to the canopy shading, cell by cell
    // somewhere in the last quarter of the range (terrainFragment's farShare takes over at
    // the same rate); between levels, block by block (floraPatchHandover), by the distance
    // of the coarser cell's centre.
    int2 parent = int2(floor(float2(cell) / float(\(FloraRenderer.patchMerge))));
    float2 eye = u.cameraPosition.xy;
    float outer = last ? 1.0 - 0.25 * floraRandom(h, 7) : 1.0 - 0.25 * floraPatchHandover(parent, tier + 1, seed);
    float outerAt = last ? 0.0 : distance((float2(parent) + 0.5) * size * float(\(FloraRenderer.patchMerge)), eye);
    float inner = first ? 1.0 : 1.0 - 0.25 * floraPatchHandover(cell, tier, seed);
    float innerAt = first ? 0.0 : distance((float2(cell) + 0.5) * size, eye);
    farthest *= outer;
    nearest *= inner;
    if (!first && innerAt < nearest * (1.0 - 2.0 * kLodHysteresis)) return;
    // Out of view whatever the ground's height: skipped before any lookup. A column from the
    // sea to the highest ground, as wide as the largest card a cell this size holds.
    {
        float reach = 1.5 * size + 30.0;
        float3 low = float3(xy, f.lods.z) - u.cameraPosition, high = float3(xy, u.maxHeight + 40.0) - u.cameraPosition;
        for (int i = 0; i < 6; i++) {
            float4 plane = f.planes[i];
            if (max(dot(plane.xyz, low), dot(plane.xyz, high)) + plane.w < -reach) return;
        }
    }
    // Only the outer edge is cut here, horizontally: the inner edge goes by 3D distance
    // below, as the single trees' end does. Cutting it horizontally too left a ring with
    // neither trees nor patches under a camera high above the ground.
    if (dot(rel, rel) > pow(farthest * (1.0 + 2.0 * kLodHysteresis), 2.0)) return;
    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    float2 uv = xy / f.lods.w;
    int community = floraPickCommunity(biome0.sample(linear, uv, level(0)), biome1.sample(linear, uv, level(0)),
                                       biome2.sample(linear, uv, level(0)), floraRandom(h, 2));
    if (community < 0) return;
    float4 e = patches[community].extent;
    if (e.z <= 0.0) return;  // nothing grows there tall enough
    // Open stands leave cells empty, by the cover of what the patch shows.
    if (floraRandom(h, 3) >= 1.3 * e.y) return;
    // A card stands clear of ground where only grass may grow by its whole half-width.
    if (structureClearance(structures, xy) < 1.15 * e.x) return;
    float2 gradient;
    float ground = floraGround(t, d, detail, pages, tiles, xy, length(rel), gradient);
    // Walls steeper than 40° are the canopy shading's: a card there stands off the slope.
    float slope;
    if (!floraGroundTakes(t, pages, tiles, xy, f.lods.z, 0.84, slope)) return;

    FloraInstance inst;
    float scale = 0.85 + 0.3 * floraRandom(h, 4);
    inst.position = packed_float3(xy.x, xy.y, ground);
    inst.scale = scale;
    float yaw = floraRandom(h, 5) * 6.2831853;
    inst.rotation = float2(cos(yaw), sin(yaw));
    inst.lean = gradient;  // the card follows the slope across it (floraPatchVertex)
    inst.tint = 0.9 + 0.2 * floraRandom(h, 6);
    inst.phase = 0.0;
    inst.height = e.z * scale;
    float3 centre = float3(xy, ground + 0.5 * inst.height) - u.cameraPosition;
    float radius = length(float2(e.x, 0.5 * e.z)) * scale;
    for (int i = 0; i < 6; i++) {
        if (dot(f.planes[i].xyz, centre) + f.planes[i].w < -radius) return;
    }
    if (floraOccluded(hzbInfo, hzb, centre + u.cameraPosition, radius)) return;
    if (!floraRockTakes(t, pages, tiles, rockMap, xy, slope, floraRandom(h, 13), true)) return;
    // Seen, a coarser card spans more ground: none where any of it is sea, nor where much
    // of it is wall (the pali keep their mat). It follows a plane through the ground across
    // it, tilting along the screen (floraPatchVertex); what it cannot follow it is not drawn
    // over, leaving it to the canopy shading: a crest or a hollow (ground off that plane by
    // more than a quarter of its trees' height), or a slope toward or away from the eye. On
    // those one card's level stand read as a shelf on the skyline, and a slope as terraces.
    if (tier > 0) {
        int steep = 0;
        float z[4];
        for (int k = 0; k < 4; k++) {
            float2 o = 0.35 * size * float2(k & 1 ? 1.0 : -1.0, k & 2 ? 1.0 : -1.0);
            float2 g;
            z[k] = floraGround(t, d, detail, pages, tiles, xy + o, length(rel + o), g);
            if (z[k] < f.lods.z + 0.5) return;
            steep += length(g) > 0.84 ? 1 : 0;
        }
        if (steep >= 2) return;
        float span = 0.7 * size;
        float2 tilt = float2(z[1] + z[3] - z[0] - z[2], z[2] + z[3] - z[0] - z[1]) / (2.0 * span);
        float mean = 0.25 * (z[0] + z[1] + z[2] + z[3]);
        float twist = 0.25 * abs(z[0] + z[3] - z[1] - z[2]);
        float allowed = 0.25 * inst.height;
        float facing = abs(dot(tilt, normalize(rel))) * 0.5 * size;
        if (facing > allowed || abs(ground - mean) > allowed || twist > allowed) return;
        inst.lean = tilt;
        inst.position = packed_float3(xy.x, xy.y, min(ground, mean));
    }

    // In range or not, faded in time as the trees' LODs are (state 0 drawn, 3 not).
    float dist = length(centre);
    uint frame = uint(f.lods2.z) & 0xffffu;
    uint key = (floraLodKey(cell, true) ^ uint(tier) * 0x632be5abu) * 0x9e3779b1u | 1u;
    int slot = floraLodSlot(lodKeys, lodValues, key, frame);
    uint state = slot >= 0 ? lodValues[slot] : 0u;
    bool seen = slot >= 0 && ((frame - (state >> 16)) & 0xffffu) <= 2u && (state >> 16) != 0u;
    uint current = state & 3u, from = (state >> 2) & 3u, progress = (state >> 4) & 0xfffu;
    uint target;
    if (seen) {
        float slack = current == 0u ? kLodHysteresis : -kLodHysteresis;
        target = (first ? dist : innerAt) > nearest * (1.0 - slack) && (last ? dist : outerAt) < farthest * (1.0 + slack) ? 0u : 3u;
    } else {
        target = (first ? dist : innerAt) > nearest && (last ? dist : outerAt) < farthest ? 0u : 3u;
        current = target;
        from = target;
        progress = kLodProgressMax;
    }
    if (target != current) {
        from = current;
        current = target;
        progress = 0u;
    } else {
        progress = min(progress + uint(f.lods2.y), kLodProgressMax);
    }
    if (slot >= 0) lodValues[slot] = current | (from << 2) | (progress << 4) | (max(frame, 1u) << 16);
    float p = float(progress) / float(kLodProgressMax);
    bool fading = progress < kLodProgressMax && from != current;
    uint capacity = uint(pp.range.z);
    if (current == 0u) {
        inst.fade = fading ? max(p, 1e-3) : 0.0;
        floraAppend(counts, instances, capacity, community, inst);
    } else if (fading && from == 0u) {
        inst.fade = -max(p, 1e-3);
        floraAppend(counts, instances, capacity, community, inst);
    }
}

// One thread per community: its patch count into the indirect arguments (the impostor quad).
kernel void floraPatchArguments(const device uint *counts [[buffer(5)]],
                                constant FloraMesh &quad [[buffer(8)]],
                                device FloraDrawArguments *args [[buffer(9)]],
                                constant FloraPatchParams &pp [[buffer(7)]],
                                uint bucket [[thread_position_in_grid]]) {
    if (bucket >= \(Communities.table.count)u) return;
    uint capacity = uint(pp.range.z);
    args[bucket].indexCount = quad.indexCount;
    args[bucket].instanceCount = min(counts[bucket], capacity);
    args[bucket].indexStart = quad.indexStart;
    args[bucket].baseVertex = quad.baseVertex;
    args[bucket].baseInstance = bucket * capacity;
}

// A patch's card: as floraImpostorVertex, its layers the community's views.
vertex FloraImpostorOut floraPatchVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                         constant Uniforms &u [[buffer(1)]],
                                         const device FloraVertex *vertices [[buffer(2)]],
                                         const device FloraInstance *instances [[buffer(3)]],
                                         constant FloraImpostor *patches [[buffer(4)]],
                                         constant uint &capacity [[buffer(5)]]) {
    FloraVertex v = vertices[vid];
    FloraInstance inst = instances[iid];
    int community = int(iid / capacity);
    float4 e = patches[community].extent;
    float3 centre = float3(inst.position) + float3(0.0, 0.0, \(FloraRenderer.patchCentre) * max(e.z, 1.0) * inst.scale);
    FloraImpostorOut o = floraImpostorFacing(u, float2(v.uv), centre, e.w * inst.scale,
                                             float2(e.x, 0.5 * (1.0 + \(FloraRenderer.patchFoot)) * max(e.z, 1.0)) * inst.scale,
                                             inst, community);
    // A coarser card follows the ground's tilt across it (floraPatches): each column of its
    // trees stands where the ground beneath it does.
    if (any(inst.lean != 0.0)) {
        o.world.z += dot(inst.lean, o.world.xy - float2(inst.position.xy));
        o.position = u.viewProjection * float4(o.world - u.cameraPosition, 1.0);
    }
    return o;
}

"""