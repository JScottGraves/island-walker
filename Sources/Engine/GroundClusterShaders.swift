import Flora

/// Metal for the blade clusters (GroundCoverRenderer; GroundCover.Clusters): spliced after
/// the blades' shaders, whose helpers (coverFarLayer, coverBladeVertex, coverShade) it uses.
let groundClusterShaderSource: String = {
    let kinds = GroundCover.Clusters.Kind.allCases
    let heights = kinds.map { String(format: "%.4f", GroundCover.Clusters.cardHeight($0)) }
    return """
// ---- Blade clusters (GroundCoverRenderer) ----

constant int kClusterKinds = \(kinds.count);
constant float kClusterSize = \(String(format: "%.4f", GroundCover.Clusters.size));
constant float kClusterTile = \(String(format: "%.4f", GroundCover.Clusters.tileSize));
constant int kClusterGrid = \(GroundCover.Clusters.tileGrid);
// The height each kind's upright cards stand to at a height factor of 1 (m).
constant float kClusterCardHeight[\(kinds.count)] = { \(heights.joined(separator: ", ")) };

// One generated cluster in its tile's slot.
struct ClusterSeed {
    float4 a;               // x, y, size factor, yaw (radians)
    float4 b;               // kind, height factor, rank (thinning keeps the lowest), random
};

// A cluster drawn this frame.
struct CoverCluster {
    float4 root;            // world position on the ground, height (m)
    float4 shape;           // size (m), yaw cos, sin, kind
    float4 ground;          // ground normal xyz, random
};

struct ClusterParams {
    float4 frustum[6];      // camera-relative planes (unjittered)
    float4 range;           // grow-in start, full (m), thinning start, end (m)
    float4 counts;          // slots per side, slot capacity, draw capacity, generate count
    float4 extra;           // camera's height above the ground (m), density scale, unused, unused
};

kernel void clusterClear(const device uint *generate [[buffer(1)]],
                         device atomic_uint *slotCounts [[buffer(2)]],
                         constant ClusterParams &cp [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= uint(cp.counts.w)) return;
    atomic_store_explicit(&slotCounts[generate[i]], 0u, memory_order_relaxed);
}

// One candidate per 2 m cell of each tile entering the ring: a cluster, or none, by how much
// of the ground the grass there hides (coverFarLayer: structures, communities, slope, shade,
// swash and patches, as the blades grow), of the kind seen most.
kernel void clusterGenerate(const device uint *generate [[buffer(1)]],
                            device atomic_uint *slotCounts [[buffer(2)]],
                            constant ClusterParams &cp [[buffer(3)]],
                            const device int4 *slotTiles [[buffer(4)]],
                            device ClusterSeed *seeds [[buffer(5)]],
                            constant TerrainParams &t [[buffer(6)]],
                            const device int *pages [[buffer(7)]],
                            constant FloraParams &f [[buffer(8)]],
                            texture2d_array<ushort, access::read> tiles [[texture(0)]],
                            texture2d<float> w0 [[texture(1)]],
                            texture2d<float> w1 [[texture(2)]],
                            texture2d<float> w2 [[texture(3)]],
                            texture2d<float> canopyCover [[texture(4)]],
                            texture2d<float> rockMap [[texture(10)]],
                            const device uchar *structures [[buffer(20)]],
                            uint3 gid [[thread_position_in_grid]]) {
    if (gid.z >= uint(cp.counts.w) || gid.x >= uint(kClusterGrid) || gid.y >= uint(kClusterGrid)) return;
    uint slot = generate[gid.z];
    int2 tile = slotTiles[slot].xy;
    int2 cell = tile * kClusterGrid + int2(gid.xy);
    float step = kClusterTile / float(kClusterGrid);
    uint h = floraHash(cell, 21u, uint(f.counts.w));
    float2 p = (float2(cell) + float2(floraRandom(h, 0), floraRandom(h, 1))) * step;
    StructureSample built = structureAt(structures, p);
    if (built.plants == kPlantsNone) return;
    // Bare rock and the crest band (RockCover) as the blades have them (coverGenerate).
    float crest = 0.0;
    if (built.structure < 0) {
        float2 rock = groundRock(t, pages, tiles, rockMap, baseSurface(t, pages, tiles, p), p);
        if (floraRandom(h, 8) < grassCleared(rock.x)) return;
        crest = rock.y;
    }
    float lawn = structureMownShare(built, p);
    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    float2 uv = p / t.domainSize;
    float e = t.cellMetres;
    float2 grad = float2(levelHeight(t, pages, tiles, 0, p + float2(e, 0.0)) - levelHeight(t, pages, tiles, 0, p - float2(e, 0.0)),
                         levelHeight(t, pages, tiles, 0, p + float2(0.0, e)) - levelHeight(t, pages, tiles, 0, p - float2(0.0, e))) / (2.0 * e);
    float shade = canopyCover.sample(linear, uv, level(0)).r;
    float grassUpkeep;
    float grass = structureGrassShare(structures, p, grassUpkeep);
    float aboveSea = levelHeight(t, pages, tiles, 0, p) - f.lods.z;
    // Seen from a little way up (cos 0.3): the patches still show, and a cluster stands for
    // its share of grass.
    float4 a = w0.sample(linear, uv, level(0)), b = w1.sample(linear, uv, level(0)), cw = w2.sample(linear, uv, level(0));
    // The crest band's ʻuki in place of the forest's cover, unless it is dry.
    coverCrestWeights(a, b, cw, crest * (1.0 - a.w));
    CoverLayer c = coverFarLayer(p, a, b, cw,
                                 lawn, built.structure >= 0 ? built.upkeep : grassUpkeep, grass, length(grad), shade, aboveSea, 0.3, 0.0);
    if (floraRandom(h, 2) >= saturate(1.6 * c.cover) * cp.extra.y) return;
    uint index = atomic_fetch_add_explicit(&slotCounts[slot], 1u, memory_order_relaxed);
    if (index >= uint(cp.counts.y)) return;
    ClusterSeed s;
    s.a = float4(p, 0.85 + 0.3 * floraRandom(h, 3), 6.2831853 * floraRandom(h, 4));
    s.b = float4(float(c.kind), 0.85 + 0.3 * floraRandom(h, 5), floraRandom(h, 6), floraRandom(h, 7));
    seeds[slot * uint(cp.counts.y) + index] = s;
}

// How much of the clusters a distance d keeps (cp.range): growing in where the blades thin
// out (their keep's complement, coverCull), thinning out towards the end.
float clusterKeep(float4 range, float d) {
    return smoothstep(range.x, range.y, d) * (1.0 - smoothstep(range.z, range.w * 0.94, d));
}

// Every frame, every kept cluster: within range (by rank, growing in and out as the blades
// do), in view and not hidden, on the ground the terrain draws there.
kernel void clusterCull(constant Uniforms &u [[buffer(0)]],
                        const device uint *slotCounts [[buffer(2)]],
                        constant ClusterParams &cp [[buffer(3)]],
                        const device ClusterSeed *seeds [[buffer(5)]],
                        constant TerrainParams &t [[buffer(6)]],
                        const device int *pages [[buffer(7)]],
                        constant DetailParams &d [[buffer(10)]],
                        device atomic_uint *drawCount [[buffer(11)]],
                        device CoverCluster *clusters [[buffer(12)]],
                        constant FloraHzb &hzbInfo [[buffer(13)]],
                        texture2d_array<ushort, access::read> tiles [[texture(0)]],
                        texture2d_array<float, access::read> detail [[texture(8)]],
                        texture2d<float> hzb [[texture(9)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint slot = gid.y;
    uint capacity = uint(cp.counts.y);
    if (gid.x >= min(slotCounts[slot], capacity)) return;
    ClusterSeed s = seeds[slot * capacity + gid.x];
    float2 rel = s.a.xy - u.cameraPosition.xy;
    float horizontal = length(rel);
    if (horizontal > cp.range.w || horizontal < cp.range.x) return;
    float keep = clusterKeep(cp.range, horizontal) * (1.0 - smoothstep(6.0, 25.0, cp.extra.x));
    float threshold = keep * (1.0 + kCoverGrowBand);
    float rank = s.b.z;
    if (rank >= threshold) return;
    float grow = max(smoothstep(0.0, 1.0, (threshold - rank) / kCoverGrowBand), 0.01);
    int kind = clamp(int(s.b.x), 0, kClusterKinds - 1);
    float far = smoothstep(cp.range.z, cp.range.w, horizontal);
    // Thinned out far off, the clusters left spread a little wider and lower.
    float height = kClusterCardHeight[kind] * s.b.y * grow * mix(1.0, 0.75, far);
    float size = kClusterSize * s.a.z * mix(1.0, 1.25, far) * sqrt(grow);
    // The 10 m data, not a coarser level's: on a rounded hilltop those lie metres below the
    // ground drawn, and the blades close by, near the frustum's floor, fell out of view (a
    // bare ring round the walker). The same four reads either way.
    float rough = levelHeight(t, pages, tiles, 0, s.a.xy);
    float3 centre = float3(s.a.xy, rough + 0.5 * height) - u.cameraPosition;
    float radius = 0.75 * size + height;
    for (int i = 0; i < 6; i++) {
        if (dot(cp.frustum[i].xyz, centre) + cp.frustum[i].w < -radius - 2.0) return;
    }
    float2 gradient;
    float ground = floraGround(t, d, detail, pages, tiles, s.a.xy, length(float3(rel, u.cameraPosition.z - rough)), gradient);
    float3 root = float3(s.a.xy, ground);
    if (floraOccluded(hzbInfo, hzb, root + float3(0.0, 0.0, 0.5 * height), radius)) return;
    uint index = atomic_fetch_add_explicit(drawCount, 1u, memory_order_relaxed);
    if (index >= uint(cp.counts.z)) return;
    CoverCluster c;
    c.root = float4(root, height);
    c.shape = float4(size, cos(s.a.w), sin(s.a.w), float(kind));
    c.ground = float4(normalize(float3(-gradient, 1.0)), s.b.w);
    clusters[index] = c;
}

kernel void clusterArguments(const device uint *drawCount [[buffer(11)]],
                             device CoverDrawArguments *args [[buffer(14)]],
                             constant ClusterParams &cp [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    if (i > 0u) return;
    // Three upright cards and one lying flat, two triangles each.
    args[0].vertexCount = 24u;
    args[0].instanceCount = min(drawCount[0], uint(cp.counts.z));
    args[0].vertexStart = 0u;
    args[0].baseInstance = 0u;
}

struct ClusterOut {
    float4 position [[position, invariant]];
    float3 world;
    float2 uv;
    float3 card [[flat]];   // the card's normal (either way)
    float3 ground [[flat]];
    int layer [[flat]];     // atlas layer: kind × 2, + 1 for the flat card
};

// A cluster's cards: three upright ones crossing at 60° through its centre, each showing a
// third of its depth (GroundCover.Clusters.slab), standing on the ground's plane and swaying
// with the gusts at the top; and one lying over it a little below half its height, seen from
// above.
vertex ClusterOut clusterVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                constant Uniforms &u [[buffer(1)]],
                                const device CoverCluster *clusters [[buffer(2)]]) {
    CoverCluster c = clusters[iid];
    uint card = vid / 6u;
    const uint2 kCorner[6] = { uint2(0, 0), uint2(1, 0), uint2(0, 1), uint2(0, 1), uint2(1, 0), uint2(1, 1) };
    uint2 corner = kCorner[vid % 6u];
    float size = c.shape.x, height = c.root.w;
    int kind = int(c.shape.w);
    float3 n = c.ground.xyz;
    float2 yaw = c.shape.yz;
    ClusterOut o;
    float3 pos;
    if (card < 3u) {
        float a = float(card) * 1.0471976;
        float2 along = float2(yaw.x * cos(a) - yaw.y * sin(a), yaw.x * sin(a) + yaw.y * cos(a));
        float side = float(corner.x) * 2.0 - 1.0;
        float2 offset = along * (0.5 * size * side);
        float up = float(corner.y);
        pos = float3(c.root.xy + offset, c.root.z - (n.x * offset.x + n.y * offset.y) / max(n.z, 0.3) - 0.04 + up * height);
        if (up > 0.0) pos.xy += tradeWindGust(u.cloudWind, u.cloudLayer.z, c.root.xy) * (0.7 * height);
        // Mirrored on some clusters' cards, for variety.
        float flip = fract(c.ground.w * 7.0 + float(card) * 0.37) < 0.5 ? 1.0 : -1.0;
        o.uv = float2(0.5 + 0.5 * side * flip, 1.0 - up);
        o.card = float3(-along.y, along.x, 0.0);
        o.layer = kind * 2;
    } else {
        float2 q = float2(corner) * 2.0 - 1.0;
        // Seen edge-on it would show as a pale streak: shrink it away at grazing angles.
        float3 toEye = u.cameraPosition - c.root.xyz;
        float cosView = abs(dot(n, toEye)) * rsqrt(max(dot(toEye, toEye), 1e-6));
        float2 offset = (0.5 * size * smoothstep(0.15, 0.35, cosView))
                      * float2(yaw.x * q.x - yaw.y * q.y, yaw.y * q.x + yaw.x * q.y);
        pos = float3(c.root.xy + offset, c.root.z - (n.x * offset.x + n.y * offset.y) / max(n.z, 0.3) + 0.4 * height);
        o.uv = float2(0.5 + 0.5 * q.x, 0.5 - 0.5 * q.y);
        o.card = n;
        o.layer = kind * 2 + 1;
    }
    o.position = u.viewProjection * float4(pos - u.cameraPosition, 1.0);
    o.world = pos;
    o.ground = n;
    return o;
}

// The atlas's coverage, alpha-tested as the cards' coverage (its mips preserve it).
constant float kClusterCutoff = 0.5;
// A cluster's cards against the blades they're baked from (clusterFragment), measured on the
// strip at 16:00 in sun and 17:30 in shade: its sunlight, its skylight.
constant float kClusterSunlit = 0.58;
constant float kClusterSky = 1.5;

fragment uint4 clusterSurface(ClusterOut in [[stage_in]],
                              texture2d_array<float> atlas [[texture(22)]]) {
    constexpr sampler s(filter::linear, mip_filter::linear, address::clamp_to_edge);
    if (atlas.sample(s, in.uv, uint(in.layer)).a < kClusterCutoff) discard_fragment();
    float3 p = in.world;
    return uint4(as_type<uint>(p.x), as_type<uint>(p.y), as_type<uint>(p.z),
                 (pack_float_to_snorm2x16(octEncode(in.ground)) & ~kImpostorSurface) | kTreeSurface);
}

fragment void clusterDepth(ClusterOut in [[stage_in]], texture2d_array<float> atlas [[texture(22)]]) {
    constexpr sampler s(filter::linear, mip_filter::linear, address::clamp_to_edge);
    if (atlas.sample(s, in.uv, uint(in.layer)).a < kClusterCutoff) discard_fragment();
}

// Shading, equal depth against the prepass: the baked blades' colour and height up them
// (the data layer's red), lit as the blades are (coverShade).
[[early_fragment_tests]]
fragment float4 clusterFragment(ClusterOut in [[stage_in]], bool front [[front_facing]],
                                constant Uniforms &u [[buffer(1)]],
                                texture2d<float> skyView [[texture(0)]],
                                texture2d<float> clouds [[texture(2)]],
                                texture2d<float> cloudDistance [[texture(3)]],
                                texture2d<float> cloudShadows [[texture(4)]],
                                texture2d<float, access::read> tracedSun [[texture(5), function_constant(kRayTraced)]],
                                texture2d<float> skyVisibility [[texture(8)]],
                                texture2d_array<float, access::read> horizons [[texture(9)]],
                                texture2d<half, access::read> lampLit [[texture(21), function_constant(kRayTraced)]],
                                const device LampData *lampData [[buffer(28), function_constant(kRayTraced)]],
                                const device uint *lampTiles [[buffer(29), function_constant(kRayTraced)]],
                                texture2d_array<float> atlas [[texture(22)]],
                                texture2d_array<float> heights [[texture(23)]]) {
    constexpr sampler s(filter::linear, mip_filter::linear, address::clamp_to_edge);
    float3 albedo = atlas.sample(s, in.uv, uint(in.layer)).rgb;
    float t = saturate(heights.sample(s, in.uv, uint(in.layer)).r);
    float3 toEye = normalize(u.cameraPosition - in.world);
    float3 card = dot(in.card, toEye) < 0.0 ? -in.card : in.card;
    float3 n = normalize(mix(in.ground, card, 0.5 * smoothstep(0.0, 0.45, t)));
    // The baked blades don't shade each other from the sun as a clump's do, and the cards
    // face it more squarely than the blades' own sides (kClusterSunlit; the far layer's
    // kCoverFarSunlit the same way), while the sky lights them a little less (kClusterSky).
    albedo *= kClusterSky;
    float3 color = coverShade(u, albedo, n, t, in.world, in.position.xy, cloudShadows, tracedSun, skyVisibility, horizons, lampLit, lampData, lampTiles,
                              kClusterSunlit / kClusterSky);
    return finishSurface(u, skyView, clouds, cloudDistance, color, in.world, in.position.xy);
}

// The atlas bake: a kind's patch of tufts (GroundCover.Clusters.patch, as CoverBlades) drawn
// with the blades' own geometry, seen side-on or from above (an orthographic viewProjection
// from `camera`), at LOD1's shape (the camera is far), without wind.
vertex CoverOut coverBakeVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                const device CoverBlade *blades [[buffer(2)]],
                                constant float4x4 &viewProjection [[buffer(3)]],
                                constant float4 &camera [[buffer(4)]]) {
    CoverBlade b = blades[iid / kCoverLeaves0];
    return coverBladeVertex(b, vid, iid % kCoverLeaves0, 5u, camera.xyz, float2(0.0), viewProjection);
}

struct ClusterBakeTargets {
    float4 albedo [[color(0)]];     // rgb: albedo (sRGB target), a: coverage
    float4 height [[color(1)]];     // r: height up the blade (0 root … 1 tip)
};

fragment ClusterBakeTargets coverBakeFragment(CoverOut in [[stage_in]]) {
    float t = saturate(in.t);
    ClusterBakeTargets o;
    o.albedo = float4(coverAlbedo(in.species, t, in.tint, in.mown, in.dead), 1.0);
    o.height = float4(t, 0.0, 0.0, 1.0);
    return o;
}

"""
}()
