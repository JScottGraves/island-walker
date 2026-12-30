/// The lamps at night (Floodlights): `lampTiles` lists the lamps reaching each tile of the
/// screen, `lampSample` looks up the shadow maps of the plants and the ground (HeadlampShadows,
/// FloodlightShadows) and traces a few shadow rays per 2×2 block for a ratio of the light they and the
/// buildings let through, `lampDenoise` smooths it over neighbours and frames, and the shading
/// passes light with every lamp of their tile and their own final normals times that ratio
/// (TerrainShaders: lampsSeen, lampsOn). `lampGlow` draws a halo round each lamp in the moist air.
/// Spliced in after the terrain's shaders (Uniforms, SunSurface, the structure map).
let floodlightShaderSource = """
// ---- Floodlights (Floodlights.swift) ----
// A lamp's light is faded out past its reach (lampReach: 220 m for a floodlight).
// Shadow rays end u.lampClearance short of a lamp (Floodlights.clearance): clear of a
// floodlight's own head, a few centimetres short of a bulb.

// A bulb's radius (m) for its shade's soft shadow.
constant float kBulbRadius = 0.04;

// The light grid (TerrainShaders: kLampTile, kTileLamps): one 8 × 8 threadgroup per tile,
// each thread a pixel's surface (from the prepass, sky left out), lists the lamps that can
// light some surface of the tile: within reach and facing it (a little past its terminator,
// as lampWeight traces), the nearest (lowest index: the buffer is nearest first) when more do
// than the list holds. Surfaces seen through the cab's glass are in the prepass too, so lamps
// lighting the apron beyond count; a floor doesn't list the bulbs of the floor below, nor a
// room a bulb certainly can't reach (lampReaches). The list's first word is its count and a
// hash of its lamps, so tiles with the same lamps have the same word (lampDenoise).
kernel void lampTiles(constant Uniforms &u [[buffer(0)]],
                      const device LampData *lamps [[buffer(1)]],
                      device uint *tiles [[buffer(2)]],
                      const device float4 *volumes [[buffer(3)]],
                      const device uint *cells [[buffer(6)]],
                      texture2d<uint, access::read> surface [[texture(0)]],
                      depth2d<float, access::read> depth [[texture(1)]],
                      uint2 local [[thread_position_in_threadgroup]],
                      uint2 tile [[threadgroup_position_in_grid]],
                      uint2 tiles2 [[threadgroups_per_grid]],
                      uint t [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint lanes [[threads_per_simdgroup]]) {
    threadgroup atomic_uint hit[kLampWords];   // a bit per lamp
    uint2 size = uint2(surface.get_width(), surface.get_height());
    // An 8×8 group per tile, one pixel of each 2×2 block (the light falls off smoothly, so no lamp
    // reaches a tile only between them).
    uint2 g = tile * kLampTile + local * 2u;
    uint2 q = min(g, size - 1u);
    bool valid = all(g < size) && depth.read(q) < 1.0;
    SunSurface s = sunSurface(surface, depth, q);
    if (t < kLampWords) atomic_store_explicit(&hit[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n = min(uint(u.lampLight.w), kLampWords * 32u);
    // The box round this SIMD group's surfaces: a lamp out of reach of it is out of reach of
    // them all. The group shares out that test, so a crowd of lamps elsewhere costs little.
    float3 lo = simd_min(valid ? s.p : float3(1e30)), hi = simd_max(valid ? s.p : float3(-1e30));
    for (uint w = 0u; w * 32u < n; w++) {
        uint near = 0u;
        for (uint b = lane; b < 32u && w * 32u + b < n; b += lanes) {
            const device LampData &L = lamps[w * 32u + b];
            float3 away = max(max(lo - L.position.xyz, L.position.xyz - hi), 0.0);
            if (dot(away, away) < L.extra.y * L.extra.y) near |= 1u << b;
        }
        near = simd_or(near);
        if (near == 0u) continue;
        uint bits = 0u;
        if (valid) {
            for (uint left = near; left != 0u; left &= left - 1u) {
                uint b = ctz(left);
                LampData L = lamps[w * 32u + b];
                float3 l = L.position.xyz - s.p;
                float d = length(l);
                // A headlamp only within its beam and the faint ring round it.
                bool aimed = !lampIsHeadlamp(L) || dot(l, L.direction.xyz) < -0.25 * d;
                if (d < L.extra.y && aimed && (s.tree || dot(s.n, l) > -0.1 * d) && lampReaches(L, s.p, volumes, cells))
                    bits |= 1u << b;
            }
        }
        bits = simd_or(bits);
        if (lane == 0u && bits != 0u) atomic_fetch_or_explicit(&hit[w], bits, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
        device uint *list = tiles + (tile.y * tiles2.x + tile.x) * (kTileLamps + 1u);
        uint m = 0u;
        for (uint w = 0u; w < kLampWords && m < kTileLamps; w++) {
            uint bits = atomic_load_explicit(&hit[w], memory_order_relaxed);
            while (bits != 0u && m < kTileLamps) {
                uint b0 = ctz(bits);
                bits &= bits - 1u;
                list[1u + m++] = w * 32u + b0;
            }
        }
        uint hash = 2166136261u;   // FNV-1a
        for (uint k = 0u; k < m; k++) hash = (hash ^ list[1u + k]) * 16777619u;
        list[0] = m | (hash * (kTileLamps + 1u));
    }
}

// Which pixel of each 2×2 block lampSample traces this frame: all four in turn, while there is
// history to gather them (otherwise the first).
uint2 lampBlockPixel(constant Uniforms &u) {
    uint k = u.jitter.w > 0.5 ? uint(u.frame.z) % 4u : 0u;
    const uint2 order[4] = { uint2(0, 0), uint2(1, 1), uint2(1, 0), uint2(0, 1) };
    return order[k];
}

// A random number in [0, 1) for each g and salt (a PCG hash).
float lampHash(uint2 g, uint salt) {
    uint v = g.x * 1664525u + g.y * 1013904223u + salt * 374761393u;
    v = v * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    v = (v >> 22u) ^ v;
    return float(v & 0xffffffu) / 16777216.0;
}
// Random numbers for pixel g, low-discrepancy over frames: each 2×2 block starts at its own
// point and steps by the golden ratio (and R2's second for two), so the few frames the denoiser blends
// cover the range evenly rather than clumping as fresh white noise would. The sequence is the
// block's, not the pixel's: a block traces another of its pixels each frame, and a pixel's own
// sequence, seen every fourth frame, would step by four times those ratios, which hardly
// covers the range. For the one number the blocks start on interleaved gradient noise (Jimenez
// 2014), which spreads the nine blocks the denoiser averages evenly too. The two are not R2's
// own pair: its first, 0.7549, is so near 3/4 that a penumbra's four points a quarter apart
// (lampVisibility) would land on the same four radii of the bulb frame after frame.
float lampRandom(constant Uniforms &u, uint2 g, uint salt) {
    float2 block = float2(g / 2u) + 5.588238 * float(salt);
    return fract(52.9829189 * fract(dot(block, float2(0.06711056, 0.00583715))) +
                 float(uint(u.frame.z) % 4096u) * 0.61803398875);
}
float2 lampRandom2(constant Uniforms &u, uint2 g, uint salt) {
    return fract(float2(lampHash(g / 2u, salt), lampHash(g / 2u, salt + 1u)) +
                 float(uint(u.frame.z) % 4096u) * float2(0.61803398875, 0.5698402910));
}

// The weight a lamp's light gets on the prepass's surface for picking which to trace and
// for the shadow ratio: its light with the facing, traced a little past the surface's own
// terminator (lampSide fades the light out there), where relief turned towards the lamp may
// still catch it.
float3 lampWeight(LampData L, SunSurface s, thread float3 &toLamp, thread float &dist) {
    float3 beam = lampBeam(L, s.p, toLamp, dist);
    if (s.tree) return beam;
    float d = dot(s.n, toLamp);
    return beam * (smoothstep(-0.1, 0.05, d) * (0.1 + 0.9 * saturate(d)));
}

float lampLuminance(float3 c) { return dot(c, float3(0.3, 0.6, 0.1)); }

// What the buildings and the walker let through of lamp L to the surface.
float lampVisibility(constant Uniforms &u, LampData L, SunSurface s, float3 toLamp, float dist, uint2 g, uint k,
                     primitive_acceleration_structure buildings, float3 buildingOrigin,
                     constant WalkerRays &walker, instance_acceleration_structure walkerBody) {
    float clearance = L.extra.x;
    if (kBuildingShadows) {
        // Towards the lamp, against the buildings, relative to their origin where floats keep
        // their millimetres. The ray stops short of the lamp's own head, yoke and arm (nothing
        // else stands that close to it): entering their dense little cluster of triangles was
        // most of the cost.
        intersector<triangle_data> isect;
        isect.accept_any_intersection(true);
        float3 origin = s.p - buildingOrigin + s.n * 0.03;
        float3 aim = toLamp;
        float reach = dist;
        if (clearance < 0.1) {
            // A bulb is a few centimetres across, so its shade's shadow has a soft edge: each
            // pixel aims at a point of its disc, a new one each frame (denoised over time).
            // k picks one of four points spread evenly over the disc (a rank-1 lattice
            // shifted by the pixel's own sequence).
            float2 n = fract(lampRandom2(u, g, 7u) + float2(k, 3u * k) * 0.25);
            float3 side = normalize(cross(toLamp, abs(toLamp.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0)));
            float3 up = cross(side, toLamp);
            float r = kBulbRadius * sqrt(n.x), a = 6.2831853 * n.y;
            float3 to = toLamp * dist + (side * cos(a) + up * sin(a)) * r;
            reach = length(to);
            aim = to / reach;
        }
        ray r(origin, aim, 0.01, max(reach - clearance, 0.02));
        if (isect.intersect(r, buildings).type != intersection_type::none) return 0.0;
    }
    // The walker's body.
    return walkerVisibility(walkerBody, walker, s.p + s.n * 0.03, toLamp, max(dist - clearance, 0.02));
}

// How much of the headlamps' light the plants and the ground let through to the surface, from the
// headlamps' shadow map (HeadlampShadows): a search finds how far off what stands in the way is,
// and the width of the shadow's soft edge follows from that and the size of the light, the two eyes
// taken as one light a hand's breadth across.
// The floodlight's maps (FloodlightShadows) are looked up the same way.
struct BeamMap {
    depth2d<float> map;
    float depth(sampler s, float2 at) const { return map.sample(s, at, level(0)); }
    float lit(sampler s, float2 at, float z) const { return map.sample_compare(s, at, z, level(0)); }
};
struct BeamMapSlice {
    depth2d_array<float> map;
    uint slice;
    float depth(sampler s, float2 at) const { return map.sample(s, at, slice, level(0)); }
    float lit(sampler s, float2 at, float z) const { return map.sample_compare(s, at, slice, z, level(0)); }
};

template <typename Map>
float beamLight(constant Uniforms &u, constant BeamShadow &b, Map map, SunSurface s, uint2 g) {
    // An impostor's flat card stands inside its own tree's crown.
    if (b.origin.w < 0.5 || (s.impostor && b.offsets.z == 0.0)) return 1.0;
    float near = b.range.x, far = b.range.y, wide = b.axis.w;
    float3 p = s.p - u.cameraPosition, q = p - b.origin.xyz;
    float along = dot(q, b.axis.xyz);
    if (along < near) return 1.0;
    // Off the surface by a texel or so there: the ground along its normal, leaves towards the lamps.
    float texel = 2.0 * wide * along / b.range.z;
    q += s.tree || s.impostor ? normalize(q) * -((s.impostor ? b.offsets.z : b.offsets.y) + 2.0 * texel) : s.n * (0.015 + 1.5 * texel);
    float3 v = float3(dot(q, b.right.xyz), dot(q, b.up.xyz), dot(q, b.axis.xyz));
    if (v.z < near) return 1.0;
    float2 at = v.xy / (v.z * wide);
    float inside = 1.0 - smoothstep(0.95, 1.0, max(abs(at.x), abs(at.y)));
    if (inside <= 0.0) return 1.0;
    // Over the map, 1 / distance is linear on a plane, and so is the depth stored: K − k / distance.
    // The ground's own plane tells how far off it is under each tap, so a wide search doesn't
    // take the ground nearer the lamps for something in the way.
    float K = far / (far - near), k = K * near;
    float inverse = 1.0 / v.z;
    float2 slope = float2(0.0);
    if (!s.tree && !s.impostor) {
        float3 n = float3(dot(s.n, b.right.xyz), dot(s.n, b.up.xyz), dot(s.n, b.axis.xyz));
        float c = dot(n, v);
        if (abs(c) > 1e-3) slope = n.xy * wide / c;
    }
    float turn = 6.2831853 * lampRandom(u, g, 5u);
    float2x2 spin = float2x2(float2(cos(turn), sin(turn)), float2(-sin(turn), cos(turn)));
    // The light's half size across and up the map, and a texel, in the map's −1…1.
    float2 light = float2(b.right.w, b.up.w) / wide;
    float least = 1.5 / b.range.z;
    float2 search = max(light * max(1.0 / b.offsets.x - inverse, 0.0), 2.0 * least);
    constexpr sampler point(filter::nearest, address::clamp_to_edge);
    float found = 0.0, sum = 0.0;
    for (int i = 0; i < 8; i++) {
        float2 d = spin * kPoisson[2 * i] * search;
        float stored = map.depth(point, (at + d) * float2(0.5, -0.5) + 0.5);
        if (stored < K - k * (inverse + dot(slope, d))) {
            // How much nearer it is, as 1 / distance: how far apart the light's two sides see it.
            sum += (K - stored) / k - inverse;
            found += 1.0;
        }
    }
    if (found == 0.0) return 1.0;
    float2 blur = max(light * max(sum / found, 0.0), least);
    constexpr sampler compare(filter::linear, compare_func::less_equal, address::clamp_to_edge);
    float lit = 0.0;
    for (int i = 0; i < 8; i++) {
        float2 d = spin * kPoisson[2 * i + 1] * blur;
        lit += map.lit(compare, (at + d) * float2(0.5, -0.5) + 0.5, K - k * (inverse + dot(slope, d)));
    }
    return mix(1.0, lit / 8.0, inside);
}

// The same for the floodlight: the plants and the ground from the map on the surface's side of
// it, then the grass near the camera.
float floodLight(constant Uniforms &u, constant FloodShadow &f, depth2d_array<float> maps, depth2d<float> grass,
                 SunSurface s, uint2 g) {
    float3 d = s.p - u.cameraPosition - f.faces[0].origin.xyz;
    float3 a = abs(d);
    uint face = -d.z > max(a.x, a.y) ? 4u : a.x > a.y ? (d.x > 0.0 ? 0u : 2u) : (d.y > 0.0 ? 1u : 3u);
    float lit = beamLight(u, f.faces[face], BeamMapSlice{ maps, face }, s, g);
    return lit > 0.0 ? lit * mix(1.0, beamLight(u, f.grass, BeamMap{ grass }, s, g), f.grass.offsets.w) : 0.0;
}

// A sheet of ground (FloodlightShadows.Ground), relative to the map's lamp.
vertex float4 beamGroundVertex(uint k [[vertex_id]], constant float4x4 &m [[buffer(0)]], const device packed_float3 *p [[buffer(1)]]) {
    return m * float4(float3(p[k]), 1.0);
}

// lampSample's answer packed: the ratio (rgb, as halves), the running mean of how much of the
// strongest lamp the block sees, 1 − depth, and the strongest lamp's index + 1 (0 for none).
uint4 lampSampleWord(float3 ratio, float near, int strongest, float visible = 1.0) {
    return uint4(as_type<uint>(half2(ratio.rg)), as_type<uint>(half2(half(ratio.b), half(visible))), as_type<uint>(near),
                 uint(strongest + 1));
}

// The shadow ratio (rgb) at one pixel of each 2×2 block, a different one each frame (the
// denoiser fills in the rest and averages them over frames): the light of its tile's lamps
// the buildings and the walker let through over their whole light. The strongest lamp there
// is traced, and one other picked in proportion to its light (an unbiased estimate of the
// rest): two rays however many lamps there are, or five in a bulb's soft shadow edge. With it, 1 − depth at that pixel (as 1 /
// distance; 0 for sky, and where no lamp faces the surface) and the strongest lamp (lampSampleWord).
kernel void lampSample(constant Uniforms &u [[buffer(0)]],
                       const device LampData *lamps [[buffer(1)]],
                       const device uint *tiles [[buffer(2)]],
                       const device float4 *volumes [[buffer(3)]],
                       const device uint *cells [[buffer(6)]],
                       texture2d<uint, access::read> surface [[texture(0)]],
                       depth2d<float, access::read> depth [[texture(1)]],
                       texture2d<uint, access::read_write> out [[texture(2)]],
                       primitive_acceleration_structure buildings [[buffer(4), function_constant(kBuildingShadows)]],
                       constant packed_float3 &buildingOrigin [[buffer(5), function_constant(kBuildingShadows)]],
                       constant WalkerRays &walker [[buffer(7)]],
                       instance_acceleration_structure walkerBody [[buffer(8)]],
                       constant BeamShadow &beam [[buffer(9)]],
                       depth2d<float> beamMap [[texture(3)]],
                       constant FloodShadow &flood [[buffer(10)]],
                       depth2d_array<float> floodMaps [[texture(4)]],
                       depth2d<float> grassMap [[texture(5)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if (any(gid >= uint2(out.get_width(), out.get_height()))) return;
    uint2 size = uint2(depth.get_width(), depth.get_height());
    uint2 g = min(gid * 2u + lampBlockPixel(u), size - 1u);
    float z = depth.read(g);
    if (z >= 1.0) { out.write(lampSampleWord(float3(1.0), 0.0, -1), gid); return; }
    const device uint *tile = tiles + lampTileIndex(u, float2(g)) * (kTileLamps + 1u);
    uint count = lampTileCount(tile);
    // No lamp reaches the tile (most of the view, with only the headlamps lit): nothing to trace.
    if (count == 0u) { out.write(lampSampleWord(float3(1.0), 1.0 - z, -1), gid); return; }
    SunSurface s = sunSurface(surface, depth, g);
    float3 origin = kBuildingShadows ? float3(buildingOrigin) : float3(0.0);
    // The whole light, the strongest lamp, and the total of those that may reach here. `skip`
    // has a bit for each lamp that needs no ray of its own.
    float3 whole = float3(0.0);
    float total = 0.0, top = 0.0;
    int strongest = -1, others = 0;
    uint skip = 0u;
    float lum[kTileLamps];
    for (uint k = 0; k < count; k++) {
        float3 toLamp;
        float dist;
        LampData L = lamps[tile[1 + k]];
        float3 f = lampWeight(L, s, toLamp, dist);
        float l = lampLuminance(f);
        lum[k] = l;
        if (l < 1e-6) continue;
        whole += f;
        // A lamp certainly hidden here (lampReaches) lets none through, with no ray.
        if (!lampReaches(L, s.p, volumes, cells)) { skip |= 1u << k; continue; }
        total += l;
        others++;
        if (l > top) { top = l; strongest = int(k); }
    }
    if (strongest < 0) {
        // Every lamp behind the surface: nothing known of their shadows here, so no distance
        // either (as sky), or this would light the edge of the wall it meets in a corner.
        out.write(skip != 0u ? lampSampleWord(float3(0.0), 1.0 - z, -1) : lampSampleWord(float3(0.0), 0.0, -1), gid);
        return;
    }
    // The strongest lamp always gets a ray: where it gives most of the light (a room's own
    // bulb) the estimate is then exact but for its own penumbra. The rest get one more ray,
    // with a chance growing with their share (all of it from a third on) and their estimate
    // scaled by its inverse, to one of them picked in proportion to its light: unbiased, and as
    // many rays however many lamps.
    float3 through = float3(0.0);
    float visible = 1.0;
    // What the floodlight's maps let through, once looked up: the same for both its heads.
    float mapped = -1.0;
    // The walker's two eyes, a few centimetres apart and the same colour, count as one lamp: the
    // ray goes to either, picked in proportion to its light, and stands for both.
    int twin = -1;
    if (lampIsHeadlamp(lamps[tile[1 + strongest]])) {
        for (uint k = 0; k < count; k++)
            if (int(k) != strongest && lum[k] >= 1e-6 && lampIsHeadlamp(lamps[tile[1 + k]])) twin = int(k);
    }
    {
        float3 toLamp;
        float dist;
        float3 other = float3(0.0);
        int traced = strongest;
        if (twin >= 0) {
            top += lum[twin];
            others--;
            skip |= 1u << uint(twin);
            int untraced = twin;
            if (lampRandom(u, g, 11u) * top < lum[twin]) { traced = twin; untraced = strongest; }
            other = lampWeight(lamps[tile[1 + untraced]], s, toLamp, dist);
        }
        LampData L = lamps[tile[1 + traced]];
        float3 f = lampWeight(L, s, toLamp, dist) + other;
        // In a penumbra, four points of the bulb's disc rather than one: the soft edge of a
        // shade's shadow stays calm. The block keeps a running mean of how much of the
        // strongest lamp it sees (lampSampleWord): partly is a penumbra; all or nothing (where
        // a ray either side would agree) gets one ray. A new strongest lamp starts it over.
        uint4 last = out.read(gid);
        float mean = float(as_type<half2>(last.y).y);
        bool same = last.w == tile[1 + strongest] + 1u && u.frame.w > 0.5;
        uint rays = (L.extra.x < 0.1 && (!same || (mean > 0.02 && mean < 0.98))) ? 4u : 1u;
        // The plants and the ground first, for the headlamps and the floodlight: a lookup, and where they let nothing
        // through no ray.
        float clear = lampIsHeadlamp(L) ? beamLight(u, beam, BeamMap{ beamMap }, s, g)
                    : lampIsMapped(L) ? floodLight(u, flood, floodMaps, grassMap, s, g) : 1.0;
        if (lampIsMapped(L)) mapped = clear;
        float seen = 0.0;
        for (uint k = 0; k < rays && clear > 0.0; k++)
            seen += lampVisibility(u, L, s, toLamp, dist, g, k, buildings, origin, walker, walkerBody);
        seen *= clear / float(rays);
        visible = same ? mix(mean, seen, 0.5) : seen;
        through = f * seen;
    }
    float rest = total - top;
    float chance = saturate(rest / (0.33 * total));
    // One number for both choices: two sequences stepping alike would keep in step with each
    // other, and favour the same lamps in a block for good.
    float random = lampRandom(u, g, 3u);
    if (others > 1 && rest > 1e-6 && random < chance) {
        float pick = random / chance * rest;
        int picked = -1;
        for (uint k = 0; k < count; k++) {
            float l = lum[k];
            if (int(k) == strongest || (skip & (1u << k)) != 0u || l < 1e-6) continue;
            picked = int(k);
            pick -= l;
            if (pick <= 0.0) break;
        }
        if (picked >= 0) {
            float3 toLamp;
            float dist;
            LampData L = lamps[tile[1 + picked]];
            float3 f = lampWeight(L, s, toLamp, dist);
            float clear = lampIsHeadlamp(L) ? beamLight(u, beam, BeamMap{ beamMap }, s, g)
                    : !lampIsMapped(L) ? 1.0 : mapped >= 0.0 ? mapped : floodLight(u, flood, floodMaps, grassMap, s, g);
            if (clear > 0.0)
                through += f * (clear * rest / (chance * lum[picked])) *
                           lampVisibility(u, L, s, toLamp, dist, g, 0u, buildings, origin, walker, walkerBody);
        }
    }
    float3 ratio = clamp(through / max(whole, float3(1e-9)), 0.0, 8.0);
    out.write(lampSampleWord(ratio, 1.0 - z, int(tile[1 + strongest]), visible), gid);
}

// The shadow ratio for every pixel: from the traced pixels of its own and the eight blocks
// round it (in tiles of the light grid with the same lamps) on the same surface (by depth),
// weighted by how near they are, then blended with last frame's at the same point (reprojected; rejected where that point was something else,
// at another distance, and clamped to the samples' range so a swinging door or the walker
// leaves no trail). With it (a) the strongest lamp's index + 1 from the nearest of those
// samples, for the shading's relief. The history keeps the ratio and the distance from that
// frame's camera.
kernel void lampDenoise(constant Uniforms &u [[buffer(0)]],
                        const device LampData *lamps [[buffer(1)]],
                        const device uint *tiles [[buffer(2)]],
                        texture2d<uint, access::read> raw [[texture(0)]],
                        texture2d<uint, access::read> surface [[texture(1)]],
                        depth2d<float, access::read> depth [[texture(2)]],
                        texture2d<half, access::read> history [[texture(3)]],
                        texture2d<half, access::write> nextHistory [[texture(4)]],
                        texture2d<half, access::write> out [[texture(5)]],
                        uint2 g [[thread_position_in_grid]]) {
    uint2 size = uint2(out.get_width(), out.get_height());
    if (any(g >= size)) return;
    float z = depth.read(g);
    if (z >= 1.0) { out.write(half4(1.0, 1.0, 1.0, 0.0), g); nextHistory.write(half4(1.0, 1.0, 1.0, 0.0), g); return; }
    // No lamp reaches the tile: the shading lights nothing there, so neither ratio nor history
    // matters (the history is left marked as unknown, at no distance).
    const device uint *list = tiles + lampTileIndex(u, float2(g)) * (kTileLamps + 1u);
    if (lampTileCount(list) == 0u) {
        out.write(half4(1.0, 1.0, 1.0, 0.0), g);
        nextHistory.write(half4(1.0, 1.0, 1.0, -1.0), g);
        return;
    }
    SunSurface s = sunSurface(surface, depth, g);
    // 1 − depth goes as 1 / distance with this projection.
    float near = 1.0 - z;
    int2 block = int2(g / 2u);
    int2 blocks = int2(raw.get_width(), raw.get_height());
    float2 offset = float2(lampBlockPixel(u));
    float3 sum = float3(0.0), lo = float3(8.0), hi = float3(0.0);
    float weight = 0.0;
    float3 closest = float3(1.0);
    float closestGap = 1e30;
    uint strongest = 0u;
    // Only blocks whose light grid tile lists the same lamps (lampTiles: the same first word):
    // their ratios are over the same light. Stopping at every tile's edge would leave the pixels
    // there fewer samples, and the noise a grid of 16 px squares.
    int2 tile = int2(g) / int(kLampTile);
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int2 b = clamp(block + int2(dx, dy), int2(0), blocks - 1);
            if (any((b * 2) / int(kLampTile) != tile) &&
                tiles[lampTileIndex(u, float2(b * 2)) * (kTileLamps + 1u)] != list[0]) continue;
            uint4 v = raw.read(uint2(b));
            float gap = abs(as_type<float>(v.z) - near) / max(near, 1e-9);
            float3 r = float3(float2(as_type<half2>(v.x)), float(as_type<half2>(v.y).x));
            if (gap < closestGap) { closestGap = gap; closest = r; strongest = v.w; }
            if (gap > 0.03) continue;
            float2 at = float2(b * 2) + offset;
            float2 d = at - float2(g);
            float w = exp(-0.08 * dot(d, d));
            sum += r * w;
            weight += w;
            lo = min(lo, r);
            hi = max(hi, r);
        }
    }
    float3 r = weight > 0.0 ? sum / weight : closest;
    if (weight <= 0.0) { lo = r; hi = r; }
    float3 result = r;
    if (u.frame.w > 0.5) {
        float4 clip = u.previousViewProjection * float4(s.p - u.previousCamera.xyz, 1.0);
        if (clip.w > 0.0) {
            float2 uv = clip.xy / clip.w * float2(0.5, -0.5) + 0.5;
            float2 at = uv * float2(size);
            if (all(at >= 0.0) && all(at < float2(size))) {
                half4 h = history.read(uint2(at));
                float before = length(s.p - u.previousCamera.xyz);
                if (abs(float(h.a) - before) < 0.03 * before + 0.05) {
                    float3 past = clamp(float3(h.rgb), lo - 0.03, hi + 0.03);
                    // Where the pixel holds still a longer history (about ten frames), so a
                    // penumbra settles; moving, a shorter one, so nothing trails.
                    float moved = length(at - (float2(g) + 0.5));
                    float fresh = mix(0.1, 0.25, saturate(moved - 0.25));
                    // Light from a lamp that moved this frame (extra.z + 2): the history is of
                    // shadows that have since shifted, so it counts for little and is held
                    // to the neighbourhood's range (no trail behind a swinging lamp).
                    if (strongest > 0u && fmod(lamps[strongest - 1u].extra.z, 4.0) > 1.5) {
                        past = clamp(float3(h.rgb), lo, hi);
                        fresh = 0.35;
                    }
                    result = mix(past, r, fresh);
                }
            }
        }
    }
    out.write(half4(half3(result), half(strongest)), g);
    nextHistory.write(half4(half3(result), half(length(s.p - u.cameraPosition))), g);
}

// A halo round each lit lamp: light scattered by the haze near it, brightest looking into
// its beam. A camera-facing quad a little in front of the glass, added over the frame.
struct GlowOut {
    float4 position [[position]];
    float2 corner;
    float strength [[flat]];
    float3 colour [[flat]];
    float radius [[flat]];
};

constant float kGlowRadius = 1.8;

vertex GlowOut lampGlowVertex(uint vid [[vertex_id]], uint lamp [[instance_id]],
                              constant Uniforms &u [[buffer(1)]],
                              const device LampData *lamps [[buffer(28)]]) {
    LampData L = lamps[lamp];
    float2 corners[6] = { float2(-1, -1), float2(1, -1), float2(1, 1), float2(-1, -1), float2(1, 1), float2(-1, 1) };
    float2 c = corners[vid];
    float3 p = L.position.xyz;
    // A dimmer lamp's halo is smaller (a door bulb's against a floodlight's); a building's
    // bulbs' smallest of all.
    float scale = clamp(sqrt(L.colour.w / max(u.lampGlass.y, 1e-3)), fmod(L.extra.z, 2.0) > 0.5 ? 0.15 : 0.3, 1.0);
    float radius = kGlowRadius * scale;
    float3 toEye = u.cameraPosition - p;
    float dist = length(toEye);
    float3 f = toEye / max(dist, 1e-3);
    float3 right = normalize(cross(float3(0.0, 0.0, 1.0), f));
    float3 up = cross(f, right);
    // Drawn 0.6 m towards the eye so the lamp's own housing doesn't hide it.
    float3 centre = p + f * min(0.6 * scale, 0.5 * dist);
    float3 world = centre + (right * c.x + up * c.y) * radius;
    GlowOut o;
    o.position = u.viewProjection * float4(world - u.cameraPosition, 1.0);
    o.corner = c;
    // Looking into the beam the glare is strong; from behind or aside only the haze glows.
    float facing = dot(-f, L.direction.xyz);
    float beam = smoothstep(L.direction.w - 0.25, L.position.w, -facing);
    o.strength = 0.12 + beam;
    o.colour = L.colour.rgb * u.lampGlass.x;
    o.radius = radius;
    return o;
}

fragment float4 lampGlowFragment(GlowOut in [[stage_in]], constant Uniforms &u [[buffer(1)]]) {
    // In the floodlight's metres, scaled to this lamp's halo.
    float r = length(in.corner) * kGlowRadius;
    if (r > kGlowRadius) discard_fragment();
    // A tight core and a wide soft skirt, faded to nothing at the quad's edge.
    float g = exp(-r * r / 0.008) * 2.0 + exp(-r / 0.18) * 0.12 + exp(-r / 0.55) * 0.012;
    g *= 1.0 - smoothstep(0.7 * kGlowRadius, kGlowRadius, r);
    float3 glow = in.colour * (g * in.strength) * u.exposure;
    // The frame is already tone mapped: add the halo's own mapped value.
    return float4(1.0 - exp(-glow), 0.0);
}
"""
