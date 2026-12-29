import Flora

/// Metal for the ground cover (GroundCoverRenderer; docs/flora.md §12). The prelude is
/// spliced into terrainShaderSource ahead of terrainFragment, which tints the ground
/// texture with it; the rest after floraShaderSource, whose scatter helpers it reuses.
let groundCoverPreludeSource = GroundCover.metalTable + groundCoverNoiseSource + groundCoverWindSource

let groundCoverWindSource = """
// The trade wind's gusts over the ground at xy (m) and time `clock` (s): its direction and
// strength (cloudWind) times a 0…1.6 gust field of two octaves travelling downwind, so a
// gust is seen to roll across a meadow. A pure function of position and time, so the
// trees can share it and a vertex's previous position (for motion vectors) is this at the
// previous clock. Returns the push, metres per metre of blade height.
float2 tradeWindGust(float4 cloudWind, float clock, float2 xy) {
    float2 wind = cloudWind.xy;
    float speed = length(wind);
    if (speed < 1e-3) return float2(0.0);
    float2 along = wind / speed;
    float2 across = float2(-along.y, along.x);
    // Gusts travel at the wind speed; the fine octave a little faster, and across the wind.
    float2 q = float2(dot(xy, along) - clock * speed, dot(xy, across));
    float g = 0.65 * coverNoise(q / float2(14.0, 9.0)) + 0.35 * coverNoise(q / float2(4.0, 3.0) + 31.7 - clock * 0.4);
    float gust = 0.25 + 1.35 * smoothstep(0.25, 0.8, g);
    return along * (0.035 * speed / 7.5) * gust;
}

// The far layer's look over its mean colour: its clumps while a pixel is smaller than them
// (the blades' own Voronoi clumps and heights, coverGenerate: taller ones catch more light,
// the ground between them darker seen from above), and the trade wind's gusts rolling
// across it (tradeWindGust's field, which bends the blades: a gust lays them over and shows
// their paler sides). Both fade to their mean as a pixel grows, so nothing shimmers.
// `view`: unit, from the eye to p; `sun` unit, towards the sun; `eyeHeight` the eye's height
// above p.
float3 coverFarDetail(CoverLayer c, float2 p, float cosZenith, float footprint, float4 cloudWind, float clock,
                      float3 view, float3 sun, float eyeHeight) {
    float3 albedo = c.albedo;
    float spacing = kCoverShapeB[c.species].y;
    float detail = 1.0 - smoothstep(0.2, 0.6, footprint / spacing);
    if (detail > 0.0) {
        // Each clump a soft tuft round its centre (the blades' clumps, coverGenerate), summed
        // over the neighbours: taller clumps lighter, the hollows between them darker.
        float2 q = p / spacing;
        // The four clumps nearest (their sites lie in the 2×2 cells round q's nearer corner).
        float2 q0 = floor(q - 0.5);
        float weight = 0.0, tall = 0.0;
        for (int j = 0; j <= 1; j++) {
            for (int i = 0; i <= 1; i++) {
                float2 k = q0 + float2(float(i), float(j));
                float2 o = k + float2(coverHash(k * 1.7 + 0.3), coverHash(k * 2.3 + 5.1));
                float2 e = q - o;
                float w = exp(-4.0 * dot(e, e));
                weight += w;
                tall += w * (coverHash(k + 1.9) - 0.5);
            }
        }
        // 0.785: the tufts' mean summed weight (π/4 per clump), so the pattern averages out.
        float tuft = 1.0 + 0.5 * tall / max(weight, 0.05) + 0.3 * (min(weight, 1.6) - 0.785) * saturate(3.0 * cosZenith + 0.3);
        albedo *= mix(1.0, tuft, detail);
    }
    // Wind: as a gust runs over the grass it bends the blades downwind and their sides catch
    // the light, a faint sheen in streaks drawn out along the wind (4:1), travelling with it;
    // strongest looking along the wind, more so towards the sun (light through and off the
    // leaning blades). A few percent, never blotches; from the air the meadow lies calm.
    float speed = length(cloudWind.xy);
    float shown = (1.0 - smoothstep(4.0, 12.0, footprint)) * (1.0 - smoothstep(10.0, 35.0, eyeHeight));
    if (speed > 1e-3 && shown > 0.0) {
        float2 along = cloudWind.xy / speed;
        float2 across = float2(-along.y, along.x);
        float2 q = float2(dot(p, along) - clock * speed, dot(p, across));
        float fine = 1.0 - smoothstep(1.0, 3.0, footprint);
        float g = 0.7 * coverNoise(q / float2(28.0, 7.0))
                + 0.3 * mix(0.5, coverNoise(q / float2(9.0, 2.2) + 31.7 - float2(clock * 0.4, 0.0)), fine);
        float2 viewH = normalize(view.xy + float2(1e-4, 0.0));
        float2 sunH = normalize(sun.xy + float2(1e-4, 0.0));
        float sheen = (0.35 + 0.65 * abs(dot(along, viewH))) * (0.6 + 0.4 * saturate(dot(viewH, sunH)));
        float s = 0.12 * saturate(speed / 7.5) * (g - 0.5) * sheen * shown;
        // Brighter where the blades lean, and a touch silvery.
        float luma = dot(albedo, float3(0.3, 0.59, 0.11));
        albedo = mix(albedo, float3(luma), saturate(3.0 * s)) * (1.0 + s);
    }
    return albedo;
}


"""

/// Noise, patches and the far tint (the cover kernels share them).
let groundCoverNoiseSource = """
float coverHash(float2 c) {
    uint h = uint(int(c.x)) * 0x8da6b343u ^ uint(int(c.y)) * 0xd8163841u;
    h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; h ^= h >> 15;
    return float(h & 0xffffu) / 65535.0;
}

float coverNoise(float2 q) {
    float2 i = floor(q), f = q - i;
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(coverHash(i), coverHash(i + float2(1.0, 0.0)), f.x),
               mix(coverHash(i + float2(0.0, 1.0)), coverHash(i + float2(1.0, 1.0)), f.x), f.y);
}

// How much of a community's cover grows at p (0…1): patches a few metres to tens of
// metres across, the patchier the community the more bare ground between. Every community
// shares the noise (coverPatchNoise); only its threshold differs.
float coverPatchNoise(float2 p) {
    return 0.6 * coverNoise(p / 7.0 + 3.1) + 0.4 * coverNoise(p / 2.3 + 17.9);
}

float coverPatchAt(float n, float patchiness) {
    return smoothstep(patchiness - 0.12, patchiness + 0.12, n);
}

float coverPatch(float2 p, float patchiness) {
    return coverPatchAt(coverPatchNoise(p), patchiness);
}

// A mown strip's blades (coverFragment) and the far layer's lawn.
constant float3 kCoverLawnRoot = float3(0.035, 0.060, 0.020);
constant float3 kCoverLawnTip = float3(0.080, 0.135, 0.040);
// About one leaf in six dry (coverVertex's `dead`), mixed this far towards straw.
constant float3 kCoverStraw = float3(0.30, 0.25, 0.13);
// How dark the blades are in their own shade and shadows, as they're drawn (calibrated
// against them where they're dense).
constant float kCoverFarOcclusion = 0.75;
constant float kCoverFarSunlit = 0.7;
// Rank grass's blades per m² (coverGenerate's kCoverRankDensity).
constant float kCoverFarRankDensity = 58.0;

// tan θ of a view cosZenith from straight down; the line of sight through the grass is
// taken to end at ~250 tangents (the ground is never quite flat that far).
float coverFarTangent(float cosZenith) {
    float c = max(cosZenith, 0.004);
    return sqrt(max(1.0 - c * c, 0.0)) / c;
}

// The share of the ground grass hides (GroundCover.Far.coverage): τ from above, λ side-on.
float coverFarCoverage(float tau, float lambda, float cosZenith) {
    return 1.0 - exp(-(tau + lambda * coverFarTangent(cosZenith)));
}

// The ground cover past its blades, as the terrain shading draws it (GroundCover.Far):
// the share of the ground it hides, the colour it shows there, its occlusion and the mean
// height of its blades. Composed as coverGenerate grows them: a structure's lawn or rank
// grass (lawnShare, upkeep), grasses only on its cut and fill slopes (left alone, as thick
// as rank grass), nothing on paving (its weeds are the paving's own shading), the
// communities elsewhere (weights w0…w2, Look.communities order), each thinned by slope
// (tan), canopy shade, the swash and its patches. footprint: the pixel's size along the
// view (m), cosZenith the view's angle from straight down.
struct CoverLayer {
    float3 albedo;
    float cover;
    float occlusion;
    float height;
    float sunlit;           // the share of the blades seen that the sun reaches
    int species;            // the one seen most (its clumps)
    int kind;               // its cluster kind (GroundCover.Clusters.Kind): species, 4 lawn, 5 rank grass
};

// One community's part of the far layer (coverFarLayer), weighted by `wi`.
void coverFarAdd(int s, float density, float t, float patchiness, float patchMean, float wi, float slopeTan,
                 float shade, float noise, float patchDetail, float tangent,
                 thread float &tau, thread float &lambda, thread float3 &root, thread float3 &tip,
                 thread float &height, thread float &dead, thread float &seen, thread float &best, thread CoverLayer &o) {
    float4 sb = kCoverShapeB[s];
    float g = wi * (1.0 - smoothstep(0.7 * sb.x, sb.x, slopeTan)) * (1.0 - (1.0 - sb.w) * shade)
            * mix(patchMean, coverPatchAt(noise, patchiness), patchDetail);
    if (g <= 0.0) return;
    float l = density * kCoverFarPerBlade[s];
    tau += g * t;
    lambda += g * l;
    // Each colour counts by how much of the view it fills.
    float k = g * (t + l * tangent);
    root += k * kCoverRoot[s];
    tip += k * kCoverTip[s];
    height += k * kCoverFarHeight[s];
    dead += k * 0.1;
    seen += k;
    if (k > best) { best = k; o.species = s; o.kind = s; }
}

// The crest band's ʻuki (kCoverCrestCommunity) in place of a share `toCrest` of the
// communities' weights: blades, clusters and the far layer all grow the same there.
void coverCrestWeights(thread float4 &a, thread float4 &b, thread float4 &c, float toCrest) {
    if (toCrest <= 0.0) return;
    float total = dot(a, 1.0) + dot(b, 1.0) + dot(c.xyz, float3(1.0));
    a *= 1.0 - toCrest; b *= 1.0 - toCrest; c *= 1.0 - toCrest;
    float add = toCrest * total;
    int k = kCoverCrestIndex;
    if (k < 4) a[k] += add; else if (k < 8) b[k - 4] += add; else c[k - 8] += add;
}

// `grass`: the share of a structure's grass-only ground (structureGrassShare), where only
// the grasses grow, left alone as thick as the strip's rank grass; `shade` the canopy's,
// over the rest.
CoverLayer coverFarLayer(float2 p, float4 w0, float4 w1, float4 w2, float lawnShare, float upkeep, float grass,
                         float slopeTan, float shade, float aboveSea, float cosZenith, float footprint) {
    CoverLayer o;
    o.albedo = 0.0;
    o.cover = 0.0;
    o.occlusion = 1.0;
    o.height = 0.0;
    o.sunlit = 1.0;
    o.species = 0;
    o.kind = 0;
    // Nothing grows on the beach face the waves run up (coverGenerate).
    float swash = smoothstep(1.5, 2.5, aboveSea);
    if (swash <= 0.0) return o;
    float tangent = coverFarTangent(cosZenith);
    float neglect = 1.0 - upkeep;
    // Patches show as patches only while a pixel is smaller than them and the grass in front
    // doesn't hide the bare ground between (its shadow along the line of sight, ~0.6 m of
    // blade × tan θ, longer than they are); otherwise each community's mean.
    float patchDetail = (1.0 - smoothstep(0.7, 2.5, footprint)) * (1.0 - smoothstep(2.0, 8.0, 0.6 * tangent));
    float noise = patchDetail > 0.0 ? coverPatchNoise(p) : 0.5;
    float tau = 0.0, lambda = 0.0, seen = 0.0, best = 0.0;
    float3 root = 0.0, tip = 0.0;
    float height = 0.0, dead = 0.0;
    float wild = 1.0 - lawnShare;
    float w[11] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2.x, w2.y, w2.z };
    for (int i = 0; i < 11; i++) {
        float wi = w[i] * wild;
        if (wi < 1e-3) continue;
        float4 cc = kCoverCommunity[i];
        int s = int(cc.x);
        float density = cc.y, patchiness = cc.z, patchMean = kCoverPatchMean[i];
        float t = kCoverFarTau[i];
        if (grass < 1.0)
            coverFarAdd(s, density, t, patchiness, patchMean, wi * (1.0 - grass), slopeTan, shade, noise, patchDetail,
                        tangent, tau, lambda, root, tip, height, dead, seen, best, o);
        if (grass > 0.0) {
            // Grass-only ground: no sedges or ferns.
            int sg = min(s, 1);
            // Left alone, as thick as the strip's rank grass.
            if (neglect > 0.0) {
                float thick = max(density, kCoverFarRankDensity * neglect);
                // Seen from above it hides more as it grows thicker, bunches still apart.
                t *= thick / max(density, 1.0);
                density = thick;
                if (patchiness > 0.35) { patchiness = 0.35; patchMean = kCoverFarRank[0].z; }
            }
            coverFarAdd(sg, density, t, patchiness, patchMean, wi * grass, slopeTan, 0.0, noise, patchDetail,
                        tangent, tau, lambda, root, tip, height, dead, seen, best, o);
        }
    }
    if (lawnShare > 0.0) {
        // The strip: mown lawn by its upkeep, the rest rank grass: kawelu bunches among ʻakiʻaki.
        float flat = 1.0 - smoothstep(0.7 * kCoverShapeB[0].x, kCoverShapeB[0].x, slopeTan);
        for (int k = 0; k < 3; k++) {
            float4 c = k == 0 ? kCoverFarLawn : kCoverFarRank[k - 1];
            int s = k == 1 ? 1 : 0;
            float share = k == 0 ? upkeep : (1.0 - upkeep) * (k == 1 ? kCoverFarRankBunchShare : 1.0 - kCoverFarRankBunchShare);
            float g = lawnShare * share * (k == 1 ? 1.0 : flat) * c.z;
            if (g <= 0.0) continue;
            tau += g * c.y;
            lambda += g * c.x;
            float v = g * (c.y + c.x * tangent);
            root += v * (k == 0 ? kCoverLawnRoot : kCoverRoot[s]);
            tip += v * (k == 0 ? kCoverLawnTip : kCoverTip[s]);
            height += v * kCoverFarHeight[s] * c.w;
            dead += v * (k == 0 ? 0.025 : 0.1);
            seen += v;
            if (v > best) { best = v; o.species = s; o.kind = k == 0 ? 4 : 5; }
        }
    }
    if (seen <= 1e-5) return o;
    o.cover = 1.0 - exp(-(tau + lambda * tangent) * swash);
    // At a slant the eye meets the upper blades and their tips; from above, down to the roots.
    float slant = 1.0 - saturate(cosZenith);
    o.albedo = mix(root, tip, mix(0.45, 0.8, slant)) / seen;
    o.albedo = mix(o.albedo, kCoverStraw, dead / seen);
    o.height = height / seen;
    // The blades' occlusion (coverFragment: 0.35 at the root to 1) over the part seen.
    o.occlusion = kCoverFarOcclusion * mix(0.75, 0.93, slant);
    o.sunlit = kCoverFarSunlit;
    return o;
}

"""

/// The cover's kernels and passes, after floraShaderSource.
let groundCoverShaderSource = """
// ---- Ground cover (GroundCoverRenderer) ----

// One generated blade, in its tile's slot: world xy, height factor and bend jitter; its
// facing (unit xy, the way its tip leans), width factor and species + a 0…1 rank (thinning
// keeps the lowest ranks).
struct CoverSeed {
    float4 a;               // x, y, height factor, bend factor
    float4 b;               // facing x, y, width factor, species + rank
};

// Where tufts switch from LOD0 (4 leaves, 5 segments) to LOD1 (2 leaves, 3 segments), and
// where LOD0 starts morphing into LOD1's shape (coverVertex), so the switch changes nothing.
constant float kCoverLod0Distance = \(GroundCover.lod0Distance);
constant float kCoverMorphStart = \(GroundCover.lod0Distance * 0.5);
// The share of rank over which a thinned-out blade grows in (coverCull).
constant float kCoverGrowBand = 0.3;

// A blade drawn this frame.
struct CoverBlade {
    float4 root;            // world position (sunk a little), height (m)
    float4 facing;          // facing x, y, width (m), bend
    float4 ground;          // ground normal xyz, species + per-blade random
};

struct CoverParams {
    float4 frustum[6];      // camera-relative planes (unjittered)
    float4 range;           // full-density distance, end distance (m), density scale, height above ground (m)
    float4 counts;          // slots per side, slot capacity, draw capacity, generate count
    float4 lods;            // LOD0 distance (m), render height (px), unused, unused
};

// Blades per m² of a mown grass strip: a dense lawn (the candidate grid's 64 per m² at most).
constant float kCoverLawnDensity = 52.0;
// Blades per m² of rank grass on an abandoned strip.
constant float kCoverRankDensity = 58.0;

// Plants the tree scatter puts near p (canopy trees and shrubs), as floraCandidate picks
// them: their stems are kept clear. Only the cheap part of the pick (cell hash, community,
// density, plant), not its slope and sea tests, so it errs on the side of clearing.
bool coverNearStem(constant FloraParams &f, texture2d<float> b0, texture2d<float> b1, texture2d<float> b2, float2 p) {
    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    for (int layer = 0; layer < 2; layer++) {
        bool canopy = layer == 0;
        float cellSize = canopy ? f.cells.x : f.cells.y;
        float clear = canopy ? 0.7 : 0.45;
        int2 c0 = int2(floor(p / cellSize));
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                int2 cell = c0 + int2(i, j);
                uint h = floraHash(cell, canopy ? 0u : 1u, uint(f.counts.w));
                float2 xy = (float2(cell) + float2(floraRandom(h, 0), floraRandom(h, 1))) * cellSize;
                if (distance(xy, p) > clear) continue;
                float2 uv = xy / f.lods.w;
                int community = floraPickCommunity(b0.sample(linear, uv, level(0)), b1.sample(linear, uv, level(0)),
                                                   b2.sample(linear, uv, level(0)), floraRandom(h, 2));
                if (community < 0) continue;
                float density = canopy ? f.community[community].x : f.community[community].y;
                if (floraRandom(h, 3) >= density * cellSize * cellSize * 1e-4) continue;
                if (floraPickPlant(canopy ? f.canopyShare : f.shrubShare, community, floraRandom(h, 4)) >= 0) return true;
            }
        }
    }
    return false;
}

// Resets the counts of the slots generated this frame.
kernel void coverClear(const device uint *generate [[buffer(1)]],
                       device atomic_uint *slotCounts [[buffer(2)]],
                       constant CoverParams &cp [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= uint(cp.counts.w)) return;
    atomic_store_explicit(&slotCounts[generate[i]], 0u, memory_order_relaxed);
}

// One candidate per grid cell of each tile entering the ring: a blade, or none. Kept until
// the tile leaves the ring. Density is the community's × slope window × wetness × canopy
// shade × patches; stems of trees and shrubs are kept clear.

kernel void coverGenerate(constant Uniforms &u [[buffer(0)]],
                          const device uint *generate [[buffer(1)]],
                          device atomic_uint *slotCounts [[buffer(2)]],
                          constant CoverParams &cp [[buffer(3)]],
                          const device int4 *slotTiles [[buffer(4)]],
                          device CoverSeed *seeds [[buffer(5)]],
                          constant TerrainParams &t [[buffer(6)]],
                          const device int *pages [[buffer(7)]],
                          constant FloraParams &f [[buffer(8)]],
                          constant uint &haveFlora [[buffer(9)]],
                          texture2d_array<ushort, access::read> tiles [[texture(0)]],
                          texture2d<float> w0 [[texture(1)]],
                          texture2d<float> w1 [[texture(2)]],
                          texture2d<float> w2 [[texture(3)]],
                          texture2d<float> canopyCover [[texture(4)]],
                          texture2d<float> b0 [[texture(5)]],
                          texture2d<float> b1 [[texture(6)]],
                          texture2d<float> b2 [[texture(7)]],
                          texture2d<float> rockMap [[texture(10)]],
                          const device uchar *structures [[buffer(20)]],
                          uint3 gid [[thread_position_in_grid]]) {
    if (gid.z >= uint(cp.counts.w) || gid.x >= uint(kCoverGrid) || gid.y >= uint(kCoverGrid)) return;
    uint slot = generate[gid.z];
    int2 tile = slotTiles[slot].xy;
    int2 cell = tile * kCoverGrid + int2(gid.xy);
    float step = kCoverTile / float(kCoverGrid);
    uint h = floraHash(cell, 9u, uint(f.counts.w));
    float2 p = (float2(cell) + float2(floraRandom(h, 0), floraRandom(h, 1))) * step;
    // Structures (StructureMap): nothing on pavement; a mown lawn of short ʻakiʻaki on a
    // grass strip, whatever the biomes grow around it; grasses only on its cut and fill
    // slopes (the sedges there give way to kawelu).
    // Abandoned (upkeep 0): grass in the paving's cracks and over its crumbled edges, and the
    // strip and its slopes gone to long rank kawelu and ʻakiʻaki instead of lawn.
    StructureSample built = structureAt(structures, p);
    float neglect = built.structure >= 0 ? 1.0 - built.upkeep : 0.0;
    float weeds = 0.0;
    if (built.plants == kPlantsNone) {
        // Nothing grows under a building's roof.
        if (neglect <= 0.0 || buildingCovers(structures, p)) return;
        StructureZoneGPU z = structureZones(structures)[built.zone];
        float2 q = built.uv + structureSeed(z);
        if (built.surface == kSurfaceConcrete) {
            // Concrete: grass along the opened joints (where the slab shading draws weeds),
            // and over the crumbled edges.
            float open;
            float joint = concreteJoint(built.uv, z.b.xy, structureSeed(z), built.upkeep, open);
            float grown = smoothstep(0.35, 0.65, coverNoise(q / 2.6 + 3.3));
            if (joint < open + 0.05) weeds = grown;
            weeds = max(weeds, smoothstep(-0.2, 0.3, concreteEdgeLoss(built.uv, structureSeed(z), z, built.upkeep)));
        } else {
            PavementCracks k = pavementCracks(q, built.upkeep, 0.0, false);
            float grown = smoothstep(0.35, 0.6, coverNoise(q / 2.9 + 6.6)) * (0.5 + 0.5 * k.heavy);
            if (k.distance < k.halfWidth + 0.06) weeds = grown;
            if (k.pothole > 0.3) weeds = max(weeds, 0.5);
            weeds = max(weeds, smoothstep(-0.2, 0.3, pavementEdgeLoss(built.uv, structureSeed(z), z.b.y, z.b.x, built.upkeep)));
        }
        if (floraRandom(h, 13) >= weeds * neglect) return;
    }
    float lawnShare = structureMownShare(built, p);
    bool lawn = floraRandom(h, 12) < lawnShare;
    bool mown = lawn && floraRandom(h, 14) < built.upkeep;
    bool rank = (lawn && !mown) || weeds > 0.0;

    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    float2 uv = p / t.domainSize;
    float4 a = w0.sample(linear, uv, level(0)), b = w1.sample(linear, uv, level(0)), c = w2.sample(linear, uv, level(0));
    int community = floraPickCommunity(a, b, c, floraRandom(h, 2));
    if (community < 0 && !lawn && !rank) return;
    float4 cc = community >= 0 ? kCoverCommunity[community] : float4(0.0);
    // None on bare rock (RockCover.grassCleared, as the clusters and the far layer have it)
    // but tufts wherever the ground still shows mostly green. Not on a structure's ground, which keeps its own grass.
    if (built.structure < 0) {
        float2 rock = groundRock(t, pages, tiles, rockMap, baseSurface(t, pages, tiles, p), p);
        if (floraRandom(h, 18) < grassCleared(rock.x)) return;
        // On the crest band, where no tree stands, the summits' ʻuki tussocks take over from
        // the forest's sedge, unless it is dry (its grass stays, among ʻaʻaliʻi).
        if (community >= 0 && floraRandom(h, 19) < rock.y * (1.0 - a.w)) cc = kCoverCrestCommunity;
    }
    if (mown) cc = float4(0.0, kCoverLawnDensity, 0.0, 1.0);
    // Rank grass: kawelu bunches among ʻakiʻaki, thick but patchy; in cracks a dense line.
    if (rank) cc = float4(floraRandom(h, 15) < 0.55 ? 1.0 : 0.0, weeds > 0.0 ? 60.0 : kCoverRankDensity, weeds > 0.0 ? 0.0 : 0.22, 1.0);
    // Left alone, the cut and fill slopes grow as thick as the strip.
    // (The slopes' edge against the natural ground feathered: structureGrassShare.)
    float grassUpkeep;
    bool grassOnly = floraRandom(h, 16) < structureGrassShare(structures, p, grassUpkeep);
    if (!lawn && !rank && grassOnly && grassUpkeep < 1.0) {
        cc.y = max(cc.y, kCoverRankDensity * (1.0 - grassUpkeep));
        cc.z = min(cc.z, 0.35);
    }
    int species = int(cc.x);
    if (grassOnly && species >= 2) species = 1;
    float4 sa = kCoverShapeA[species], sb = kCoverShapeB[species];
    float density = cc.y * cp.range.z * step * step;
    // Slope from the data's own 10 m grid: nothing steeper than the species grows on.
    float e = t.cellMetres;
    float2 grad = float2(levelHeight(t, pages, tiles, 0, p + float2(e, 0.0)) - levelHeight(t, pages, tiles, 0, p - float2(e, 0.0)),
                         levelHeight(t, pages, tiles, 0, p + float2(0.0, e)) - levelHeight(t, pages, tiles, 0, p - float2(0.0, e))) / (2.0 * e);
    float slope = length(grad);
    density *= 1.0 - smoothstep(0.7 * sa.x, sa.x, slope);
    // Nothing grows on the beach face the waves run up (the swash; terrainFragment): bare below
    // ~1.5 m above the sea, thinning in up to 2.5 m.
    density *= smoothstep(1.5, 2.5, levelHeight(t, pages, tiles, 0, p) - f.lods.z);
    // Wetter communities nearby help the forest sedge.
    float wet = b.y + b.z + a.z + c.x;  // wet forest, riparian, marsh, bog
    if (species == 3) density *= 0.7 + 0.3 * saturate(2.0 * wet);
    float shade = canopyCover.sample(linear, uv, level(0)).r;
    density *= 1.0 - (1.0 - sb.w) * shade;
    density *= coverPatch(p, cc.z);
    // Clumps: Voronoi cells of the species' spacing, sharing a lean and a height; bunch
    // species keep only the blades near a clump's centre.
    float spacing = sb.y;
    float2 q = p / spacing;
    float2 q0 = floor(q);
    float best = 1e9;
    float2 centre = 0.0, clumpCell = 0.0;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            float2 k = q0 + float2(float(i), float(j));
            float2 o = k + float2(coverHash(k * 1.7 + 0.3), coverHash(k * 2.3 + 5.1));
            float dd = distance(q, o);
            if (dd < best) { best = dd; centre = o * spacing; clumpCell = k; }
        }
    }
    float bunch = sb.z;
    if (bunch > 0.0) {
        float r = bunch * spacing * (0.7 + 0.6 * coverHash(clumpCell + 9.7));
        if (best * spacing > r) return;
    }
    if (floraRandom(h, 3) >= density) return;
    // Trees and shrubs aren't scattered where only grass grows, so no stems to keep clear.
    if (haveFlora != 0u && built.plants == kPlantsUntouched && coverNearStem(f, b0, b1, b2, p)) return;

    // Facing: away from the clump's centre (a tussock fans out), with some spread; the
    // clump leans one way together.
    float2 out = p - centre;
    float lean = coverHash(clumpCell + 3.3) * 6.2831853;
    float2 dir = length(out) > 1e-3 ? normalize(out) : float2(cos(lean), sin(lean));
    float spread = (floraRandom(h, 4) - 0.5) * 1.6;
    dir = normalize(mix(dir, float2(cos(lean), sin(lean)), 0.35));
    dir = float2(dir.x * cos(spread) - dir.y * sin(spread), dir.x * sin(spread) + dir.y * cos(spread));
    float clumpHeight = 0.75 + 0.5 * coverHash(clumpCell + 1.9);
    // Bunches are tallest in the middle.
    float centreFactor = bunch > 0.0 ? 1.0 - 0.35 * saturate(best * spacing / max(bunch * spacing, 1e-3)) : 1.0;
    uint index = atomic_fetch_add_explicit(&slotCounts[slot], 1u, memory_order_relaxed);
    if (index >= uint(cp.counts.y)) return;
    CoverSeed s;
    // Mown: an even 9–15 cm (coverCull's height for ʻakiʻaki at these factors), standing straighter.
    // Rank grass a little taller than the wild's, and bending further under its own length.
    float rankHeight = rank && weeds <= 0.0 ? 1.15 + 0.25 * floraRandom(h, 16) : 1.0;
    s.a = mown ? float4(p, 0.55 + 0.2 * floraRandom(h, 5), 0.4 + 0.3 * floraRandom(h, 6))
               : float4(p, rankHeight * clumpHeight * centreFactor * (0.7 + 0.6 * floraRandom(h, 5)),
                        (rank ? 1.1 : 0.7) + 0.6 * floraRandom(h, 6));
    // Mown blades carry kCoverSpecies more in their species code (a lawn's green, coverFragment).
    s.b = float4(dir, 0.7 + 0.6 * floraRandom(h, 7), float(species + (mown ? kCoverSpecies : 0)) + 0.999 * floraRandom(h, 8));
    seeds[slot * uint(cp.counts.y) + index] = s;
}

// Every frame, every kept blade: within range (full density to range.x, thinning by rank
// and shrinking to range.y), in view and not hidden (last frame's pyramid), then on the
// ground the terrain draws there, into LOD0 or LOD1's list.
kernel void coverCull(constant Uniforms &u [[buffer(0)]],
                      const device uint *slotCounts [[buffer(2)]],
                      constant CoverParams &cp [[buffer(3)]],
                      const device CoverSeed *seeds [[buffer(5)]],
                      constant TerrainParams &t [[buffer(6)]],
                      const device int *pages [[buffer(7)]],
                      constant DetailParams &d [[buffer(10)]],
                      device atomic_uint *drawCounts [[buffer(11)]],
                      device CoverBlade *blades [[buffer(12)]],
                      constant FloraHzb &hzbInfo [[buffer(13)]],
                      texture2d_array<ushort, access::read> tiles [[texture(0)]],
                      texture2d_array<float, access::read> detail [[texture(8)]],
                      texture2d<float> hzb [[texture(9)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint slot = gid.y;
    uint capacity = uint(cp.counts.y);
    if (gid.x >= min(slotCounts[slot], capacity)) return;
    CoverSeed s = seeds[slot * capacity + gid.x];
    float2 rel = s.a.xy - u.cameraPosition.xy;
    float end = cp.range.y;
    if (dot(rel, rel) > end * end) return;
    int species = int(s.b.w) % kCoverSpecies;
    float rank = fract(s.b.w);
    float4 sa = kCoverShapeA[species];
    // Fade out when flying: none once the camera stands 25 m above the ground.
    float above = cp.range.w;
    float keep = (1.0 - smoothstep(6.0, 25.0, above));
    float horizontal = length(rel);
    float far = smoothstep(cp.range.x, end * 0.94, horizontal);
    keep *= 1.0 - far;
    // Thinning without popping: a blade doesn't appear or vanish at full size when the
    // threshold crosses its rank, it grows from nothing over kCoverGrowBand of rank (a few
    // metres of walking), so the band's edge is a gradient of ever smaller tufts.
    float threshold = keep * (1.0 + kCoverGrowBand);
    if (rank >= threshold) return;
    float grow = max(smoothstep(0.0, 1.0, (threshold - rank) / kCoverGrowBand), 0.01);
    float height = mix(sa.x, sa.y, saturate(s.a.z - 0.5)) * s.a.z * mix(1.0, 0.65, far) * grow;
    // The 10 m data, not a coarser level's: on a rounded hilltop those lie metres below the
    // ground drawn, and the blades close by, near the frustum's floor, fell out of view (a
    // bare ring round the walker). The same four reads either way.
    float rough = levelHeight(t, pages, tiles, 0, s.a.xy);
    float3 centre = float3(s.a.xy, rough + 0.5 * height) - u.cameraPosition;
    float radius = height + 0.5;
    for (int i = 0; i < 6; i++) {
        if (dot(cp.frustum[i].xyz, centre) + cp.frustum[i].w < -radius - 2.0) return;
    }
    float2 gradient;
    // Standing on the ground drawn here, tilted with it. The slope a blade may grow on is the
    // generation's say (coverGenerate, on the 10 m data): testing it again here on the drawn
    // level's slope, which changes with the camera's distance, made tufts on steep ground
    // come and go as the walker moved.
    float ground = floraGround(t, d, detail, pages, tiles, s.a.xy, length(float3(rel, u.cameraPosition.z - rough)), gradient);
    float3 root = float3(s.a.xy, ground);
    if (floraOccluded(hzbInfo, hzb, root + float3(0.0, 0.0, 0.5 * height), radius)) return;
    float dist = distance(root, u.cameraPosition);
    // Thinner blades stay at least a pixel wide; thinned ones widen to keep the coverage.
    float pixel = dist * 1.1547 / cp.lods.y;
    float width = max(sa.z * s.b.z * mix(1.0, 1.8, far) * sqrt(grow), pixel * grow);
    int lod = dist < kCoverLod0Distance ? 0 : 1;
    uint drawCapacity = uint(cp.counts.z);
    uint index = atomic_fetch_add_explicit(&drawCounts[lod], 1u, memory_order_relaxed);
    if (index >= drawCapacity) return;
    CoverBlade b;
    b.root = float4(root - float3(0.0, 0.0, 0.03), height);
    b.facing = float4(s.b.xy, width, sa.w * s.a.w);
    b.ground = float4(normalize(float3(-gradient, 1.0)), floor(s.b.w) + 0.999 * fract(rank * 7.31 + s.a.z));
    blades[uint(lod) * drawCapacity + index] = b;
}

// MTLDrawPrimitivesIndirectArguments.
struct CoverDrawArguments {
    uint vertexCount;
    uint instanceCount;
    uint vertexStart;
    uint baseInstance;
};

// Leaves per tuft, near and far.
constant uint kCoverLeaves0 = 4u, kCoverLeaves1 = 2u;

kernel void coverArguments(const device uint *drawCounts [[buffer(11)]],
                           device CoverDrawArguments *args [[buffer(14)]],
                           constant CoverParams &cp [[buffer(3)]],
                           uint lod [[thread_position_in_grid]]) {
    if (lod > 1u) return;
    uint capacity = uint(cp.counts.z);
    // Segments 5 and 3, two vertices each plus the tip; each blade a tuft of leaves.
    uint leaves = lod == 0u ? kCoverLeaves0 : kCoverLeaves1;
    args[lod].vertexCount = lod == 0u ? 12u : 8u;
    args[lod].instanceCount = min(drawCounts[lod], capacity) * leaves;
    args[lod].vertexStart = 0u;
    args[lod].baseInstance = lod * capacity * leaves;
}

struct CoverOut {
    float4 position [[position, invariant]];
    float3 world;
    float3 normal;
    float3 ground;
    float t [[user(along)]];
    float tint;
    float dead [[flat]];
    int species [[flat]];
    float mown [[flat]];
};

float3 coverBezier(float3 p0, float3 p1, float3 p2, float t) {
    return (1.0 - t) * (1.0 - t) * p0 + 2.0 * t * (1.0 - t) * p1 + t * t * p2;
}

// A blade as a quadratic Bézier from its root, built from the vertex id (a triangle strip,
// two vertices per segment, both at the tip for the last), leaning with the ground's normal
// and pushed by the gusts.
// (`camera`: the eye, for the round stems' facing and the LOD morph; `gust`: the wind's push,
// metres per metre of height. The atlas bake (coverBakeVertex) draws the same tufts.)
CoverOut coverBladeVertex(CoverBlade b, uint vid, uint leaf, uint segments, float3 camera, float2 gust,
                          float4x4 viewProjection) {
    // One instance per leaf of a tuft: the leaves fan out round the blade's facing from
    // roots a few centimetres apart, the outer ones shorter.
    // Leaves 0 and 1 are the inner pair, drawn at both LODs with the same fan and size;
    // LOD0 adds the outer pair (2, 3), which shrink away and hand their width to the inner
    // pair as the tuft nears the LOD switch, while its 5-segment curve morphs into LOD1's
    // 3 segments. At the switch LOD0 is LOD1, so nothing pops.
    bool near = segments == 5u;
    int species = int(b.ground.w) % kCoverSpecies;
    bool mown = int(b.ground.w) >= kCoverSpecies;
    float r = fract(b.ground.w * 13.7 + float(leaf) * 0.618);
    const float kFanSlot[4] = { -0.5, 0.5, -1.5, 1.5 };
    float fan = kFanSlot[leaf] * 0.7 + (r - 0.5) * 0.5;
    b.facing.xy = float2(b.facing.x * cos(fan) - b.facing.y * sin(fan), b.facing.x * sin(fan) + b.facing.y * cos(fan));
    b.root.xy += b.facing.xy * (0.04 * r);
    float morph = near ? smoothstep(kCoverMorphStart, kCoverLod0Distance, distance(b.root.xyz, camera)) : 1.0;
    float height = b.root.w * (leaf == 0u ? 1.0 : 0.7 + 0.3 * r);
    // (Never quite zero: a zero-length blade has no tangent.)
    if (leaf >= 2u) height *= max(1.0 - morph, 0.01);
    // The inner pair carries the tuft's coverage once the outer pair is gone.
    else b.facing.z *= 1.0 + 0.35 * morph;
    float3 n = b.ground.xyz;
    float3 up = normalize(float3(0.0, 0.0, 1.0) + n * 0.5);
    float3 facing = normalize(float3(b.facing.xy, 0.0) - up * dot(float3(b.facing.xy, 0.0), up));
    float bend = b.facing.w;
    float3 p0 = b.root.xyz;
    float3 p1 = p0 + up * (height * 0.6) + facing * (height * bend * 0.15);
    float3 p2 = p0 + up * (height * (1.0 - 0.45 * bend)) + facing * (height * bend * 0.75);
    gust *= height;
    p2.xy += gust * 1.0;
    p1.xy += gust * 0.35;
    // Keep the blade's length about the same as it bends over in the wind.
    p2.z -= 0.5 * dot(gust, gust) / max(height, 0.05);

    uint seg = min(vid / 2u, segments);
    float t = float(seg) / float(segments);
    float side = (vid & 1u) == 0u ? -1.0 : 1.0;
    float3 pos = coverBezier(p0, p1, p2, t);
    float3 tangent = normalize(2.0 * (1.0 - t) * (p1 - p0) + 2.0 * t * (p2 - p1));
    if (near && morph > 0.0) {
        // Towards LOD1's polyline: the point at t on its three straight segments.
        float j = min(floor(t * 3.0), 2.0);
        float3 a = coverBezier(p0, p1, p2, j / 3.0), c = coverBezier(p0, p1, p2, (j + 1.0) / 3.0);
        float k = t * 3.0 - j;
        pos = mix(pos, mix(a, c, k), morph);
        // And the tangent LOD1's vertices have, interpolated as its shading interpolates them.
        float ta = j / 3.0, tc = (j + 1.0) / 3.0;
        float3 da = 2.0 * (1.0 - ta) * (p1 - p0) + 2.0 * ta * (p2 - p1);
        float3 dc = 2.0 * (1.0 - tc) * (p1 - p0) + 2.0 * tc * (p2 - p1);
        tangent = normalize(mix(tangent, normalize(mix(normalize(da), normalize(dc), k)), morph));
    }
    float3 across;
    if (kCoverRound[species] != 0) {
        across = normalize(cross(tangent, normalize(camera - pos)));
    } else {
        across = normalize(cross(tangent, facing));
    }
    float taper = kCoverRound[species] != 0 ? 1.0 - 0.6 * t : pow(1.0 - t, 0.8);
    float halfWidth = 0.5 * b.facing.z * taper;
    pos += across * (side * halfWidth);
    float3 normal = normalize(cross(across, tangent));
    // Rounded: the normal tilts out towards each edge.
    normal = normalize(normal + across * (side * 0.6));

    CoverOut o;
    o.position = viewProjection * float4(pos - camera, 1.0);
    o.world = pos;
    o.normal = normal;
    o.ground = n;
    o.t = t;
    o.tint = 0.8 + 0.4 * fract(b.ground.w);
    o.dead = r < (mown ? 0.05 : 0.16) ? 0.4 + 2.5 * r : 0.0;
    o.species = species;
    o.mown = mown ? 1.0 : 0.0;
    return o;
}

vertex CoverOut coverVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                            constant Uniforms &u [[buffer(1)]],
                            const device CoverBlade *blades [[buffer(2)]],
                            constant uint &segments [[buffer(3)]]) {
    uint leaves = segments == 5u ? kCoverLeaves0 : kCoverLeaves1;
    CoverBlade b = blades[iid / leaves];
    float2 gust = tradeWindGust(u.cloudWind, u.cloudLayer.z, b.root.xy);
    return coverBladeVertex(b, vid, iid % leaves, segments, u.cameraPosition, gust, u.viewProjection);
}

// Prepass with ray-traced shadows: the surface, marked as a tree pixel (two-sided, so the
// sun rays treat it like leaves; within a metre of the ground it takes the ground's).
fragment uint4 coverSurface(CoverOut in [[stage_in]], bool front [[front_facing]]) {
    float3 n = normalize(front ? in.normal : -in.normal);
    float3 p = in.world;
    return uint4(as_type<uint>(p.x), as_type<uint>(p.y), as_type<uint>(p.z),
                 (pack_float_to_snorm2x16(octEncode(n)) & ~kImpostorSurface) | kTreeSurface);
}

fragment void coverDepth(CoverOut in [[stage_in]]) {}

// A blade's colour from root to tip (t), its tint, whether mown or a dry leaf.
float3 coverAlbedo(int species, float t, float tint, float mown, float dead) {
    float3 albedo = mix(kCoverRoot[species], kCoverTip[species], smoothstep(0.0, 0.85, t)) * tint;
    // Mown: the cut leaf's green, not the seed heads' grey and straw.
    if (mown > 0.0) albedo = mix(kCoverLawnRoot, kCoverLawnTip, smoothstep(0.0, 0.85, t)) * tint;
    // About one leaf in six dry and straw-coloured, as in any stand of grass or sedge.
    return mix(albedo, kCoverStraw * tint, dead);
}

// Grass lit as a layer more than as single blades (n: the normal halfway to the ground's, all
// of the way at the root; t: height up the blade), the sun's visibility traced (or from the
// horizon map), lamps, and sun through the blade looking towards a low sun. The blades
// (coverFragment) and their clusters (clusterFragment) both.
float3 coverShade(constant Uniforms &u, float3 albedo, float3 n, float t, float3 world, float2 pixel,
                  texture2d<float> cloudShadows, texture2d<float, access::read> tracedSun,
                  texture2d<float> skyVisibility, texture2d_array<float, access::read> horizons,
                  texture2d<half, access::read> lampLit,
                  const device LampData *lampData, const device uint *lampTiles, float sunlit = 1.0) {
    float occlusion = mix(0.35, 1.0, smoothstep(0.0, 0.6, t));
    float3 l = normalize(u.sunDirection);
    float nDotL = saturate((dot(n, l) + 0.4) / 1.4);
    float cloudSun = cloudSunlight(u, cloudShadows, world);
    float sunVisibility = 0.0;
    if (l.z > -0.01 && cloudSun > 0.01) {
        if (kRayTraced) {
            sunVisibility = tracedSunAt(tracedSun, uint2(pixel));
        } else {
            int side = int(horizons.get_width());
            uint2 cell = uint2(clamp(int2(world.xy / u.cloudLayer.w * float(side)), int2(0), int2(side - 1)));
            float2 bounds;
            float margin = horizonMargin(horizons.read(cell, 0) * M_PI_2_F, horizons.read(cell, 1) * M_PI_2_F,
                                         horizons.read(cell, 2) * M_PI_2_F, horizons.read(cell, 3) * M_PI_2_F, l, bounds);
            sunVisibility = smoothstep(0.0, 1.0, saturate((margin + 0.01) / 0.02));
        }
    }
    sunVisibility *= cloudSun * sunlit;
    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    float sky = saturate(skyVisibility.sample(linear, world.xy / u.cloudLayer.w, level(0)).r);
    float3 color = litSurface(u, albedo, n, nDotL, sunVisibility, sky, occlusion * walkerSkyOcclusion(u, world, float3(0.0, 0.0, 1.0)), cloudSun);
    if (kRayTraced) {
        // Lit as a layer, wrapped like a leaf card's (no relief).
        LampsSeen lamps = lampsSeen(u, lampLit, lampData, lampTiles, pixel, world, n, true);
        color += lampAlbedo(u, albedo) * (lampsOn(u, lamps, world, n, n, true, 1.0) * occlusion);
    }
    // Sun through the blade looking towards a low sun.
    float back = saturate(dot(normalize(world - u.cameraPosition), l));
    float low = 1.0 - smoothstep(0.2, 0.7, l.z);
    color += albedo * u.sunRadiance * (0.6 * sunVisibility * back * back * low * t);
    return color;
}

// Shading: equal depth against the prepass. Colour from root to tip, the root blended into
// the ground (colour, normal and occlusion), and sun through the blade when looking
// towards a low sun.
[[early_fragment_tests]]
fragment float4 coverFragment(CoverOut in [[stage_in]], bool front [[front_facing]],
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
                                const device uint *lampTiles [[buffer(29), function_constant(kRayTraced)]]) {
    float t = saturate(in.t);
    float3 albedo = coverAlbedo(in.species, t, in.tint, in.mown, in.dead);
    float3 blade = normalize(front ? in.normal : -in.normal);
    float3 n = normalize(mix(in.ground, blade, 0.5 * smoothstep(0.0, 0.45, t)));
    float3 color = coverShade(u, albedo, n, t, in.world, in.position.xy, cloudShadows, tracedSun, skyVisibility, horizons, lampLit, lampData, lampTiles);
    return finishSurface(u, skyView, clouds, cloudDistance, color, in.world, in.position.xy);
}

"""
