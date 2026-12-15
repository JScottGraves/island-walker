/// Metal source for fine terrain detail (plan §4.1, TerrainDetail): the surface below the
/// bundle's 10 m grid, generated on the GPU into clipmap levels around the camera. Spliced
/// into terrainShaderSource after the streamed-height functions it builds on.
import IslandCore

let detailShaderSource = """
// One clipmap level: `size`² samples, sample j at world j × spacing (vertices of the
// matching CDLOD level land on samples), stored at texel j mod size so moving the camera
// only rewrites the rows and columns that scroll in.
struct DetailLevel {
    int2 origin;            // first sample index held
    float spacing;          // metres between samples
    int valid;
};

struct DetailParams {
    int levels;             // 0 = finest; level k has spacing cell × 2^(k − levels)
    int size;
    uint seed;
    float seaLevel;
    DetailLevel level[8];
};

struct DetailUpdate {
    int level;
    int oldValid;
    int2 oldOrigin;
};

int2 wrapIndex(int2 j, int n) { return ((j % n) + n) % n; }

bool detailCovers(constant DetailParams &d, int l, float2 xy) {
    DetailLevel L = d.level[l];
    if (L.valid == 0) return false;
    int2 i = int2(floor(xy / L.spacing));
    return all(i >= L.origin) && all(i + 1 < L.origin + d.size);
}

float detailSample(constant DetailParams &d, texture2d_array<float, access::read> detail, int l, float2 xy) {
    float2 s = xy / d.level[l].spacing;
    float2 s0 = floor(s);
    float2 f = s - s0;
    int2 i = int2(s0);
    int n = d.size;
    // One wrap (integer remainders are slow on the GPU), its neighbour by a compare.
    uint2 a = uint2(wrapIndex(i, n));
    uint2 b = select(a + 1u, uint2(0u), a + 1u >= uint(n));
    float h00 = detail.read(a, uint(l)).r;
    float h10 = detail.read(uint2(b.x, a.y), uint(l)).r;
    float h01 = detail.read(uint2(a.x, b.y), uint(l)).r;
    float h11 = detail.read(b, uint(l)).r;
    return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

// Surface `l` of the whole chain: detail level l while l < d.levels, else data level
// l − d.levels. A detail level that doesn't hold xy (yet) hands over to the next one up.
float chainHeight(constant TerrainParams &t, constant DetailParams &d,
                  texture2d_array<float, access::read> detail, const device int *pages,
                  texture2d_array<ushort, access::read> tiles, int l, float2 xy) {
    for (; l < d.levels; l++) {
        if (detailCovers(d, l, xy)) return detailSample(d, detail, l, xy);
    }
    return levelHeight(t, pages, tiles, min(l - d.levels, t.levels - 1), xy);
}

// The surface a LOD-`lod` vertex sits on, blended into the next LOD's as it morphs.
float surfaceHeight(constant TerrainParams &t, constant DetailParams &d,
                    texture2d_array<float, access::read> detail, const device int *pages,
                    texture2d_array<ushort, access::read> tiles, int lod, float morph, float2 xy) {
    if (lod >= d.levels) return terrainHeight(t, pages, tiles, lod - d.levels, morph, xy);
    float h = chainHeight(t, d, detail, pages, tiles, lod, xy);
    if (morph > 0.0) h = mix(h, chainHeight(t, d, detail, pages, tiles, lod + 1, xy), morph);
    return h;
}

// ---- Generating the detail ----

uint detailHash(int2 p, uint seed) {
    uint h = uint(p.x) * 0x8da6b343u + uint(p.y) * 0xd8163841u + seed * 0xcb1ab31fu;
    h ^= h >> 16; h *= 0x7feb352du;
    h ^= h >> 15; h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

float hashUnit(uint h) { return float(h >> 8) * (1.0 / 16777216.0); }

// Gradient noise, roughly in [−1, 1], lattice spacing 1.
float gradientNoise(float2 p, uint seed) {
    float2 i = floor(p);
    float2 f = p - i;
    int2 c = int2(i);
    float2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float4 g;
    for (int k = 0; k < 4; k++) {
        int2 o = int2(k & 1, k >> 1);
        float a = hashUnit(detailHash(c + o, seed)) * 6.2831853;
        g[k] = dot(float2(cos(a), sin(a)), f - float2(o));
    }
    return 1.4 * mix(mix(g.x, g.y, u.x), mix(g.z, g.w, u.x), u.y);
}

// How much of an octave of wavelength `lambda` a level can hold: none at or below
// `lambdaMin` (twice its spacing), all of it from twice that.
float band(float lambda, float lambdaMin) { return saturate(lambda / lambdaMin - 1.0); }

// Each octave turned by ~37° so lattice directions don't line up across octaves.
constant float2x2 kOctaveTurn = float2x2(float2(0.8, 0.6), float2(-0.6, 0.8));

// Broken rock and rough lava: ridged noise, sharp crests and blocky hollows, 12 m down.
float rockRelief(float2 xy, float lambdaMin, uint seed) {
    float sum = 0.0, amp = 1.0, lambda = 12.0;
    float2 p = xy;
    for (int o = 0; o < 7 && lambda > lambdaMin; o++) {
        float n = 1.0 - abs(gradientNoise(p / lambda, seed + uint(o)));
        sum += amp * band(lambda, lambdaMin) * (n * n - 0.5);
        amp *= 0.55;
        lambda *= 0.5;
        p = kOctaveTurn * p;
    }
    return sum;
}

// ---- Basalt on bare rock (research/pali-rock.md, option C) ----
// Lava piles up in flows a few metres thick; erosion leaves their edges as ledges and
// risers, cooling joints split them into blocks, and dikes of harder rock stand proud.

// Stacked flows: a soft terrace on the height `h`, layers ~2–6 m thick (varying up the
// face) and wavering ±2 m, so a face of slope `slope` gets ledges a quarter as steep and
// risers four times as steep between them. An offset (m) a metre or so either way;
// `weight` 0…1. The riser's width on the ground (its layer over the slope) decides which
// levels can hold it.
float rockBenches(float h, float2 xy, float slope, float weight, float lambdaMin, uint seed) {
    const float layer = 4.2;
    float riser = layer / max(slope, 0.5);
    float amp = weight * band(riser, lambdaMin);
    if (amp <= 0.0) return 0.0;
    float hw = h + 2.0 * gradientNoise(xy / 40.0, seed + 41u);
    // Layer counted up the warped height: thicker and thinner flows, but never a function of
    // the height times the place (which would tilt the layers on a long face).
    float u = hw / layer + 0.3 * gradientNoise(float2(hw / 9.0, 0.37), seed + 40u);
    float f = fract(u);
    float s = smoothstep(0.7, 1.0, f);
    return amp * 0.75 * layer * (s - f + 0.35);
}

// Cooling joints: blocks about 3.5 m across (a jittered grid's Voronoi cells), each a little
// higher or lower, cracks half a metre deep between them. Continuous: both sides of a crack
// meet at its bottom.
float jointBlocks(float2 xy, float lambdaMin, uint seed) {
    const float cell = 3.5;
    float amp = band(cell, lambdaMin);
    if (amp <= 0.0) return 0.0;
    float2 q = xy / cell;
    int2 c0 = int2(floor(q));
    float f1 = 1e9, f2 = 1e9;
    uint nearest = 0u;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            int2 c = c0 + int2(i, j);
            uint hh = detailHash(c, seed + 50u);
            float2 o = float2(c) + 0.15 + 0.7 * float2(hashUnit(hh), hashUnit(detailHash(c, seed + 51u)));
            float dd = distance(q, o);
            if (dd < f1) { f2 = f1; f1 = dd; nearest = hh; }
            else if (dd < f2) f2 = dd;
        }
    }
    float block = 0.5 * (hashUnit(nearest * 747796405u + 1u) - 0.5);
    float edge = smoothstep(0.0, 0.1, (f2 - f1) * cell / 3.5);
    return amp * mix(-0.5, block, edge);
}

// Dikes: narrow walls of harder rock (1–2 m wide, up to ~1.8 m proud) along the rift's
// direction, where noise stretched 7:1 along it crosses zero.
float dikeFins(float2 xy, float lambdaMin, uint seed) {
    float amp = band(4.0, lambdaMin);
    if (amp <= 0.0) return 0.0;
    float2 q = float2(0.82 * xy.x + 0.57 * xy.y, -0.57 * xy.x + 0.82 * xy.y);
    float n = gradientNoise(float2(q.x / 130.0, q.y / 18.0), seed + 60u);
    float r = 1.0 - smoothstep(0.0, 0.07, abs(n));
    return amp * 1.8 * r * (2.0 - r);
}

// Soil hummocks and, from about 2 m down, clumpy tussocks: soft fBm turning billowy
// (rounded tops, sharp creases between) in the small octaves, 8 m down.
float soilRelief(float2 xy, float lambdaMin, uint seed) {
    float sum = 0.0, amp = 1.0, lambda = 8.0;
    float2 p = xy;
    for (int o = 0; o < 7 && lambda > lambdaMin; o++) {
        float n = gradientNoise(p / lambda, seed + 16u + uint(o));
        if (lambda < 2.5) n = 1.2 * (0.6 - abs(n));
        sum += amp * band(lambda, lambdaMin) * n;
        amp *= lambda < 2.5 ? 0.75 : 0.55;
        lambda *= 0.5;
        p = kOctaveTurn * p;
    }
    return sum;
}

// Rills and small gullies running straight downhill: noise stretched 4:1 along the
// slope, whose zero lines become narrow grooves. Coordinates turn with the slope only in
// eight fixed steps (blending the two nearest), since turning them continuously would
// shear the pattern by kilometres this far from the origin.
float gullies(float2 xy, float2 downhill, float lambdaMin, uint seed) {
    float k = atan2(downhill.y, downhill.x) / (M_PI_F / 8.0);
    float k0 = floor(k);
    float w = k - k0;
    float sum = 0.0;
    for (int j = 0; j < 2; j++) {
        int turn = ((int(k0) + j) % 8 + 8) % 8;
        float a = float(turn) * (M_PI_F / 8.0);
        float2 along = float2(cos(a), sin(a));
        float2 q = float2(dot(xy, along), dot(xy, float2(-along.y, along.x)));
        float groove = 0.0, amp = 1.0, lambda = 6.0;
        for (int o = 0; o < 3 && lambda > lambdaMin; o++) {
            float r = 1.0 - abs(gradientNoise(float2(q.x / (4.0 * lambda), q.y / lambda), seed + 32u + uint(turn * 4 + o)));
            groove -= amp * band(lambda, lambdaMin) * r * r * r * r;
            amp *= 0.5;
            lambda *= 0.5;
        }
        sum += (j == 0 ? 1.0 - w : w) * groove;
    }
    return sum;
}

// Loose boulders, 0.3–1.1 m in radius, mostly small: at most one per 3 m cell, kept where
// a hash falls under `density`. Each has a lumpy outline, a flattened top, a faceted
// surface and its base sunk into the ground; the tallest wins where they touch.
float boulders(float2 xy, float density, float lambdaMin, uint seed) {
    const float cell = 3.0;
    int2 c = int2(floor(xy / cell));
    float h = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int2 k = c + int2(dx, dy);
            uint r = detailHash(k, seed + 64u);
            if (hashUnit(r) >= density) continue;
            float2 centre = (float2(k) + float2(hashUnit(r * 0x9e3779b9u), hashUnit(r * 0x85ebca6bu))) * cell;
            float u = hashUnit(r * 0xc2b2ae35u);
            float radius = mix(0.3, 1.1, u * u);
            float weight = band(2.0 * radius, lambdaMin);
            if (weight <= 0.0) continue;
            float2 q = (xy - centre) / radius;
            if (length_squared(q) > 2.0) continue;
            uint own = r * 0x27d4eb2fu;
            // Lumpy outline and facets, both at the boulder's own scale.
            float d2 = length_squared(q) * (1.0 + 0.45 * gradientNoise(q * 1.3, own));
            if (d2 >= 1.0) continue;
            float facets = 1.0 - abs(gradientNoise(q * 2.2, own + 1u));
            float dome = min(sqrt(1.0 - d2), 0.75) * (0.8 + 0.3 * facets);
            float stone = radius * (0.75 * dome - 0.15);
            h = max(h, weight * stone);
        }
    }
    return h;
}

// Catmull-Rom weights and their derivatives for the four samples around t ∈ [0, 1).
float4 crWeights(float t) {
    float t2 = t * t, t3 = t2 * t;
    return float4(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2);
}

float4 crSlopes(float t) {
    float t2 = t * t;
    return float4(-1.5 * t2 + 2.0 * t - 0.5, 4.5 * t2 - 5.0 * t, -4.5 * t2 + 4.0 * t + 0.5, 1.5 * t2 - t);
}

// The baked surface under fine detail: Catmull-Rom through the level-0 samples (smooth,
// and through every sample, unlike the bilinear surface drawn further out), with its
// gradient and the sum of second differences (m; > 0 in hollows, < 0 on crests).
struct BaseSurface {
    float height;
    float2 gradient;
    float curvature;
};

BaseSurface baseSurface(constant TerrainParams &t, const device int *pages,
                        texture2d_array<ushort, access::read> tiles, float2 xy) {
    float2 s = xy / t.cellMetres - 0.5;
    float2 s0 = floor(s);
    float2 f = s - s0;
    int2 i = int2(s0) - 1;
    float p[4][4];
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            p[y][x] = t.heightOffset + t.heightScale * rawHeight(t, pages, tiles, 0, i + int2(x, y));
        }
    }
    float4 wx = crWeights(f.x), wy = crWeights(f.y), dx = crSlopes(f.x), dy = crSlopes(f.y);
    BaseSurface b;
    b.height = 0.0;
    b.gradient = float2(0.0);
    for (int y = 0; y < 4; y++) {
        float4 row = float4(p[y][0], p[y][1], p[y][2], p[y][3]);
        b.height += wy[y] * dot(wx, row);
        b.gradient.x += wy[y] * dot(dx, row);
        b.gradient.y += dy[y] * dot(wx, row);
    }
    b.gradient /= t.cellMetres;
    float c11 = p[1][0] + p[1][2] + p[0][1] + p[2][1] - 4.0 * p[1][1];
    float c12 = p[1][1] + p[1][3] + p[0][2] + p[2][2] - 4.0 * p[1][2];
    float c21 = p[2][0] + p[2][2] + p[1][1] + p[3][1] - 4.0 * p[2][1];
    float c22 = p[2][1] + p[2][3] + p[1][2] + p[3][2] - 4.0 * p[2][2];
    b.curvature = mix(mix(c11, c12, f.x), mix(c21, c22, f.x), f.y);
    return b;
}

""" + RockCover.metal + """
// The bake's bare-rock propensity (RockCover.propensity, the bundle's "rock" channel) and
// crest wind exposure (its "exposure" channel) at xy.
float2 rockMaps(constant TerrainParams &t, texture2d<float> rockMap, float2 xy) {
    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    return rockMap.sample(linear, xy / t.domainSize, level(0)).rg;
}

float rockPropensity(constant TerrainParams &t, texture2d<float> rockMap, float2 xy) {
    return rockMaps(t, rockMap, xy).x;
}

// RockCover.knife on data level `level` (bilinear): along each axis how far the ground falls
// on the lower side of a crest within r, over r, the two combined as a vector.
float crestKnife(constant TerrainParams &t, const device int *pages, texture2d_array<ushort, access::read> tiles,
                 int level, float2 xy, float r) {
    float c = levelHeight(t, pages, tiles, level, xy);
    float kx = max(0.0, min(c - levelHeight(t, pages, tiles, level, xy - float2(r, 0.0)),
                            c - levelHeight(t, pages, tiles, level, xy + float2(r, 0.0)))) / r;
    float ky = max(0.0, min(c - levelHeight(t, pages, tiles, level, xy - float2(0.0, r)),
                            c - levelHeight(t, pages, tiles, level, xy + float2(0.0, r)))) / r;
    return length(float2(kx, ky));
}

constant float kCrestRadius = \(RockCover.crestRadius);

// Bare rock on the 10 m surface (RockCover): slope from the base surface b at xy, crests over
// kCrestRadius. What every consumer near the camera reads, so plants, grass, ground textures
// and fine relief agree on where the rock is.
float baseRock(constant TerrainParams &t, const device int *pages, texture2d_array<ushort, access::read> tiles,
               BaseSurface b, float2 xy, float propensity) {
    return rockCover(propensity, length(b.gradient), crestKnife(t, pages, tiles, 0, xy, kCrestRadius));
}

// Bare rock (x) and crest band (y, RockCover.crestBand) on the 10 m surface, as baseRock,
// sharing the crest's samples.
float2 groundRock(constant TerrainParams &t, const device int *pages, texture2d_array<ushort, access::read> tiles,
                  texture2d<float> rockMap, BaseSurface b, float2 xy) {
    float2 m = rockMaps(t, rockMap, xy);
    float crest = crestKnife(t, pages, tiles, 0, xy, kCrestRadius);
    return float2(rockCover(m.x, length(b.gradient), crest), crestBand(crest, m.y));
}

// Whether a plant or blade at a hash `r` (0…1) gives way to rock: all of them on bare rock, a
// few left in the cracks at middling cover (`cracks`: the share kept where cover is 0.5).
// RockCover.clears on the CPU (the walker's tree trunks).
bool rockClears(float rock, float r, float cracks) {
    return r < smoothstep(0.15, 0.85, rock) * (1.0 + (1.0 - 2.0 * abs(rock - 0.5)) * (1.0 - 2.0 * cracks));
}

// Over this many metres outside a structure's graded box the generated relief comes back
// (StructureMap: the edge distance), so a runway's shoulder doesn't end at a seam.
constant float kGradeFade = 6.0;

// The fine surface at xy, holding wavelengths down to `lambdaMin`. What it adds follows
// the baked island: broken rock on steep ground, crests, hard and dry rock; soft soil
// hummocks elsewhere; rills down hillsides, deepest where it rains most; smooth sediment
// on valley floors and along streams; nothing on beaches or under the sea. Inside a
// structure's graded zones it is the grade line exactly (no noise, none of the baked
// heights' 7 cm steps), the relief easing back in over kGradeFade outside them.
float detailHeight(constant TerrainParams &t, constant DetailParams &d, const device int *pages,
                   texture2d_array<ushort, access::read> tiles,
                   texture2d<float> rainMap, texture2d<float> drainageMap, texture2d<float> hardnessMap,
                   texture2d<float> rockMap, const device uchar *structures, float2 xy, float lambdaMin) {
    StructureSample built = structureAt(structures, xy);
    bool nearGrade = built.structure >= 0 && built.edge < kGradeFade;
    if (nearGrade && built.edge <= 0.0) return built.gradeHeight;
    BaseSurface b = baseSurface(t, pages, tiles, xy);
    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    float2 uv = xy / t.domainSize;
    float rain = rainMap.sample(linear, uv, level(0)).r;          // m a year
    float logArea = drainageMap.sample(linear, uv, level(0)).r;   // log10 m² upstream
    float hardness = hardnessMap.sample(linear, uv, level(0)).r;

    float above = b.height - d.seaLevel;
    float slope = length(b.gradient);
    float steep = smoothstep(0.25, 1.0, slope);
    float crest = smoothstep(0.3, 3.0, -b.curvature);
    float hollow = smoothstep(0.3, 3.0, b.curvature);
    float stream = smoothstep(5.0, 6.5, logArea);
    float valleyFloor = saturate(max(stream, hollow) * (1.0 - steep));
    float wet = smoothstep(1.0, 4.0, rain);
    float rock = saturate(steep + 0.5 * crest + 0.35 * (1.0 - wet) * smoothstep(0.03, 0.2, slope));
    rock *= mix(0.6, 1.0, saturate((hardness - 0.4) / 0.8)) * (1.0 - 0.8 * valleyFloor);
    // The bare rock the ground textures and plants see (RockCover) is broken rock here too,
    // shaped as basalt: benches on its faces, joint blocks, dikes where the rock is hard.
    float bare = baseRock(t, pages, tiles, b, xy, rockPropensity(t, rockMap, xy));
    rock = max(rock, bare);
    float basalt = smoothstep(0.3, 0.8, bare);
    // Above the beach, or on a sea cliff; fading out a few metres under water.
    float land = max(smoothstep(0.5, 4.0, above), steep) * smoothstep(-3.0, 0.0, above);

    float rockAmp = 0.8 * rock * (1.0 - 0.5 * basalt);
    float soilAmp = 0.22 * (1.0 - rock) * (1.0 - 0.5 * valleyFloor);
    float gullyAmp = 0.6 * smoothstep(0.08, 0.4, slope) * (1.0 - smoothstep(1.3, 2.2, slope))
                   * mix(0.5, 1.0, wet) * (1.0 - valleyFloor);
    float boulderDensity = (0.015 + 0.3 * rock) * (1.0 - smoothstep(1.2, 2.0, slope));

    uint seed = d.seed;
    float h = 0.0;
    if (rockAmp > 0.01) h += rockAmp * rockRelief(xy, lambdaMin, seed);
    if (basalt > 0.01) {
        h += rockBenches(b.height, xy, slope, basalt * smoothstep(0.3, 0.9, slope), lambdaMin, seed);
        h += basalt * jointBlocks(xy, lambdaMin, seed);
        float dikes = smoothstep(0.95, 1.2, hardness);
        if (dikes > 0.01) h += basalt * dikes * dikeFins(xy, lambdaMin, seed);
    }
    if (soilAmp > 0.01) h += soilAmp * soilRelief(xy, lambdaMin, seed);
    if (gullyAmp > 0.01 && slope > 1e-3) h += gullyAmp * gullies(xy, b.gradient, lambdaMin, seed);
    if (land > 0.0) h += boulders(xy, boulderDensity * land, lambdaMin, seed);
    if (nearGrade) {
        // The baked bank already leaves the grade line here; within the first 3 m the base
        // eases off the exact line, and the relief fades back in over the whole band.
        float base = mix(built.gradeHeight, b.height, smoothstep(0.0, 3.0, built.edge));
        return base + land * h * smoothstep(0.0, kGradeFade, built.edge);
    }
    return b.height + land * h;
}

// Fills the samples of detail level `u.level` that scrolled into it (all of them when it
// held nothing before). One thread per texel.
kernel void detailUpdate(uint2 gid [[thread_position_in_grid]],
                         constant TerrainParams &t [[buffer(0)]],
                         constant DetailParams &d [[buffer(1)]],
                         constant DetailUpdate &u [[buffer(2)]],
                         const device int *pages [[buffer(3)]],
                         texture2d_array<ushort, access::read> tiles [[texture(0)]],
                         texture2d_array<float, access::write> detail [[texture(1)]],
                         texture2d<float> rainMap [[texture(2)]],
                         texture2d<float> drainageMap [[texture(3)]],
                         texture2d<float> hardnessMap [[texture(4)]],
                         texture2d<float> rockMap [[texture(5)]],
                         const device uchar *structures [[buffer(20)]]) {
    int n = d.size;
    if (int(gid.x) >= n || int(gid.y) >= n) return;
    DetailLevel L = d.level[u.level];
    int2 j = L.origin + wrapIndex(int2(gid) - L.origin, n);
    if (u.oldValid != 0 && all(j >= u.oldOrigin) && all(j < u.oldOrigin + n)) return;
    float h = detailHeight(t, d, pages, tiles, rainMap, drainageMap, hardnessMap, rockMap, structures,
                           float2(j) * L.spacing, 2.0 * L.spacing);
    detail.write(float4(h, 0.0, 0.0, 0.0), gid, uint(u.level));
}
"""
