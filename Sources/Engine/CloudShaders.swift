/// Metal source for the trade-wind cloud layer (research/clouds.md): a 2.5D cloud layer
/// in the Horizon Zero Dawn / Frostbite style. A compute pass marches it at reduced
/// resolution up to the terrain depth, a second pass blends each frame into a history
/// (temporal accumulation, which turns the per-pixel step jitter into smooth cloud), and
/// the sky and terrain shaders composite the result in HDR before tone mapping.
///
/// Where clouds are comes from islandgen's baked orographic coverage (standing over the
/// windward slopes and crest) plus drifting ocean cumulus; a height profile between the
/// cloud base and the trade-wind inversion shapes them; noise textures advected with the
/// trade wind give the shapes and erode the edges (research/clouds.md §13: Perlin–Worley shapes, Worley
/// erosion of the rim chosen by pixel footprint, wisps low and billows high). Lighting: sun through a short light march with dual-lobe
/// Henyey–Greenstein and Wrenninge multiple-scattering octaves, sky and ground ambient,
/// Hillaire's energy-conserving step integration. Inserted after `Uniforms` and the sky
/// helpers in the terrain shader.
let cloudShaderSource = """

constant float kEarthRadius = 6360000.0;
// Cumulus extinction per metre at full density (~40 m visibility inside a dense cloud core).
constant float kCloudExtinction = 0.025;
// Noise tiles (metres): the Perlin–Worley shape texture repeats every kCloudShapeTile,
// the Worley edge erosion every kCloudDetailTile, and the same Worley texture swings the
// coverage of big clouds every kCloudBankTile.
constant float kCloudShapeTile = 4000.0;
constant float kCloudDetailTile = 700.0;
constant float kCloudBankTile = 6300.0;
// The light march and shadow map sample the shape at kCloudLightScale, without edge
// erosion, but fine enough that the shape keeps its gaps (a blurred, uniform shape lets
// less light into the cloud, since transmittance is convex in density).
constant float kCloudLightScale = 100.0;
// Angle one cloud texel subtends (≤360 rows over a 60° view), for footprints.
constant float kCloudPixelAngle = 0.003;

float cloudHash(float3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float valueNoise(float3 x) {
    float3 i = floor(x);
    float3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(cloudHash(i + float3(0, 0, 0)), cloudHash(i + float3(1, 0, 0)), f.x),
                   mix(cloudHash(i + float3(0, 1, 0)), cloudHash(i + float3(1, 1, 0)), f.x), f.y),
               mix(mix(cloudHash(i + float3(0, 0, 1)), cloudHash(i + float3(1, 0, 1)), f.x),
                   mix(cloudHash(i + float3(0, 1, 1)), cloudHash(i + float3(1, 1, 1)), f.x), f.y), f.z);
}

float fbm3(float3 p, int octaves) {
    float sum = 0.0, amplitude = 0.5, norm = 0.0;
    for (int k = 0; k < octaves; k++) {
        sum += amplitude * valueNoise(p);
        norm += amplitude;
        p = p * 2.03 + float3(17.1, 9.3, 4.7);
        amplitude *= 0.5;
    }
    return sum / norm;
}

float remapRange(float v, float lo, float hi, float newLo, float newHi) {
    return newLo + (v - lo) / max(hi - lo, 1e-4) * (newHi - newLo);
}

// Tileable noise for the cloud textures, baked once at start (Schneider 2015).
float3 tileHash(float3 cell, float period) {
    uint3 q = uint3(int3(cell - period * floor(cell / period)));
    q = q * uint3(1597334673u, 3812015801u, 2798796415u);
    q = (q.x ^ q.y ^ q.z) * uint3(1597334673u, 3812015801u, 2798796415u);
    return float3(q) * (1.0 / 4294967295.0);
}

// Gradient noise repeating every `period` cells, roughly in [-1, 1].
float tileGradient(float3 x, float period) {
    float3 i = floor(x), f = fract(x);
    float3 w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float c[8];
    for (int k = 0; k < 8; k++) {
        float3 o = float3(float(k & 1), float((k >> 1) & 1), float(k >> 2));
        float3 g = normalize(tileHash(i + o, period) * 2.0 - 1.0 + 1e-4);
        c[k] = dot(g, f - o);
    }
    return mix(mix(mix(c[0], c[1], w.x), mix(c[2], c[3], w.x), w.y),
               mix(mix(c[4], c[5], w.x), mix(c[6], c[7], w.x), w.y), w.z) * 1.6;
}

// Inverted Worley noise (1 at the feature points, falling away between them).
float tileWorley(float3 x, float period) {
    float3 i = floor(x), f = fract(x);
    float nearest = 1e4;
    for (int z = -1; z <= 1; z++)
        for (int y = -1; y <= 1; y++)
            for (int k = -1; k <= 1; k++) {
                float3 o = float3(float(k), float(y), float(z));
                float3 d = o + tileHash(i + o, period) - f;
                nearest = min(nearest, dot(d, d));
            }
    return 1.0 - saturate(sqrt(nearest));
}

float worleyFbm(float3 p, float frequency) {
    return tileWorley(p * frequency, frequency) * 0.625
         + tileWorley(p * frequency * 2.0, frequency * 2.0) * 0.25
         + tileWorley(p * frequency * 4.0, frequency * 4.0) * 0.125;
}

// Shape texture: R Perlin–Worley (billowy, connected), GBA Worley fBm at 4, 8, 16 cells.
kernel void cloudShapeNoise(texture3d<float, access::write> out [[texture(0)]],
                            uint3 g [[thread_position_in_grid]]) {
    uint n = out.get_width();
    if (any(g >= n)) return;
    float3 p = (float3(g) + 0.5) / float(n);
    float perlin = 0.0, amplitude = 1.0, frequency = 4.0;
    for (int k = 0; k < 6; k++) {
        perlin += amplitude * tileGradient(p * frequency, frequency);
        frequency *= 2.0;
        amplitude *= 0.55;
    }
    // Billowy Perlin, dilated by inverted Worley (Schneider 2017: remap(perlin, 1 - worley, 1, 0, 1)).
    perlin = abs(saturate(0.5 + 0.25 * perlin) * 2.0 - 1.0);
    float w0 = worleyFbm(p, 4.0), w1 = worleyFbm(p, 8.0), w2 = worleyFbm(p, 16.0);
    float perlinWorley = saturate(remapRange(perlin, w0 - 1.0, 1.0, 0.0, 1.0));
    out.write(float4(perlinWorley, w0, w1, w2), g);
}

// Edge-detail texture: Worley fBm at 2, 4 and 8 cells; A a second, offset layer that
// warps the others' coordinates (a cheap stand-in for curl noise).
kernel void cloudDetailNoise(texture3d<float, access::write> out [[texture(0)]],
                             uint3 g [[thread_position_in_grid]]) {
    uint n = out.get_width();
    if (any(g >= n)) return;
    float3 p = (float3(g) + 0.5) / float(n);
    out.write(float4(worleyFbm(p, 2.0), worleyFbm(p, 4.0), worleyFbm(p, 8.0),
                     0.5 + 0.5 * tileGradient(p * 4.0 + 11.0, 4.0)), g);
}

// Cloud cover at a ground position: baked orographic cloud, which stays put over the
// terrain, or drifting ocean cumulus, whichever is more.
float cloudCoverage(constant Uniforms &u, texture2d<float> cloudMap, float2 xy) {
    constexpr sampler s(filter::linear, address::clamp_to_zero);
    float clock = u.cloudLayer.z;
    float orographic = cloudMap.sample(s, xy / u.cloudLayer.w).r * u.cloudWind.z;
    float2 drift = xy - u.cloudWind.xy * clock;
    float field = fbm3(float3(drift / 6000.0, 0.37), 2);
    float cumulus = 0.55 * smoothstep(0.52, 0.72, field);
    // Even the cap cloud on the crest has breaks in it.
    return min(max(orographic, cumulus), 0.88);
}

// Height above the sea of a point, on a curved Earth centred below the camera's x, y.
float altitude(constant Uniforms &u, float3 p) {
    float2 d = p.xy - u.cameraPosition.xy;
    float r = length(float3(d, p.z + kEarthRadius));
    return r - kEarthRadius;
}

// Cloud density at a world position (0 outside the layer). `scale` is the smallest feature
// worth drawing there, in metres (a texel's footprint, or a light-march step): it picks the
// noise mips and fades each erosion octave in and out over a range rather than at a seam.
// `erode` is false for the light march and shadows, which need only the bulk shape.
float cloudDensity(constant Uniforms &u, texture2d<float> cloudMap, texture3d<float> shapeNoise,
                   texture3d<float> detailNoise, float3 p, float scale, bool erode) {
    float base = u.cloudLayer.x, top = u.cloudLayer.y;
    float h = altitude(u, p);
    if (h < base || h > top) return 0.0;
    float coverage = cloudCoverage(u, cloudMap, p.xy);
    if (coverage < 0.02) return 0.0;
    // Heavier cover grows taller towards the inversion; tops flatten under it.
    float localTop = base + (top - base) * mix(0.35, 1.0, coverage);
    float hn = (h - base) / max(localTop - base, 1.0);
    if (hn > 1.0) return 0.0;
    float profile = saturate(hn / 0.12) * saturate((1.0 - hn) / 0.3);
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat);
    // The air streams through the standing cloud: only the texture moves with the wind.
    float3 q = float3(p.xy - u.cloudWind.xy * u.cloudLayer.z, h);
    float shapeLod = clamp(log2(scale * float(shapeNoise.get_width()) / kCloudShapeTile), 0.0, 6.0);
    float4 n = shapeNoise.sample(s, q / kCloudShapeTile, level(shapeLod));
    float worley = n.g * 0.625 + n.b * 0.25 + n.a * 0.125;
    float shape = saturate(remapRange(n.r, worley - 1.0, 1.0, 0.0, 1.0));
    // Matched to the spread of the value noise the coverage was tuned for (its quantiles
    // from 10% to 99% agree within 0.02), so a coverage of c still fills about c of the sky.
    shape = saturate(shape * 1.762 - 0.613) * profile;
    // Big clouds are ragged at the kilometre scale as well (Lovejoy 1982): cut the
    // coverage by up to all of it over cells of 0.8–3 km, so banks get bays, gaps and towers.
    // It barely raises coverage elsewhere, since that merged separate cumulus into one
    // mass; multiplicative, so clear sky stays clear. It shapes the bulk cloud, so the
    // light march and shadows see it too.
    if (shape <= 1.0 - 1.2 * coverage) return 0.0;  // clear even at the largest swing
    float bankLod = clamp(log2(scale * float(detailNoise.get_width()) / kCloudBankTile), 0.0, 5.0);
    float3 bank = detailNoise.sample(s, q / kCloudBankTile + float3(0.31, 0.17, 0.53), level(bankLod)).rgb;
    // Median 0.48 and spread 0.10 of this Worley mix, measured on the baked noise.
    float swing = clamp((bank.r * 0.6 + bank.g * 0.4 - 0.48) / 0.10, -2.5, 2.5);
    coverage = saturate(coverage * (1.0 + (swing < 0.0 ? 0.4 : 0.08) * swing));
    float d = saturate(remapRange(shape, 1.0 - coverage, 1.0, 0.0, 1.0));
    float fade = 1.0 - smoothstep(kCloudDetailTile / 16.0, kCloudDetailTile / 8.0, scale);
    if (erode && fade > 0.0 && d > 0.0 && d < 0.9) {
        // Erode the rim, not the core (Schneider 2015/2017; edges mix with dry air, the core
        // doesn't: Heus & Jonker 2008). Warp the detail so edges swirl and tear. Fades out
        // once a texel spans its finest Worley cells (tile / 8).
        float lod = clamp(log2(scale * float(detailNoise.get_width()) / kCloudDetailTile), 0.0, 5.0);
        float3 dq = q / kCloudDetailTile;
        float warp = detailNoise.sample(s, dq * 0.37, level(lod)).a;
        dq += (warp - 0.5) * float3(0.6, 0.6, 0.3);
        float3 w = detailNoise.sample(s, dq, level(lod)).rgb;
        float fine = w.r * 0.625 + w.g * 0.25 + w.b * 0.125;
        // Inverted Worley low in the cloud tears it into wisps; plain Worley higher up
        // leaves rounded billows (Schneider 2015).
        float erosion = mix(1.0 - fine, fine, saturate(hn * 4.0));
        d = saturate(remapRange(d, 0.45 * fade * erosion, 1.0, 0.0, 1.0));
    }
    // Real cumulus edges are abrupt: liquid water appears within metres of the boundary.
    // Seen from outside, raise thin density so an edge goes from clear to solid quickly
    // instead of through a few hundred metres of haze (Nubis³ sharpens low densities the
    // same way). Not within ~300 m of the camera, where a walker in the cloud should still
    // see through its thin parts, nor in the light march.
    float sharpen = erode ? smoothstep(1.0, 3.0, scale) : 0.0;
    return d > 0.0 ? pow(d, mix(1.0, 0.4, sharpen)) : 0.0;
}

float henyeyGreenstein(float c, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * M_PI_F * pow(1.0 + g2 - 2.0 * g * c, 1.5));
}

// Distances along a ray where it is inside the spherical shell between radii r0 and r1
// around the Earth's centre (the cloud layer): returns (enter, exit), exit < enter if none.
float2 shellSegment(float3 origin, float3 dir, float r0, float r1) {
    float b = dot(origin, dir);
    float c0 = dot(origin, origin) - r0 * r0;
    float c1 = dot(origin, origin) - r1 * r1;
    float d1 = b * b - c1;
    if (d1 < 0.0) return float2(1.0, 0.0);
    float outerFar = -b + sqrt(d1), outerNear = -b - sqrt(d1);
    float d0 = b * b - c0;
    float innerNear = 1e12, innerFar = -1e12;
    if (d0 >= 0.0) { innerNear = -b - sqrt(d0); innerFar = -b + sqrt(d0); }
    float r = length(origin);
    if (r < r0) {
        // Below the base: from the base up to the top.
        return float2(innerFar, outerFar);
    } else if (r < r1) {
        // Inside the layer: to the top, or down to the base if the ray hits it first.
        float exitAt = (d0 >= 0.0 && innerNear > 0.0) ? innerNear : outerFar;
        return float2(0.0, exitAt);
    } else {
        // Above: from the top down to the base (or out again).
        if (outerNear < 0.0) return float2(1.0, 0.0);
        float exitAt = (d0 >= 0.0 && innerNear > 0.0) ? innerNear : outerFar;
        return float2(outerNear, exitAt);
    }
}

struct CloudResult {
    float3 light;         // in-scattered radiance, before haze
    float transmittance;
    float distance;       // transmittance-weighted distance to the cloud
};

// Marches the cloud layer from the camera along `dir` up to `maxDistance` (the terrain,
// or far away for the sky). Radiance is in the renderer's display units (π · k · L).
CloudResult marchClouds(constant Uniforms &u, texture2d<float> cloudMap, texture3d<float> shapeNoise,
                        texture3d<float> detailNoise, float3 dir, float maxDistance, float2 pixel) {
    CloudResult result;
    result.light = 0.0;
    result.transmittance = 1.0;
    result.distance = maxDistance;
    float3 origin = float3(0.0, 0.0, u.cameraPosition.z + kEarthRadius);
    float2 seg = shellSegment(origin, dir, kEarthRadius + u.cloudLayer.x, kEarthRadius + u.cloudLayer.y);
    float start = max(seg.x, 0.0);
    float end = min(min(seg.y, maxDistance), 120000.0);
    if (end <= start) return result;

    float3 l = normalize(u.sunDirection);
    float cosTheta = dot(dir, l);
    float3 sun = u.sunRadiance * M_PI_F;
    float3 skyUp = skyIrradiance(u, float3(0.0, 0.0, 1.0));
    // What the ground below bounces up: green land or dark sea, lit by sun and sky.
    float3 ground = float3(0.05, 0.07, 0.06) * (u.sunRadiance * max(l.z, 0.0) + skyUp);
    // Light inside a cloud has scattered many times: most of the sky's blue is washed out.
    float skyLum = dot(skyUp, float3(0.2126, 0.7152, 0.0722));
    float3 skyNeutral = mix(skyUp, float3(skyLum), 0.6);

    end = min(end, start + 60000.0);
    if (end <= start) return result;
    // Steps of ~1.25% of the distance (15–300 m), so a cloud lobe gets several samples at any
    // range: a few long fixed steps sliced distant banks into regular ridges. Empty air is
    // crossed two steps at a time; the first hit backs up and re-enters at the short step,
    // which holds until several samples in a row come up empty (Schneider 2017). Longer
    // skips jumped thin slices of banks seen edge-on and tore them into horizontal bars.
    // The start moves every frame and the history averages the jitter out.
    float jitter = fract(52.9829189 * fract(dot(pixel, float2(0.06711056, 0.00583715))));
    float weightedDistance = 0.0, weight = 0.0;
    float t = start + jitter * clamp(start * 0.0125, 15.0, 300.0);
    bool fine = false;
    int empty = 0;
    for (int k = 0; k < 160 && t < end; k++) {
        float dt = clamp(t * 0.0125, 15.0, 300.0);
        float3 p = u.cameraPosition + dir * t;
        float density = cloudDensity(u, cloudMap, shapeNoise, detailNoise, p, max(t * kCloudPixelAngle, 1.0), true);
        if (density <= 0.0) {
            if (++empty > 8) fine = false;
            t += fine ? dt : 2.0 * dt;
            continue;
        }
        if (!fine) {
            fine = true;
            empty = 0;
            t = max(t - 2.0 * dt, start);
            continue;
        }
        empty = 0;
        float tSample = t;
        float stepLength = min(dt, end - tSample);  // not past the terrain behind
        t += dt;
        // Thin the cloud right around the camera so a walker inside it still sees the
        // ground at their feet: fog, not a grey wall.
        float sigma = density * kCloudExtinction * mix(0.3, 1.0, saturate(tSample / 400.0));

        // Optical depth towards the sun over a few coarse samples (~550 m in total), their
        // spacing jittered with the view march so it doesn't print as bands of shading.
        float tau = 0.0, tl = 0.0;
        float lightStep = 50.0 * (0.75 + 0.5 * jitter);
        for (int j = 0; j < 3; j++) {
            tl += lightStep;
            tau += cloudDensity(u, cloudMap, shapeNoise, detailNoise, p + l * (tl - 0.5 * lightStep),
                                max(lightStep, kCloudLightScale), false) * kCloudExtinction * lightStep;
            lightStep *= 3.0;
        }
        // Sun: dual-lobe phase (silver linings towards the sun, a little back-scatter),
        // plus Wrenninge octaves standing in for multiple scattering.
        float3 inScatter = 0.0;
        float a = 1.0, b = 1.0, c = 1.0;
        for (int o = 0; o < 4; o++) {
            float phase = mix(henyeyGreenstein(cosTheta, -0.3 * c), henyeyGreenstein(cosTheta, 0.8 * c), 0.7);
            inScatter += sun * (a * phase * exp(-b * tau));
            a *= 0.5; b *= 0.5; c *= 0.5;
        }
        // Ambient: sky above (more of it near the tops), ground below.
        float hn = saturate((altitude(u, p) - u.cloudLayer.x) / (u.cloudLayer.y - u.cloudLayer.x));
        inScatter += 0.5 * skyNeutral * mix(0.5, 1.0, hn) + 0.5 * ground * (1.0 - 0.6 * hn);

        float stepT = exp(-sigma * stepLength);
        // Energy-conserving integration over the step (cloud albedo ~1: scattering = extinction).
        result.light += result.transmittance * inScatter * (1.0 - stepT);
        float absorbed = result.transmittance * (1.0 - stepT);
        weightedDistance += absorbed * tSample;
        weight += absorbed;
        result.transmittance *= stepT;
        if (result.transmittance < 0.01) break;
    }
    if (weight > 0.0) result.distance = weightedDistance / weight;
    return result;
}

// Where the view along `dir` ends with no terrain in the way: the sea below the horizon,
// else far away.
float skyViewEnd(constant Uniforms &u, float3 dir) {
    return dir.z < 0.0 ? max(u.cameraPosition.z - u.seaLevel, 1.0) / max(-dir.z, 1e-5) : 1e9;
}

// Full-resolution pixels per cloud texel along each axis: 2 at 720p, more above so the
// march costs about the same at any resolution (the renderer sizes the textures).
uint cloudScale(constant Uniforms &u, uint cloudWidth) {
    return max(1u, uint(round(u.frame.x / float(cloudWidth))));
}

// The full-resolution pixel that cloud texel `g` is marched through (centre at
// s·g + ⌊s/2⌋ + 0.5 in pixel coordinates for scale s).
uint2 cloudPixel(constant Uniforms &u, uint2 g, uint scale) {
    return min(g * scale + scale / 2, uint2(u.frame.xy) - 1);
}

float3 pixelDirection(constant Uniforms &u, float2 pixelCentre, float depth, thread float &distance) {
    float2 ndc = float2(pixelCentre.x / u.frame.x * 2.0 - 1.0, 1.0 - pixelCentre.y / u.frame.y * 2.0);
    float4 farPoint = u.inverseViewProjection * float4(ndc, 1.0, 1.0);
    float3 dir = normalize(farPoint.xyz / farPoint.w);
    if (depth >= 1.0) {
        distance = skyViewEnd(u, dir);
    } else {
        float4 q = u.inverseViewProjection * float4(ndc, depth, 1.0);
        distance = length(q.xyz / q.w);
    }
    return dir;
}

// Pass 1: march the clouds for each reduced-resolution texel up to the terrain (or sea, or
// sky) behind it. Writes hazed cloud light and transmittance, plus (distance to what lies
// behind, distance to the cloud) for upsampling and reprojection.
kernel void cloudMarch(constant Uniforms &u [[buffer(0)]],
                       depth2d<float, access::read> depth [[texture(0)]],
                       texture2d<float> skyView [[texture(1)]],
                       texture2d<float> cloudMap [[texture(2)]],
                       texture3d<float> shapeNoise [[texture(5)]],
                       texture3d<float> detailNoise [[texture(6)]],
                       texture2d<float, access::write> cloudOut [[texture(3)]],
                       texture2d<float, access::write> distanceOut [[texture(4)]],
                       uint2 g [[thread_position_in_grid]]) {
    if (g.x >= cloudOut.get_width() || g.y >= cloudOut.get_height()) return;
    uint2 pixel = cloudPixel(u, g, cloudScale(u, cloudOut.get_width()));
    float behind;
    float3 dir = pixelDirection(u, float2(pixel) + 0.5, depth.read(pixel), behind);
    // Interleaved gradient noise shifted every frame (Jimenez 2014): over the history's
    // ~10 frames each texel sees evenly spread step offsets.
    float2 jitter = float2(g) + 5.588238 * fmod(u.frame.z, 64.0);
    CloudResult c = marchClouds(u, cloudMap, shapeNoise, detailNoise, dir, behind, jitter);
    float3 light = 0.0;
    if (c.transmittance < 0.999) {
        // Aerial perspective over the cloud, at the cloud's own distance.
        float haze = kHazeMax * (1.0 - exp(-c.distance / kHazeDistance));
        light = mix(c.light, skyAbove(skyView, dir) * (1.0 - c.transmittance), haze);
    }
    cloudOut.write(float4(light, c.transmittance), g);
    distanceOut.write(float4(behind, c.transmittance < 0.999 ? c.distance : behind, 0.0, 0.0), g);
}

// Pass 2: blend this frame's clouds into the history. The history is reprojected through
// the cloud's own distance, kept only where it saw the same surface behind, and clamped to
// this frame's neighbourhood so moving clouds and a moving sun don't leave ghosts.
kernel void cloudResolve(constant Uniforms &u [[buffer(0)]],
                         texture2d<float> current [[texture(0)]],
                         texture2d<float> currentDistance [[texture(1)]],
                         texture2d<float> history [[texture(2)]],
                         texture2d<float> historyDistance [[texture(3)]],
                         texture2d<float, access::write> resolved [[texture(4)]],
                         texture2d<float, access::write> resolvedDistance [[texture(5)]],
                         uint2 g [[thread_position_in_grid]]) {
    int2 size = int2(current.get_width(), current.get_height());
    if (int(g.x) >= size.x || int(g.y) >= size.y) return;
    float4 c = current.read(g);
    float2 d = currentDistance.read(g).xy;
    float4 lo = c, hi = c;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            float4 s = current.read(uint2(clamp(int2(g) + int2(x, y), int2(0), size - 1)));
            lo = min(lo, s);
            hi = max(hi, s);
        }
    }
    float4 result = c;
    if (u.frame.w > 0.5) {
        uint scale = cloudScale(u, uint(size.x));
        uint2 pixel = cloudPixel(u, g, scale);
        float unused;
        float3 dir = pixelDirection(u, float2(pixel) + 0.5, 1.0, unused);
        float3 world = u.cameraPosition + dir * min(d.y, 200000.0);
        float4 clip = u.previousViewProjection * float4(world - u.previousCamera.xyz, 1.0);
        if (clip.w > 0.0) {
            float2 ndc = clip.xy / clip.w;
            float2 previousPixel = float2((0.5 + 0.5 * ndc.x) * u.frame.x, (0.5 - 0.5 * ndc.y) * u.frame.y);
            float2 uv = ((previousPixel - 0.5 - float(scale / 2)) / float(scale) + 0.5) / float2(size);
            if (all(uv >= 0.0) && all(uv <= 1.0)) {
                constexpr sampler s(filter::linear, address::clamp_to_edge);
                float previousBehind = historyDistance.sample(s, uv).x;
                if (abs(previousBehind - d.x) < 0.05 * d.x) {
                    float4 h = clamp(history.sample(s, uv), lo, hi);
                    result = mix(h, c, 0.1);
                }
            }
        }
    }
    resolved.write(result, g);
    resolvedDistance.write(float4(d, 0.0, 0.0), g);
}

// Composites the resolved reduced-resolution clouds over a colour `distance` away, at full
// resolution: a bilinear upsample that favours texels which saw the same distance behind,
// so clouds don't bleed across the terrain's silhouette.
float3 compositeClouds(constant Uniforms &u, texture2d<float> clouds, texture2d<float> cloudDistance,
                       float3 color, float2 pixelCentre, float distance) {
    uint scale = cloudScale(u, clouds.get_width());
    float2 h = (pixelCentre - 0.5 - float(scale / 2)) / float(scale);
    float2 g0 = floor(h);
    float2 f = h - g0;
    int2 size = int2(clouds.get_width(), clouds.get_height());
    float4 sum = 0.0;
    float weight = 0.0;
    float4 closest = 0.0;
    float closestError = 1e30;
    for (int k = 0; k < 4; k++) {
        int2 o = int2(k & 1, k >> 1);
        uint2 q = uint2(clamp(int2(g0) + o, int2(0), size - 1));
        float4 s = clouds.read(q);
        float error = abs(cloudDistance.read(q).x - distance) / max(distance, 1.0);
        float bilinear = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
        float w = max(bilinear, 1e-3) * exp(-(error / 0.05) * (error / 0.05));
        sum += s * w;
        weight += w;
        if (error < closestError) { closestError = error; closest = s; }
    }
    float4 c = weight > 1e-4 ? sum / weight : closest;
    return color * c.a + c.rgb;
}

// Sunlight reaching a terrain point through the cloud layer (cloud shadows), from a
// coarse march along the sun direction.
float cloudShadow(constant Uniforms &u, texture2d<float> cloudMap, texture3d<float> shapeNoise,
                  texture3d<float> detailNoise, float3 p) {
    float3 l = normalize(u.sunDirection);
    if (l.z <= 0.02) return 1.0;
    float base = u.cloudLayer.x, top = u.cloudLayer.y;
    float h0 = max(p.z, 0.0);
    if (h0 >= top) return 1.0;
    float t0 = max(base - h0, 0.0) / l.z, t1 = (top - h0) / l.z;
    float tau = 0.0;
    const int samples = 6;
    float dt = (t1 - t0) / float(samples);
    for (int k = 0; k < samples; k++) {
        float3 q = p + l * (t0 + (float(k) + 0.5) * dt);
        tau += cloudDensity(u, cloudMap, shapeNoise, detailNoise, q, max(dt, kCloudLightScale), false) * kCloudExtinction * dt;
    }
    // Light scattered forward through the cloud keeps its shadow from going fully black.
    return mix(0.3, 1.0, exp(-tau));
}

// Defined with the cirrus sheet (cirrusShaderSource, after this).
float cirrusShadow(float4 cirrus, texture2d<float> noise, float3 p, float3 sunDir);

// The cloud shadow map: sunlight through the layer from the cloud base up, over the
// island. Marched once per texel each frame instead of once per pixel.
kernel void cloudShadowMap(constant Uniforms &u [[buffer(0)]],
                           texture2d<float> cloudMap [[texture(0)]],
                           texture2d<float, access::write> shadows [[texture(1)]],
                           texture3d<float> shapeNoise [[texture(2)]],
                           texture3d<float> detailNoise [[texture(3)]],
                           texture2d<float> cirrusNoise [[texture(4)]],
                           uint2 g [[thread_position_in_grid]]) {
    uint side = shadows.get_width();
    if (g.x >= side || g.y >= side) return;
    float2 xy = (float2(g) + 0.5) / float(side) * u.cloudLayer.w;
    float3 p = float3(xy, u.cloudLayer.x);
    // The cirrus sheet far above dims the sun a little more (cirrusShadow, CirrusShaders).
    shadows.write(float4(cloudShadow(u, cloudMap, shapeNoise, detailNoise, p) * cirrusShadow(u.cirrus, cirrusNoise, p, u.sunDirection)), g);
}

// Sunlight reaching a ground point through the clouds, from the shadow map: follow the
// sun up to the cloud base and read the transmittance there.
float cloudSunlight(constant Uniforms &u, texture2d<float> shadows, float3 p) {
    float3 l = normalize(u.sunDirection);
    if (l.z <= 0.02 || p.z >= u.cloudLayer.y) return 1.0;
    float2 xy = p.xy + l.xy * (max(u.cloudLayer.x - p.z, 0.0) / l.z);
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    return shadows.sample(s, xy / u.cloudLayer.w).r;
}

"""
