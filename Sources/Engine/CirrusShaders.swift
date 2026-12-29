import IslandCore

/// Metal source for the high cirrus sheet (IslandCore.Cirrus): a flat layer of ice cloud
/// ~10 km up, drawn per sky pixel rather than marched, after the 2.5-D cirrus sub-layer of
/// Guerrilla's Nubis (Schneider, SIGGRAPH 2022): three tiling cirrus textures (streaky,
/// wispy, round) blended by a cloud-type field, shaped by a coverage field.
///
/// The textures are baked at start (cirrusFieldBake, then cirrusAtlasBake) from the way
/// cirrus forms: dense generating cells (heads) drop ice that the wind shear drags into
/// curved, fading trails (fallstreaks, the hooks of cirrus uncinus), with fine parallel
/// fibres along the flow (line integral convolution of noise along a wavy wind field);
/// softer streaked wisps; and cirrocumulus grains. Lit by the sunlight that reaches its
/// altitude (a table over the sun's local elevation, so it stays lit and reddens after
/// sunset at the ground), with a strongly forward ice-crystal phase, and by the sky; hazed
/// by the air below it. It also dims the sun on the ground a little. Inserted after
/// `cloudShaderSource`.
let cirrusShaderSource = """

constant float kCirrusAltitude = \(Float(Cirrus.altitude));
constant float kCirrusSunLow = \(Float(Cirrus.sunTableLow));
// The atlas tile (metres): ~80 m texels at 1024², streaks several kilometres long.
constant float kCirrusTile = 80000.0;
// Large fields read from the atlas's smooth channel: coverage, cloud type, which of two
// streak directions.
constant float kCirrusCoverScale = 200000.0;
constant float kCirrusTypeScale = 160000.0;
constant float kCirrusTurnScale = 120000.0;
// Vertical optical depth at full density: thin, the blue shows through most of a sheet.
constant float kCirrusDepth = 0.7;
// Beyond these distances the strands blur into the soft band real cirrus makes at the
// horizon (fibres foreshortened below a pixel), instead of rows of dashes.
constant float kCirrusSoftNear = 40000.0;
constant float kCirrusSoftFar = 140000.0;
// Light reaches the views through the air below the sheet, which is mostly in the
// lowest kilometres: the haze the sheet takes is that of this much low air at most.
constant float kCirrusHazeAir = 4000.0;

// Pass 1 of the atlas: per texel of the tile, the wind's local direction (R, radians from
// the mean), the generating heads (G), fine noise ~3 texels across for fibres (B), smooth fBm (A).
kernel void cirrusFieldBake(texture2d<float, access::write> out [[texture(0)]],
                            uint2 g [[thread_position_in_grid]]) {
    uint n = out.get_width();
    if (any(g >= n)) return;
    float2 p = (float2(g) + 0.5) / float(n);
    float angle = 0.0, smooth = 0.0, amplitude = 1.0, norm = 0.0, frequency = 2.0;
    for (int k = 0; k < 5; k++) {
        smooth += amplitude * tileGradient(float3(p * frequency, 0.5), frequency);
        if (k < 3) angle += amplitude * tileGradient(float3(p * frequency * 1.5, 7.5), frequency * 1.5);
        norm += amplitude;
        frequency *= 2.0;
        amplitude *= 0.5;
    }
    // Heads: sparse tufts at Worley cell centres, each as strong as a smooth noise there
    // (and many too weak to show), so some trails are bold and most are faint.
    float heads = 0.0;
    for (int octave = 0; octave < 2; octave++) {
        float f = octave == 0 ? 12.0 : 24.0;
        float w = tileWorley(float3(p * f, 2.5 + float(octave)), f);
        float strength = saturate(0.5 + 1.4 * tileGradient(float3(p * 8.0, 9.5 + float(octave)), 8.0));
        float size = mix(0.8, 0.55, strength);
        heads = max(heads, smoothstep(size, size + 0.3, w) * smoothstep(0.35, 0.95, strength) * (octave == 0 ? 1.0 : 0.6));
    }
    // Generating cells cluster where the air is moist: none over wide stretches.
    // (fBm sums spread narrowly about 0: stretch the smooth field to fill 0…1.)
    float field = saturate(0.5 + 1.4 * smooth / norm);
    heads *= smoothstep(0.45, 0.7, field);
    float fine = saturate(0.5 + 0.9 * tileGradient(float3(p * float(n) / 3.0, 13.5), float(n) / 3.0));
    out.write(float4(0.5 * angle, heads, fine, field), g);
}

// Pass 2: the three cirrus textures and the smooth field. R streaky: heads shedding trails
// that the shear bends into hooks, threaded with fibres; G wispy: soft streaked bands;
// B round: cirrocumulus grains in patches; A the smooth field, for the large-scale maps.
kernel void cirrusAtlasBake(texture2d<float> field [[texture(0)]],
                            texture2d<float, access::write> out [[texture(1)]],
                            uint2 g [[thread_position_in_grid]]) {
    uint n = out.get_width();
    if (any(g >= n)) return;
    constexpr sampler s(filter::linear, address::repeat);
    float texel = 1.0 / float(n);
    float2 p0 = (float2(g) + 0.5) * texel;
    float4 here = field.sample(s, p0);
    // Upstream: the ice in this texel fell from heads up the wind; the farther, the more
    // it has sublimated, and the shear turns the trail a little more with each step (hooks).
    float trail = 0.0, fibre = 0.0, wisp = 0.0;
    float2 p = p0;
    for (int k = 1; k <= 128; k++) {
        float a = field.sample(s, p).r + 0.004 * float(k);
        p -= float2(cos(a), sin(a)) * (2.0 * texel);
        float4 f = field.sample(s, p);
        // Overlapping trails add up (softly), so neighbouring streaks merge into bundles.
        trail += f.g * exp(-float(k) / 60.0) * 0.05;
        wisp += f.a;
    }
    // Fibres: the fine noise averaged along the flow both ways, in sub-texel steps so the
    // fibres come out smooth rather than dashed.
    for (int dir = -1; dir <= 1; dir += 2) {
        p = p0;
        for (int k = 1; k <= 24; k++) {
            float a = field.sample(s, p).r;
            p += float(dir) * float2(cos(a), sin(a)) * (0.7 * texel);
            fibre += field.sample(s, p).b;
        }
    }
    fibre /= 48.0;
    wisp /= 128.0;
    trail = 1.0 - exp(-trail);
    // Averaging along the flow narrows the spread: stretch it back out into fibres.
    float strands = saturate(0.5 + (fibre - 0.5) * 4.0);
    // Trails from the heads, in a faint fibrous veil where the smooth field is high.
    float veil = 0.2 * smoothstep(0.6, 0.85, wisp);
    float streaky = saturate((trail * 1.4 + 0.5 * here.g + veil) * (0.5 + 0.5 * strands));
    float wispy = smoothstep(0.55, 0.85, wisp) * (0.6 + 0.4 * strands);
    float grains = tileWorley(float3(p0 * 160.0, 4.5), 160.0) * (0.6 + 0.4 * tileWorley(float3(p0 * 48.0, 5.5), 48.0));
    float round = smoothstep(0.3, 0.8, grains) * smoothstep(0.6, 0.85, here.a);
    out.write(float4(streaky, wispy, round, here.a), g);
}

// Distance along `dir` from a camera `height` metres up to the sheet, on the curved Earth;
// negative if the sea is in the way (below the horizon) or the camera is above it.
float cirrusDistance(float height, float3 dir) {
    float r = kEarthRadius + max(height, 0.0);
    float top = kEarthRadius + kCirrusAltitude;
    if (r >= top) return -1.0;
    float b = r * dir.z;
    if (b < 0.0 && b * b - (r * r - kEarthRadius * kEarthRadius) >= 0.0) return -1.0;
    return -b + sqrt(b * b - (r * r - top * top));
}

// Vertical optical depth of the sheet over world `xy`. `cirrus` is the uniform (upper wind
// xy, coverage, clock); `alongFoot` and `acrossFoot` are the pixel's footprint on the sheet
// (metres) along and across the view's heading `heading` (unit, xy): they pick the mips
// (anisotropically), so distant fibres thin out instead of shimmering. `soften` (0…1)
// blurs the strands into their mean, for the far sheet.
float cirrusDepth(float4 cirrus, texture2d<float> atlas, float2 xy, float2 heading, float alongFoot, float acrossFoot,
                  float soften) {
    float coverage = cirrus.z;
    if (coverage <= 0.0) return 0.0;
    float speed = length(cirrus.xy);
    float2 w = speed > 1e-3 ? cirrus.xy / speed : float2(1.0, 0.0);
    float2 drift = xy - cirrus.xy * cirrus.w;
    // Into the wind's frame: x along it, y across.
    float2x2 toWind = float2x2(float2(w.x, -w.y), float2(w.y, w.x));
    float2 q = toWind * drift;
    // Softening widens the footprint to a few kilometres (≈ 5 mips down): fibres merge.
    float blur = 4000.0 * soften;
    float2 fx = toWind * (heading * max(alongFoot, blur)), fy = toWind * (float2(-heading.y, heading.x) * max(acrossFoot, blur));
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));
    // Large fields (smooth channel): where the sheet is, what kind, which way it streams.
    float cover = atlas.sample(s, q / kCirrusCoverScale + 0.37, level(0.0)).a;
    float2 tq = float2(q.x * 0.8 - q.y * 0.6, q.x * 0.6 + q.y * 0.8);
    float type = smoothstep(0.38, 0.62, atlas.sample(s, tq / kCirrusTypeScale + 0.71, level(0.0)).a);
    float turn = smoothstep(0.4, 0.6, atlas.sample(s, q / kCirrusTurnScale + float2(0.13, 0.52), level(0.0)).a);
    // Local coverage: the global setting, swung by the field (Nubis' coverage NDF).
    float c = saturate(coverage + (cover - 0.5) * 1.2);
    if (c <= 0.02) return 0.0;
    // The atlas, twice: streaks rotated +12° and −18° from the wind, at different offsets
    // and scales, blended by the turn field, so the direction wanders over the sky and the
    // tile never shows its repeat.
    float4 m = 0.0;
    for (int k = 0; k < 2; k++) {
        float weight = k == 0 ? 1.0 - turn : turn;
        if (weight < 0.01) continue;
        float angle = k == 0 ? 0.21 : -0.31;
        float scale = k == 0 ? kCirrusTile : kCirrusTile * 1.37;
        float2 r = float2(cos(angle), sin(angle));
        float2x2 rot = float2x2(float2(r.x, -r.y), float2(r.y, r.x));
        float2 offset = k == 0 ? float2(0.0) : float2(0.43, 0.29);
        m += weight * atlas.sample(s, rot * q / scale + offset,
                                   gradient2d(rot * fx / scale, rot * fy / scale));
    }
    // Nubis' 2.5-D density: streaky → wispy → round over type, then coverage shapes it.
    float d = type < 0.5 ? mix(m.r, m.g, type * 2.0) : mix(m.g, m.b, type * 2.0 - 1.0);
    d = pow(saturate(d), 1.0 - (c * 1.8 - 0.9));
    d *= smoothstep(0.1, 0.55, c);
    return kCirrusDepth * d;
}

// Footprint of a pixel `pixelAngle` wide on the sheet seen `t` away along `dir` from a
// camera `height` up: (along, across) in metres.
float2 cirrusFootprint(float height, float3 dir, float t, float pixelAngle) {
    float r = kEarthRadius + kCirrusAltitude;
    float3 p = float3(dir.xy * t, kEarthRadius + height + dir.z * t);
    float cosIncidence = max(dot(dir, p) / r, 0.03);
    float across = t * pixelAngle;
    return float2(across / cosIncidence, across);
}

// The sheet along `dir` from `camera`: radiance it adds (rgb, display units, unhazed) and
// the transmittance it leaves (a), plus how far away it is. `sunTable` is
// Cirrus.sunTable(); `skyUp` the sky's irradiance on a level surface.
struct CirrusSample {
    float3 light;
    float transmittance;
    float distance;
};

CirrusSample cirrusLayer(float4 cirrus, texture2d<float> noise, texture2d<float> sunTable,
                         float3 camera, float3 dir, float pixelAngle, float3 sunDir, float3 skyUp) {
    CirrusSample c;
    c.light = 0.0;
    c.transmittance = 1.0;
    c.distance = -1.0;
    if (cirrus.z <= 0.0 || camera.z >= kCirrusAltitude) return c;
    float t = cirrusDistance(camera.z, dir);
    if (t < 0.0) return c;
    c.distance = t;
    float2 foot = cirrusFootprint(camera.z, dir, t, pixelAngle);
    float2 heading = length(dir.xy) > 1e-4 ? normalize(dir.xy) : float2(1.0, 0.0);
    float soften = smoothstep(kCirrusSoftNear, kCirrusSoftFar, t);
    float tau = cirrusDepth(cirrus, noise, camera.xy + dir.xy * t, heading, foot.x, foot.y, soften);
    // Beyond a few hundred kilometres the sheet is a sliver at the horizon: fade it out
    // there rather than draw its texture squashed into a line.
    tau *= 1.0 - smoothstep(180000.0, 320000.0, t);
    if (tau <= 0.0) return c;
    // Up at the sheet, relative to the Earth's centre below the camera.
    float3 up = normalize(float3(dir.xy * t, kEarthRadius + camera.z + dir.z * t));
    float slant = 1.0 / max(dot(dir, up), 0.08);
    float3 l = normalize(sunDir);
    float mu = dot(l, up);
    constexpr sampler ls(filter::linear, address::clamp_to_edge);
    float3 sun = sunTable.sample(ls, float2(sqrt(saturate((mu - kCirrusSunLow) / (1.0 - kCirrusSunLow))), 0.5)).rgb;
    // Ice crystals throw most light forward (a bright aureole round the sun), some back.
    float cosTheta = dot(dir, l);
    float phase = 0.6 * henyeyGreenstein(cosTheta, 0.8) + 0.4 * henyeyGreenstein(cosTheta, 0.0);
    float3 source = sun * (M_PI_F * phase) + 0.8 * skyUp;
    float opacity = 1.0 - exp(-tau * slant);
    c.light = source * opacity;
    c.transmittance = 1.0 - opacity;
    return c;
}

// The sheet over `color` (the sky behind it, its sun disc and stars included): hazed by the
// low air in front of it towards `sky`, the air's own colour along the view.
float3 compositeCirrus(CirrusSample c, float3 color, float3 sky, float3 dir) {
    if (c.transmittance >= 1.0) return color;
    float air = min(c.distance, kCirrusHazeAir / max(dir.z, 1e-3));
    float haze = kHazeMax * (1.0 - exp(-air / kHazeDistance));
    return color * c.transmittance + mix(c.light, sky * (1.0 - c.transmittance), haze);
}

// Sunlight reaching ground point `p` through the sheet: a faint, broad dimming (a thin
// veil scatters most of what it intercepts forward, so it is gentler than its opacity).
float cirrusShadow(float4 cirrus, texture2d<float> noise, float3 p, float3 sunDir) {
    float3 l = normalize(sunDir);
    if (cirrus.z <= 0.0 || l.z <= 0.03 || p.z >= kCirrusAltitude) return 1.0;
    float t = (kCirrusAltitude - p.z) / l.z;
    float2 heading = length(l.xy) > 1e-4 ? normalize(l.xy) : float2(1.0, 0.0);
    // A blurred read: a ground point sees the sheet through the sun's half-degree disc.
    float tau = cirrusDepth(cirrus, noise, p.xy + l.xy * t, heading, 600.0, 600.0, 0.0);
    return mix(1.0, exp(-tau / l.z), 0.5);
}

"""
