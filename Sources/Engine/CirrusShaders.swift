import IslandCore

/// Metal source for the high cirrus sheet (IslandCore.Cirrus): a flat layer of ice cloud
/// ~10 km up, drawn per sky pixel rather than marched. Its optical depth comes from one
/// tiling noise texture read three times in the upper wind's frame: kilometres-wide patches,
/// fibres stretched along the wind and finer hairs, the fibres bent by a warp so they hook
/// and curl. Lit by the sunlight that reaches its altitude (a table over the sun's local
/// elevation, so it stays lit and reddens after sunset at the ground), with a strongly
/// forward ice-crystal phase, and by the sky; hazed by the air below it. It also dims the
/// sun on the ground a little. Inserted after `cloudShaderSource`.
let cirrusShaderSource = """

constant float kCirrusAltitude = \(Float(Cirrus.altitude));
constant float kCirrusSunLow = \(Float(Cirrus.sunTableLow));
// The noise tile (metres at scale 1); each read scales it.
constant float kCirrusPatchScale = 45000.0;   // patches and gaps, isotropic
constant float2 kCirrusTuftScale = float2(24000.0, 9000.0);   // tufts of strands in a patch
constant float2 kCirrusFibreScale = float2(40000.0, 5000.0);   // along, across the wind
constant float2 kCirrusHairScale = float2(14000.0, 1600.0);
constant float kCirrusWarpScale = 60000.0;
// Vertical optical depth of the thickest parts: a thin veil, the sun shows through.
constant float kCirrusDepth = 0.6;
// Light reaches the views through the air below the sheet, which is mostly in the
// lowest kilometres: the haze the sheet takes is that of this much low air at most.
constant float kCirrusHazeAir = 4000.0;

// Tiling noise for the sheet, baked once: R smooth fBm (patches), G ridged fBm (fibres:
// thin bright ridges), B a warp field, A a second ridged fBm, offset (hairs).
kernel void cirrusNoiseBake(texture2d<float, access::write> out [[texture(0)]],
                            uint2 g [[thread_position_in_grid]]) {
    uint n = out.get_width();
    if (any(g >= n)) return;
    float2 p = (float2(g) + 0.5) / float(n);
    float smooth = 0.0, ridged = 0.0, ridged2 = 0.0, warp = 0.0;
    float amplitude = 1.0, norm = 0.0, frequency = 2.0;
    for (int k = 0; k < 5; k++) {
        smooth += amplitude * tileGradient(float3(p * frequency, 0.5), frequency);
        warp += amplitude * tileGradient(float3(p * frequency * 2.0, 7.5), frequency * 2.0);
        float r = 1.0 - abs(tileGradient(float3(p * frequency * 4.0, 3.5), frequency * 4.0));
        float r2 = 1.0 - abs(tileGradient(float3(p * frequency * 4.0, 11.5), frequency * 4.0));
        ridged += amplitude * r * r * r;
        ridged2 += amplitude * r2 * r2 * r2;
        norm += amplitude;
        frequency *= 2.0;
        amplitude *= 0.5;
    }
    out.write(float4(saturate(0.5 + 0.5 * smooth / norm), saturate(ridged / norm),
                     saturate(0.5 + 0.5 * warp / norm), saturate(ridged2 / norm)), g);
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
// (anisotropically), so distant fibres thin out instead of shimmering.
float cirrusDepth(float4 cirrus, texture2d<float> noise, float2 xy, float2 heading, float alongFoot, float acrossFoot) {
    float coverage = cirrus.z;
    if (coverage <= 0.0) return 0.0;
    float speed = length(cirrus.xy);
    float2 w = speed > 1e-3 ? cirrus.xy / speed : float2(1.0, 0.0);
    float2 drift = xy - cirrus.xy * cirrus.w;
    // Into the wind's frame: x along it, y across.
    float2 q = float2(dot(drift, w), dot(drift, float2(-w.y, w.x)));
    float2 fx = heading * alongFoot, fy = float2(-heading.y, heading.x) * acrossFoot;
    fx = float2(dot(fx, w), dot(fx, float2(-w.y, w.x)));
    fy = float2(dot(fy, w), dot(fy, float2(-w.y, w.x)));
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));
    float patch = noise.sample(s, q / kCirrusPatchScale + 0.37, gradient2d(fx / kCirrusPatchScale, fy / kCirrusPatchScale)).r;
    // Smooth fBm sits near 0.5 with a spread of ~0.09: put the edge of the patches where
    // about `coverage` of the sky lies inside them.
    float edge = 0.5 + 0.11 * (1.0 - 2.0 * coverage);
    float inside = smoothstep(edge - 0.04, edge + 0.06, patch);
    if (inside <= 0.0) return 0.0;
    float warp = noise.sample(s, q / kCirrusWarpScale, gradient2d(fx / kCirrusWarpScale, fy / kCirrusWarpScale)).b;
    float2 bend = float2(0.1, 0.5) * (warp - 0.5);
    // Strands come in tufts: a smooth field, stretched along the wind, thins and gaps them.
    float tuft = noise.sample(s, q / kCirrusTuftScale + float2(0.61, 0.13) + bend, gradient2d(fx / kCirrusTuftScale, fy / kCirrusTuftScale)).r;
    float clump = smoothstep(0.40, 0.62, tuft);
    float fibre = noise.sample(s, q / kCirrusFibreScale + bend, gradient2d(fx / kCirrusFibreScale, fy / kCirrusFibreScale)).g;
    float hair = noise.sample(s, q / kCirrusHairScale + 1.7 * bend, gradient2d(fx / kCirrusHairScale, fy / kCirrusHairScale)).a;
    // Fibres carry the sheet; hairs fray its strands. Thin where the patch thins out.
    float strands = saturate((fibre - 0.3) * 2.4) * mix(0.5, 1.0, hair) + 0.2 * saturate((hair - 0.4) * 2.0);
    float body = inside * clump;
    // A faint veil between the strands where they are thickest (cirrostratus).
    return kCirrusDepth * (saturate(strands) * body * saturate(strands + body - 0.4) + 0.1 * body * body);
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
    float tau = cirrusDepth(cirrus, noise, camera.xy + dir.xy * t, heading, foot.x, foot.y);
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
    float tau = cirrusDepth(cirrus, noise, p.xy + l.xy * t, heading, 600.0, 600.0);
    return mix(1.0, exp(-tau / l.z), 0.5);
}

"""
