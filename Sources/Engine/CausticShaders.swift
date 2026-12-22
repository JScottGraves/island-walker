/// Metal source for the sea floor's caustics (Caustics; research/anywater.md, item 1). The
/// splatting pass and `causticsAt`, which oceanFloor reads them with; oceanShaderSource starts
/// with it (after the prelude: it needs oceanUV).
let causticShaderSource = """
// ---- Caustics (Caustics.swift) ----
struct CausticParams {
    float4 sun;         // towards the sun (xyz), patch side (m)
    float4 slice;       // plane depth (m), slope mip, grid cells across the patch, margin cells
    float4 channel;     // the channel this plane adds to
};

constant int2 kCausticCorners[6] = {int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 0), int2(1, 1), int2(0, 1)};

struct CausticOut {
    float4 position [[position]];
    float2 old;         // where the light crossed the surface (m in the patch)
};

// The slope (∂h/∂x, ∂h/∂y) of the shortest cascade at uv, as a cubic B-spline over the mip's
// texels from four bilinear taps (GPU Gems 2, ch. 20): the landed light goes with the slope's
// derivative, which bilinear makes piecewise constant, and every texel then lands as its own
// bead along the lines.
float2 causticSlope(texture2d_array<float> derivatives, float2 uv, float lod) {
    constexpr sampler s(filter::linear, mip_filter::nearest, address::repeat);
    float size = float(derivatives.get_width()) / exp2(lod);
    float2 st = uv * size - 0.5, i = floor(st), f = st - i;
    float2 f2 = f * f, f3 = f2 * f;
    float2 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0, w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    float2 w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0, w3 = f3 / 6.0;
    float2 g0 = w0 + w1, g1 = w2 + w3;
    float2 h0 = (i - 0.5 + w1 / g0) / size, h1 = (i + 1.5 + w3 / g1) / size;
    level l(lod);
    return g0.y * (g0.x * derivatives.sample(s, h0, 3, l).xy + g1.x * derivatives.sample(s, float2(h1.x, h0.y), 3, l).xy)
         + g1.y * (g0.x * derivatives.sample(s, float2(h0.x, h1.y), 3, l).xy + g1.x * derivatives.sample(s, h1, 3, l).xy);
}

// One corner of the plane's grid (six per cell, cells in rows), refracted from the surface to
// the plane, less the landing of flat water, in the map's clip space.
vertex CausticOut causticVertex(uint vid [[vertex_id]], constant CausticParams &p [[buffer(0)]],
                                texture2d_array<float> derivatives [[texture(0)]]) {
    int cells = int(p.slice.z), margin = int(p.slice.w), side = cells + 2 * margin;
    int cell = int(vid / 6u), corner = int(vid % 6u);
    int2 q = int2(cell % side, cell / side) - margin + kCausticCorners[corner];
    float2 uv = float2(q) / float(cells);
    float patch = p.sun.w, depth = p.slice.x;
    float2 s = causticSlope(derivatives, uv, p.slice.y);
    float3 l = p.sun.xyz;
    float3 t = refract(-l, normalize(float3(-s, 1.0)), 1.0 / 1.333);
    float3 t0 = refract(-l, float3(0.0, 0.0, 1.0), 1.0 / 1.333);
    float2 landed = uv * patch + t.xy * (depth / max(-t.z, 0.05)) - t0.xy * (depth / max(-t0.z, 0.05));
    float2 m = landed / patch;
    CausticOut out;
    // Texture rows run down from the top of clip space: v = m.y.
    out.position = float4(m.x * 2.0 - 1.0, 1.0 - m.y * 2.0, 0.0, 1.0);
    out.old = uv * patch;
    return out;
}

// The landed triangle's light per area: its area at the surface over its area here (one texel's,
// times how much surface one texel covers), so energy is kept; capped where a fold squeezes a
// triangle to a sliver (its light then lost rather than a speck many times the sun).
fragment float4 causticFragment(CausticOut in [[stage_in]], constant CausticParams &p [[buffer(0)]]) {
    float2 dx = dfdx(in.old), dy = dfdy(in.old);
    float texel = p.sun.w / 512.0;
    float ratio = min(abs(dx.x * dy.y - dx.y * dy.x) / (texel * texel), 16.0);
    return p.channel * ratio;
}

// How much brighter than over a flat sea the direct sun is on the floor at `xy`, `below` metres
// under the mean sea (1: no pattern), for waves `atten` of the open sea's (the shortest
// cascade's factor there), seen over `footprint` metres a pixel. Read at the point where the
// sun's ray entered the water (the map has flat water's landing taken out), blurred by the sun's
// disc (0.53°) over the depth, and faded into 1 between the planes' depths and past 10 m.
float causticsAt(constant OceanParams &o, constant Uniforms &u, texture2d<float> caustics, float2 xy, float below,
                 float atten, float footprint) {
    float3 l = normalize(u.sunDirection);
    if (o.time.w <= 0.0 || l.z <= 0.02 || below <= 0.0 || atten <= 0.0) return 1.0;
    float3 t0 = refract(-l, float3(0.0, 0.0, 1.0), 1.0 / 1.333);
    float2 entry = xy - t0.xy * (below / max(-t0.z, 0.05));
    float patch = 1.0 / o.invPatch[3];
    float texel = patch / 512.0;
    float blur = max(0.0093 * below, footprint);
    float lod = log2(max(blur / texel, 1.0));
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat);
    float3 c = caustics.sample(s, oceanUV(o, 3, entry), level(lod)).rgb - 1.0;
    float e;
    if (below < 1.5) e = c.r * (below / 1.5);
    else if (below < 4.0) e = mix(c.r, c.g, (below - 1.5) / 2.5);
    else if (below < 10.0) e = mix(c.g, c.b, (below - 4.0) / 6.0);
    else e = c.b * (1.0 - smoothstep(10.0, 25.0, below));
    return max(1.0 + e * atten, 0.0);
}
"""
