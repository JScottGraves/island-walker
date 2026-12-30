/// Metal source for the ocean surface (OceanRenderer; research/ocean.md).
///
/// `oceanPreludeSource` goes into the terrain source after `finishSurface`, so the sky pass
/// can shade the sea beyond the far plane the same way; `oceanShaderSource` is appended
/// after everything else.

/// Shared by the sky pass and the ocean: parameters, the sky environment and the shading.
let oceanPreludeSource = """
// ---- Ocean (OceanRenderer, OceanShaders) ----
struct OceanParams {
    float4 invPatch;        // 1 / patch side (m) per cascade
    float4 meanK;           // per cascade: mean wavenumber, for the TMA depth factor
    float4 slopeXX;         // per cascade: expected slope variance along x, y, and covariance
    float4 slopeYY;
    float4 slopeXY;
    float4 remainder;       // Cox–Munk slope variance no cascade resolves: up-, crosswind; wind dir (x, y)
    float4 origin[2];       // per cascade (xy, xy): a whole number of patches near the camera
    float4 morphStart[4];   // per LOD of the sea's quadtree
    float4 morphEnd[4];
    float4 grid;            // finest cell (m), LOD count, significant wave height (m), choppiness
    float4 time;            // seconds into the sea's loop, last frame's, surf waves' height scale, caustics on (1/0)
    float4 absorption;      // water absorption per metre (rgb)
    float4 scattering;      // molecular scattering per metre (rgb); w: particle scattering per metre
    float4 sss;             // subsurface tint (rgb), strength
    float4 surf;            // significant height of the wind sea (with the trade swell) and of the swell (m),
                            // swell period (s), depth-limited Hs/h for the long waves (only w used now)
    float4 surfFrom;        // xy: the shore's backwash and setup (swashBase); z: glitter facet size (m, 0 off: oceanSparkle); w: slicks' strength (0 off)
    float4 waves;           // the surf's systems (the refraction texture's): trade swell and north
                            // swell periods (s), breaker index (Hs/h), waves per set
    float4 breaking;        // breaking waves: Iribarren scale, lip on (1/0), impact foam cell (m) and side (cells)
};

constant float kWaterIndex = 1.333;

// Unpolarised Fresnel reflectance of water for a cosine `c` on the air side (Look.waterReflectance).
float waterFresnel(float c) {
    c = clamp(c, 1e-4, 1.0);
    float st2 = (1.0 - c * c) / (kWaterIndex * kWaterIndex);
    float ct = sqrt(max(1.0 - st2, 0.0));
    float rs = (c - kWaterIndex * ct) / (c + kWaterIndex * ct);
    float rp = (kWaterIndex * c - ct) / (kWaterIndex * c + ct);
    return 0.5 * (rs * rs + rp * rp);
}

// The upper hemisphere on a square (octahedral, turned 45°), for the sky environment.
float2 hemiOctEncode(float3 d) {
    d.z = max(d.z, 0.0);
    float2 p = d.xy / (abs(d.x) + abs(d.y) + d.z);
    return float2(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
}

float3 hemiOctDecode(float2 uv) {
    float2 q = uv * 2.0 - 1.0;
    float2 p = float2(q.x + q.y, q.x - q.y) * 0.5;
    return normalize(float3(p, max(1.0 - abs(p.x) - abs(p.y), 0.0)));
}

// Sky (and the cloud cover in it) along `r`, blurred over a lobe `width` radians across.
float3 oceanEnvironment(texture2d<float> env, float3 r, float width) {
    constexpr sampler s(filter::linear, mip_filter::linear, address::clamp_to_edge);
    float texel = 1.6 / float(env.get_width());   // radians per texel, roughly
    float lod = log2(max(width / texel, 1.0));
    return env.sample(s, hemiOctEncode(r), level(lod)).rgb;
}

// ---- Reflections of what the last frame drew (research/ocean.md, step O5) ----
// The sea mirrors the island, the clouds, the cirrus and a sunset sky by marching its
// reflected ray through the last frame (TerrainRenderer's reflection source: half resolution,
// the tone mapping undone, rgb post-exposure; a: view depth, kReflectionSky for the sky, below
// 0 where the frame holds nothing to mirror: the sun's disc, the sea past the far plane).
// Where the frame never saw what the ray meets, the sky environment stands in.
constant float kReflectionSky = 60000.0;
// The tone mapper's highlights are undone up to this display value (~3.4 before it): the sun's
// disc, which the glint draws, and clipped whites stay bounded.
constant float kReflectionPeak = 0.98;
// Steps of the march through the last frame from each water pixel.
constant int kReflectionSteps = 14;

// pbrNeutral undone (exact below kReflectionPeak).
float3 pbrNeutralInverse(float3 color) {
    const float start = 0.8 - 0.04;
    const float desaturation = 0.15;
    const float d = 1.0 - start;
    float newPeak = min(max(color.r, max(color.g, color.b)), kReflectionPeak);
    color = min(color, float3(newPeak));
    if (newPeak < start) return color;
    float peak = d * d / (1.0 - newPeak) - d + start;
    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    float3 scaled = (color - g * newPeak) / max(1.0 - g, 1e-4);
    return max(scaled, 0.0) * (peak / newPeak);
}

// Where the ray from water point `p` in direction `r` first meets what the last frame (`scene`,
// drawn through `vp` from `camera`) drew: metres along the ray, or -1 if it meets nothing on
// the frame. It steps out geometrically to 30 km; a hit is where it first passes less than
// about a step behind what the frame drew (things it passes far behind, nearer the eye, hide
// what it meets instead), refined by halving.
float seaMarch(float4x4 vp, float3 camera, texture2d<float> scene, float3 p, float3 r, int steps) {
    if (scene.get_width() < 2 || steps <= 0) return -1.0;
    constexpr sampler nearest(filter::nearest, address::clamp_to_edge);
    float3 o = p - camera;
    // Start clear of the water's own pixel (its waves stand in front of the ray there).
    float t0 = 0.5 + 0.02 * length(o);
    const float tMax = 30000.0;
    float ratio = pow(tMax / t0, 1.0 / float(steps));
    float lastT = 0.0, lastW = (vp * float4(o, 1.0)).w;
    float t = t0;
    for (int k = 0; k < steps; k++, lastT = t, t *= ratio) {
        float4 clip = vp * float4(o + r * t, 1.0);
        if (clip.w < 0.3) return -1.0;
        float2 uv = float2(0.5 + 0.5 * clip.x / clip.w, 0.5 - 0.5 * clip.y / clip.w);
        if (any(uv < 0.0) || any(uv > 1.0)) return -1.0;
        float drawn = scene.sample(nearest, uv, level(0)).a;
        float behind = clip.w - drawn;
        if (drawn > 0.0 && drawn < kReflectionSky && behind > 0.0
            && behind <= 1.5 * max(clip.w - lastW, 0.0) + 0.02 * drawn) {
            float a = lastT, b = t;
            for (int i = 0; i < 5; i++) {
                float m = 0.5 * (a + b);
                float4 c = vp * float4(o + r * m, 1.0);
                float2 q = float2(0.5 + 0.5 * c.x / c.w, 0.5 - 0.5 * c.y / c.w);
                float d = scene.sample(nearest, q, level(0)).a;
                if (d > 0.0 && d < kReflectionSky && c.w > d) b = m; else a = m;
            }
            return b;
        }
        lastW = clip.w;
    }
    return -1.0;
}

// The last frame's light along the ray from water point `p` in direction `r`, blurred over
// `width` radians, without marching: first what the frame drew `start` metres along the ray
// (where a neighbouring ray's march met something), or along r as seen from the eye (right for
// the sky and far land) without one, then twice more where the ray reaches the depth drawn
// there (relief-mapping style), which settles it on the land it meets. Pre-exposure radiance and its weight, 0 off the frame or where the frame holds
// nothing, falling where the depths disagree (an edge, something in front of the water).
float4 seaScreenDirection(float4x4 vp, float3 camera, texture2d<float> scene, float3 p, float3 r, float width,
                          float exposure, float start) {
    if (scene.get_width() < 2) return 0.0;
    float3 o = p - camera;
    float wp = (vp * float4(o, 1.0)).w;
    float4 clip = vp * float4(r, 0.0);
    float wr = clip.w;
    if (wr <= 1e-4) return 0.0;
    constexpr sampler blur(filter::linear, mip_filter::linear, address::clamp_to_edge);
    float pixelAngle = 1.1547 / float(scene.get_height());
    float lod = log2(max(width / pixelAngle, 1.0));
    float2 sky = float2(0.5 + 0.5 * clip.x / clip.w, 0.5 - 0.5 * clip.y / clip.w);
    float2 uv = sky;
    if (start > 0.0) {
        float4 c = vp * float4(o + r * start, 1.0);
        if (c.w > 0.3) uv = float2(0.5 + 0.5 * c.x / c.w, 0.5 - 0.5 * c.y / c.w);
    }
    if (any(uv < 0.0) || any(uv > 1.0)) return 0.0;
    float4 seen = scene.sample(blur, uv, level(lod));
    // Past what the march met, the sky: seen along r from anywhere alike.
    if (start > 0.0 && seen.a >= 0.5 * kReflectionSky) {
        uv = sky;
        if (any(uv < 0.0) || any(uv > 1.0)) return 0.0;
        seen = scene.sample(blur, uv, level(lod));
    }
    float agree = 1.0;
    for (int i = 0; i < 2 && seen.a < 0.5 * kReflectionSky; i++) {
        if (seen.a <= 0.0) return 0.0;
        float t = (seen.a - wp) / wr;
        // Drawn nearer than the water (a texel straddling nearer sea, near the horizon): keep it.
        if (t <= 0.0) break;
        float4 c = vp * float4(o + r * t, 1.0);
        uv = float2(0.5 + 0.5 * c.x / c.w, 0.5 - 0.5 * c.y / c.w);
        if (any(uv < 0.0) || any(uv > 1.0)) return 0.0;
        seen = scene.sample(blur, uv, level(lod));
        agree = 1.0 - smoothstep(0.15, 0.4, abs(seen.a - c.w) / max(c.w, 1.0));
    }
    float2 edge = min(uv, 1.0 - uv);
    float weight = smoothstep(0.0, 0.04, min(edge.x, edge.y)) * agree * step(0.0, seen.a);
    return float4(seen.rgb / exposure, weight);
}

// The water's reflection at `p` (normal `n`, slope covariance `variance` that no normal resolves,
// `v` towards the eye): the sky environment overlaid with what the last frame drew. Seen at a
// slant, the facets' slopes along the view swing the mirrored ray up and down far more than those
// across it swing it sideways, so the reflection is a vertical smear (as a sunset or an island
// streaks down the sea): three rays spread along that swing, each blurred only by the sideways one.
// The mirrored ray is marched (`steps`; 0 for none) to find land just behind the water.
float3 seaReflection(constant Uniforms &u, texture2d<float> env, texture2d<float> scene, float3 p, float3 v,
                     float3 n, float3 variance, int steps) {
    float2 e = length(v.xy) > 1e-4 ? -normalize(v.xy) : float2(0.0, 1.0);
    float2 side = float2(-e.y, e.x);
    float along = sqrt(max(variance.x * e.x * e.x + 2.0 * variance.z * e.x * e.y + variance.y * e.y * e.y, 1e-8));
    float across = sqrt(max(variance.x * side.x * side.x - 2.0 * variance.z * side.x * side.y
                            + variance.y * side.y * side.y, 1e-8));
    float2 slope = n.xy / max(n.z, 0.05);
    float3 r = reflect(-v, n);
    r = normalize(float3(r.xy, max(r.z, 0.0)));
    float3 rs = reflect(-v, normalize(float3(slope + side * across, 1.0)));
    float sideways = 2.0 * acos(clamp(dot(r, normalize(float3(rs.xy, max(rs.z, 0.0)))), -1.0, 1.0));
    // The middle ray marched once; the others start where it met something.
    float hit = r.z > 0.0 ? seaMarch(u.previousViewProjection, u.previousCamera.xyz, scene, p, r, steps) : -1.0;
    float3 sum = 0.0;
    float total = 0.0;
    for (int k = 0; k < 3; k++) {
        float t = float(k - 1) * 1.3;
        float3 rk = reflect(-v, normalize(float3(slope + e * (t * along), 1.0)));
        rk = normalize(float3(rk.xy, max(rk.z, 0.0)));
        float w = exp(-0.5 * t * t);
        float3 c = oceanEnvironment(env, rk, sideways);
        if (rk.z > 0.0) {
            float4 seen = seaScreenDirection(u.previousViewProjection, u.previousCamera.xyz, scene, p, rk, sideways,
                                             u.exposure, hit);
            c = mix(c, seen.rgb, seen.a);
        }
        sum += w * c;
        total += w;
    }
    return sum / total;
}

// Cascade c's patch coordinates at plane position xy.
float2 oceanUV(constant OceanParams &o, int c, float2 xy) {
    float2 origin = c < 2 ? (c == 0 ? o.origin[0].xy : o.origin[0].zw) : (c == 2 ? o.origin[1].xy : o.origin[1].zw);
    return (xy - origin) * o.invPatch[c];
}

// The TMA amplitude factor √φ(ω_h) for a deep-water wavenumber k over `depth` metres
// (OceanSpectrum.depthAttenuation).
float oceanDepthFactor(float k, float depth) {
    float w = sqrt(max(k * depth, 0.0));
    float phi = w <= 1.0 ? 0.5 * w * w : (w < 2.0 ? 1.0 - 0.5 * (2.0 - w) * (2.0 - w) : 1.0);
    return sqrt(phi);
}

// Amplitude factor of cascade c over `depth` metres where the sea's shelter (SeaShelter) leaves
// it `shelter` of the open sea's (OceanSpectrum.shallowFactor for the long waves): the long-wave
// cascades keep their (sheltered) height until the depth limits the sea's significant height to
// surf.w × depth; the short ones (≤ ~6 m) by the TMA factor, which barely touches them.
float oceanWaveFactor(constant OceanParams &o, int c, float depth, float shelter) {
    if (c >= 2) return shelter * oceanDepthFactor(o.meanK[c], depth);
    return min(shelter, saturate(o.surf.w * max(depth, 0.0) / max(o.grid.z, 0.1)));
}

// Unresolved (Cox–Munk) slope covariance turned into world axes: (xx, yy, xy).
float3 oceanRemainder(constant OceanParams &o) {
    float2 w = o.remainder.zw;
    float up = o.remainder.x, across = o.remainder.y;
    return float3(up * w.x * w.x + across * w.y * w.y, up * w.y * w.y + across * w.x * w.x, (up - across) * w.x * w.y);
}

// The water seen at one point. `n`: shading normal; `slope`: its mean slope (−n.xy / n.z);
// `variance`: slope covariance (xx, yy, xy) around it that no normal resolves; `v`: towards
// the eye; `floorLight`: the sea floor's light already through the water (0 for open sea);
// `path`: metres the view travels underwater to that floor (huge for open sea); `sunLight`:
// sun visibility × cloud; `crest`: height above the mean sea (m). Pre-exposure radiance.
// Sun glitter (after Ultra Water, MIT; research/anywater.md, item 4): the glint is made of a
// finite number of facets (`facet` metres across) that mirror the sun's disc. Over a cell a
// pixel wide (`footprint` m, in world axes so it stays put as the view moves) the count is
// Poisson with mean `lam` (how many facets the smooth glint stands for there); the glint is
// scaled by count / mean (1 on average), each cell drawing anew a few times a second and
// crossfading, so the glint twinkles instead of lying as a smooth smear. Fades to 1 where so
// many facets fill a cell that they average out.
float oceanPoisson(float lam, float r) {
    if (lam > 8.0) {
        // Normal (logistic) approximation.
        float z = 0.5513 * log(max(r, 1e-6) / max(1.0 - r, 1e-6));
        return max(floor(lam + sqrt(lam) * z + 0.5), 0.0);
    }
    float p = exp(-lam), f = p, k = 0.0;
    for (int i = 0; i < 24 && r > f; i++) {
        k += 1.0;
        p *= lam / k;
        f += p;
    }
    return k;
}

constant float kSparkleCap = 4.0;

float oceanSparkle(float density, float2 xy, float footprint, float facet, float time) {
    if (facet <= 0.0 || footprint <= 0.0) return 1.0;
    // Cells no finer than 1 cm (world coordinates are tens of kilometres: float steps ~4 mm).
    float lvl = log2(max(footprint, 0.01));
    float l0 = floor(lvl), fl = lvl - l0;
    float t = time * 4.0, slot = floor(t), ft = smoothstep(0.0, 1.0, t - slot);
    float g[2];
    for (int k = 0; k < 2; k++) {
        float cell = exp2(l0 + float(k));
        // At least kSparkleCap⁻¹ facets per cell: sparser glints would each have to be brighter
        // than the cap to keep the smooth glint's mean, and the cap threw that light away (the
        // whole sun path went dark where the facets were few). Sparser than that, that share of
        // the cells glints at the cap instead. (A low cap: the tone mapper clips brighter specks,
        // and the path then reads dimmer than the smooth glint.)
        float lam = max(density * (cell / facet) * (cell / facet), 1.0 / kSparkleCap);
        if (lam > 60.0) { g[k] = 1.0; continue; }
        int2 c = int2(floor(xy / cell));
        uint seed = uint(int(l0) + k + 64);
        float n0 = oceanPoisson(lam, hashUnit(detailHash(c, seed * 7919u + uint(int(slot)))));
        float n1 = oceanPoisson(lam, hashUnit(detailHash(c, seed * 7919u + uint(int(slot) + 1))));
        g[k] = mix(n0, n1, ft) / lam;
    }
    return min(mix(g[0], g[1], fl), 2.0 * kSparkleCap);
}

float3 oceanShade(constant Uniforms &u, constant OceanParams &o, texture2d<float> env, texture2d<float> scene,
                  float3 p, int steps, float3 n, float2 slope,
                  float3 variance, float3 v, float3 floorLight, float path, float sunLight, float crest,
                  float2 xy, float footprint) {
    float3 l = normalize(u.sunDirection);
    // Facets turned towards the eye cover more of what it sees, the more so the more grazing
    // the view: the mean seen facet leans towards the eye by about σ² tan θ (at most ~0.8σ,
    // the mean of the half that faces it). This is most of why a distant bay keeps its colour
    // instead of turning into a mirror of the horizon.
    float2 e = length(v.xy) > 1e-4 ? normalize(v.xy) : float2(1.0, 0.0);
    float along = variance.x * e.x * e.x + 2.0 * variance.z * e.x * e.y + variance.y * e.y * e.y;
    float tanView = length(v.xy) / max(v.z, 0.02);
    float lean = min(along * tanView, 0.8 * sqrt(max(along, 0.0)));
    n = normalize(float3(n.xy / max(n.z, 0.2) + e * lean, 1.0));
    float nv = max(dot(n, v), 1e-3);
    float fresnel = waterFresnel(nv);
    // Reflection: what the last frame drew along the mirrored rays (the island, clouds, cirrus),
    // else the sky environment, blurred by the unresolved slopes (seaReflection; `steps` 0
    // marches nothing).
    float3 color = fresnel * seaReflection(u, env, scene, p, v, n, variance, steps);

    // Sun glint (Cox & Munk): the share of facets whose slope mirrors the sun into the eye,
    // a Gaussian of their anisotropic slope covariance around the resolved mean slope.
    if (l.z > 0.0 && sunLight > 0.0) {
        float3 h = normalize(l + v);
        float2 hs = -h.xy / max(h.z, 0.05) - slope;
        float det = max(variance.x * variance.y - variance.z * variance.z, 1e-8);
        float q = (variance.y * hs.x * hs.x - 2.0 * variance.z * hs.x * hs.y + variance.x * hs.y * hs.y) / det;
        float p = exp(-0.5 * q) / (6.2831853 * sqrt(det));
        float hz = max(h.z, 0.05);
        float glint = waterFresnel(dot(h, v)) * p / (4.0 * max(v.z, 0.08) * hz * hz * hz * hz);
        // The share of a facet's slopes that sees the sun's disc (0.27° across, a slope circle
        // ~0.0024 / h_z² wide) gives the facets per cell that mirror it.
        float facets = p * 1.8e-5 / (hz * hz * hz * hz);
        // A pixel's footprint on the water is stretched 1/cos θ along the view: at a grazing
        // view it holds that many more facets, and the far sun path stays smooth.
        glint *= oceanSparkle(facets / max(v.z, 0.02), xy, footprint, o.surfFrom.z, o.time.x);
        color += u.sunRadiance * (glint * sunLight * smoothstep(0.0, 0.03, l.z));
    }

    // Light from below the surface: the floor, single scattering in the water column (sun
    // and sky, the sun dimming with depth), and the glow of sunlit crests seen from behind.
    float3 t = refract(-v, n, 1.0 / kWaterIndex);
    float down = max(-t.z, 0.05);
    float sunCos = sqrt(max(1.0 - (1.0 - l.z * l.z) / (kWaterIndex * kWaterIndex), 0.05));
    float3 a = o.absorption.rgb, bw = o.scattering.rgb;
    float bp = o.scattering.w;
    float3 c = a + bw + bp;
    // Downwelling light fades with depth by about absorption plus backscatter over the
    // refracted sun's cosine.
    float3 kd = (a + 0.5 * bw + 0.02 * bp) / sunCos;
    float3 kappa = c + kd * down;
    float3 column = (1.0 - exp(-kappa * min(path, 1e4))) / kappa;
    float3 sunDir = float3(-l.xy / kWaterIndex, -sunCos);
    float cosTheta = dot(sunDir, -t);
    // Water molecules: Rayleigh-like; particles: forward-peaked Henyey–Greenstein (g = 0.9).
    float rayleigh = 0.0596831 * (1.0 + cosTheta * cosTheta);
    float g = 0.9, hg = (1.0 - g * g) / (12.566371 * pow(1.0 + g * g - 2.0 * g * cosTheta, 1.5));
    float sunIn = l.z > 0.0 ? (1.0 - waterFresnel(l.z)) * l.z / sunCos : 0.0;
    float3 sky = skyIrradiance(u, float3(0.0, 0.0, 1.0));
    float3 inscatter = (bw * rayleigh + bp * hg) * (u.sunRadiance * (sunIn * sunLight))
                     + (bw + 0.02 * bp) * sky * (2.0 / 12.566371);
    // Crests hold thin, sunlit water that scatters more towards the eye; troughs sit in the
    // waves' shade and look deeper: the light from within the water rises and falls with the
    // height (neutral at the mean sea), so the swell's shapes read from a distance.
    float height = clamp(1.6 * crest / max(o.grid.z, 0.1), -1.0, 1.0);
    float3 below = floorLight + inscatter * column * (1.0 + 0.35 * height);
    // Crests lit from behind: thin water the sun shines through, green-blue.
    float2 toSun = length(l.xy) > 1e-3 ? normalize(l.xy) : float2(1.0, 0.0);
    float2 look = length(v.xy) > 1e-3 ? -normalize(v.xy) : float2(0.0, 1.0);
    float back = pow(saturate(dot(look, toSun)), 4.0) * saturate(1.2 - l.z);
    float lift = saturate(crest / max(o.grid.z, 0.1) + 0.2);
    below += u.sunRadiance * o.sss.rgb * (o.sss.w * back * lift * sunLight * pow(1.0 - nv, 2.0));
    // And a glow of the crests from any side, where the sun is up.
    float glow = saturate(height) * saturate(height);
    below += u.sunRadiance * o.sss.rgb * (0.35 * o.sss.w * glow * sunLight * saturate(l.z + 0.2));
    return color + (1.0 - fresnel) * below;
}

// The open sea with no detail left: a flat mean surface whose slopes are all variance.
float3 oceanFlatVariance(constant OceanParams &o) {
    float3 v = oceanRemainder(o);
    for (int c = 0; c < 4; c++) v += float3(o.slopeXX[c], o.slopeYY[c], o.slopeXY[c]);
    return v;
}

"""

let swashShaderSource = """
// ---- Swash (research/ocean.md, step O4): water running up the sand ----
// Each wave that reaches the shore runs up the beach as a thin sheet, slows, stops at its
// run-up, and drains back, over ~65% of the swell's period, timed by the same wave clock as the
// surf (OceanShaders' surfFoam). The terrain draws it over the sand (terrainFragment): the sheet
// (wet sand through a few centimetres of water, a sky sheen and glint, foam lace along the
// uprush's edge), sand the waves covered lately darker, foam stranded along the highest line.

// Beach slope for the run-up (Hawaiian sand beaches ~1:20), share of the period a swash
// lasts, and how far inland of the smoothed shoreline it is looked for (m).
constant float kSwashBeta = 0.05;
constant float kSwashShare = 0.65;
constant float kSwashReach = 80.0;
// The uprush's water over the sand behind its front (m): the water's vertices lift to it
// (oceanSwash).
constant float kSwashSheet = 0.06;
// How far below the front the lifted water stops (m): the bore's foam is the sand's (swashSheet).
constant float kSwashBore = 0.04;

// The shore texture at uv, bilinear in full precision: the hardware's filter weights have 8
// bits, which on this coarse texture steps the shore distance by decimetres, and the swash's
// clock and the patterns it carries (×1/β) turn those steps into a lattice of metre-wide jumps.
float4 shoreAt(texture2d<float> shore, float2 uv) {
    float2 size = float2(shore.get_width(), shore.get_height());
    float2 s = clamp(uv * size - 0.5, float2(0.0), size - 1.001);
    float2 i = floor(s), f = s - i;
    uint2 a = uint2(i), b = min(a + 1u, uint2(size) - 1u);
    float4 t00 = shore.read(a), t10 = shore.read(uint2(b.x, a.y)), t01 = shore.read(uint2(a.x, b.y)), t11 = shore.read(b);
    return mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y);
}

// A wave texel unpacked: each system's arrival, each one's height (the two halfs in z).
float4 surfWavesTexel(float4 t) {
    half2 h = as_type<half2>(t.z);
    return float4(t.xy, float2(h));
}

// The surf's wave texture (WaveRefraction: each system's arrival in its periods, its local
// significant height, and the water's depth) at xy, bilinear in full precision (the arrival
// runs to hundreds of periods): the arrivals and heights, and through `depth` the depth; with
// the arrivals' gradient per metre through `gradient` (x's in xy, y's in zw: the bilinear's own,
// so fronts drawn from it and their slopes agree).
float4 surfWavesAt(texture2d<float> waves, float2 xy, float domain, thread float4 &gradient, thread float &depth) {
    float2 size = float2(waves.get_width(), waves.get_height());
    float2 s = clamp(xy / domain * size - 0.5, float2(0.0), size - 1.001);
    float2 i = floor(s), f = s - i;
    uint2 a = uint2(i), b = min(a + 1u, uint2(size) - 1u);
    float4 r00 = waves.read(a), r10 = waves.read(uint2(b.x, a.y)), r01 = waves.read(uint2(a.x, b.y)), r11 = waves.read(b);
    depth = mix(mix(r00.w, r10.w, f.x), mix(r01.w, r11.w, f.x), f.y);
    float4 t00 = surfWavesTexel(r00), t10 = surfWavesTexel(r10), t01 = surfWavesTexel(r01), t11 = surfWavesTexel(r11);
    float scale = size.x / domain;
    gradient = float4(mix(t10.xy - t00.xy, t11.xy - t01.xy, f.y), mix(t01.xy - t00.xy, t11.xy - t10.xy, f.x)) * scale;
    return mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y);
}

// The sets' timing along the coast (0…1, drifting over kilometres; surfSet), worked out once
// per vertex or pixel.
float surfSetDrift(float2 xy) {
    return groundNoise(xy / 3000.0 + 5.3);
}

// How big wave n of a system is within its set (0.45…1): the beat of two close periods, a set
// every o.waves.w waves, shifted along the coast by `drift` (surfSetDrift).
float surfSet(constant OceanParams &o, float n, float drift) {
    return 0.45 + 0.55 * abs(cos(3.14159265 * (n + o.waves.w * drift) / o.waves.w));
}

// The swash's wave clock at a beach point (from the wave texture there): the system bringing
// the most energy (its arrival in periods, period), and the height its bores reach the sand
// with as Stockdon's offshore height (the bake's local height on the sand is the breakers' last,
// depth-limited one: ×1.5, up to 2.5 m).
float3 swashClock(constant OceanParams &o, float4 waves, thread float &hs) {
    hs = min(1.5 * sqrt(waves.z * waves.z + waves.w * waves.w), 2.5);
    return waves.w > waves.z ? float3(waves.y, o.waves.y, 1.0) : float3(waves.x, o.waves.x, 0.0);
}

// Height (m above the sea) wave n runs up to at xy: ~0.4 of Stockdon et al.'s 2% run-up (a
// typical wave's) for waves of height hs and the swell's period on kSwashBeta, varying wave to wave
// in sections along the shore, with cusps every few metres.
float swashRunupScale(float hs, float period) {
    float l0 = 9.81 * period * period / 6.2831853;
    float s = sqrt(max(hs, 0.05) * l0);
    return 0.38 * 1.1 * (0.35 * kSwashBeta * s + 0.5 * s * sqrt(0.563 * kSwashBeta * kSwashBeta + 0.004));
}

float swashRunup(constant OceanParams &o, float hs, float period, float2 xy, float n, float drift) {
    float wave = 0.55 + 0.45 * groundNoise(xy / 120.0 + n * 1.37);
    float cusps = 1.0 + 0.3 * (groundNoise(xy / 6.0 + n * 0.53) - 0.5);
    return swashRunupScale(hs, period) * wave * cusps * surfSet(o, n, drift);
}

// Each wave's section along the shore (0…1, its own every wave; surfBreakers deals the
// whitewater's sections from it and the fronts peel by it). Turned off the noise's lattice,
// whose squares would show in the sections' ends.
float surfSection(float2 xy, float n, float period) {
    float2 r = float2(0.866 * xy.x - 0.5 * xy.y, 0.5 * xy.x + 0.866 * xy.y);
    return groundNoise(r / 160.0 + n * 1.37 + period);
}

// The surf's wave clock at xy: which wave's front the point is behind (the last to have passed
// it, its front peeled back 0.08 × its section: wave n's front is where wave + 0.08 s_n = n),
// with that wave's section and through `u0` how far behind it (in periods, 0 at the front and
// growing to the next front, ~1 on). Everything a wave carries (its set, sections, breaking)
// runs on unbroken from its front to the next one's: rounding `wave` instead would hand the
// trail over to the next wave half way, cutting it off in a seam along the crests. Through
// `next`, the next wave's section (surfCrest's face; unused, the compiler drops it).
float surfClock(float2 xy, float wave, float period, thread float &section, thread float &u0, thread float &next) {
    float k = floor(wave);
    // Peels are 0…0.08, so the front ahead of `wave` is k + 1's if it has already passed (with
    // its peel), and k's otherwise.
    float s = surfSection(xy, k + 1.0, period);
    float n = k + 1.0;
    if (wave + 0.08 * s < n) {
        n = k;
        next = s;
        s = surfSection(xy, k, period);
    } else {
        next = surfSection(xy, k + 2.0, period);
    }
    section = s;
    u0 = wave + 0.08 * s - n;
    return n;
}

// Where in its swash the wave at xy is (0…1 of the period since its bore reached the shore),
// and which wave (n): the surf's own clock (surfClock), so each swash starts as the bore that
// breaks on that stretch of shore arrives, sections peeling alike. `arrival` is the crests'
// arrival there in periods (the wave texture's, read at the waterline so the timing doesn't run
// on up the beach).
float swashPhase(float arrival, float period, float2 xy, float time, thread float &n) {
    float section, phase, next;
    n = surfClock(xy, time / period - arrival, period, section, phase, next);
    return phase;
}

// The still sea's line on the beach moves (research/anywater.md): each bore's backwash draws the
// water down below the still level, about backwash= of the run-up's scale (swashRunupScale),
// before the next bore lifts it again, and the surf's setup raises it near the shore, about
// setup= of it, more in a set than in a lull (the surf beat). (Of the run-up, not the height:
// shares of the 2.5 m height on an exposed beach drew it down 0.75 m and flooded the flat
// berm above it.) Without these the water met the
// sand along one fixed contour, a still line the swash only ever ran up from. (OceanParams'
// surfFrom.xy: backwash=, setup= in ISLAND_OCEAN.)

// The swash's clock (swashClock) at a point near the shore, for the sand's pixels and the
// water's vertices alike (so the sheet and the water's edge agree): the waves' clock and height
// where they reach the sand, read at the waterline (5 m inland of the smoothed shoreline, from the
// shore texel `shoreTexel` at xy), so the timing doesn't run on up the beach, nor differ out in
// the water (read there, the still line drained in one place and flooded the next, across the
// shore); through `up` the
// up-beach direction along the smoothed shore field.
float3 swashClockAt(constant OceanParams &o, texture2d<float> shore, texture2d<float> waves, float domain, float2 xy,
                    float4 shoreTexel, thread float &hs, thread float2 &up) {
    float e = 60.0 / domain;
    float2 uv = xy / domain;
    float2 grad = float2(shoreAt(shore, uv + float2(e, 0.0)).r - shoreAt(shore, uv - float2(e, 0.0)).r,
                         shoreAt(shore, uv + float2(0.0, e)).r - shoreAt(shore, uv - float2(0.0, e)).r);
    up = length(grad) > 1e-4 ? -normalize(grad) : float2(0.0, 1.0);
    float4 gradient;
    float bakeDepth;
    float4 wavesTexel = surfWavesAt(waves, xy + up * (shoreTexel.r + 5.0), domain, gradient, bakeDepth);
    return swashClock(o, wavesTexel, hs);
}

// The still sea's level at the shore as the surf moves it (m above the sea) at the swash's
// `phase` (swashPhase): the setup, swelling with the sets ~2 waves after they break (the surf
// beat, over the 7 waves of a set), less the backwash's drawdown, deepest as the next bore
// arrives and filled in as it runs up. Continuous from one wave to the next.
float swashBase(constant OceanParams &o, float hs, float arrival, float period, float time, float phase, float drift) {
    float set = surfSet(o, time / period - arrival - 2.0, drift);
    float x = phase / kSwashShare;
    float down = phase < kSwashShare ? (1.0 - x) * (1.0 - x) : smoothstep(kSwashShare, 1.0, phase);
    return swashRunupScale(hs, period) * (o.surfFrom.y * set - o.surfFrom.x * down);
}

// Sand `h` metres above the sea: (x) how wet the last few swashes left it (drying over ~20 s),
// (y) the foam they stranded along their highest line (fading over a few seconds), (z) metres
// the current sheet's front stands above it (≤ 0 where it hasn't reached), (w) the swash's
// phase; and through `front` and `runup0` the front's height now and this wave's run-up.
// The swash's front at xy now (m above the sea; the sand's sheet and the water's vertices
// alike): from the moving still line (swashBase) up the run-up and back, but no higher than the
// run-up: on top of it the setup carried the sheet onto the flat berm above, where it flooded
// whole triangles of the mesh at once (straight edges). Through `phase`, `n`, `base` and
// `runup0` the swash's phase and wave, the still line and this wave's run-up.
float swashFront(constant OceanParams &o, float hs, float arrival, float period, float2 xy, float time, float drift,
                 thread float &phase, thread float &n, thread float &base, thread float &runup0) {
    phase = swashPhase(arrival, period, xy, time, n);
    runup0 = swashRunup(o, hs, period, xy, n, drift);
    float x0 = phase / kSwashShare;
    base = swashBase(o, hs, arrival, period, time, phase, drift);
    return min(base + (phase < kSwashShare ? runup0 * 4.0 * x0 * (1.0 - x0) : 0.0), max(runup0, base));
}

float4 swashSand(constant OceanParams &o, float hs, float arrival, float period, float2 xy, float h, float time,
                 float drift, thread float &front, thread float &runup0) {
    float n, phase, base;
    front = swashFront(o, hs, arrival, period, xy, time, drift, phase, n, base, runup0);
    float wet = 0.0, foam = 0.0;
    for (int k = 0; k < 4; k++) {
        float runup = swashRunup(o, hs, period, xy, n - float(k), drift);
        float since = (phase + float(k) - 0.5 * kSwashShare) * period;   // s since its highest
        float reach = runup;
        if (k == 0 && since < 0.0) {
            reach = front;
        }
        float covered = 1.0 - smoothstep(reach - 0.04, reach + 0.02, h);
        wet = max(wet, covered * exp(-max(since, 0.0) / 20.0));
        if (since > 0.0) foam = max(foam, (1.0 - smoothstep(0.0, 0.012, abs(h - runup))) * exp(-since / 4.0));
    }
    return float4(wet, foam, front - h, phase);
}

// Value noise in 0…1 with a fully mixed hash (Murmur3's finaliser, high bits): groundNoise's
// keeps low bits that repeat in lattice patterns once thresholded into foam.
float swashNoise(float2 q) {
    float2 i = floor(q), f = q - i;
    f = f * f * (3.0 - 2.0 * f);
    float v[4];
    for (int k = 0; k < 4; k++) {
        int2 c = int2(i) + int2(k & 1, k >> 1);
        uint h = uint(c.x) * 0x85ebca6bu + uint(c.y) * 0xc2b2ae35u + 0x9e3779b9u;
        h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
        v[k] = float(h >> 8) / 16777215.0;
    }
    return mix(mix(v[0], v[1], f.x), mix(v[2], v[3], f.x), f.y);
}

// Cells: 1 at a jittered centre per unit cell, falling to 0 a cell away (Worley, nearest).
float foamCells(float2 q) {
    float2 c0 = floor(q);
    float best = 1e9;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            int2 c = int2(c0) + int2(i, j);
            uint h = uint(c.x) * 0x85ebca6bu + uint(c.y) * 0xc2b2ae35u + 0x27d4eb2fu;
            h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
            float2 jitter = float2(float(h & 0xffffu), float(h >> 16)) / 65535.0;
            float2 d = q - float2(c) - jitter;
            best = min(best, dot(d, d));
        }
    }
    return 1.0 - saturate(sqrt(best));
}

// The swash sheet's look at a sand point (terrainFragment): coverage (x), the leading bore's
// foam (y), the foam and scum carried in the sheet (z), and its thickness in metres (w); and
// through `ripple` a slope for the moving ripples on it. `above` is the front's height over the
// sand (swashSand z), `phase` the swash's phase, `up` the up-beach direction, `footprint` metres
// per pixel, `local` xy wrapped every 4 km in full precision (VOut.local: the world's float xy
// tens of kilometres out steps by ~8 mm, and the patterns' contours showed those steps as
// hairlines close up).
float4 swashSheet(constant OceanParams &o, float hs, float period, float2 xy, float2 local, float above, float front, float runup, float phase,
                  float2 up, float footprint, float time, float heightWidth, thread float2 &ripple) {
    ripple = 0.0;
    float4 r = 0.0;
    // A crisp edge, antialiased over the pixel (the front is a contour of the sand's height).
    // `heightWidth` is fwidth of the sand's height, taken by the caller where every pixel of the
    // quad runs it (the front moves little across a pixel): taken here, inside the swash's
    // branch, quads on its edge read garbage from pixels that skipped it, a dotted contour line.
    float aa = max(heightWidth, 1e-4);
    r.x = saturate(above / aa + 0.5) * (phase < kSwashShare ? 1.0 : 0.0);
    if (r.x <= 0.0) return r;
    float x = phase / kSwashShare;
    // How far up the beach the water has been carried (m): the front's distance on the slope.
    // Patterns in coordinates wrapped every 4 km (seams that far apart) and turned off the
    // noise's lattice: at world coordinates tens of kilometres out, noise a few decimetres
    // across loses its precision and shows its cells.
    // The carried distance from the clock alone (the swash's phase without its arrival delay up
    // the beach): the delay shifts the front a metre per metre up, and would squeeze the patterns.
    float ca = time / period + 0.08 * swashNoise(xy / 160.0);
    float xa = fract(ca) / kSwashShare;
    // A smooth run-up (no cusps, no wave-to-wave sections): varying over a few metres, it would
    // shear the patterns into streaks up the beach.
    float smoothRunup = 0.75 * swashRunup(o, hs, period, float2(0.0), 0.0, 0.5) / max(0.55 + 0.45 * swashNoise(float2(0.0)), 0.1);
    float travelled = (xa < 1.0 ? smoothRunup * 4.0 * xa * (1.0 - xa) : 0.0) / kSwashBeta;
    float2 q = local - up * travelled;
    q = float2(0.8 * q.x - 0.6 * q.y, 0.6 * q.x + 0.8 * q.y);
    // The bore: white water along the leading edge, 0.5–2 m wide on the slope, strong early on
    // the uprush and thinning as it slows.
    float uprush = saturate(1.0 - x / 0.5);
    float width = mix(0.5, 2.0, uprush) * kSwashBeta;
    float rag = swashNoise(q / 1.1 + 6.1);
    float bore = (1.0 - smoothstep(0.0, width * (0.6 + 0.8 * rag), above)) * uprush;
    float churn = smoothstep(0.25, 0.65, swashNoise(q / 0.35 + 3.3));
    r.y = saturate(bore * (0.55 + 0.45 * churn));
    // Foam and scum riding in the sheet: patches carried up with it and back, thinner the
    // further behind the bore and the later in the swash. In q's fixed axes: turned into the
    // beach's own (up, across) and squashed along it, q (kilometres from the wrap's origin) swung
    // with every millimetre step of `up`, which the shore texture resolves only that finely tens of
    // kilometres out, and the cells jumped by decimetres: hairlines up the beach, a few cm apart.
    float behind = above / max(runup, 0.05);
    float2 sq = q;
    // Rounded blobs (a cell pattern, not thresholded value noise, whose bilinear lattice shows as
    // dashes), with a little finer lace through them.
    float blobs = smoothstep(0.45, 0.75, foamCells(sq / 1.4 + 1.9));
    float specks = smoothstep(0.55, 0.85, foamCells(sq / 0.45 + 8.8));
    float patches = 0.75 * blobs + 0.35 * specks * (1.0 - blobs);
    float scum = patches * (1.0 - smoothstep(0.1, 0.6, behind)) * mix(0.75, 0.12, saturate(x));
    r.z = mix(scum, 0.15 * mix(0.8, 0.25, x), smoothstep(0.05, 0.3, footprint));
    // Thickness: a few centimetres behind the bore, a film near the edge and on the backwash.
    r.w = min(above, 0.08) * mix(1.0, 0.4, smoothstep(0.5, 1.0, x));
    // Ripples: irregular, two scales, carried with the flow and drifting on their own; gentle
    // (slopes of a few hundredths), so the film stays glassy and its reflection only wavers.
    float2 p = local - up * travelled;
    p = float2(0.6 * p.x - 0.8 * p.y, 0.8 * p.x + 0.6 * p.y);
    float2 slope = 0.0;
    const float2 octave[2] = { float2(0.9, 0.025), float2(0.33, 0.012) };
    for (int k = 0; k < 2; k++) {
        float2 rq = p / octave[k].x + time * float2(0.21, -0.13) * float(k + 1) + float(k) * 17.3;
        float e = 0.2;
        float c0 = swashNoise(rq);
        slope += float2(swashNoise(rq + float2(e, 0.0)) - c0, swashNoise(rq + float2(0.0, e)) - c0) / (e * octave[k].x)
               * octave[k].y * octave[k].x * 4.0;
    }
    ripple = slope * (1.0 - smoothstep(0.03, 0.15, footprint));
    return r;
}

"""

let oceanShaderSource = causticShaderSource + """
// ---- Ocean: spectrum, FFT, displacement maps (OceanRenderer.update) ----
constant uint kOceanN = 256;

float2 cmul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

// Inverse FFTs of 256 points in threadgroup memory: 4 fields at once, 128 threads, radix-2
// decimation in time in place from bit-reversed input; e^{iπm/128} from a table.
void oceanButterflies(threadgroup float2 (*buffer)[256], threadgroup float2 *twiddle, uint t) {
    for (uint s = 1u; s < kOceanN; s <<= 1u) {
        uint j = t % s, i0 = (t / s) * 2u * s + j, i1 = i0 + s;
        float2 w = twiddle[j * (128u / s)];
        for (uint f = 0u; f < 4u; f++) {
            float2 a = buffer[f][i0], b = cmul(buffer[f][i1], w);
            buffer[f][i0] = a + b;
            buffer[f][i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Pass 1, one threadgroup per row of a cascade (the cascades this frame updates): h(k, t) = h0(k) e^{−iωt} + conj(h0(−k)) e^{iωt}
// and from it four complex fields, each two real ones packed as f + ig (Tessendorf 2001):
// horizontal displacement x + iy, height + i·∂Dx/∂y, slope ∂h/∂x + i·∂h/∂y, and
// ∂Dx/∂x + i·∂Dy/∂y; then the row's inverse FFT of each.
kernel void oceanRows(constant OceanParams &o [[buffer(0)]],
                      const device float4 *h0 [[buffer(1)]],
                      const device float *omega [[buffer(2)]],
                      device float2 *spectrum [[buffer(3)]],
                      constant uint4 &cascades [[buffer(4)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]]) {
    threadgroup float2 buffer[4][256];
    threadgroup float2 twiddle[128];
    uint y = group.x, c = cascades[group.y], plane = kOceanN * kOceanN;
    float a = 3.14159265 * float(t) / 128.0;
    twiddle[t] = float2(cos(a), sin(a));
    float dk = 6.2831853 * o.invPatch[c];
    float ky = (float(y) - float(kOceanN / 2)) * dk;
    for (uint x = t; x < kOceanN; x += 128u) {
        uint idx = c * plane + y * kOceanN + x;
        float4 h00 = h0[idx];
        float phase = omega[idx] * o.time.x;
        float cw = cos(phase), sw = sin(phase);
        float2 h = cmul(h00.xy, float2(cw, -sw)) + cmul(float2(h00.z, -h00.w), float2(cw, sw));
        float kx = (float(x) - float(kOceanN / 2)) * dk;
        float k = sqrt(kx * kx + ky * ky);
        float ik = k > 1e-6 ? 1.0 / k : 0.0;
        float2 ih = float2(-h.y, h.x);
        uint r = reverse_bits(x) >> 24;
        buffer[0][r] = ih * (kx * ik) - h * (ky * ik);
        buffer[1][r] = h - ih * (kx * ky * ik);
        buffer[2][r] = ih * kx - h * ky;
        buffer[3][r] = -h * (kx * kx * ik) - ih * (ky * ky * ik);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    oceanButterflies(buffer, twiddle, t);
    for (uint x = t; x < kOceanN; x += 128u) {
        for (uint f = 0u; f < 4u; f++) spectrum[(c * 4u + f) * plane + y * kOceanN + x] = buffer[f][x];
    }
}

// Pass 2, one threadgroup per column of a cascade: the columns' inverse FFTs, then the maps:
// displacement (λDx, λDy, h, λ∂Dx/∂y), derivatives (∂h/∂x, ∂h/∂y, λ∂Dx/∂x, λ∂Dy/∂y; with the
// displacement's last, the Jacobian), and the slopes' second moments for filtering (LEAN:
// variance = E[s²] − E[s]² in any mip).
kernel void oceanColumns(constant OceanParams &o [[buffer(0)]],
                         const device float2 *spectrum [[buffer(1)]],
                         texture2d_array<float, access::write> displacement [[texture(0)]],
                         texture2d_array<float, access::write> derivatives [[texture(1)]],
                         texture2d_array<float, access::write> moments [[texture(2)]],
                         constant uint4 &cascades [[buffer(4)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
    threadgroup float2 buffer[4][256];
    threadgroup float2 twiddle[128];
    uint x = group.x, c = cascades[group.y], plane = kOceanN * kOceanN;
    float a = 3.14159265 * float(t) / 128.0;
    twiddle[t] = float2(cos(a), sin(a));
    for (uint y = t; y < kOceanN; y += 128u) {
        uint r = reverse_bits(y) >> 24;
        for (uint f = 0u; f < 4u; f++) buffer[f][r] = spectrum[(c * 4u + f) * plane + y * kOceanN + x];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    oceanButterflies(buffer, twiddle, t);
    float lambda = o.grid.w;
    for (uint y = t; y < kOceanN; y += 128u) {
        // The spectrum is centred on k = 0: undo the half-period shift.
        float sign = ((x + y) & 1u) != 0u ? -1.0 : 1.0;
        float2 d = buffer[0][y] * sign, b = buffer[1][y] * sign;
        float2 s = buffer[2][y] * sign, e = buffer[3][y] * sign;
        uint2 p = uint2(x, y);
        displacement.write(float4(lambda * d.x, lambda * d.y, b.x, lambda * b.y), p, c);
        derivatives.write(float4(s.x, s.y, lambda * e.x, lambda * e.y), p, c);
        moments.write(float4(s.x * s.x, s.y * s.y, s.x * s.y, 0.0), p, c);
    }
}

// ---- Whitecaps (research/waves.md, gap 3; Atlas, GDC 2019; Crest) ----
// Each of the long cascades keeps a foam map in its patch's space, fixed in the world: where its
// crests fold (the Jacobian of the choppy displacement drops well under 1, by some multiple of
// the cascade's own spread of it, λσ_slope) foam is added, the more the longer and harder the
// crest folds, and everywhere it fades by e^(−dt/τ). The crest runs on at the waves' speed and
// leaves its foam behind to thin out over seconds, as whitecaps do (5–20 s).

// Seconds the foam fades over (e-folding), the fold that starts a cap (in the cascade's σ of
// 1 − J under 1), the fold's span from a trace of foam to a full cap, how fast a held fold
// piles it up (per second; up to 1.5, a dense cap that lasts longer), and how fast it spreads
// into its neighbours (per second: an ageing patch widens and thins).
constant float kFoamFade = 6.0;
constant float kFoamOnset = 2.95;
constant float kFoamSpan = 0.6;
constant float kFoamGrowth = 0.6;
constant float kFoamSpread = 0.4;

// One step of the foam over every cascade with whitecaps (z): `step` xyz the seconds each fades
// by (−1: not updated this frame, kept as it was), w 1 to start over from this moment's folds.
kernel void oceanFoam(constant OceanParams &o [[buffer(0)]],
                      constant float4 &step [[buffer(1)]],
                      texture2d_array<float, access::read> derivatives [[texture(0)]],
                      texture2d_array<float, access::read> displacement [[texture(1)]],
                      texture2d_array<float, access::read> previous [[texture(2)]],
                      texture2d_array<float, access::write> foam [[texture(3)]],
                      uint3 g [[thread_position_in_grid]]) {
    if (g.x >= foam.get_width() || g.y >= foam.get_height()) return;
    uint c = g.z;
    float dt = step[c];
    float f = previous.read(g.xy, c).r;
    if (dt >= 0.0 || step.w > 0.5) {
        float4 dv = derivatives.read(g.xy, c);
        float shear = displacement.read(g.xy, c).w;
        float j = (1.0 + dv.z) * (1.0 + dv.w) - shear * shear;
        float sigma = max(o.grid.w * sqrt(max(o.slopeXX[c] + o.slopeYY[c], 0.0)), 1e-3);
        float inject = saturate((1.0 - kFoamOnset * sigma - j) / (kFoamSpan * sigma));
        float held = max(dt, 0.0);
        if (step.w > 0.5) {
            f = inject;
        } else {
            uint2 last = uint2(foam.get_width() - 1, foam.get_height() - 1);
            float around = previous.read(uint2(g.x == 0 ? last.x : g.x - 1, g.y), c).r
                         + previous.read(uint2(g.x == last.x ? 0 : g.x + 1, g.y), c).r
                         + previous.read(uint2(g.x, g.y == 0 ? last.y : g.y - 1), c).r
                         + previous.read(uint2(g.x, g.y == last.y ? 0 : g.y + 1), c).r;
            f = mix(f, 0.25 * around, saturate(kFoamSpread * held)) * exp(-held / kFoamFade);
        }
        f = min(max(f, inject) + inject * held * kFoamGrowth, 1.5);
    }
    foam.write(float4(f, 0.0, 0.0, 0.0), g.xy, c);
}

// The sky environment the sea reflects: the sky-view LUT lifted to the horizon, the cirrus, and the
// cloud cover over the camera at the cloud base (lit grey bases, hazed with distance).
kernel void oceanSkyEnvironment(constant Uniforms &u [[buffer(0)]],
                                texture2d<float> skyView [[texture(0)]],
                                texture2d<float> cloudMap [[texture(1)]],
                                texture2d<float, access::write> env [[texture(2)]],
                                texture2d<float> cirrusNoise [[texture(3)]],
                                texture2d<float> cirrusSun [[texture(4)]],
                                uint2 g [[thread_position_in_grid]]) {
    uint side = env.get_width();
    if (g.x >= side || g.y >= side) return;
    float3 d = hemiOctDecode((float2(g) + 0.5) / float(side));
    float3 color = skyAbove(skyView, d);
    // The cirrus sheet over the sky (as skyFragment draws it), a texel's width blurred.
    if (d.z > 0.0) {
        CirrusSample cirrus = cirrusLayer(u.cirrus, cirrusNoise, cirrusSun, u.cameraPosition, d, 1.6 / float(side),
                                          u.sunDirection, skyIrradiance(u, float3(0.0, 0.0, 1.0)));
        color = compositeCirrus(cirrus, color, color, d);
    }
    float base = u.cloudLayer.x;
    if (d.z > 0.02 && u.cameraPosition.z < base) {
        float t = (base - u.cameraPosition.z) / d.z;
        float cover = cloudCoverage(u, cloudMap, u.cameraPosition.xy + d.xy * t);
        float3 l = normalize(u.sunDirection);
        // Seen from near the sea, a cumulus shows its sunlit flanks as much as its base.
        float3 cloud = (u.sunRadiance * (0.25 + 0.6 * max(l.z, 0.0)) + skyIrradiance(u, float3(0.0, 0.0, 1.0))) * (0.85 / 3.14159265);
        cloud = mix(cloud, skyAbove(skyView, d), kHazeMax * (1.0 - exp(-t / kHazeDistance)));
        color = mix(color, cloud, 0.75 * smoothstep(0.15, 0.55, cover));
    }
    env.write(float4(color, 1.0), g);
}

// The reflection source the next frame's sea marches through (seaReflection), from this
// frame's shaded colour and depth: each texel a 2×2 block, the tone mapping undone (rgb, post-
// exposure), and its view depth (the nearest of the four) or kReflectionSky where all four
// are sky. The sun's disc is replaced by the sky behind it (the glint mirrors the sun, and the
// tone mapper clipped it anyway); the sea past the far plane (sky depth, below the horizon)
// is marked -1: nothing to mirror.
kernel void seaReflectionSource(constant Uniforms &u [[buffer(0)]],
                                texture2d<float, access::read> color [[texture(0)]],
                                depth2d<float, access::read> depth [[texture(1)]],
                                texture2d<float, access::write> out [[texture(2)]],
                                texture2d<float> skyView [[texture(3)]],
                                uint2 g [[thread_position_in_grid]]) {
    if (g.x >= out.get_width() || g.y >= out.get_height()) return;
    uint2 size = uint2(color.get_width(), color.get_height());
    float3 l = normalize(u.sunDirection);
    float3 sum = 0.0;
    float nearest = 1e30, n = 0.0;
    bool sky = true, blank = false;
    for (uint k = 0; k < 4; k++) {
        uint2 q = min(g * 2 + uint2(k & 1, k >> 1), size - 1);
        float z = depth.read(q);
        float2 ndc = float2((float(q.x) + 0.5) / float(size.x) * 2.0 - 1.0, 1.0 - (float(q.y) + 0.5) / float(size.y) * 2.0);
        float3 c = pbrNeutralInverse(color.read(q).rgb);
        if (z >= 1.0) {
            float4 far = u.inverseViewProjection * float4(ndc, 1.0, 1.0);
            float3 dir = normalize(far.xyz / far.w);
            if (dir.z < 0.0) blank = true;
            else if (dot(dir, l) > cos(0.0065)) c = skyRadiance(skyView, dir) * u.exposure;
        } else {
            sky = false;
            float4 w = u.inverseViewProjection * float4(ndc, z, 1.0);
            nearest = min(nearest, (u.viewProjection * float4(w.xyz / w.w, 1.0)).w);
        }
        sum += c;
        n += 1.0;
    }
    float a = sky ? (blank ? -1.0 : 65000.0) : min(nearest, 0.9 * kReflectionSky);
    out.write(float4(sum / n, a), g);
}

// ---- Ocean: the surface (OceanRenderer.draw*) ----
struct OceanOut {
    float4 position [[position, invariant]];
    float3 world;           // displaced surface
    float2 plane;           // the undisplaced point, where the maps are read
    float depth;            // water depth under it (m)
    float crest;            // its height above the mean sea (m)
    // Near the camera, the floor's slope (xy) and convexity (z) under the vertex, valid where
    // w is 1 (oceanFloorShape); further out the fragment works them out itself.
    float4 floorShape;
    float4 surf;            // surfSetting: each system's height, smoothed depth, lace
    float4 crests;          // each system's arrival (periods) and crest spacing (m)
    float4 heading;         // each system's direction of travel
    float drift;            // the sets' timing (surfSetDrift)
    float2 beta;            // the bed's slope along each system's heading (surfSetting)
    float filter;           // metres the vertex's displacement was filtered over (OceanPoint)
    float3 surfShape;       // the surf's slope (xy) and stretch (z) there (surfWave)
    float swash;            // the still line's swing by the shore (m, oceanSwash)
    float4 shelter;         // OceanPoint's
    float calm;
};

struct OceanMotionOut {
    float4 position [[position, invariant]];
    float3 world;           // displaced surface
    float4 now;             // this frame's clip position (jittered)
    float4 before;          // where last frame's surface put this point, in last frame's clip space
};

// The water's clip position, pulled a hair towards the eye in depth (an NDC offset worth
// ~1 mm at 100 m and tens of metres at 8 km). A few kilometres out depth steps grow coarser
// than the shallows are deep, and interpolation error of a step would let the sea floor poke
// through; land that low by the shore is under a pixel at that range.
float4 oceanClip(constant Uniforms &u, float3 world) {
    float4 clip = u.viewProjection * float4(world - u.cameraPosition, 1.0);
    clip.z -= 2e-7 * clip.w;
    return clip;
}

// Metres per pixel at `distance` (60° vertical field of view).
float oceanFootprint(constant Uniforms &u, float distance) {
    return distance * 1.1547 / u.frame.y;
}

// Water depth under xy from the streamed heights at a level as coarse as the grid; off the
// heightfield, the open ocean.
float oceanWaterDepth(constant Uniforms &u, constant TerrainParams &t, const device int *pages,
                      texture2d_array<ushort, access::read> tiles, float2 xy, float spacing) {
    if (any(xy < 0.0) || any(xy > float2(t.domainSize))) return 4000.0;
    int level = clamp(int(floor(log2(max(spacing / t.cellMetres, 1.0)))), 0, t.levels - 1);
    return u.seaLevel - levelHeight(t, pages, tiles, level, xy);
}

struct OceanPoint {
    float2 plane;
    float depth;
    float filter;           // metres the displacement is filtered over (mesh and pixel)
    float4 shelter;         // each cascade's share of the open sea's amplitude (SeaShelter)
    float calm;             // the capillary roughness's share of the open sea's (the wind's lee)
};

// The sea's shelter at xy: each cascade's amplitude factor, and the capillaries' (shore.y).
// Past the domain it opens up to the open sea over a few kilometres.
float4 oceanShelter(constant TerrainParams &t, texture2d<float> shelter, texture2d<float> shore, float2 xy,
                    thread float &calm) {
    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    float2 size = float2(t.domainSize);
    float2 uv = xy / size;
    float outside = length(max(max(-xy, xy - size), 0.0));
    float open = smoothstep(0.0, 4000.0, outside);
    calm = mix(shore.sample(linear, uv, level(0)).y, 1.0, open);
    return mix(shelter.sample(linear, uv, level(0)), float4(1.0), open);
}

// A vertex of a sea node's grid: CDLOD morphing onto the next level's grid towards the
// ring's far edge, as terrainVertex does.
OceanPoint oceanPoint(constant Uniforms &u, constant OceanParams &o, constant TerrainParams &t, TerrainNode node,
                      uint vid, const device int *pages, texture2d_array<ushort, access::read> tiles,
                      texture2d<float> shelter, texture2d<float> shore) {
    uint row = uint(node.quads + 1);
    float2 g = float2(float(vid % row), float(vid / row));
    float spacing = ldexp(o.grid.x, node.lod);
    float2 xy = node.origin + g * spacing;
    float distance0 = distance(float3(xy, u.seaLevel), u.cameraPosition);
    float ms = at(o.morphStart, node.lod), me = at(o.morphEnd, node.lod);
    float morph = saturate((distance0 - ms) / max(me - ms, 1.0));
    xy -= fmod(g, 2.0) * spacing * morph;
    OceanPoint p;
    p.plane = xy;
    p.depth = oceanWaterDepth(u, t, pages, tiles, xy, spacing);
    float footprint = oceanFootprint(u, distance(float3(xy, u.seaLevel), u.cameraPosition));
    p.filter = max(spacing * (1.0 + morph), footprint);
    p.shelter = oceanShelter(t, shelter, shore, xy, p.calm);
    return p;
}

// Displacement at a point from the four cascades, each filtered to the grid (its mip) and
// faded out where its waves drop under ~2 filter widths, each shrunk by the depth.
float3 oceanDisplacement(constant OceanParams &o, texture2d_array<float> maps, OceanPoint p) {
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat);
    float3 d = 0.0;
    for (int c = 0; c < 4; c++) {
        float wavelength = 6.2831853 / max(o.meanK[c], 1e-4);
        float w = smoothstep(2.0, 4.0, wavelength / p.filter);
        if (w <= 0.0) continue;
        float mip = log2(max(p.filter * float(kOceanN) * o.invPatch[c], 1.0));
        float4 v = maps.sample(s, oceanUV(o, c, p.plane), uint(c), level(mip));
        d += v.xyz * (w * oceanWaveFactor(o, c, p.depth, p.shelter[c]));
    }
    return d;
}

// ---- Surf (research/ocean.md, step O4, shore foam) ----
// Foam where waves break arriving at the shore: each swell system's crests as refracted and
// shoaled over the bathymetry (WaveRefraction, baked into the wave texture), breaking where a
// wave's height nears the depth; whitewater bands with a sharp front and a fading trail on
// the crests' own clock, crowding and bending as the crests do, broken into sections along the
// shore and grouped into sets; a lace of residual foam at the waterline. Advected bubbles, faded to their mean coverage where a pixel
// spans them.

// Gradient noise in about −1…1 for the foam, without trigonometry: each lattice point's
// gradient straight from its hash (gradientNoise's costs a sine and cosine a corner).
float foamNoise(float2 p, uint seed) {
    float2 i = floor(p), f = p - i;
    float2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float4 g;
    for (int k = 0; k < 4; k++) {
        int2 o = int2(k & 1, k >> 1);
        int2 c = int2(i) + o;
        uint h = uint(c.x) * 0x85ebca6bu + uint(c.y) * 0xc2b2ae35u + seed * 0x9e3779b9u;
        h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
        float2 grad = float2(float(h & 0xffffu), float(h >> 16)) * (2.0 / 65535.0) - 1.0;
        g[k] = dot(grad, f - float2(o));
    }
    return 1.6 * mix(mix(g.x, g.y, u.x), mix(g.z, g.w, u.x), u.y);
}

// Two independent foamNoise fields at once (one hash a corner, its bits split between them).
float2 foamNoise2(float2 p, uint seed) {
    float2 i = floor(p), f = p - i;
    float2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float4 gx, gy;
    for (int k = 0; k < 4; k++) {
        int2 o = int2(k & 1, k >> 1);
        int2 c = int2(i) + o;
        uint h = uint(c.x) * 0x85ebca6bu + uint(c.y) * 0xc2b2ae35u + seed * 0x9e3779b9u;
        h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
        float4 grad = float4(float(h & 0xffu), float((h >> 8) & 0xffu), float((h >> 16) & 0xffu), float(h >> 24))
                      * (2.0 / 255.0) - 1.0;
        float2 d = f - float2(o);
        gx[k] = dot(grad.xy, d);
        gy[k] = dot(grad.zw, d);
    }
    return 1.6 * float2(mix(mix(gx.x, gx.y, u.x), mix(gx.z, gx.w, u.x), u.y),
                        mix(mix(gy.x, gy.y, u.x), mix(gy.z, gy.w, u.x), u.y));
}

// Foam's rafts at q (in cell units, on a jittered lattice): 1 where there is foam. The cells
// are a power diagram (each centre weighted at random, so cells of mixed sizes). Foam is
// what's left around holes punched in them: `open` 0 (young, dense foam) leaves a blanket with
// a few small round holes in some cells; towards 1 (thinning, old) every cell's hole grows
// until only the walls between them are left, fat where three cells meet (the holes don't
// reach the corners), each wall its own thickness, and more and more of them gone (`gaps`),
// so cells merge into bigger holes. `aa`: the edges' softness (cell units).
float foamRafts(float2 q, float open, float aa) {
    float2 c0 = floor(q);
    float b1 = 1e9, b2 = 1e9;
    float2 p1 = 0.0, p2 = 0.0;
    uint h1 = 0u, h2 = 0u;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            int2 c = int2(c0) + int2(i, j);
            uint h = (uint(c.x) * 1597334677u) ^ (uint(c.y) * 3812015801u);
            h *= 1597334677u;
            h ^= h >> 15;
            float2 p = float2(c) + 0.1 + 0.8 * float2(float(h & 0xffu), float((h >> 8) & 0xffu)) / 255.0;
            float2 d = q - p;
            // Power distance: a weight up to a quarter cell² grows a cell at its neighbours' cost.
            float pd = dot(d, d) - 0.3 * float((h >> 16) & 0xffu) / 255.0;
            if (pd < b1) {
                b2 = b1; p2 = p1; h2 = h1;
                b1 = pd; p1 = p; h1 = h;
            } else if (pd < b2) {
                b2 = pd; p2 = p; h2 = h;
            }
        }
    }
    // Distance to the wall between the two nearest cells (their power bisector).
    float wallDist = (b2 - b1) / max(2.0 * length(p2 - p1), 1e-3);
    // Holes: in a share of the cells when the foam is young, every one as it opens up, each
    // its own size.
    float2 rand1 = float2(float(h1 >> 24), float((h1 >> 4) & 0xffu)) / 255.0;
    float2 rand2 = float2(float(h2 >> 24), float((h2 >> 4) & 0xffu)) / 255.0;
    float share = mix(0.3, 1.05, open);
    float size = mix(0.05, 0.62, open);
    // A cell's hole grows in from nothing as the share passes it (popping in whole flickered).
    float g1 = saturate((share - rand1.y) / 0.12), g2 = saturate((share - rand2.y) / 0.12);
    float r1 = g1 > 0.0 ? size * (0.4 + 0.9 * rand1.x) * g1 - aa : -1.0;
    float r2 = g2 > 0.0 ? size * (0.4 + 0.9 * rand2.x) * g2 - aa : -1.0;
    // Holes are bubbles burst out of the foam: squashed each its own way and with ragged rims
    // (a little noise on the distance), not circles.
    float2 rim = foamNoise2(q * 2.7, 41u);
    float2 s1 = float2(1.0 + 0.5 * (rand1.x - 0.5), 1.0 - 0.5 * (rand1.y - 0.5));
    float2 s2 = float2(1.0 + 0.5 * (rand2.y - 0.5), 1.0 - 0.5 * (rand2.x - 0.5));
    float d1 = length((q - p1) * s1) + 0.09 * rim.x, d2 = length((q - p2) * s2) + 0.09 * rim.y;
    float hole = max(1.0 - smoothstep(r1 - aa, r1 + aa, d1), 1.0 - smoothstep(r2 - aa, r2 + aa, d2));
    // The wall between them: its own thickness, or gone.
    uint pair = (h1 ^ h2) * 2654435761u;
    pair ^= pair >> 13;
    // Past 1 (the oldest foam) the walls go on thinning and breaking until none are left.
    float thick = max(mix(0.09, 0.025, open), 0.0) * (0.4 + 1.2 * float(pair & 0xffu) / 255.0);
    // Walls and cells fade out over a stretch of `open` rather than vanish at a threshold:
    // the foam ages every frame, and a cell or wall switching off at once flickered.
    float gapAt = float((pair >> 8) & 0xffu) / 255.0;
    float gap = smoothstep(gapAt - 0.08, gapAt + 0.08, 0.45 * open + 2.0 * max(open - 1.0, 0.0));
    float wall = (1.0 - gap) * (1.0 - smoothstep(thick, thick + aa, wallDist));
    // The oldest (open 1…1.4): whole cells' remains dissolve, at random, until none are left.
    float goneAt = rand1.x * 0.7 + rand1.y * 0.3;
    float gone = smoothstep(goneAt - 0.12, goneAt + 0.12, 2.5 * (open - 1.0));
    return max(1.0 - hole, wall) * (1.0 - gone);
}

// The shorebreak (surfSetting): metres from the (smoothed) shoreline over which the waves
// re-form (all of them within x, none past y), their significant height's share of the
// bigger system's offshore one, and the beach's underwater step they break on (rise over run).
// (A share of the offshore height, not of the inner water's smoothed depth: that varied from
// beach to beach with the bar ~150 m out, and broke them anywhere from the sand to 60 m out.
// 0.26 of the 2.3 m trade swell, ~0.6 m, breaks ~1.4 m deep: 30–40 m out on the step. Both
// systems the same: the inner water sets it, and the 1.5 m north swell's own share broke ~10 m out.)
// Re-forming from 100 m in leaves the bores' whitewater over the inner bar and a 30–40 m lull of
// green waves before the shorebreak (from 130 m the surf zone looked empty from the air).
constant float2 kShoreFace = float2(50.0, 100.0);
constant float kReform = 0.26;
constant float kShoreFaceSlope = 0.08;

// What the surf does around a water point, worked out per vertex from the wave texture
// (WaveRefraction: the crests refracted and shoaled over the bathymetry): the trade swell's and
// the north swell's local significant heights (x, y, m; none in pockets of sea a few tens of
// metres inland of the smoothed shoreline), the depth they break against (z: the water's depth
// smoothed over ~150 m, or the local one where shallower) and how much waterline
// lace waves leave (w); through `crests` each system's arrival (in its periods) and the spacing
// of its crests (m), through `heading` the direction each travels, and through `drift` the
// sets' timing (surfSetDrift). Out past where the sets' biggest waves break (~2.5 Hs deep, at
// least 8 m) there is none.
float4 surfSetting(constant Uniforms &u, constant OceanParams &o, constant TerrainParams &t, texture2d<float> shore,
                   texture2d<float> waves, texture2d<float> slopes, float2 xy, float depth, thread float4 &crests,
                   thread float4 &heading, thread float &drift, thread float2 &beta) {
    crests = float4(0.0, 0.0, 1.0, 1.0);
    heading = float4(0.0, 1.0, 0.0, 1.0);
    drift = 0.0;
    beta = 0.02;
    if (depth > 8.0 || any(xy < 0.0) || any(xy > float2(t.domainSize))) return float4(0.0, 0.0, 1e4, 0.0);
    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    float4 setting = shore.sample(linear, xy / t.domainSize, level(0));
    float4 gradient;
    float local;
    float4 w = surfWavesAt(waves, xy, t.domainSize, gradient, local);
    // None in pockets of sea a few tens of metres inland of the smoothed shoreline, fading in
    // from 8 m deep.
    // (Out to where its sets' biggest waves break, ~2.5 Hs deep, not a fixed 8 m: the trade
    // swell's break lay at 6 m on the swell-facing coasts, right in the fade.)
    float reach = max(8.0, 3.0 * max(w.z, w.w));
    float inland = (1.0 - smoothstep(25.0, 60.0, -setting.r)) * (1.0 - smoothstep(0.75 * reach, reach, depth));
    float2 g1 = float2(gradient.x, gradient.z), g2 = float2(gradient.y, gradient.w);
    float l1 = length(g1), l2 = length(g2);
    // Spacing between crests: the wavelength over the smoothed depth (held to WaveRefraction's
    // 2 m, as the bake's speeds), L0·√tanh(k0·h) (Eckart). The texture's own gradient (1/|∇τ|,
    // the same by the eikonal) steps from texel to texel, and so would the fronts' widths.
    float2 l0 = 9.81 * o.waves.xy * o.waves.xy / 6.2831853;
    float hc = max(setting.a, 2.0);
    float2 spacing = l0 * sqrt(tanh(6.2831853 * hc / l0));
    crests = float4(w.x, w.y, spacing);
    heading = float4(l1 > 1e-5 ? g1 / l1 : float2(0.0, 1.0), l2 > 1e-5 ? g2 / l2 : float2(0.0, 1.0));
    float hs = length(w.zw);
    float lace = max(saturate(hs / 1.0), 0.35) * inland;
    drift = surfSetDrift(xy);
    // The bed's slope along each system's heading (its breakers' progress and type), baked at
    // load (SurfLip.bedSlopes) from the depth the surf breaks against.
    beta = slopes.sample(linear, xy / t.domainSize, level(0)).xy;
    // Breaking against the shallower of the smoothed depth and the bake's (~40 m): the bake held
    // the heights to its own, and the shore break and the reef's knolls are where it is less.
    float breakDepth = min(setting.a, local);
    // The shorebreak (research/anywater.md): inside the outer break the waves are bores in a
    // saturated surf zone (the bake's Hs ≈ 0.6 h), which never break again. Nearing the beach
    // they re-form, smaller, over the inner water (Hs ~kReform of the offshore height) and break
    // again on the beach's steep underwater step: there the breaking depth is the floor's own,
    // and the bed as steep as that step (Refine.shorefaceSlope), so they plunge.
    float face = 1.0 - smoothstep(kShoreFace.x, kShoreFace.y, setting.r);
    if (face > 0.0) {
        float2 reformed = min(w.zw, kReform * max(o.surf.x, o.surf.y));
        w.zw = mix(w.zw, reformed, face);
        breakDepth = mix(breakDepth, max(depth, 0.0), face);
        beta = mix(beta, max(beta, float2(kShoreFaceSlope)), face);
    }
    return float4(w.z * inland, w.w * inland, breakDepth, lace);
}

// ---- Breaking waves (research/waves.md, item 4): face, lip and plunge ----
// Each wave's break progress p on its way in: 0 where it starts to break (the whitewater's own
// onset, H ≈ 0.78 h, jittered along the shore and wave to wave), ~0.3 with its face standing
// vertical, 0.5–0.8 throwing its crest forward, 1 collapsed into the bore. It is measured as the
// metres past the break line, (h_b − h) / tan β over the bed's slope along the wave's heading,
// in units of the distance a breaker takes to collapse (2.5–5 breaking heights, plunging to
// spilling). The breaker's type from the Iribarren number ξ = tan β / √(H_b / L0): spilling
// (the crest only crumbles) under ~0.3, plunging (a lip thrown ahead) over ~0.6.
// (Malan, Horizon Forbidden West, SIGGRAPH 2022; Thürey et al. 2007 for the lip.)

// The break line's ratio of the surf's own test (smoothstep(0.7, 0.9) of the set's H over h).
constant float kBreakRatio = 0.8;

// The break line's jitter for wave `index` at xy (tens of metres along the shore, every wave
// its own): 0.9…1.1.
float surfOnset(float2 xy, float index) {
    float2 r = float2(0.866 * xy.x - 0.5 * xy.y, 0.5 * xy.x + 0.866 * xy.y);
    return 0.9 + 0.2 * groundNoise(r / 35.0 + index * 0.71 + 2.9);
}

// Depth (m) a wave of its set's share `set` of the local significant height `hs` starts to break at.
float surfBreakDepth(constant OceanParams &o, float hs, float set, float onset) {
    return onset * hs * (0.6 + 0.5 * set) / (o.waves.z * kBreakRatio);
}

// The breaker's type, 0 spilling … 1 plunging, for a wave breaking `hb` metres deep on a bed
// sloping `beta` along its heading (o.breaking.x scales ξ for tuning).
float surfPlunge(constant OceanParams &o, float hb, float beta, float period) {
    float l0 = 9.81 * period * period / 6.2831853;
    float xi = clamp(beta, 0.0, 0.3) / sqrt(max(0.78 * hb, 0.05) / l0);
    return smoothstep(0.3, 0.6, xi * o.breaking.x);
}

// Break progress of a wave breaking `hb` metres deep (type `plunge`) whose crest is `ahead`
// metres shoreward of a point `h` metres deep on a bed sloping `beta`.
float surfProgress(float hb, float h, float beta, float plunge, float ahead) {
    float b = max(beta, 0.01);
    float span = mix(5.0, 2.5, plunge) * max(0.78 * hb, 0.3);
    return ((hb - max(h, 0.0)) / b + ahead) / span;
}

// How far a wave has risen from its shoaling height to its breaking one (0…1) at progress p.
float surfRise(float p) {
    return smoothstep(-0.6, 0.3, p);
}

// A breaker's shape at progress p (type `plunge`): its height's gain over the shoaling wave's (x;
// it peaks up as it breaks, then falls to the bore's), its face's width as a share of the
// shoaling one's (y), and how far forward its crest is thrown, in face widths (z: 0.5 stands
// the face vertical, more folds it under an overhanging lip; back to 0 as it collapses).
float3 surfShape(float p, float plunge) {
    float rise = surfRise(p);
    float collapse = smoothstep(0.55, 1.05, p);
    float gain = (1.0 + 0.15 * plunge * rise) * mix(1.0, mix(0.6, 0.45, plunge), collapse);
    float face = mix(1.0, mix(0.7, 0.4, plunge), rise);
    float over = 0.5 * smoothstep(0.0, 0.3, p) + mix(0.12, 1.8, plunge) * smoothstep(0.3, 0.7, p);
    return float3(gain, face, over * (1.0 - smoothstep(0.75, 1.05, p)));
}

// One crest's profile at ξ metres ahead of it along its heading (behind: negative), `a` high
// with a back `wb` and a face `wf` metres long (e-folding), its crest thrown `throwF` face widths
// forward: the height (x) and its slope dz/dξ (y), the forward displacement d (z: the higher the
// more, (z/a)² of the throw, so the face stands up, then folds under the crest) and dd/dξ (w).
float4 surfCrestProfile(float a, float xi, float wb, float wf, float throwF) {
    if (a <= 0.0) return 0.0;
    float z, dz;
    if (xi < 0.0) {
        z = a * exp(xi / wb);
        dz = z / wb;
    } else {
        z = a * exp(-xi / wf);
        dz = -z / wf;
    }
    float r = z / a;
    return float4(z, dz, throwF * wf * r * r, 2.0 * throwF * wf * r * dz / a);
}

// One system's breakers at xy: a wave train coming in with crests `spacing` metres apart, each
// a solid whitewater roller a couple of wave heights wide with an irregular leading edge, in
// sections that peel a little, trailing clumpy foam that thins over ~35 m behind it. Each wave
// is its set's share of the local significant height `hs` (surfSet) and breaks where that
// nears the breaker depth over the smoothed depth `h`: the sets' big waves further out, the
// small ones only on the inside. Returns its foam cover; through `front`, how much is the roller.
float surfBreakers(constant OceanParams &o, float arrival, float spacing, float hs, float h, float beta, float period,
                   float2 xy, float ragged, float footprint, float drift, float weight, thread float &front,
                   thread float &age, thread float &wave) {
    front = 0.0;
    age = 0.0;
    wave = 0.0;
    // Sections 50–300 m long, re-dealt every wave, peeling: each one's front lags a little
    // towards one end. In world axes (xy is tens of kilometres: rotating it by the waves'
    // direction, which varies across a triangle, would scramble every pattern).
    float section, u0, next;
    float index = surfClock(xy, o.time.x / period - arrival + 2.2 * ragged / spacing, period, section, u0, next);
    // How long ago this wave's front passed (s), and which wave it was: its foam's own clock.
    age = u0 * period;
    wave = index;
    // (The foam's clock runs even where no wave of this system breaks: the waterline's lace
    // reads it, and with none, age and wave stuck at 0 pinned it to the same spots for good.)
    if (hs < 0.05 || weight <= 0.0) return 0.0;
    float set = surfSet(o, index, drift);
    // Waves break near H/h ≈ 0.78: a set's biggest (~1.8 Hs) from Hs/h ≈ 0.43, ~0.72 of the bake's
    // saturated Hs/h (o.waves.z), where all of them have broken. Breakers also need waves of some
    // size (over ~0.2 m).
    // The break line is ragged over tens of metres and dealt anew every wave, and the
    // whitewater thickens over some metres from it: a crisp line along the (smooth) heights'
    // contour would cut each wave's trail off in a straight edge across it.
    float depthHs = o.waves.z * max(h, 0.5);
    // The whitewater starts where the breaker lands (surfProgress): at once for a spilling one,
    // its crest crumbling, and for a plunging one ~0.85 of the way, where its lip hits the water
    // ahead of it (SurfLip's sheet lands there too). Judged where this wave's crest passed this
    // point, so its trail starts at the landing, not along the whole crest behind it.
    float hb = surfBreakDepth(o, hs, set, surfOnset(xy, index));
    float plunge = surfPlunge(o, hb, beta, period);
    float land = mix(0.05, 0.85, plunge);
    float breaking = smoothstep(land - 0.15, land + 0.05, surfProgress(hb, h, beta, plunge, 0.0))
                     * smoothstep(0.15, 0.3, hs * set);
    // A solid roller 4–10 m wide.
    float width = clamp(4.0 * hs * set, 4.0, 10.0) / spacing;
    float f = 1.0 - smoothstep(0.6 * width, 1.4 * width, u0);
    // Dense whitewater right behind the roller, thinning into clumps over ~15 m and a short
    // lace, gone 2.5–6.5 s after the front (on the foam's clock, not by distance: a long trail of
    // thin cover reached the next wave, and drawn as rafts it left a standing web over the
    // whole surf zone).
    float trail = (0.85 * exp(-u0 * spacing / 15.0) + 0.2 * exp(-u0 * spacing / 30.0))
                  * (1.0 - smoothstep(2.5, 6.5, age));
    // Section ends ragged, and tapering over some tens of metres (the foam thinning into
    // clumps there), not cut straight across.
    float on = smoothstep(0.25, 0.5, section + 0.15 * ragged);
    // The leading edge feathered over half a metre (or a pixel), not cut.
    float lead = smoothstep(0.0, max(0.5, footprint) / spacing, u0);
    float bands = on * lead * max(f, trail);
    // A pixel wider than a fraction of the spacing sees the mean whitewater over a set.
    float spread = smoothstep(0.05, 0.25, footprint / spacing);
    // (The trail's integral, cut off where it has faded: ~4 s of the front's travel.)
    float mean = 0.55 * (width + min(0.85 * 15.0 + 0.2 * 30.0, 4.0 * spacing / period) / spacing);
    float meanBreaking = smoothstep(0.7, 0.9, 0.95 * hs / depthHs) * smoothstep(0.15, 0.3, 0.75 * hs);
    front = weight * breaking * on * lead * f * (1.0 - spread);
    return weight * mix(breaking * bands, meanBreaking * mean, spread);
}

// Foam cover (0…1) at a water point `depth` metres deep, from its surf setting, with the
// camera's `footprint` (m): both systems' breakers (surfBreakers) and a lace of residual foam at
// the waterline. Returns the cover, and through `roller` how much of it is the front (brighter).
// Each system's share of the surf (0…1): a system under ~30% of the other's height is left out
// (fading in to 50%), its breakers lost among the bigger ones'.
float2 surfWeights(float4 setting) {
    float top = max(max(setting.x, setting.y), 1e-3);
    return smoothstep(0.3, 0.5, setting.xy / top);
}

float surfFoam(constant OceanParams &o, float4 setting, float4 crests, float2 heading, float2 beta, float2 xy, float depth,
               float footprint, float drift, float impact, thread float &roller) {
    roller = 0.0;
    // The leading edge, a metre or two ragged.
    float ragged = groundNoise(xy / 2.5 + 4.1) - 0.5;
    float2 weight = surfWeights(setting);
    float f1, f2, age1, age2, wave1, wave2;
    float b1 = surfBreakers(o, crests.x, crests.z, setting.x, setting.z, beta.x, o.waves.x, xy, ragged, footprint, drift, weight.x,
                            f1, age1, wave1);
    float b2 = surfBreakers(o, crests.y, crests.w, setting.y, setting.z, beta.y, o.waves.y, xy, ragged, footprint, drift, weight.y,
                            f2, age2, wave2);
    // Where plunging lips hit the water (SurfLip's impact foam): fresh whitewater, as the roller's.
    b1 = max(b1, impact);
    f1 = max(f1, impact);
    // In world axes, wrapped every 4 km and turned off the noise's lattice.
    float2 local = xy - floor(xy / 4096.0) * 4096.0;
    float2 rs = float2(0.8 * local.x - 0.6 * local.y, 0.6 * local.x + 0.8 * local.y);
    // The whitewater runs on into the shallows as a thinning, ragged bore up to where it has run
    // out, a depth that varies along the shore over metres (a few to ~35 cm: on a 1:20 beach
    // the bore's end wanders by metres), not a contour line; past it the swash sheet on the sand
    // carries the bore on (swashSheet). Thinning into clumps, not fading as a whole.
    float n1 = swashNoise(rs / 1.4 + 2.7), n2 = swashNoise(rs / 7.0 + 9.1);
    float runout = 0.03 + 0.22 * n2 + 0.1 * n1;
    float run = smoothstep(runout - 0.02, runout + 0.3, depth);
    // Inside it, the roller's front runs on in clumps, with only a thin lace of its trail.
    float clumps = smoothstep(0.35, 0.7, swashNoise(rs / 0.8 + 5.3) + 0.35 * run);
    float shallow = clumps * max(0.85 * max(f1, f2), 0.3 * max(b1, b2));
    float bore = mix(shallow, max(b1, b2), run) * smoothstep(0.0, 0.03, depth);
    // Residual foam at the waterline in patches and threads, not a strip.
    // The foam's own clock: the wave whose whitewater this is (the bigger system's) and how long
    // since its front passed.
    // The bigger system's (by its local height, which holds still): choosing by whose foam is
    // brighter this frame swapped the whole pattern back and forth where the two were alike.
    bool second = setting.y > setting.x;
    float age = second ? age2 : age1, wave = second ? wave2 : wave1;
    // How old the foam is: fresh for a second or two, old (opened up, breaking into a few
    // streaks) by ~5 s.
    float old = smoothstep(1.0, 5.0, age);
    // Each wave leaves a fresh pattern, drifting on with it and ageing: its rafts' walls thin
    // and break, its cells open up, and what's left is pulled out into streaks. (Drifting by the
    // sea's whole time instead magnified the slightest turn of the waves' heading into streaks.)
    // The drift speeds up as the foam ages (the bore's return flow and the next wave's
    // pull), so the old foam moves rather than standing on the water.
    // At the waterline the foam left behind rides the swash instead: carried up the beach as
    // the wave runs up and back down with the backwash (a couple of metres each way at 1–2 m/s
    // over the wave's period), drifting slowly seaward. Carried on by the bore there it crept
    // shoreward a metre every second or so and read as standing still.
    float period = max(second ? o.waves.y : o.waves.x, 4.0);
    float swashing = 1.0 - smoothstep(0.05, 0.6, depth);
    float slosh = 2.5 * sin(6.2831853 * saturate(age / period)) - 0.2 * age;
    float carried = mix(0.6 * age + 0.12 * age * age, slosh, swashing);
    float2 q = xy - heading * carried + float2(fract(wave * 0.6180340), fract(wave * 0.3819660)) * 977.0;
    // In world axes, turned off every lattice, and warped (more as it ages: stretched).
    float2 r = float2(0.8 * q.x - 0.6 * q.y, 0.6 * q.x + 0.8 * q.y);
    // Residual foam at the waterline in patches and threads, not a strip, thinning between waves.
    // Its patches are the wave's own (r: new with each wave, drifting with it): drawn from the
    // world's fixed coordinates they stood still on the water, wave after wave, and their outline
    // was a narrow threshold of one noise, a hard white edge; now they fade in over a wider
    // range and die away as the wave ages, until the next wave's front brings fresh ones.
    float lace = (1.0 - smoothstep(0.02, 0.15, depth)) * smoothstep(0.3, 0.85, swashNoise(r / 0.6 + 1.9) + 0.25 * n2);
    float laceAge = (1.0 - 0.6 * old) * (1.0 - smoothstep(5.0, 12.0, age));
    float cover = saturate(bore + lace * 0.6 * setting.w * laceAge);
    if (cover <= 0.02) return 0.0;
    roller = max(f1, f2);
    // A pixel this coarse sees only the foam's cover.
    if (footprint >= 0.5) return cover;
    float2 warp = foamNoise2(r / 2.3, 11u) * (1.0 + 1.5 * old);
    // Patches and streaks 5–20 m across: dense foam beside thin (x), and where the rafts are
    // tight and bubbly or wide and open (y; more of them wide as the foam ages).
    float2 patch = foamNoise2(r / 11.0 + 0.6 * warp, 5u);
    float thick = saturate(cover * (0.75 + 0.55 * patch.x));
    // How far the foam has opened up: dense young whitewater a blanket with holes, thinning
    // foam a web of walls, the oldest a few broken filaments.
    // (Past 1 the last walls break away; under the roller, none.)
    // Held at 1 (a web of walls): past it the oldest foam's cells dissolve one by one, which in
    // the shallows left polygon shards; the trail's cover fades it out instead.
    float open = clamp(1.25 - 1.3 * thick + 0.6 * old - 1.5 * roller, 0.0, 1.0);
    float wide = smoothstep(-0.06, 0.06, patch.y + 0.5 * old - 0.2);
    // Warped at two scales so the rafts' walls (straight bisectors between cells) bend.
    float2 rw = r + 0.4 * warp + 0.18 * foamNoise2(r / 0.6 + 3.7, 29u);
    // Soft edges, ~5–10 cm at the least: bubbles, not cut paper.
    float aaFine = max(0.1, 1.2 * footprint / 0.5), aaWide = max(0.06, 1.2 * footprint / 1.5);
    float tight = wide < 1.0 ? foamRafts(rw / 0.5, open, aaFine) : 0.0;
    float loose = wide > 0.0 ? foamRafts(float2(0.5 * rw.x - 0.87 * rw.y, 0.87 * rw.x + 0.5 * rw.y) / 1.5 + 31.7, open, aaWide) : 0.0;
    // Where tight rafts meet wide ones both sets of holes are punched (a short way into each
    // side), not one faded through the other.
    float rafts = min(mix(1.0, tight, saturate(2.0 - 2.0 * wide)), mix(1.0, loose, saturate(2.0 * wide)));
    // As the cover thins the foam breaks up into a few streaks (~10 m along, 3 m across, in
    // world axes) with clear water between, rather than a web drawn evenly over the surf zone:
    // only where the streaks' noise tops what the cover leaves.
    float streak = 0.5 + 0.8 * foamNoise(float2(0.6 * r.x + 0.8 * r.y, 0.8 * r.x - 0.6 * r.y) / float2(10.0, 3.0)
                                         + 0.25 * warp, 37u);
    // (The waterline's thin residual foam thins out over a wider margin: a crisp cut there drew
    // hard white outlines on the water.)
    float margin = mix(0.08, 0.4, swashing * (1.0 - roller));
    float keep = smoothstep(-margin, margin, streak - 1.05 + 2.6 * thick - 0.3 * old + roller);
    float lacy = rafts * keep;
    // A pixel too coarse for the rafts sees their mean.
    lacy = mix(lacy, thick * (1.0 - 0.6 * open) * saturate(2.6 * thick - 0.3 * old + roller + 0.05),
               smoothstep(0.12, 0.35, footprint / mix(0.5, 1.5, wide)));
    // Thin foam is partly see-through (the water shows through it), dense foam opaque.
    lacy *= mix(mix(0.55, 0.35, swashing), 1.0, saturate(1.4 * thick + roller));
    return mix(lacy, cover, smoothstep(0.08, 0.5, footprint));
}

// The whitecaps' whiteness (0…1) at xy (oceanFoam's maps): each cascade's foam over `filter`
// (m, the pixel's footprint along the view; its mips, far out, the mean cover over the patch)
// with its pattern drawn at `footprint` (m, the pixel's size), less where its waves are
// sheltered (`atten`: oceanWaveFactor) and none over the last few metres of water (the surf's).
// Fresh foam (≥ 1) is a dense blanket with a few holes, ageing foam a web of walls and streaks
// stretched downwind, the oldest broken filaments (foamRafts), thinner and more see-through as
// it goes; a pixel too coarse for that sees their mean.
float oceanFoamCover(constant OceanParams &o, texture2d_array<float> foam, float2 xy, float filter, float footprint,
                     float4 atten, float depth) {
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat);
    float shallow = smoothstep(3.0, 8.0, depth);
    if (shallow <= 0.0) return 0.0;
    float f = 0.0;
    for (int c = 0; c < 3; c++) {
        float mip = log2(max(filter * float(kOceanN) * o.invPatch[c], 1.0));
        f += foam.sample(s, oceanUV(o, c, xy), uint(c), level(mip)).r * smoothstep(0.55, 0.9, atten[c]);
    }
    f *= shallow;
    if (f < 0.01) return 0.0;
    float alpha = mix(0.35, 0.92, saturate(f));
    float mean = alpha * min(f, 1.0) * 0.6;
    float coarse = smoothstep(0.12, 0.5, footprint);
    if (coarse >= 1.0) return mean;
    // Downwind (x) and across in world axes (the wind is the same everywhere), wrapped every
    // 4 km, turned off the lattices and warped.
    float2 w = length(o.remainder.zw) > 0.5 ? normalize(o.remainder.zw) : float2(1.0, 0.0);
    float2 local = xy - floor(xy / 4096.0) * 4096.0;
    float2 q = float2(dot(local, w), dot(local, float2(-w.y, w.x)));
    float2 warp = foamNoise2(q / float2(3.0, 1.6), 17u);
    // Patchy and streaked downwind (5 m along, 1.5 m across): the cap's outline broken up, not
    // the maps' smooth contour, and some of it thicker than the rest.
    float streak = 0.5 + 0.8 * foamNoise(q / float2(5.0, 1.5) + 0.7 * warp, 23u);
    float d = f * (0.5 + streak);
    // Rafts 1.2 m along the wind, 0.45 m across: the ageing foam streaks downwind. Soft edges
    // (a few centimetres at least).
    float2 r = (q + 0.5 * warp) / float2(1.2, 0.45);
    float open = clamp(1.15 - 0.8 * d, 0.0, 1.0);
    float lace = foamRafts(r, open, max(0.14, footprint / 0.45));
    // Through ageing foam, bubbles a third the size: it reads as foam, not cut-out sheets.
    if (lace > 0.0 && open > 0.15 && footprint < 0.08) {
        float fine = foamRafts(r * 3.1 + 17.3, 0.85 * open, max(0.14, 3.1 * footprint / 0.45));
        lace *= mix(1.0, fine, saturate(1.5 * open - 0.2) * (1.0 - smoothstep(0.03, 0.08, footprint)));
    }
    float white = lace * mix(0.35, 0.92, saturate(d)) * smoothstep(0.03, 0.25, d);
    return mix(white, mean, coarse);
}

// ---- Surf waves: the swell's crests shoaling in under the breakers ----
// One wave's height in surfCrest before it breaks: its set's share of the local significant
// height, lower where its section won't break, faded out where `filter` (m) can't resolve the
// face. (Its break, surfShape, raises and then collapses it.)
float surfCrestHeight(constant OceanParams &o, float hs, float n, float section, float spacing, float filter,
                      float drift, float weight) {
    float on = smoothstep(0.3, 0.45, section);
    float set = surfSet(o, n, drift);
    return weight * o.time.z * 0.45 * 0.7 * hs * set * mix(0.55, 1.0, on)
           // Faded where the grid (or a pixel) is too coarse for the face (~3 m).
           * (1.0 - smoothstep(0.08, 0.2, filter / spacing));
}

// One system's crests at xy, from its arrival and its setting (surfSetting): its height about
// the mean sea (z), the forward displacement of the water along the heading (d), and their
// derivatives along it (dz, dd: the face's slope and the stretch or fold of the surface).
struct SurfCrestOut {
    float z;
    float d;
    float dz;
    float dd;
};

// One system's crests (surfBreakers' clock): a wave its set's share of the local significant
// height, with a long gentle back behind the crest and a steep face ahead of it, faded out where
// `filter` (m) can't resolve it. As it breaks (surfProgress, surfShape) it peaks up, its face
// steepens and stands up, a plunging one's crest is thrown forward over it, and it collapses
// into the bore. `beta` is the bed's slope along the heading.
SurfCrestOut surfCrest(constant OceanParams &o, float arrival, float spacing, float hs, float h, float beta, float period,
                       float2 xy, float filter, float time, float drift, float weight) {
    SurfCrestOut r = {0.0, 0.0, 0.0, 0.0};
    if (hs < 0.05 || weight <= 0.0) return r;
    // The crest the point is behind (surfClock), u0 periods back from it: its long gentle back;
    // and the next one's, v periods ahead: that wave's steep face, at its own height.
    float wave = time / period - arrival;
    float section, u0, next;
    float n = surfClock(xy, wave, period, section, u0, next);
    float v = max(n + 1.0 - 0.08 * next - wave, 0.0);
    // Each crest's break: n's crest is u0 periods ahead (shoreward), n + 1's v behind.
    float hb0 = surfBreakDepth(o, hs, surfSet(o, n, drift), surfOnset(xy, n));
    float hb1 = surfBreakDepth(o, hs, surfSet(o, n + 1.0, drift), surfOnset(xy, n + 1.0));
    float plunge0 = surfPlunge(o, hb0, beta, period), plunge1 = surfPlunge(o, hb1, beta, period);
    float p0 = surfProgress(hb0, h, beta, plunge0, u0 * spacing), p1 = surfProgress(hb1, h, beta, plunge1, -v * spacing);
    float3 s0 = surfShape(p0, plunge0), s1 = surfShape(p1, plunge1);
    // Its height: the shoaling wave's (kept low, the cascades carry the swell's height out
    // there), rising as it nears its break to a breaker's crest, ~0.7 of its height H_b = 0.78 h_b
    // over the mean sea (as tall in a set's lull where its section won't break: those don't
    // reach their break line), then the shape's gain (peaking, collapsing).
    float f0 = surfCrestHeight(o, hs, n, section, spacing, filter, drift, weight);
    float f1 = surfCrestHeight(o, hs, n + 1.0, next, spacing, filter, drift, weight);
    float scale = o.time.z / 1.5 * (1.0 - smoothstep(0.08, 0.2, filter / spacing)) * weight;
    float a0 = mix(f0, 0.55 * hb0 * scale * smoothstep(0.3, 0.45, section), surfRise(p0)) * s0.x;
    float a1 = mix(f1, 0.55 * hb1 * scale * smoothstep(0.3, 0.45, next), surfRise(p1)) * s1.x;
    // The back ~0.16 of the spacing; the face 0.05, narrowing as it breaks, but never finer
    // than the grid resolves (or the throw is left out).
    float wb = 0.16 * spacing;
    float wf0 = max(max(0.05 * spacing * s0.y, 1.2 * filter), 0.25);
    float wf1 = max(max(0.05 * spacing * s1.y, 1.2 * filter), 0.25);
    float t0 = s0.z * (1.0 - smoothstep(0.4, 1.0, filter / wf0)), t1 = s1.z * (1.0 - smoothstep(0.4, 1.0, filter / wf1));
    float4 back = surfCrestProfile(a0, -u0 * spacing, wb, wf0, t0);
    float4 face = surfCrestProfile(a1, v * spacing, wb, wf1, t1);
    // The higher of the two crests' heights (and its slope); their forward displacements summed
    // (each continuous, and next to nothing away from its own crest), so none tears where the
    // height goes over from one wave to the next.
    float4 c = back.x > face.x ? back : face;
    c.zw = back.zw + face.zw;
    // Less the profile's mean (∫f: a·wb + a·wf), so the sea keeps its level, going over from one
    // wave's to the next's between their crests (u0 falls by 1/spacing a metre along the heading).
    float gap = max(u0 + v, 1e-3);
    float m0 = a0 * (0.16 + wf0 / spacing), m1 = a1 * (0.16 + wf1 / spacing);
    r.z = c.x - mix(m0, m1, u0 / gap);
    r.dz = c.y + (m1 - m0) / (gap * spacing);
    r.d = c.z;
    r.dd = c.w;
    return r;
}

// Both systems' surf crests (surfCrest), none deeper than ~6 m (the cascades carry the sea
// there) or in pockets of sea inland of the shoreline: the height (m), and through `shift` the
// water's horizontal displacement, `slope` the height's gradient and `stretch` d(shift)/d(heading)
// summed over the systems (1 + stretch < 0 where a thrown crest folds the surface over).
float surfWave(constant OceanParams &o, float4 setting, float4 crests, float4 heading, float2 beta, float drift, float2 xy,
               float depth, float filter, float time, thread float2 &shift, thread float2 &slope, thread float &stretch) {
    shift = 0.0;
    slope = 0.0;
    stretch = 0.0;
    if (setting.x + setting.y <= 0.0 || o.time.z <= 0.0) return 0.0;
    float2 weight = surfWeights(setting);
    SurfCrestOut c1 = surfCrest(o, crests.x, crests.z, setting.x, setting.z, beta.x, o.waves.x, xy, filter, time, drift, weight.x);
    SurfCrestOut c2 = surfCrest(o, crests.y, crests.w, setting.y, setting.z, beta.y, o.waves.y, xy, filter, time, drift, weight.y);
    // Faded out past where the sets' biggest waves break (~2.5 Hs deep), the cascades carrying
    // the sea beyond: a fixed 4–6 m cut the crest off just where the trade swell breaks.
    float deep = max(6.0, 2.8 * max(setting.x, setting.y));
    float fade = (1.0 - smoothstep(0.7 * deep, deep, depth)) * saturate(setting.w / 0.35);
    shift = (heading.xy * c1.d + heading.zw * c2.d) * fade;
    slope = (heading.xy * c1.dz + heading.zw * c2.dz) * fade;
    stretch = (c1.dd + c2.dd) * fade;
    return (c1.z + c2.z) * fade;
}

// The water's displacement at a sea grid point at `time`: the cascades' (from `maps`) and the
// surf's waves, kept off the bottom: a trough can't sink through it (which would show the floor
// dry in the swash), nor a crest heap up over the beach (water a few centimetres deep over the
// sand). Every pass that draws the water works it out the same way.
float3 oceanWater(constant OceanParams &o, texture2d_array<float> maps, OceanPoint p, float4 setting, float4 crests,
                  float4 heading, float2 beta, float drift, float time, float swash, thread float3 &surfDerivatives) {
    float3 d = oceanDisplacement(o, maps, p);
    float2 shift, slope;
    float stretch;
    surfDerivatives = 0.0;
    d.z += surfWave(o, setting, crests, heading, beta, drift, p.plane, p.depth, p.filter, time, shift, slope, stretch);
    d.xy += shift;
    surfDerivatives = float3(slope, stretch);
    // (A breaker's crest stands up to ~0.8 of the depth over the bar: the deeper of the vertex's
    // own depth and the surf's smooth breaking depth, so the crest doesn't follow the floor's
    // bumps; both run out at the waterline.)
    d.z = clamp(d.z, -0.9 * max(p.depth, 0.0), 0.8 * max(max(p.depth, setting.z) - 0.3, 0.0));
    // Then the still line's swing (oceanSwash), which does draw the water off the sand between
    // bores and over it with the setup.
    d.z += swash;
    return d;
}

// The still sea's swing by the shore (swashBase) at a water vertex at `time`, the same as the
// sand's swash reads (terrainFragment): full over the sand and the last half metre of water,
// gone by 3 m deep and 25–40 m out past the smoothed shoreline (where the sand stops looking).
float oceanSwash(constant Uniforms &u, constant OceanParams &o, constant TerrainParams &t, const device int *pages,
                 texture2d_array<ushort, access::read> tiles, texture2d<float> shore, texture2d<float> waves,
                 float2 xy, float depth, float time) {
    if (depth > 3.0) return 0.0;
    float4 shoreTexel = shoreAt(shore, xy / u.cloudLayer.w);
    if (shoreTexel.r <= -kSwashReach || shoreTexel.r >= 40.0) return 0.0;
    float hs;
    float2 up;
    float3 clock = swashClockAt(o, shore, waves, u.cloudLayer.w, xy, shoreTexel, hs, up);
    float n, phase, base, runup;
    float front = swashFront(o, hs, clock.x, clock.y, xy, time, surfSetDrift(xy), phase, n, base, runup);
    // Over the sand the uprush lifts the water too, as a sheet a few centimetres thick behind its
    // front (swashSheet's), up to the front: where the front stands over the sand the water's
    // edge is there, and the depth test against the sand draws it. Never below the still line.
    float sand = -depth;
    // Its edge kSwashBore behind the front, so the sand's sheet still draws the bore's foam
    // along the front (the water drawn over it hid it).
    float level = max(base, min(front - kSwashBore, sand + kSwashSheet));
    // Raised only where the sea reaches: not over a runnel behind a berm the water doesn't top
    // (the sand 5–40 m down the beach higher than the level), which it filled as a flat grey
    // pond on dry sand.
    if (level > 0.0) {
        float berm = -1e4;
        for (int k = 0; k < 4; k++) {
            berm = max(berm, levelHeight(t, pages, tiles, 0, xy - up * (5.0 * float(1 << k))));
        }
        level *= 1.0 - smoothstep(level - 0.02, level + 0.05, berm - u.seaLevel);
    }
    // Spent 25–60 m inland of the smoothed shoreline as the sand's swash is (terrainFragment's
    // reach): cut off at kSwashReach, the setup lifted the water over low flat sand far inland,
    // ending along a straight edge.
    return level * (1.0 - smoothstep(0.5, 3.0, depth)) * (1.0 - smoothstep(25.0, 40.0, shoreTexel.r))
           * (1.0 - smoothstep(25.0, 60.0, -shoreTexel.r));
}

// The floor's slope and convexity over ~20 m around xy (as terrainVertex's ridge): its
// normal is normalize(-slope, 1); reef darkens where convexity is positive.
float3 oceanFloorShape(constant TerrainParams &t, const device int *pages, texture2d_array<ushort, access::read> tiles,
                       int level, float2 xy, float h) {
    const float r = 20.0;
    float hx0 = levelHeight(t, pages, tiles, level, xy - float2(r, 0.0)), hx1 = levelHeight(t, pages, tiles, level, xy + float2(r, 0.0));
    float hy0 = levelHeight(t, pages, tiles, level, xy - float2(0.0, r)), hy1 = levelHeight(t, pages, tiles, level, xy + float2(0.0, r));
    return float3((hx1 - hx0) / (2.0 * r), (hy1 - hy0) / (2.0 * r), -(hx0 + hx1 + hy0 + hy1 - 4.0 * h) / r);
}

// Grid spacing under which the vertices work out the floor's shape (finer than its 20 m scale).
constant float kFloorShapeSpacing = 8.0;

vertex OceanOut oceanVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                            constant Uniforms &u [[buffer(1)]],
                            constant TerrainParams &t [[buffer(3)]],
                            const device TerrainNode *nodes [[buffer(4)]],
                            const device int *pages [[buffer(5)]],
                            constant OceanParams &o [[buffer(7)]],
                            texture2d_array<ushort, access::read> tiles [[texture(0)]],
                            texture2d_array<float> displacement [[texture(4)]],
                            texture2d<float> shore [[texture(6)]],
                            texture2d<float> waves [[texture(7)]],
                            texture2d<float> shelter [[texture(8)]],
                            texture2d<float> slopes [[texture(9)]]) {
    OceanPoint p = oceanPoint(u, o, t, nodes[iid], vid, pages, tiles, shelter, shore);
    OceanOut out;
    out.shelter = p.shelter;
    out.calm = p.calm;
    out.surf = surfSetting(u, o, t, shore, waves, slopes, p.plane, p.depth, out.crests, out.heading, out.drift, out.beta);
    out.filter = p.filter;
    out.swash = oceanSwash(u, o, t, pages, tiles, shore, waves, p.plane, p.depth, o.time.x);
    float3 d = oceanWater(o, displacement, p, out.surf, out.crests, out.heading, out.beta, out.drift, o.time.x, out.swash,
                          out.surfShape);
    out.world = float3(p.plane + d.xy, u.seaLevel + d.z);
    out.position = oceanClip(u, out.world);
    out.plane = p.plane;
    out.depth = p.depth;
    out.crest = d.z;
    out.floorShape = 0.0;
    if (p.filter < kFloorShapeSpacing && p.depth < 120.0 && all(p.plane > 0.0) && all(p.plane < float2(t.domainSize))) {
        out.floorShape = float4(oceanFloorShape(t, pages, tiles, 0, p.plane, u.seaLevel - p.depth), 1.0);
    }
    return out;
}

// Motion of the water itself for temporal antialiasing: the same point under last frame's
// displacement and camera.
vertex OceanMotionOut oceanMotionVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                        constant Uniforms &u [[buffer(1)]],
                                        constant TerrainParams &t [[buffer(3)]],
                                        const device TerrainNode *nodes [[buffer(4)]],
                                        const device int *pages [[buffer(5)]],
                                        constant OceanParams &o [[buffer(7)]],
                                        texture2d_array<ushort, access::read> tiles [[texture(0)]],
                                        texture2d_array<float> displacement [[texture(4)]],
                                        texture2d_array<float> previous [[texture(5)]],
                                        texture2d<float> shore [[texture(6)]],
                                        texture2d<float> waves [[texture(7)]],
                                        texture2d<float> shelter [[texture(8)]],
                                        texture2d<float> slopes [[texture(9)]]) {
    OceanPoint p = oceanPoint(u, o, t, nodes[iid], vid, pages, tiles, shelter, shore);
    float4 crests, heading;
    float drift;
    float2 beta;
    float4 setting = surfSetting(u, o, t, shore, waves, slopes, p.plane, p.depth, crests, heading, drift, beta);
    float3 unused;
    float3 d = oceanWater(o, displacement, p, setting, crests, heading, beta, drift, o.time.x,
                          oceanSwash(u, o, t, pages, tiles, shore, waves, p.plane, p.depth, o.time.x), unused);
    float3 world = float3(p.plane + d.xy, u.seaLevel + d.z);
    float3 d0 = oceanWater(o, previous, p, setting, crests, heading, beta, drift, o.time.y,
                           oceanSwash(u, o, t, pages, tiles, shore, waves, p.plane, p.depth, o.time.y), unused);
    float3 before = float3(p.plane + d0.xy, u.seaLevel + d0.z);
    OceanMotionOut out;
    out.world = world;
    out.position = oceanClip(u, world);
    out.now = out.position;
    out.before = u.previousViewProjection * float4(before - u.previousCamera.xyz, 1.0);
    return out;
}

// Depth prepass: the water's surface for sunShadow (with ray tracing) and its own motion
// for temporal antialiasing, written straight into the motion texture (with this frame's
// parity, so motionVectors leaves it) by the water that passes the depth test: drawn after
// everything else in the prepass, that is the water left in view.
void oceanWriteMotion(constant Uniforms &u, OceanMotionOut in, texture2d<float, access::write> motion) {
    float2 m = in.before.w > 1e-3 ? clipToUV(in.before) - unjitteredUV(u, in.now) : float2(0.0);
    motion.write(float4(m.x, motionWithParity(m.y, uint(u.frame.z) & 1u), 0.0, 0.0), uint2(in.position.xy));
}

uint4 oceanSurfaceTexel(float3 p) {
    return uint4(as_type<uint>(p.x), as_type<uint>(p.y), as_type<uint>(p.z),
                 pack_float_to_snorm2x16(octEncode(float3(0.0, 0.0, 1.0))) & ~(kTreeSurface | kImpostorSurface));
}

[[early_fragment_tests]]
fragment uint4 oceanSurfaceMotion(OceanMotionOut in [[stage_in]], constant Uniforms &u [[buffer(1)]],
                                  texture2d<float, access::write> motion [[texture(10)]]) {
    oceanWriteMotion(u, in, motion);
    return oceanSurfaceTexel(in.world);
}

[[early_fragment_tests]]
fragment void oceanMotion(OceanMotionOut in [[stage_in]], constant Uniforms &u [[buffer(1)]],
                          texture2d<float, access::write> motion [[texture(10)]]) {
    oceanWriteMotion(u, in, motion);
}

fragment uint4 oceanSurface(OceanOut in [[stage_in]]) {
    return oceanSurfaceTexel(in.world);
}

// Foam where plunging lips hit the water (SurfLip, lipCollide): a world-fixed grid wrapped
// every o.breaking.w cells of o.breaking.z metres (fixed point, 1/4096), bilinear; none past the
// window around the camera it holds.
float lipFoamAt(constant OceanParams &o, const device uint *foam, float2 camera, float2 xy) {
    float cell = o.breaking.z;
    int side = int(o.breaking.w);
    if (any(abs(xy - camera) > 0.5 * cell * float(side) - 4.0 * cell)) return 0.0;
    float2 q = xy / cell - 0.5;
    float2 i = floor(q), f = q - i;
    int2 c = int2(i);
    float v[4];
    for (int k = 0; k < 4; k++) {
        int2 g = c + int2(k & 1, k >> 1);
        int2 w = ((g % side) + side) % side;
        v[k] = float(foam[w.y * side + w.x]) / 4096.0;
    }
    return saturate(mix(mix(v[0], v[1], f.x), mix(v[2], v[3], f.x), f.y));
}

// The sea floor seen from the water surface at `p` along the refracted view `t`: where that ray
// meets the floor (one refinement from the depth straight below, which is the refraction's
// offset), its depth below the surface (`below`) and the metres travelled underwater (`path`),
// and its light as it leaves the floor (pre-exposure): wet sand, darker on knolls and patch reefs
// (convex over ~20 m, as terrainVertex's ridge), lit by the sun through the surface's shadows.
struct OceanFloor {
    float3 light;
    float below;
    float path;
};

OceanFloor oceanFloor(constant Uniforms &u, constant TerrainParams &t, const device int *pages,
                      texture2d_array<ushort, access::read> tiles, float3 p, float3 dir, float depth,
                      float footprint, float sunLight, float cloudSun, float4 shape,
                      constant OceanParams &o, texture2d<float> caustics, float causticAtten) {
    // Heights two levels finer than the pixel: a level as coarse as the pixel blends the land
    // into the floor along a shore and lifts the channels beside it.
    int level = clamp(int(floor(log2(max(footprint / t.cellMetres, 1.0)))) - 2, 0, t.levels - 1);
    float down = max(-dir.z, 0.05);
    float below = max(depth + (p.z - u.seaLevel), 0.0);
    float2 xy = p.xy + dir.xy * (below / down);
    float h = levelHeight(t, pages, tiles, level, xy);
    OceanFloor f;
    f.below = max(p.z - h, 0.0);
    f.path = f.below / down;
    xy = p.xy + dir.xy * f.path;
    // Near the camera the vertices have the floor's shape already (a few metres off along the
    // refracted ray, well inside its 20 m scale).
    float3 s = shape.w > 0.999 ? shape.xyz : oceanFloorShape(t, pages, tiles, level, xy, h);
    float3 n = normalize(float3(-s.xy, 1.0));
    float ridge = s.z;
    float reef = saturate(ridge * 3.0) * (1.0 - smoothstep(8.0, 25.0, u.seaLevel - h));
    // Sand under water is soaked, as the wet beach above the waterline is (terrainFragment).
    float3 albedo = mix(kSand * kWetSand, kReef, reef) * (0.88 + 0.24 * groundNoise(xy / 3.7 + 5.0));
    float3 l = normalize(u.sunDirection);
    // The waves gather the sun into moving lines on the floor (Caustics): only its direct light.
    float caustic = causticsAt(o, u, caustics, xy, f.below, causticAtten, footprint);
    f.light = litSurface(u, albedo, n, saturate(dot(n, l)), sunLight * caustic, 1.0, 1.0, cloudSun);
    return f;
}

// The water's colour, drawn over the shaded scene in the same pass (after the terrain, trees
// and ground cover). Normals and their filtered variance from the cascades' derivative and
// moment maps (each faded out to pure variance as it drops below the pixel); the sea floor
// beneath (oceanFloor), seen through the water column; then haze and clouds. Records which
// cascades it used in `used` (a bit each, once per SIMD group and only when new), so the
// renderer can skip the ones no pixel needs (the short waves seen from a summit).
[[early_fragment_tests]]
fragment float4 oceanFragment(OceanOut in [[stage_in]], constant Uniforms &u [[buffer(1)]],
                              constant OceanParams &o [[buffer(7)]],
                              texture2d<float> skyView [[texture(0)]],
                              texture2d<float> clouds [[texture(2)]],
                              texture2d<float> cloudDistance [[texture(3)]],
                              texture2d<float> cloudShadows [[texture(4)]],
                              texture2d<float, access::read> tracedSun [[texture(5), function_constant(kRayTraced)]],
                              texture2d_array<float> derivatives [[texture(6)]],
                              texture2d_array<float> moments [[texture(7)]],
                              texture2d<float> environment [[texture(8)]],
                              texture2d_array<float> foam [[texture(12)]],
                              texture2d<float> caustics [[texture(13)]],
                              texture2d<float> reflection [[texture(14)]],
                              constant TerrainParams &t [[buffer(3)]],
                              const device int *pages [[buffer(5)]],
                              texture2d_array<ushort, access::read> tiles [[texture(9)]],
                              device atomic_uint *used [[buffer(8)]],
                              const device uint *lipFoam [[buffer(9)]]) {
    constexpr sampler aniso(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(4));
    float3 toEye = u.cameraPosition - in.world;
    float dist = length(toEye);
    float3 v = toEye / max(dist, 1e-3);
    float footprint = oceanFootprint(u, dist) / max(abs(v.z), 0.05);
    float2 slope = 0.0, stretch = 0.0;
    float4 atten4 = 0.0;    // each cascade's amplitude factor here (the whitecaps')
    // Sheltered water is smoother at every scale: its capillaries follow the wind's lee, its
    // cascades their systems' shelter, so the glint narrows and calm water reads glassy.
    // The last half metre of water lies glassy, as the swash sheet on the sand beside it does
    // (swashSheet): rough to the edge, it showed the wet floor through dull grey water right
    // up to the sheet's bright sky reflection, a hard line along the shore.
    float glassy = 0.05 + 0.95 * smoothstep(0.0, 0.5, in.depth + in.swash);
    // Slicks (research/anywater.md, item 4): long patches of calmer water, where surface films
    // damp the capillaries and the shortest waves, so the far sea is not one even speckle.
    float slick = mix(1.0 - o.surfFrom.w, 1.0,
                      smoothstep(0.3, 0.7, groundNoise(in.plane / float2(420.0, 160.0) + 17.3)
                                           * 0.7 + 0.3 * groundNoise(in.plane / 61.0 + 3.1)));
    float3 variance = oceanRemainder(o) * in.calm * glassy * (slick * slick);
    uint mask = 0u;
    for (int c = 0; c < 4; c++) {
        float atten = oceanWaveFactor(o, c, in.depth, in.shelter[c]);
        atten4[c] = atten;
        atten *= sqrt(glassy);
        if (c == 3) atten *= mix(1.0, slick, 0.6);
        float3 whole = float3(o.slopeXX[c], o.slopeYY[c], o.slopeXY[c]) * (atten * atten);
        // Past ~7 mips the map is its own mean: just variance.
        float mip = log2(max(footprint * float(kOceanN) * o.invPatch[c], 1.0));
        float w = 1.0 - smoothstep(5.0, 7.0, mip);
        if (w > 0.0) mask |= 1u << uint(c);
        if (w <= 0.0) {
            variance += whole;
            continue;
        }
        float2 uv = oceanUV(o, c, in.plane);
        float4 dv = derivatives.sample(aniso, uv, uint(c)) * atten;
        float4 mo = moments.sample(aniso, uv, uint(c)) * (atten * atten);
        slope += w * dv.xy;
        stretch += w * dv.zw;
        float3 filtered = max(float3(mo.x - dv.x * dv.x, mo.y - dv.y * dv.y, 0.0), 0.0);
        filtered.z = mo.z - dv.x * dv.y;
        variance += w * w * filtered + (1.0 - w * w) * whole;
    }
    uint group = simd_or(mask);
    if (simd_is_first() && (atomic_load_explicit(used, memory_order_relaxed) & group) != group) {
        atomic_fetch_or_explicit(used, group, memory_order_relaxed);
    }
    float2 s = slope / max(1.0 + stretch, 0.2);
    // The surf's waves (the vertices lift the water by them, oceanWater), filtered as the
    // vertices were: a breaker's face stands up and a plunging crest folds over it (1 + its
    // stretch under 0), the normal then facing forward and down under the lip.
    float4 heading = float4(length(in.heading.xy) > 1e-3 ? normalize(in.heading.xy) : float2(0.0, 1.0),
                            length(in.heading.zw) > 1e-3 ? normalize(in.heading.zw) : float2(0.0, 1.0));
    float3 n = normalize(float3(-s, 1.0));
    if (in.surf.x + in.surf.y > 0.0) {
        // From the vertices (a face is never narrower than the grid resolves, surfCrest).
        float nz = 1.0 + in.surfShape.z;
        n = normalize(float3(-(in.surfShape.xy + s * saturate(nz)), nz));
        // Under a folded crest the eye may see the sheet's other side: light it as the side seen.
        if (nz < 0.3 && dot(n, v) < 0.0) n = -n;
    }
    float3 l = normalize(u.sunDirection);

    float cloudSun = cloudSunlight(u, cloudShadows, in.world);
    float sunLight = cloudSun;
    if (kRayTraced) sunLight *= tracedSunAt(tracedSun, uint2(in.position.xy));

    // The floor along the refracted view: its light dimmed on the way down to it and back up.
    // Under more than ~120 m of water none shows; past the heightfield there is none.
    float3 floorLight = 0.0;
    float path = 1e5;
    // The water's depth here from the floor's own heights (the vertices' is coarser, and near
    // the shore reads part land), for the surf.
    float waterDepth = in.depth;
    if (in.depth < 120.0) {
        float3 refracted = refract(-v, n, 1.0 / kWaterIndex);
        OceanFloor f = oceanFloor(u, t, pages, tiles, in.world, refracted, in.depth, footprint, sunLight, cloudSun, in.floorShape,
                                  o, caustics, atten4[3]);
        path = f.path;
        // From the mean sea down to the floor: the surface's facets (triangles a few centimetres
        // apart in the shallows) would draw the foam's edges along them.
        // (From the still line where the surf has moved it, oceanSwash: the waterline's lace
        // goes with the water's edge.)
        waterDepth = max(f.below - (in.world.z - u.seaLevel - in.swash), 0.0);
        float sunCos = sqrt(max(1.0 - (1.0 - l.z * l.z) / (kWaterIndex * kWaterIndex), 0.05));
        float3 kd = (o.absorption.rgb + 0.5 * o.scattering.rgb + 0.02 * o.scattering.w) / sunCos;
        float3 c = o.absorption.rgb + o.scattering.rgb + o.scattering.w;
        floorLight = f.light * exp(-kd * f.below - c * path);
    }
    float3 color = oceanShade(u, o, environment, reflection, in.world, kReflectionSteps, n, -n.xy / max(n.z, 0.05), variance, v,
                              floorLight, path, sunLight, in.crest,
                              in.plane, oceanFootprint(u, dist));
    // Foam over the shallows (its own white: albedo ~0.8, lit by sun and sky, in the sun's and
    // the clouds' shadows), hiding the glint and the water beneath where it's dense.
    if (in.surf.x + in.surf.y > 0.05 || waterDepth < 0.12) {
        float roller;
        float impact = o.breaking.y > 0.0 ? lipFoamAt(o, lipFoam, u.cameraPosition.xy, in.plane) : 0.0;
        float foam = surfFoam(o, in.surf, in.crests, in.surf.y > in.surf.x ? heading.zw : heading.xy, in.beta, in.plane, waterDepth,
                              oceanFootprint(u, dist), in.drift, impact, roller);
        if (foam > 0.0) {
            // The roller's churned water brighter (0.88) than the foam it leaves (0.75).
            float albedo = mix(0.75, 0.88, roller) * (0.92 + 0.12 * swashNoise(in.plane / 1.7 + 3.1));
            // Lit by the surface it rides on: a breaker's face turned from the sun reads as a face
            // (on flat water this is the sun's cosine and the whole sky, as before).
            float3 white = albedo * (u.sunRadiance * (saturate(dot(n, l)) * sunLight)
                                     + skyIrradiance(u, float3(0.0, 0.0, 1.0)) * (0.6 + 0.4 * n.z));
            color = mix(color, white, foam);
        }
    }
    // Whitecaps (research/waves.md, gap 3): the foam the cascades' breaking crests left
    // (oceanFoam), fading behind them; out past a few metres of water (the surf has the shallows).
    float cap = oceanFoamCover(o, foam, in.plane, footprint, oceanFootprint(u, dist), atten4, in.depth);
    if (cap > 0.0) {
        float3 white = 0.8 * (u.sunRadiance * (saturate(l.z) * sunLight) + skyIrradiance(u, float3(0.0, 0.0, 1.0)));
        color = mix(color, white, cap);
    }
    return finishSurface(u, skyView, clouds, cloudDistance, color, in.world, in.position.xy);
}
"""
