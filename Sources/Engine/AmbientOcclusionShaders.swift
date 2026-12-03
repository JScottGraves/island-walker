/// Contact shadows (AmbientOcclusion): the horizon search of GTAO (Jimenez et al. 2016) with
/// the sky each sample hides kept as a bitmask of sectors (Therrien et al. 2023), so a thin
/// trunk or blade hides only its own width and the sky behind it stays open. Appended to
/// the terrain source.
let ambientOcclusionShaderSource = """

struct AOParams {
    float4 corner;          // view ray of the top left corner, per metre of view depth; w near plane
    float4 across;          // the ray's change over the whole width; w far plane
    float4 down;            // and height; w frame number
    float4 size;            // full resolution (px); half-resolution pixels a metre spans at 1 m
    float4 search;          // radius (m), thickness (m), strength, end (m)
    float4 counts;          // slices, steps each way
};

constant float kAOSky = 1e6;

// Half-resolution pixels stand on the even full-resolution ones.
float3 aoRay(constant AOParams &a, float2 pixel) {
    float2 uv = (pixel + 0.5) / a.size.xy;
    return a.corner.xyz + a.across.xyz * uv.x + a.down.xyz * uv.y;
}

float aoViewDepth(constant AOParams &a, float d) {
    // As far × near / (far − d (far − near)), keeping 1 − d's precision.
    return d >= 1.0 ? kAOSky : a.corner.w * a.across.w / (a.across.w * (1.0 - d) + a.corner.w * d);
}

kernel void aoDepth(constant AOParams &a [[buffer(0)]],
                    depth2d<float, access::read> depth [[texture(0)]],
                    texture2d<float, access::write> out [[texture(1)]],
                    uint2 g [[thread_position_in_grid]]) {
    out.write(float4(aoViewDepth(a, depth.read(g * 2u))), g);
}

// One of the four texels, turning from texel to texel: a real surface, never a mean of two.
kernel void aoDepthMip(texture2d<float, access::read> in [[texture(0)]],
                       texture2d<float, access::write> out [[texture(1)]],
                       uint2 g [[thread_position_in_grid]]) {
    uint2 q = g * 2u + uint2(g.y & 1u, g.x & 1u);
    out.write(in.read(min(q, uint2(in.get_width(), in.get_height()) - 1u)), g);
}

float aoNoise(float2 p) { return fract(52.9829189 * fract(dot(p, float2(0.06711056, 0.00583715)))); }

// Open share of the cosine-weighted sky (r) within the radius, and one over the view depth (g),
// which runs linearly across the screen on a plane: negative on the sea, and past the end, which
// aoSmooth leaves open and keeps out of other surfaces' means.
kernel void aoSearch(constant AOParams &a [[buffer(0)]],
                     texture2d<float, access::read> depths [[texture(0)]],
                     texture2d<uint, access::read> surface [[texture(1)]],
                     texture2d<float, access::write> out [[texture(2)]],
                     uint2 g [[thread_position_in_grid]]) {
    float z = depths.read(g, 0).r;
    float radius = a.search.x, end = a.search.w;
    uint packed = z < end ? surface.read(g * 2u).w : kSeaSurface;
    if (packed == kSeaSurface) {
        out.write(float4(1.0, -1.0 / z, 0.0, 0.0), g);
        return;
    }
    float2 centre = float2(g * 2u);
    float3 ray = aoRay(a, centre);
    float3 p = ray * z;
    float3 v = -normalize(ray);
    float3 n = octDecode(unpack_snorm2x16_to_float(packed));
    // Leaf cards carry their crown's normal, which may face away: turned to the viewer's side.
    float facing = dot(n, v);
    if (facing < 0.05) n = normalize(n + v * (0.05 - facing));
    // Lifted a little, so the facets of the ground's mesh don't occlude each other.
    p += n * (0.0015 * z);

    float reach = min(radius * a.size.z / z, 128.0);
    float frame = a.down.w;
    float2 spot = float2(g) + 5.588238 * frame;
    float turn = aoNoise(spot), start = aoNoise(spot.yx + 31.7);
    int slices = int(a.counts.x), steps = int(a.counts.y);
    int2 last = int2(depths.get_width(), depths.get_height()) - 1;
    float open = 0.0, weight = 0.0;
    for (int k = 0; k < slices; k++) {
        float angle = (float(k) + turn) * M_PI_F / float(slices);
        float2 dir = float2(cos(angle), sin(angle));
        // The slice: the plane through the view direction and this screen direction.
        float3 t = a.across.xyz * (dir.x / a.size.x) + a.down.xyz * (dir.y / a.size.y);
        t = normalize(t - v * dot(t, v));
        float3 axis = cross(v, t);
        float3 nSlice = n - axis * dot(n, axis);
        float length2 = dot(nSlice, nSlice);
        if (length2 < 1e-4) continue;
        float share = sqrt(length2);
        // In the slice, 90° from the normal, towards `dir`.
        float3 side = cross(nSlice, axis) / share;
        if (dot(side, t) < 0.0) side = -side;
        uint hidden = 0u;
        for (int s = 0; s < 2 * steps; s++) {
            float sign = (s & 1) == 0 ? 1.0 : -1.0;
            float f = (float(s >> 1) + fract(start + 0.618034 * float(k) + 0.5 * float(s & 1))) / float(steps);
            // Denser near the pixel, and at least a pixel away.
            float offset = 1.0 + (reach - 1.0) * f * f;
            if (reach < 1.0) offset = 1.0;
            int2 q = int2(round(float2(g) + dir * (sign * offset)));
            if (any(q < 0) || any(q > last)) continue;
            int mip = clamp(int(log2(offset) - 2.5), 0, \(AmbientOcclusion.mipCount - 1));
            int2 m = q >> mip;
            float zq = depths.read(uint2(m), uint(mip)).r;
            // Back down to the pixel whose depth that texel kept (aoDepthMip).
            for (int i = 0; i < mip; i++) m = m * 2 + (m.yx & 1);
            float3 q3 = aoRay(a, float2(min(m, last) * 2)) * zq;
            float3 d = q3 - p;
            float r = length(d);
            // A soft edge: each pixel and frame draws the radius a little differently.
            if (r > radius * (0.6 + 0.4 * start) || r < 1e-4) continue;
            float3 back = d - v * a.search.y;
            // Along the surface and above it. Height from the true normal, not the slice's: samples
            // snap to whole pixels beside the slice, and at grazing views the ground there
            // would stand up out of it.
            float2 x = float2(dot(d, side), dot(back, side));
            float2 up = float2(dot(d, n), dot(back, n)) / share;
            if (up.x <= 0.0) continue;
            // Cosine-weighted position along the half circle over the surface, −1 … 1. From the
            // front, the hidden arc runs away from the viewer: under the surface only on the
            // sample's own side.
            x = select(float2(sign), x * rsqrt(max(x * x + up * up, 1e-12)), up > 0.0);
            x = 0.5 + 0.5 * clamp(x, -1.0, 1.0);
            uint lo = uint(round(32.0 * min(x.x, x.y))), hi = uint(round(32.0 * max(x.x, x.y)));
            if (hi > lo) hidden |= (hi - lo >= 32u ? 0xffffffffu : ((1u << (hi - lo)) - 1u)) << lo;
        }
        open += share * (1.0 - float(popcount(hidden)) / 32.0);
        weight += share;
    }
    float ao = weight > 0.0 ? open / weight : 1.0;
    out.write(float4(ao, 1.0 / z, 0.0, 0.0), g);
}

// The noise averaged over 3×3 pixels of the same surface: those whose depth carries on the
// slope to the nearer-matching neighbour each way. (The prepass's normals would say it too, but
// reading that wide texture costs more than the whole search.)
kernel void aoSmooth(constant AOParams &a [[buffer(0)]],
                     texture2d<float, access::read> in [[texture(0)]],
                     texture2d<float, access::write> out [[texture(1)]],
                     uint2 g [[thread_position_in_grid]]) {
    float2 c = in.read(g).rg;
    if (c.g <= 0.0) { out.write(float4(c, 0.0, 0.0), g); return; }
    int2 last = int2(in.get_width(), in.get_height()) - 1;
    float2 v[9];
    for (int k = 0; k < 9; k++) v[k] = in.read(uint2(clamp(int2(g) + int2(k % 3, k / 3) - 1, int2(0), last))).rg;
    float left = c.g - v[3].g, right = v[5].g - c.g, above = c.g - v[1].g, below = v[7].g - c.g;
    float2 slope = float2(abs(left) < abs(right) ? left : right, abs(above) < abs(below) ? above : below);
    float sum = 0.0, weight = 0.0;
    for (int k = 0; k < 9; k++) {
        float expected = c.g + dot(slope, float2(k % 3, k / 3) - 1.0);
        float w = k == 4 ? 1.0 : saturate(1.0 - abs(v[k].g - expected) / (0.01 * c.g + 0.03 * c.g * c.g));
        sum += w * v[k].r;
        weight += w;
    }
    out.write(float4(sum / weight, c.g, 0.0, 0.0), g);
}

// To full resolution, into the traced sun's blue, faded out with distance. Pixels between
// half-resolution ones take the mean of those around them where they lie on one plane with
// them, else of the ones at their own depth. The sky and what lies past the end keep the 1
// sunShadow wrote.
kernel void aoUpsample(constant AOParams &a [[buffer(0)]],
                       texture2d<float, access::read> in [[texture(0)]],
                       depth2d<float, access::read> depth [[texture(1)]],
                       texture2d<float, access::read_write> sun [[texture(2)]],
                       uint2 g [[thread_position_in_grid]]) {
    float z = aoViewDepth(a, depth.read(g));
    float end = a.search.w;
    if (z >= end) return;
    uint2 base = g >> 1, odd = g & 1u;
    float ao = in.read(base).r;
    if (any(odd != 0u)) {
        uint2 last = uint2(in.get_width(), in.get_height()) - 1u;
        uint2 far = min(base + odd, last);
        float2 v0 = in.read(base).rg, v1 = in.read(far).rg, v2 = v0, v3 = v1;
        if (all(odd != 0u)) {
            v2 = in.read(uint2(far.x, base.y)).rg;
            v3 = in.read(uint2(base.x, far.y)).rg;
        }
        float4 value = float4(v0.r, v1.r, v2.r, v3.r), inverse = abs(float4(v0.g, v1.g, v2.g, v3.g));
        float own = 1.0 / z, tolerance = 0.01 * own + 0.03 * own * own;
        // Opposite neighbours' means meet a plane's depth here.
        bool2 plane = abs(0.5 * (inverse.xz + inverse.yw) - own) < tolerance;
        float4 w = saturate(1.0 - abs(inverse - own) / (4.0 * tolerance)) + 0.001;
        w = select(w, float4(1.0), plane.xxyy);
        ao = dot(w, value) / (w.x + w.y + w.z + w.w);
    }
    ao = pow(saturate(ao), a.search.z);
    ao = mix(ao, 1.0, smoothstep(0.667 * end, end, z));
    float4 s = sun.read(g);
    sun.write(float4(s.rg, ao, s.a), g);
}
"""
