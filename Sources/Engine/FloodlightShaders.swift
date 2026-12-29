/// The floodlights at night (Floodlights): `lampLight` traces the buildings' shadows on every
/// pixel's surface from the prepass, one channel per lamp, which the shading passes light
/// with their own final normals (TerrainShaders: lampsSeen, lampsOn), and `lampGlow` draws a
/// halo round each lamp in the moist air.
/// Spliced in after the terrain's shaders (Uniforms, SunSurface, the structure map).
let floodlightShaderSource = """
// ---- Floodlights (Floodlights.swift) ----
// A lamp's light is faded out past its reach (lampReach: 220 m for a floodlight).
// Shadow rays end u.lampClearance short of a lamp (Floodlights.clearance): clear of a
// floodlight's own head, a few centimetres short of a bulb.

// A bulb's radius (m) for its shade's soft shadow.
constant float kBulbRadius = 0.04;

// Two numbers in [0, 1) for a pixel's point of a bulb's disc: interleaved gradient noise,
// stepped on by the golden ratios each frame while there is history to average them.
float2 bulbDither(constant Uniforms &u, uint2 g) {
    float2 p = float2(g);
    float step = u.frame.z * u.jitter.w;
    return float2(fract(52.9829189 * fract(dot(p, float2(0.06711056, 0.00583715))) + 0.618034 * step),
                  fract(52.9829189 * fract(dot(p + 17.0, float2(0.00583715, 0.06711056))) + 0.754878 * step));
}

// Which lamps the buildings hide from a pass 1 pixel, from the pass 0 pixels of the 2×2
// blocks touching it (their masks, one per block: the lamps hidden + 16 × the lamps traced).
// `known`: the lamps those four settle: all four traced them and agree, and stand at this
// pixel's distance (within 2%: the same surface, not one behind or in front). Depth alone
// keeps the look-up cheap: this runs on every pixel a lamp reaches.
uint sharedLampShadows(depth2d<float, access::read> depth, texture2d<uint, access::read_write> masks,
                       uint2 g, uint2 size, thread uint &known) {
    uint2 base = g & ~1u;
    uint2 off = (g & 1u) * 2u;
    uint2 last = (size - 1u) & ~1u;
    uint2 corners[4] = { min(base, last), min(base + uint2(off.x, 0u), last), min(base + uint2(0u, off.y), last),
                         min(base + off, last) };
    // 1 − depth goes as 1 / distance with this projection.
    float near = 1.0 - depth.read(g);
    known = 15u;
    uint hidden = 0u, shown = 0u;
    for (int k = 0; k < 4; k++) {
        float other = 1.0 - depth.read(corners[k]);
        if (abs(other - near) > 0.02 * near) { known = 0u; return 0u; }
        uint m = masks.read(corners[k] / 2u).r;
        known &= m >> 4u;
        hidden |= m & 15u;
        shown |= ~m & 15u;
    }
    // Lamps some of them see and others don't: a shadow's edge, traced here.
    known &= ~(hidden & shown);
    return hidden & known;
}

// Near a lamp, two passes like the sun's: pass 0 traces the lamps' shadow rays at one pixel per
// 2×2 block, pass 1 shares their answers where they agree and traces at the shadows' edges.
// Pass 2 is the one pass that traces every pixel, cheaper when the lamps are all far off.
kernel void lampLight(constant Uniforms &u [[buffer(0)]],
                      constant uint &pass [[buffer(2)]],
                      texture2d<uint, access::read> surface [[texture(0)]],
                      depth2d<float, access::read> depth [[texture(1)]],
                      texture2d<half, access::write> out [[texture(2)]],
                      texture2d<uint, access::read_write> masks [[texture(3)]],
                      primitive_acceleration_structure buildings [[buffer(4), function_constant(kBuildingShadows)]],
                      constant packed_float3 &buildingOrigin [[buffer(5), function_constant(kBuildingShadows)]],
                      constant WalkerRays &walker [[buffer(7)]],
                      instance_acceleration_structure walkerBody [[buffer(8)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint2 g = pass == 0u ? gid * 2u : gid;   // (1: every pixel not traced in pass 0; 2: every one)
    uint2 size = uint2(out.get_width(), out.get_height());
    if (any(g >= size)) return;
    if (pass == 1u && all((g & 1u) == 0u)) return;
    SunSurface s = sunSurface(surface, depth, g);
    // 1 for each lamp the buildings don't hide; 0 where it is hidden or doesn't reach.
    float4 seen = float4(0.0);
    int count = int(u.lampLight.w);
    uint hidden = 0u, traced = 0u, known = 0u, shared = 0u;
    if (!s.sky) {
        if (kBuildingShadows && pass == 1u) shared = sharedLampShadows(depth, masks, g, size, known);
        for (int i = 0; i < count; i++) {
            float3 toLamp;
            float dist;
            float3 beam = lampBeam(u, i, s.p, toLamp, dist);
            // Traced a little past the surface's own terminator (lampSide fades the light
            // out there), where relief turned towards the lamp may still catch it.
            float facing = s.tree ? 1.0 : smoothstep(-0.1, 0.05, dot(s.n, toLamp));
            if (max(beam.r, max(beam.g, beam.b)) * facing < 1e-5) continue;
            uint bit = 1u << uint(i);
            if (kBuildingShadows && (known & bit) != 0u) {
                if ((shared & bit) != 0u) continue;
            } else if (kBuildingShadows) {
                // Towards the lamp, against the buildings, relative to their origin where
                // floats keep their millimetres. The ray stops short of the lamp's own head,
                // yoke and arm (nothing else stands that close to it): entering their dense
                // little cluster of triangles was most of the cost.
                intersector<triangle_data> isect;
                isect.accept_any_intersection(true);
                float3 origin = s.p - float3(buildingOrigin) + s.n * 0.03;
                float3 aim = toLamp;
                float reach = dist;
                if (u.lampClearance[i] < 0.1) {
                    // A bulb is a few centimetres across, so its shade's shadow has a soft edge:
                    // each pixel aims at a point of its disc, shifted with the pixel and frame
                    // (history averages them; without it they hold still).
                    float2 n = bulbDither(u, g);
                    float3 side = normalize(cross(toLamp, abs(toLamp.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0)));
                    float3 up = cross(side, toLamp);
                    float r = kBulbRadius * sqrt(n.x), a = 6.2831853 * n.y;
                    float3 to = toLamp * dist + (side * cos(a) + up * sin(a)) * r;
                    reach = length(to);
                    aim = to / reach;
                }
                ray r(origin, aim, 0.01, max(reach - u.lampClearance[i], 0.02));
                traced |= bit;
                if (isect.intersect(r, buildings).type != intersection_type::none) { hidden |= bit; continue; }
            }
            // The walker's body, per pixel (not in the shared masks).
            seen[i] = walkerVisibility(walkerBody, walker, s.p + s.n * 0.03, toLamp, max(dist - u.lampClearance[i], 0.02));
        }
    }
    out.write(half4(seen), g);
    if (pass == 0u) masks.write(uint4(hidden + 16u * traced), gid);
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
                              constant Uniforms &u [[buffer(1)]]) {
    float2 corners[6] = { float2(-1, -1), float2(1, -1), float2(1, 1), float2(-1, -1), float2(1, 1), float2(-1, 1) };
    float2 c = corners[vid];
    float3 p = u.lampPosition[lamp].xyz;
    // A dimmer lamp's halo is smaller (a door bulb's against a floodlight's).
    float scale = clamp(sqrt(u.lampColour[lamp].w / max(u.lampGlass.y, 1e-3)), 0.3, 1.0);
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
    float facing = dot(-f, u.lampDirection[lamp].xyz);
    float beam = smoothstep(u.lampDirection[lamp].w - 0.25, u.lampPosition[lamp].w, -facing);
    o.strength = 0.12 + beam;
    o.colour = u.lampColour[lamp].rgb * u.lampGlass.x;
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
