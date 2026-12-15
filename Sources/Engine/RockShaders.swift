/// The basalt kit (RockRenderer): its pieces drawn instanced where RockField stands them,
/// shaded as the ground's bare rock (the same hex-tiled texture, walls' planes and colour over
/// tens of metres), their sun shadows traced by sunShadow against an instance acceleration
/// structure of them (rockVisibility, in the terrain's shaders). Spliced in after the
/// buildings' shaders.
let rockShaderSource = """
// ---- The basalt kit (RockRenderer) ----
struct RockVertex {
    packed_float3 position;     // the piece's frame: x along the ridge, front −y, z up from its ground line
    packed_float3 normal;
};

struct RockInstanceGPU {
    float4 place;   // its ground line's origin (world), yaw (radians)
    float4 info;    // scale, its top over the ground line (m, scaled), spare
};

// Up close the full piece, from kRockLodStart the coarse copy, dithered across between them;
// faded out the same way from kRockFadeStart to kRockFadeEnd (RockRenderer.radius beyond).
constant float kRockLodStart = 55.0, kRockLodEnd = 75.0, kRockFadeStart = 380.0, kRockFadeEnd = 480.0;

struct RockOut {
    float4 position [[position, invariant]];   // the prepass and shading pass must agree
    float3 world;
    float3 relative;
    float3 normal;
    float height;               // over the ground line (m)
    float keep [[flat]];        // share of the piece's pixels this draw keeps (dithered)
    int lod [[flat]];
};

vertex RockOut rockVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                          constant Uniforms &u [[buffer(1)]],
                          const device RockVertex *vertices [[buffer(2)]],
                          const device RockInstanceGPU *instances [[buffer(3)]],
                          constant int &lod [[buffer(4)]]) {
    RockInstanceGPU r = instances[iid];
    float3 toPiece = r.place.xyz - u.cameraPosition;
    float dist = length(toPiece + float3(0.0, 0.0, 0.5 * r.info.y));
    float coarse = saturate((dist - kRockLodStart) / (kRockLodEnd - kRockLodStart));
    float fade = 1.0 - saturate((dist - kRockFadeStart) / (kRockFadeEnd - kRockFadeStart));
    RockOut o;
    o.keep = (lod == 0 ? 1.0 - coarse : coarse) * fade;
    o.lod = lod;
    RockVertex v = vertices[vid];
    float c = cos(r.place.w), s = sin(r.place.w), k = r.info.x;
    float3 p = float3(v.position);
    float3 n = float3(v.normal);
    float3 turned = float3(c * p.x - s * p.y, s * p.x + c * p.y, p.z) * k;
    o.relative = turned + toPiece;
    o.world = turned + r.place.xyz;
    o.normal = float3(c * n.x - s * n.y, s * n.x + c * n.y, n.z);
    o.height = p.z * k;
    // A draw that keeps none of it: every corner at one point, so nothing is rasterised.
    o.position = o.keep <= 0.0 ? float4(2.0, 2.0, 2.0, 1.0) : u.viewProjection * float4(o.relative, 1.0);
    return o;
}

// The dither that splits a piece's pixels between its two copies (complementary: the full
// one keeps t < keep, the coarse one t ≥ 1 − keep) and fades it out, stepped by the frame so
// TAA blends it.
bool rockDiscarded(RockOut in, constant Uniforms &u) {
    if (in.keep >= 1.0) return false;
    float t = fract(52.9829189 * fract(dot(in.position.xy, float2(0.06711056, 0.00583715))) + 0.618034 * u.frame.z);
    return in.lod == 0 ? t >= in.keep : t < 1.0 - in.keep;
}

// Prepass with ray-traced shadows: the surface for sunShadow, its normal the triangle's own.
fragment uint4 rockSurface(RockOut in [[stage_in]], constant Uniforms &u [[buffer(1)]]) {
    if (rockDiscarded(in, u)) discard_fragment();
    float3 n = cross(dfdx(in.relative), dfdy(in.relative));
    n = dot(n, n) > 1e-20 ? normalize(n) : normalize(in.normal);
    if (dot(n, -in.relative) < 0.0) n = -n;
    float3 p = in.world;
    return uint4(as_type<uint>(p.x), as_type<uint>(p.y), as_type<uint>(p.z),
                 pack_float_to_snorm2x16(octEncode(n)) & ~(kTreeSurface | kImpostorSurface));
}

fragment void rockDepth(RockOut in [[stage_in]], constant Uniforms &u [[buffer(1)]]) {
    if (rockDiscarded(in, u)) discard_fragment();
}

// Equal depth to the prepass, tested before it runs (no discard: a pixel the prepass dithered
// away holds another surface's depth), so the pieces' buried bases cost nothing here.
[[early_fragment_tests]]
fragment float4 rockFragment(RockOut in [[stage_in]], constant Uniforms &u [[buffer(1)]],
                             texture2d<float> skyView [[texture(0)]],
                             texture2d<float> clouds [[texture(2)]],
                             texture2d<float> cloudDistance [[texture(3)]],
                             texture2d<float> cloudShadows [[texture(4)]],
                             texture2d<float, access::read> tracedSun [[texture(5), function_constant(kRayTraced)]],
                             texture2d<float> skyVisibility [[texture(8)]],
                             texture2d_array<float, access::read> horizons [[texture(9)]],
                             texture2d_array<float> groundAlbedo [[texture(12)]],
                             texture2d_array<float> groundNormal [[texture(13)]]) {
    float3 n = normalize(in.normal);
    if (dot(n, -in.relative) < 0.0) n = -n;
    float3 dqx = dfdx(in.relative), dqy = dfdy(in.relative);
    float3 q = in.world;
    // The ground's bare rock (groundOnPlane, without its parallax: these have real relief):
    // hex-tiled along the plane the face is laid on, its colour over tens of metres.
    GroundPlane planes[3];
    groundPlanes(n, planes);
    float3 mul, add;
    rockMacro(q, mul, add);
    float3 colour = 0.0, normalSum = 0.0;
    float total = 0.0;
    for (int i = 0; i < 3; i++) {
        GroundPlane g = planes[i];
        if (g.weight < 0.01) continue;
        GroundTexel t = rockHexLayer(groundAlbedo, groundNormal, planeCoords(g, q), kRockTile, planeCoords(g, dqx),
                                     planeCoords(g, dqy));
        float3 tu = normalize(g.u - n * dot(n, g.u)), tv = normalize(g.v - n * dot(n, g.v));
        colour += (t.albedo.rgb * mul + add) * g.weight;
        normalSum += normalize((tu * t.normal.x + tv * t.normal.y) * 0.6 + n * max(t.normal.z, 0.05)) * g.weight;
        total += g.weight;
    }
    float3 albedo = colour / max(total, 1e-4) * (0.88 + 0.24 * groundNoise(q.xy / 3.7 + 5.0));
    float3 nm = normalize(normalSum);

    float3 l = normalize(u.sunDirection);
    float nDotL = saturate(dot(nm, l));
    float cloudSun = cloudSunlight(u, cloudShadows, in.world);
    float sunVisibility = 0.0;
    if (l.z > -0.01 && cloudSun > 0.01 && dot(n, l) > 0.0) {
        if (kRayTraced) {
            sunVisibility = tracedSunAt(tracedSun, uint2(in.position.xy));
        } else {
            int side = int(horizons.get_width());
            uint2 cell = uint2(clamp(int2(in.world.xy / u.cloudLayer.w * float(side)), int2(0), int2(side - 1)));
            float2 bounds;
            float margin = horizonMargin(horizons.read(cell, 0) * M_PI_2_F, horizons.read(cell, 1) * M_PI_2_F,
                                         horizons.read(cell, 2) * M_PI_2_F, horizons.read(cell, 3) * M_PI_2_F, l, bounds);
            sunVisibility = smoothstep(0.0, 1.0, saturate((margin + 0.01) / 0.02));
        }
    }
    sunVisibility *= cloudSun;
    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    float sky = saturate(skyVisibility.sample(linear, in.world.xy / u.cloudLayer.w, level(0)).r);
    // Darker where it meets the ground and under its overhangs, where less sky reaches.
    float occlusion = mix(0.55, 1.0, smoothstep(-0.2, 1.2, in.height)) * mix(0.6, 1.0, saturate(0.5 + 0.5 * n.z));
    occlusion *= walkerSkyOcclusion(u, in.world, n);
    float3 color = litSurface(u, albedo, nm, nDotL, sunVisibility, sky, occlusion, cloudSun);
    return finishSurface(u, skyView, clouds, cloudDistance, color, in.world, in.position.xy);
}
"""
