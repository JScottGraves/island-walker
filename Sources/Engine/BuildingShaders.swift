/// Buildings (BuildingRenderer): drawn after the terrain in the depth prepass and the
/// shading pass, their shadows traced by sunShadow against their own acceleration structure.
/// Spliced in after the terrain's shaders (Uniforms, litSurface, finishSurface, octEncode,
/// the structure map).
let buildingShaderSource = """
// ---- Buildings (BuildingRenderer) ----
struct BuildingVertex {
    float4 position;    // world xyz (m), material code
    float4 normal;      // world normal, packed paint colour (8 bits a channel)
    float4 pattern;     // the material's pattern coordinates (m), height above the floor (m)
    float4 surface;     // textured: glTF texture coordinates, texture set (−1: none); spare
};

// The doors swung to this frame's angles (BuildingRenderer.updateDoors): each door vertex
// from where it stands shut (`rest`: world position and normal, its door's index in the
// position's w), turned about its door's hinge, into the drawn vertices and the sun rays'
// copy (relative to `origin`, refit after).
struct DoorTurn { float2 hinge; float2 cosSin; };
kernel void poseDoors(device BuildingVertex *vertices [[buffer(0)]],
                      const device float4 *rest [[buffer(1)]],
                      const device uint *target [[buffer(2)]],
                      constant DoorTurn *doors [[buffer(3)]],
                      device float *traced [[buffer(4)]],
                      constant float4 &origin [[buffer(5)]],
                      constant uint &count [[buffer(6)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    float4 p = rest[2u * i], n = rest[2u * i + 1u];
    DoorTurn d = doors[uint(p.w)];
    float2x2 turn = float2x2(float2(d.cosSin.x, d.cosSin.y), float2(-d.cosSin.y, d.cosSin.x));
    float2 xy = d.hinge + turn * (p.xy - d.hinge);
    uint k = target[i];
    vertices[k].position.xy = xy;
    vertices[k].normal.xy = turn * n.xy;
    if (origin.w > 0.0) {
        traced[3u * k] = xy.x - origin.x;
        traced[3u * k + 1u] = xy.y - origin.y;
    }
}

struct BuildingOut {
    float4 position [[position]];
    float3 world;
    float3 relative;    // world − camera, for derivatives that keep their precision
    float3 normal;
    float3 pattern;
    float3 tint [[flat]];   // paint colour
    int material [[flat]];
    int walker [[flat]];    // 1 on the walker's body (WalkerBodyRenderer)
    float2 uv0;             // textured: the maps' texture coordinates
    int textureSet [[flat]];
};

constant int kBlock = 0, kRoofIron = 1, kCladding = 2, kCastConcrete = 3, kSteel = 4, kPaint = 5, kGalvanised = 6,
             kRubber = 7, kSolar = 8, kLamp = 9, kWalker = 10, kStainless = 11, kWalkerLight = 12,
             kWalkerLens = 13, kTextured = 14, kSurface = 15;

vertex BuildingOut buildingVertex(uint vid [[vertex_id]],
                                  constant Uniforms &u [[buffer(1)]],
                                  const device BuildingVertex *vertices [[buffer(2)]]) {
    BuildingVertex v = vertices[vid];
    BuildingOut o;
    float3 relative = v.position.xyz - u.cameraPosition;
    o.position = u.viewProjection * float4(relative, 1.0);
    o.world = v.position.xyz;
    o.relative = relative;
    o.normal = v.normal.xyz;
    o.pattern = v.pattern.xyz;
    o.material = int(v.position.w);
    o.walker = 0;
    o.uv0 = v.surface.xy;
    o.textureSet = int(v.surface.z);
    uint c = uint(v.normal.w);
    o.tint = float3(float((c >> 16) & 255u), float((c >> 8) & 255u), float(c & 255u)) * (1.0 / 255.0);
    return o;
}

// Thin parts (roof sheets, cladding, door leaves) are seen from both sides: the normal
// turned towards the eye.
float3 buildingFacingNormal(BuildingOut in) {
    float3 n = normalize(in.normal);
    return dot(n, -in.relative) < 0.0 ? -n : n;
}

// Prepass with ray-traced shadows: the surface for sunShadow (neither tree nor impostor).
// The rays leave along the triangle's own normal, not the smoothed one: on a round pipe or
// tank shell the smoothed normal leans over the next facet, which then shadows the pixel in
// stripes. Turned towards the eye like the shading normal.
uint4 buildingSurfaceTexel(BuildingOut in) {
    float3 n = cross(dfdx(in.relative), dfdy(in.relative));
    n = dot(n, n) > 1e-20 ? normalize(n) : buildingFacingNormal(in);
    if (dot(n, -in.relative) < 0.0) n = -n;
    float3 p = in.world;
    return uint4(as_type<uint>(p.x), as_type<uint>(p.y), as_type<uint>(p.z),
                 pack_float_to_snorm2x16(octEncode(n)) & ~(kTreeSurface | kImpostorSurface));
}

fragment uint4 buildingSurface(BuildingOut in [[stage_in]]) { return buildingSurfaceTexel(in); }

// ---- Textured models (ModelTextures): glTF metallic-roughness materials ----
struct TextureSetGPU {
    float4 baseColorFactor;
    float4 emissive;        // rgb: factor × strength; w: the normal map's scale
    float4 params;          // metallic, roughness, occlusion strength, alpha cutoff (−1: opaque)
    int4 layers;            // base colour, normal, metal-rough, occlusion (−1: none)
    int4 layers2;           // emissive
    float4 relief;          // x: the relief's depth (m), its height the metal-rough map's red; 0: none
};

// An emissive map's white, in the renderer's radiance: as bright as the walker's LEDs.
constant float kTexturedEmission = 4.0;

constexpr sampler kModelMapSampler(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));

// MASK materials, cut out where their alpha is under the cutoff: in the depth prepass, so the
// shading pass's equal depth test leaves the holes to what's behind.
bool texturedCutOut(BuildingOut in, texture2d_array<float> baseColor, const device TextureSetGPU *sets) {
    gradient2d g(dfdx(in.uv0), dfdy(in.uv0));
    if (in.material != kTextured || in.textureSet < 0) return false;
    TextureSetGPU s = sets[in.textureSet];
    if (s.params.w < 0.0) return false;
    float a = s.baseColorFactor.a;
    if (s.layers.x >= 0) a *= baseColor.sample(kModelMapSampler, in.uv0, uint(s.layers.x), g).a;
    return a < s.params.w;
}

fragment uint4 buildingSurfaceMasked(BuildingOut in [[stage_in]],
                                     texture2d_array<float> baseColor [[texture(24)]],
                                     const device TextureSetGPU *sets [[buffer(16)]]) {
    uint4 texel = buildingSurfaceTexel(in);
    if (texturedCutOut(in, baseColor, sets)) discard_fragment();
    return texel;
}

fragment void buildingMasked(BuildingOut in [[stage_in]],
                             texture2d_array<float> baseColor [[texture(24)]],
                             const device TextureSetGPU *sets [[buffer(16)]]) {
    if (texturedCutOut(in, baseColor, sets)) discard_fragment();
}

// A textured surface at a pixel: base colour, shading normal (tangent-space map on a frame
// from the screen derivatives of the position and texture coordinates), metal, roughness,
// occlusion and emission.
struct TexturedSurface {
    float3 base;
    float3 normal;
    float metallic;
    float roughness;
    float occlusion;
    float3 emissive;
};

// The derivatives come from the caller, taken where every pixel of the quad runs (the maps are
// sampled with them: this runs only on textured pixels).
TexturedSurface texturedSurface(BuildingOut in, float2 uv, float3 n, float3 dp1, float3 dp2, float2 duv1, float2 duv2,
                                const device TextureSetGPU *sets,
                                texture2d_array<float> baseColor, texture2d_array<float> normalMap,
                                texture2d_array<float> metalRough, texture2d_array<float> occlusionMap,
                                texture2d_array<float> emissiveMap) {
    TextureSetGPU s = sets[max(in.textureSet, 0)];
    gradient2d g(duv1, duv2);
    TexturedSurface t;
    float4 base = s.baseColorFactor;
    if (s.layers.x >= 0) base *= baseColor.sample(kModelMapSampler, uv, uint(s.layers.x), g);
    t.base = saturate(base.rgb);
    t.normal = n;
    if (s.layers.y >= 0) {
        // The frame: T and B along the gradients of u and v on the surface (camera-relative
        // positions keep their precision), signed so a mirrored or back-facing triangle
        // turns them with it.
        float3 perp2 = cross(dp2, n), perp1 = cross(n, dp1);
        float3 T = perp2 * duv1.x + perp1 * duv2.x;
        float3 B = perp2 * duv1.y + perp1 * duv2.y;
        float d = dot(n, cross(dp1, dp2));
        float len2 = max(dot(T, T), dot(B, B));
        if (len2 > 1e-30) {
            float scale = (d < 0.0 ? -1.0 : 1.0) * rsqrt(len2);
            T *= scale;
            B *= scale;
            float3 m = normalMap.sample(kModelMapSampler, uv, uint(s.layers.y), g).xyz * 2.0 - 1.0;
            m.xy *= s.emissive.w;
            // glTF's maps are +Y up the image, and v runs down it.
            float3 mapped = T * m.x - B * m.y + n * max(m.z, 1e-3);
            if (dot(mapped, mapped) > 1e-12) t.normal = normalize(mapped);
        }
    }
    t.metallic = s.params.x;
    t.roughness = s.params.y;
    if (s.layers.z >= 0) {
        float4 mr = metalRough.sample(kModelMapSampler, uv, uint(s.layers.z), g);
        t.roughness *= mr.g;
        t.metallic *= mr.b;
    }
    t.metallic = saturate(t.metallic);
    t.roughness = clamp(t.roughness, 0.045, 1.0);
    t.occlusion = 1.0;
    if (s.layers.w >= 0) {
        float ao = occlusionMap.sample(kModelMapSampler, uv, uint(s.layers.w), g).r;
        t.occlusion = 1.0 + s.params.z * (ao - 1.0);
    }
    t.emissive = s.emissive.rgb;
    if (s.layers2.x >= 0) t.emissive *= emissiveMap.sample(kModelMapSampler, uv, uint(s.layers2.x), g).rgb;
    return t;
}

// ---- Textured models' relief (a set whose relief.x is its depth: the metal-rough map's red
// is its height, 1 the outermost, at the mesh's own surface) ----
// Close up, the view ray is followed into the relief (parallax occlusion mapping) and the
// point it meets shades itself from the sun and the strongest lamp; it fades out
// continuously by the pixel's size, by when a pixel is wider than the corrugations.
constant float kModelReliefReach = 2.5;
float modelReliefFade(float footprint) { return 1.0 - smoothstep(0.005, 0.015, footprint); }

struct ModelRelief {
    float2 uv;      // where the view ray meets the relief
    float sun;      // the relief's own shadow toward the sun (1 lit)
    float lamp;     // and toward the strongest lamp
    float cavity;   // how much less sky reaches down there
};

// How far below the mesh's surface the relief lies at uv (m).
float modelReliefSink(texture2d_array<float> mr, uint layer, float2 uv, gradient2d g, float depth) {
    return (1.0 - mr.sample(kModelMapSampler, uv, layer, g).r) * depth;
}

// The relief's shadow toward a light: from the point the view ray met (sunk m down at uv),
// up the light's direction (uv per metre up) to the surface; 1 lit.
float modelReliefShadow(texture2d_array<float> mr, uint layer, float2 uv, gradient2d g, float depth,
                        float sunk, float2 toLight) {
    if (sunk < 1e-4) return 1.0;
    float shade = 0.0;
    constexpr int kSteps = 5;
    for (int k = 1; k <= kSteps; k++) {
        float up = sunk * float(k) / float(kSteps);
        float under = sunk - up;                       // the ray's depth here
        float s = modelReliefSink(mr, layer, uv + toLight * up, g, depth);
        shade = max(shade, saturate((under - s) / (0.25 * depth)) * (1.0 - 0.6 * float(k - 1) / float(kSteps)));
    }
    return 1.0 - shade;
}

// gu, gv: the gradients of u and v on the surface (uv per metre); v: to the camera.
ModelRelief modelRelief(texture2d_array<float> mr, uint layer, float2 uv, gradient2d g, float depth,
                        float3 n, float3 gu, float3 gv, float3 v, float3 l, float3 lampL, bool lampLit,
                        float steps, float jitter, float fade, float shadow) {
    ModelRelief r = { uv, 1.0, 1.0, 1.0 };
    // The view ray's run in uv per metre it goes in (a grazing view's run held back).
    float vn = max(dot(v, n), 0.2);
    float3 w = -v / vn;
    float2 dir = float2(dot(w, gu), dot(w, gv));
    // At most kModelReliefReach × the depth along the surface: past a UV island's margin it
    // would read its neighbour.
    float run = length(float2(dot(w, normalize(gu)), dot(w, normalize(gv))));
    if (run > kModelReliefReach) dir *= kModelReliefReach / run;
    int count = int(clamp(mix(4.0, steps, 1.0 - vn), 4.0, steps));
    float dz = depth / float(count);
    float zPrev = 0.0, gapPrev = -modelReliefSink(mr, layer, uv, g, depth);
    float hit = 0.0;
    if (gapPrev < 0.0) {
        hit = depth;
        for (int i = 0; i < count; i++) {
            float z = (float(i) + jitter) * dz;
            float gap = z - modelReliefSink(mr, layer, uv + dir * z, g, depth);
            if (gap >= 0.0) {
                hit = mix(zPrev, z, gapPrev / (gapPrev - gap));
                break;
            }
            zPrev = z;
            gapPrev = gap;
        }
    }
    r.uv = uv + dir * hit * fade;
    float ln = dot(l, n);
    if (ln > 0.0 && shadow > 0.0) {
        float2 toSun = float2(dot(l, gu), dot(l, gv)) / max(ln, 0.2);
        r.sun = mix(1.0, modelReliefShadow(mr, layer, r.uv, g, depth, hit, toSun), shadow * fade);
    }
    float lampLn = dot(lampL, n);
    if (lampLit && lampLn > 0.0 && shadow > 0.0) {
        float2 toLamp = float2(dot(lampL, gu), dot(lampL, gv)) / max(lampLn, 0.2);
        r.lamp = mix(1.0, modelReliefShadow(mr, layer, r.uv, g, depth, hit, toLamp), shadow * fade);
    }
    r.cavity = 1.0 - 0.35 * fade * saturate(hit / depth);
    return r;
}

// The split-sum's environment term, fitted (Karis, mobile): scale and bias on F0.
float2 texturedEnvBRDF(float roughness, float nv) {
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    float4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    return float2(-1.04, 1.04) * a004 + r.zw;
}

// Glossy reflection on a textured surface: the sun through GGX (Smith visibility, Schlick
// Fresnel), scaled like the diffuse (sunRadiance is irradiance over π), and the sky along the
// reflected ray, blurred towards its irradiance as the surface roughens, through the
// environment term and what of the sky the surface sees.
float3 texturedSpecular(constant Uniforms &u, texture2d<float> skyView, TexturedSurface t, float3 v, float3 l,
                        float sunVisibility, float skySeen) {
    float3 n = t.normal;
    float3 f0 = mix(float3(0.04), t.base, t.metallic);
    float nv = max(dot(n, v), 1e-3);
    float3 color = float3(0.0);
    float nl = dot(n, l);
    if (nl > 0.0 && sunVisibility > 0.0) {
        float3 h = normalize(l + v);
        float nh = saturate(dot(n, h)), vh = saturate(dot(v, h));
        float a = t.roughness * t.roughness, a2 = a * a;
        float dd = nh * nh * (a2 - 1.0) + 1.0;
        float D = a2 / (M_PI_F * dd * dd);
        float k = a * 0.5;
        float V = 0.25 / ((nl * (1.0 - k) + k) * (nv * (1.0 - k) + k));
        float3 F = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
        color += u.sunRadiance * (M_PI_F * D * V * nl * sunVisibility) * F;
    }
    float3 r = reflect(-v, n);
    float blur = saturate(t.roughness * t.roughness * 1.5);
    float3 sky = mix(skyAbove(skyView, r), skyIrradiance(u, r), blur);
    float2 env = texturedEnvBRDF(t.roughness, nv);
    // Rays going under the horizon see the ground, not the sky: let the horizon cut them.
    float above = smoothstep(-0.15, 0.1, r.z);
    color += sky * (f0 * env.x + env.y) * (skySeen * mix(0.35, 1.0, above));
    return color;
}

float buildingHash(float2 c) {
    uint h = uint(int(c.x)) * 0x8da6b343u ^ uint(int(c.y)) * 0xd8163841u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return float(h >> 8) * (1.0 / 16777216.0);
}

// Two octaves of the structure map's value noise, 0…1.
float buildingNoise(float2 q) {
    return 0.65 * structureNoise(q) + 0.35 * structureNoise(q * 2.7 + 5.3);
}

struct BuildingLook {
    float3 albedo;
    float3 normal;
    float shine;        // share of bare metal that glints in the sun
    float faceDepth;    // blocks: the face's texture depth below its grains' tops (m)
    float faceWeight;   // how much of that shows (0 once a pixel spans the grains)
};

// Galvanised iron gone to rust: patchy, heaviest along the laps and the lower edges, in
// streaks running down the sheet (`down` the pattern axis rust runs along).
float buildingRust(float2 q, float2 down, float edges) {
    float2 streak = float2(dot(q, down) * 0.15, dot(q, float2(down.y, -down.x)) * 3.0);
    float patch = buildingNoise(q / 1.9 + 1.7);
    float runs = structureNoise(streak + 9.1);
    return smoothstep(0.45, 0.8, 0.55 * patch + 0.35 * runs + 0.35 * edges);
}

float3 buildingRustColour(float2 q) {
    return mix(float3(0.16, 0.065, 0.03), float3(0.36, 0.15, 0.055), structureNoise(q / 0.7 + 3.3));
}

// Corrugations: the surface's tilt across them (a sine 19 mm deep every 76 mm), faded out
// before a pixel spans one.
float buildingCorrugation(float x, float footprint) {
    float pitch = 0.076;
    float fade = 1.0 - smoothstep(0.25, 0.7, footprint / pitch);
    return 0.0095 * 2.0 * M_PI_F / pitch * cos(x / pitch * 2.0 * M_PI_F) * fade;
}

// ---- Block relief ----
// Concrete block walls close up have depth: the mortar joints are eroded back between the
// blocks and the view ray is followed down into them (parallax occlusion, like the paving's
// cracks: TerrainShaders' pavementParallax). The block faces are the top of that relief and
// stay put, so only the joints pay for the march; the faces' own coarse texture (blockFace),
// a few millimetres deep, tilts the normal and shades itself. Everything it changes fades
// with the pixel's size, so once a pixel spans a joint the wall is as it was without it.

// 400 × 200 mm block in running bond, the joints' centre lines on the cells' edges.
struct BlockCell {
    float2 f;       // from the cell's corner (m)
    float2 id;      // column, course
};
BlockCell blockCell(float2 q) {
    BlockCell c;
    float row = floor(q.y / 0.2);
    float shift = fmod(abs(row), 2.0) * 0.2;
    float a = q.x + shift;
    float col = floor(a / 0.4);
    c.f = float2(a - col * 0.4, q.y - row * 0.2);
    c.id = float2(col, row);
    return c;
}

constant float kBlockDepth = 0.018;     // the deepest the relief goes (m)
constant float kBlockJoint = 0.005;     // the mortar's half width
constant float kBlockRound = 0.002;     // the arrises worn round this far
constant float kBlockFace = 0.0058;     // the faces' deepest pores below their grains' tops
// The longest run along the wall per metre into it: past it, grazing rays step so far between
// samples that the joints' edges stair-step.
constant float kBlockReach = 6.0;

// How far below the block faces the wall is at q (m, 0 on a face).
float blockDepth(float2 q) {
    BlockCell c = blockCell(q);
    float2 e2 = min(c.f, float2(0.4, 0.2) - c.f);
    float s = min(e2.x, e2.y) - kBlockJoint;    // into the block from its arris (under 0: mortar)
    if (s >= kBlockRound) return 0.0;
    if (s < 0.0) {
        // Mortar weathered back 4–16 mm, unevenly, washed out in places; a little hollowed.
        float jd = 0.004 + 0.012 * smoothstep(0.3, 0.95, structureNoise(q / 0.13 + 3.7));
        return jd * (0.8 + 0.2 * saturate(-s / kBlockJoint));
    }
    // The arrises worn round.
    return kBlockRound * (1.0 - smoothstep(0.0, kBlockRound, s));
}

// The block face's coarse, open texture: how far below its grains' tops the face is at q (m,
// 0…kBlockFace) and that depth's slope along the pattern axes. Rounded grains of aggregate a
// couple of centimetres across, grit on them, and pores between.
float blockFace(float2 q, thread float2 &slope) {
    // Each noise turned its own way, so no grid shows in the pores' shapes.
    const float2x2 r1 = float2x2(float2(0.80, 0.60), float2(-0.60, 0.80));
    const float2x2 r2 = float2x2(float2(0.28, -0.96), float2(0.96, 0.28));
    const float2x2 r3 = float2x2(float2(-0.53, 0.85), float2(-0.85, -0.53));
    float2 ga, gb, gp, gr;
    float a = structureNoise(r1 * q / 0.018 + 1.3, ga);
    float b = structureNoise(r2 * q / 0.006 + 7.7, gb);
    float p = 0.6 * structureNoise(r3 * q / 0.009 + 4.1, gp) + 0.4 * structureNoise(r1 * q / 0.0045 + 2.2, gr);
    float t = saturate((p - 0.62) / 0.16);
    float pore = t * t * (3.0 - 2.0 * t);
    // Gradients back to the pattern's axes (the transpose turns them back).
    float2 dp = transpose(r3) * gp * (0.6 / 0.009) + transpose(r1) * gr * (0.4 / 0.0045);
    slope = -0.003 * (transpose(r1) * ga) / 0.018 - 0.0008 * (transpose(r2) * gb) / 0.006
          + 0.002 * (6.0 * t * (1.0 - t) / 0.16) * dp;
    return 0.003 * (1.0 - a) + 0.0008 * (1.0 - b) + 0.002 * pore;
}
float blockFace(float2 q) {
    float2 slope;
    return blockFace(q, slope);
}

// Sun on a point of the face `depth` below its grains' tops: blocked where the grains beside
// it rise over the ray towards the sun (sunDir: run along the wall per metre out of it).
float blockFaceSun(float2 q, float depth, float2 sunDir) {
    if (depth <= 0.0003) return 1.0;
    float block = 0.0;
    for (int i = 1; i <= 3; i++) {
        float rise = depth * (float(i) - 0.5) / 3.0;
        block = max(block, saturate((depth - rise - blockFace(q + sunDir * rise) - 0.0001) / 0.0005));
    }
    return 1.0 - block;
}

// 1 while a pixel is a few millimetres across, falling smoothly to 0 by 12 mm (a joint's width).
float blockReliefFade(float footprint) { return 1.0 - smoothstep(0.004, 0.012, footprint); }

// Parallax through the joints: dir is the view ray's run along the wall per metre
// it goes in, in pattern axes. Returns the shift of q to where the ray meets the wall, and
// through `depthOut` how deep that is (m). A point on a block face stays put.
float2 blockParallax(float2 q, float2 dir, float jitter, thread float &depthOut) {
    depthOut = 0.0;
    float d0 = blockDepth(q);
    if (d0 <= 0.0) return 0.0;
    // In even drops to the deepest the relief goes, then halved between the last two: a
    // block's side is a step, which a straight-line guess would land short of.
    const int count = 8;
    float dt = kBlockDepth / float(count);
    float t = 0.0, prevT = 0.0, gap = d0;
    for (int i = 0; i <= count && gap > 0.0; i++) {
        prevT = t;
        t = dt * (float(i) + jitter);
        gap = blockDepth(q + dir * t) - t;    // the ray above the wall while positive
    }
    if (gap > 0.0) { depthOut = t; return dir * t; }
    for (int i = 0; i < 4; i++) {
        float mid = 0.5 * (prevT + t);
        if (blockDepth(q + dir * mid) - mid > 0.0) prevT = mid; else t = mid;
    }
    float hit = 0.5 * (prevT + t);
    depthOut = hit;
    return dir * hit;
}

// Sun on a point `depth` metres down in a joint: blocked where the wall beside it
// rises over the ray towards the sun (sunDir: run along the wall per metre out of it).
float blockSun(float2 q, float depth, float2 sunDir) {
    if (depth <= 0.001) return 1.0;
    float block = 0.0;
    const int count = 4;
    for (int i = 1; i <= count; i++) {
        float rise = depth * (float(i) - 0.5) / float(count);
        float wall = blockDepth(q + sunDir * rise);
        // A quarter of a millimetre's allowance, so the floor the point sits on doesn't shade itself.
        block = max(block, saturate((depth - rise - wall - 0.00025) / 0.00075));
    }
    return 1.0 - block;
}

BuildingLook buildingLook(int material, float3 pattern, float3 n, float3 tangent, float3 bitangent,
                          float footprint, float eaves, bool underside, float3 tint) {
    BuildingLook look;
    look.normal = n;
    look.shine = 0.0;
    look.faceDepth = 0.0;
    look.faceWeight = 0.0;
    float2 q = pattern.xy;
    float h = pattern.z;
    if (material == kBlock) {
        // 400 × 200 mm block in running bond, 10 mm mortar joints (q: where the view ray met
        // the wall, after the joints' parallax).
        BlockCell c = blockCell(q);
        float2 f = c.f;
        float joint = min(min(f.x, 0.4 - f.x), min(f.y, 0.2 - f.y));
        float w = max(footprint, 0.002);
        float mortar = 1.0 - smoothstep(kBlockJoint - w, kBlockJoint + w, joint);
        mortar = mix(mortar, 0.07, smoothstep(0.02, 0.06, footprint));
        float tint = 0.9 + 0.2 * buildingHash(c.id);
        float3 block = float3(0.34, 0.33, 0.30) * tint * (0.92 + 0.16 * structureNoise(q / 0.09));
        // Close up: the joints (blockDepth) tilt the normal, and the face's coarse texture
        // (blockFace) tilts it, darkens its pores and keeps the whitewash out of them, gone
        // once a pixel spans the grains.
        float near = 1.0 - smoothstep(0.008, 0.02, footprint);
        float3 tilt = 0.0;
        if (near > 0.0 && joint < kBlockJoint + kBlockRound) {
            float e = max(0.001, 0.5 * footprint);
            float d0 = blockDepth(q);
            float2 slope = (float2(blockDepth(q + float2(e, 0.0)), blockDepth(q + float2(0.0, e))) - d0) / e;
            tilt = tangent * slope.x + bitangent * slope.y;
            // Steep sides eased off, so the joints' edges don't turn to black lines.
            tilt *= near / sqrt(1.0 + dot(tilt, tilt) / 1.5);
        }
        float fine = 1.0 - smoothstep(0.003, 0.012, footprint);
        float pores = 0.0;
        if (fine > 0.0) {
            float2 slope;
            float d = blockFace(q, slope);
            float3 grain = tangent * slope.x + bitangent * slope.y;
            tilt += grain * (fine / sqrt(1.0 + dot(grain, grain) / 2.0));
            pores = fine * smoothstep(0.0025, 0.0045, d);
            block *= 1.0 - 0.3 * pores;
            look.faceDepth = d;
            look.faceWeight = fine;
        }
        look.normal = normalize(n + tilt);
        // Whitewash, flaked off in patches (ragged edges close up), most of it gone near the
        // ground, never down in the pores.
        float wash = smoothstep(0.5, 0.66, buildingNoise(q / 1.6 + 2.2) + 0.15 * smoothstep(0.5, 2.5, h)
                                + 0.1 * structureNoise(q / 0.25) + 0.06 * fine * structureNoise(q / 0.035 + 1.9));
        float3 albedo = mix(block, float3(0.60, 0.58, 0.52), 0.85 * wash * (1.0 - 0.7 * pores));
        // The mortar: darker from afar, where it stands for the joints' shade too.
        albedo = mix(albedo, mix(float3(0.25, 0.24, 0.22), float3(0.33, 0.32, 0.29), near), mortar);
        // Mildew in grey-green blotches, worst low down where the wall stays damp.
        float mildew = smoothstep(0.48, 0.78, buildingNoise(q / 0.9 + 11.3) + 0.15 * structureNoise(q / 0.12 + 4.4))
                     * (0.45 + 0.55 * (1.0 - smoothstep(0.4, 2.2, h)));
        albedo = mix(albedo, float3(0.15, 0.16, 0.12), 0.6 * mildew);
        // Grime run down from the eaves and the window sills, and rising damp with black
        // algae along the foot.
        float runs = structureNoise(float2(q.x * 2.2, q.y * 0.18) + 4.1);
        float fromTop = smoothstep(eaves - 2.5, eaves, h) + 0.5 * structureNoise(float2(q.x * 0.7, 3.0));
        albedo *= 1.0 - 0.45 * saturate(fromTop * smoothstep(0.35, 0.75, runs));
        float damp = 1.0 - smoothstep(0.15, 0.7 + 0.6 * buildingNoise(q / 1.3 + 7.0), h);
        albedo = mix(albedo, float3(0.075, 0.08, 0.055), 0.75 * damp);
        look.albedo = albedo;
    } else if (material == kRoofIron || material == kCladding) {
        // Roof sheets: corrugations run down the arch (the profile varies along the depth,
        // pattern y), sheet laps every 0.9 m along the depth and 3 m down the arch. Cladding
        // and door leaves: vertical corrugations (the profile varies along pattern x).
        bool roof = material == kRoofIron;
        float across = roof ? q.y : q.x;
        float tilt = buildingCorrugation(across, footprint);
        look.normal = normalize(n - (roof ? bitangent : tangent) * tilt);
        float lap = roof ? min(abs(fract(q.y / 0.9 + 0.5) - 0.5) * 0.9, abs(fract(q.x / 3.0 + 0.5) - 0.5) * 3.0)
                         : abs(fract(q.x / 0.85 + 0.5) - 0.5) * 0.85;
        float edges = 1.0 - smoothstep(0.0, 0.25, lap);
        float2 down = roof ? float2(1.0, 0.0) : float2(0.0, 1.0);
        if (!roof) edges = max(edges, 1.0 - smoothstep(0.0, 0.9, h));   // the leaves' feet
        float rust = buildingRust(q, down, edges);
        float3 bare = roof ? float3(0.40, 0.41, 0.41) : float3(0.20, 0.27, 0.24);   // galvanised; faded green paint
        bare *= 0.88 + 0.24 * buildingNoise(q / 2.3 + 8.8);
        if (underside) {
            bare *= 0.75;
            rust *= 0.6;
        }
        look.albedo = mix(bare, buildingRustColour(q), rust);
        look.shine = (roof ? 0.35 : 0.08) * (1.0 - rust);
    } else if (material == kPaint) {
        // Paint on steel, years in the sun and salt air: chalked paler and greyer, grime
        // splashed up from the ground, rust weeping down from seams and edges (pattern y is
        // height on walls), and chipped through to rust in patches.
        bool wall = abs(n.z) < 0.7;
        float chalk = 0.35 + 0.3 * buildingNoise(q / 2.1 + 1.3);
        float grey = dot(tint, float3(0.3, 0.55, 0.15));
        float3 paint = mix(tint, mix(float3(grey), float3(0.78, 0.77, 0.72), 0.5), chalk * 0.55);
        paint *= 0.9 + 0.12 * structureNoise(q / 0.35 + 2.0);
        float splash = 1.0 - smoothstep(0.1, 0.9 + 0.5 * buildingNoise(q / 0.9 + 4.4), h);
        paint = mix(paint, float3(0.16, 0.14, 0.11), 0.6 * splash);
        // Rust weeps in thin runs down walls, from patches of failed paint higher up.
        float weep = 0.0;
        if (wall) {
            float runs = structureNoise(float2(q.x * 9.0, q.y * 0.35) + 6.2);
            float source = smoothstep(0.5, 0.75, buildingNoise(float2(q.x / 0.6, q.y / 3.0) + 3.9));
            weep = smoothstep(0.7, 0.9, runs) * source;
        }
        // Chips: small flecks, thicker low down where things knock it, and a few larger
        // blisters where the coat let go.
        float flecks = smoothstep(0.86, 0.92, structureNoise(q / 0.05 + 8.1) * (0.7 + 0.35 * buildingNoise(q / 1.3))
                                              + 0.2 * splash);
        float blisters = smoothstep(0.84, 0.9, buildingNoise(q / 0.22 + 1.9));
        // The flecks fade to their average share once a pixel spans several.
        float near = 1.0 - smoothstep(0.012, 0.04, footprint);
        float chips = max(flecks * near + (0.02 + 0.06 * splash) * (1.0 - near), blisters);
        float rust = saturate(max(chips, 0.6 * weep));
        if (underside) paint *= 0.8;
        look.albedo = mix(paint, buildingRustColour(q), rust);
        look.shine = 0.05 * (1.0 - rust);
    } else if (material == kGalvanised) {
        // Dull zinc mottled with white rust, a little red rust where it's worn through.
        float mottle = buildingNoise(q / 0.6 + 2.7);
        float3 zinc = mix(float3(0.36, 0.37, 0.37), float3(0.55, 0.55, 0.52), smoothstep(0.4, 0.8, mottle));
        float rust = smoothstep(0.72, 0.86, buildingNoise(q / 0.8 + 5.5));
        look.albedo = mix(zinc, buildingRustColour(q), rust);
        look.shine = 0.2 * (1.0 - rust);
    } else if (material == kSolar) {
        // Photovoltaic cells under glass: dark blue squares 156 mm across, thin silver
        // busbars along them and a pale gap between; dust settled over the years.
        float2 cell = fract(q / 0.156);
        float2 edge = min(cell, 1.0 - cell) * 0.156;
        float gap = 1.0 - smoothstep(0.0015, 0.003, min(edge.x, edge.y));
        float bus = 1.0 - smoothstep(0.0006, 0.0012, abs(fract(q.x / 0.052) - 0.5) * 0.052);
        float near = 1.0 - smoothstep(0.004, 0.02, footprint);
        float3 cells = float3(0.025, 0.035, 0.075) * (0.85 + 0.3 * buildingNoise(q / 0.4 + 3.3));
        look.albedo = mix(cells, float3(0.45, 0.47, 0.5), near * max(gap, 0.6 * bus) + (1.0 - near) * 0.06);
        float dust = buildingNoise(q / 0.3 + 7.1);
        look.albedo = mix(look.albedo, float3(0.32, 0.29, 0.24), 0.25 * dust);
        look.shine = 0.9 * (1.0 - 0.5 * dust);
    } else if (material == kLamp) {
        // A floodlight's glass, dark with the reflector behind it until the lamp is lit
        // (buildingFragment adds the glow).
        look.albedo = float3(0.05, 0.05, 0.045) * (0.9 + 0.2 * buildingNoise(q / 0.1));
        look.shine = 0.6;
    } else if (material == kRubber) {
        // Black rubber gone grey and crazed in the sun.
        look.albedo = mix(float3(0.03), float3(0.075, 0.075, 0.07), buildingNoise(q / 0.2 + 1.1));
    } else if (material == kWalker) {
        // The walker's paint (yellow, gunmetal, black stencils or red labels, the vertex's colour), satin, worn through to
        // its stainless steel in scuffed patches and chips, scuffed most on the up-facing
        // plates; dust kicked up on its legs. q is laid on the part as modelled, so the wear
        // moves with it.
        float3 paint = tint * (0.9 + 0.15 * buildingNoise(q / 0.11 + 2.6));
        // Light wear: only small scuffs and flecks (the paint mostly intact).
        float scuff = smoothstep(0.85, 0.88, buildingNoise(q / 0.06 + 7.3) + 0.1 * saturate(n.z));
        float near = 1.0 - smoothstep(0.004, 0.015, footprint);
        float flecks = smoothstep(0.93, 0.96, structureNoise(q / 0.012 + 1.7));
        float bare = max(scuff, flecks * near + 0.03 * (1.0 - near));
        float3 steel = float3(0.52, 0.53, 0.54) * (0.85 + 0.2 * structureNoise(float2(q.x * 60.0, q.y * 2.0)));
        float dust = (1.0 - smoothstep(0.05, 0.45, h)) * (0.4 + 0.3 * buildingNoise(q / 0.07));
        look.albedo = mix(mix(paint, steel, bare), float3(0.22, 0.19, 0.15), dust * 0.6);
        look.shine = mix(0.25, 0.8, bare) * (1.0 - dust);
    } else if (material == kStainless) {
        // Brushed stainless: the rams' rods and the fittings, light grey, the grain along q.x.
        look.albedo = float3(0.55, 0.56, 0.57) * (0.88 + 0.18 * structureNoise(float2(q.x * 80.0, q.y * 3.0)));
        look.shine = 0.85;
    } else if (material == kWalkerLight) {
        // The eyes' LEDs: their own colour (buildingFragment adds their glow).
        look.albedo = saturate(tint);
        look.shine = 0.6;
    } else if (material == kWalkerLens) {
        // The eyes' lenses: black glass.
        look.albedo = float3(0.01, 0.012, 0.015);
        look.shine = 1.0;
    } else if (material == kCastConcrete) {
        float stain = buildingNoise(q / 1.1 + 6.6);
        look.albedo = float3(0.43, 0.42, 0.39) * (0.8 + 0.3 * stain);
        look.albedo = mix(look.albedo, float3(0.12, 0.12, 0.10), 0.5 * smoothstep(0.55, 0.8, structureNoise(float2(q.x * 3.0, q.y * 0.3))));
    } else {
        look.albedo = mix(float3(0.07, 0.045, 0.03), float3(0.18, 0.08, 0.035), structureNoise(q / 0.3));
    }
    return look;
}


// ---- Kit surfaces (KitSurfaces): photo-scanned materials laid in metres ----
// Each layer's colour (sRGB) and detail (the normal map's x and y, OpenGL, and height), laid by
// the box projection's plane coordinates (`pattern`, metres) through hex tiles: three tile
// corners blended by weight and height, each shifted (and turned, for layers without a
// direction), so no repeat shows. Over that: colour patches tens of metres across, rain
// streaks down outside walls, splashed dirt at their foot, plaster flaked off in patches, and
// paint tinted with the vertex's colour.
struct KitLayer { float tile; bool turns; };
constant KitLayer kKitLayers[6] = {
    {1.8, false},   // outside: whitewash over block, stained (runs downwards)
    {3.2, true},    // plaster
    {1.0, true},    // peeling plaster
    {3.0, true},    // concrete
    {2.2, true},    // rust
    {1.0, false},   // paint (runs downwards)
};
constant int kKitOutside = 0, kKitPlaster = 1, kKitPeeling = 2, kKitConcrete = 3, kKitPaint = 5;

struct KitTexel { float3 albedo; float2 slope; float height; };

// One layer through the hex tiles at q (metres in the surface's plane, y up on walls), dq1/dq2
// its screen derivatives; `salt` decorrelates layers.
KitTexel kitLayer(texture2d_array<float> albedo, texture2d_array<float> detail, int layer, float2 q,
                  float2 dq1, float2 dq2, uint salt) {
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));
    KitLayer kl = kKitLayers[layer];
    float2 p = q / kl.tile;
    HexCorners h = hexCorners(p);
    float3 c = 0.0;
    float2 n = 0.0;
    float height = 0.0, wsum = 0.0;
    for (int k = 0; k < 3; k++) {
        if (h.w[k] < 0.05) continue;
        uint r = hexHash(h.corner[k], 11u + salt);
        float a = kl.turns ? float(r & 0xffffu) / 65536.0 * 6.2831853 : 0.0;
        float2 turn = float2(cos(a), sin(a));
        float2 shift = float2(float((r >> 16) & 0xffu), float(r >> 24)) / 256.0;
        float2 rp = float2(turn.x * p.x - turn.y * p.y, turn.y * p.x + turn.x * p.y);
        // Image rows run down: v = −up.
        float2 uv = float2(rp.x, -rp.y) + shift;
        float2 g1 = float2(turn.x * dq1.x - turn.y * dq1.y, -(turn.y * dq1.x + turn.x * dq1.y)) / kl.tile;
        float2 g2 = float2(turn.x * dq2.x - turn.y * dq2.y, -(turn.y * dq2.x + turn.x * dq2.y)) / kl.tile;
        gradient2d g = gradient2d(g1, g2);
        float3 col = albedo.sample(s, uv, uint(layer), g).rgb;
        float3 d = detail.sample(s, uv, uint(layer), g).xyz;
        float2 t = d.xy * 2.0 - 1.0;
        float wk = h.w[k] * exp2(6.0 * d.z);
        c += wk * col;
        // From the corner's turned frame back to the plane's axes.
        n += wk * float2(turn.x * t.x + turn.y * t.y, -turn.y * t.x + turn.x * t.y);
        height += wk * d.z;
        wsum += wk;
    }
    KitTexel o;
    o.albedo = c / max(wsum, 1e-6);
    o.slope = n / max(wsum, 1e-6);
    o.height = height / max(wsum, 1e-6);
    return o;
}

// Each layer's scale to the albedo it stands for (the scans' mean linear albedos run 0.09 to
// 0.5): whitewash outside 0.45, plaster inside 0.5, concrete 0.24. (Plaster and concrete have
// the rough plaster's light and dark mixed in by tools/kit_surfaces.py.)
constant float kKitGain[6] = {1.8, 1.85, 0.95, 2.6, 1.3, 1.0};

BuildingLook kitSurface(texture2d_array<float> albedo, texture2d_array<float> detail, int layer, float3 world,
                        float3 pattern, float3 n, float3 tangent, float3 bitangent, float2 dq1, float2 dq2,
                        float3 tint) {
    float2 q = pattern.xy;
    float z = pattern.z;   // height in the model (m), 0 at the ground
    KitTexel t = kitLayer(albedo, detail, layer, q, dq1, dq2, 0u);
    t.albedo *= kKitGain[layer];
    bool wall = abs(n.z) < 0.5;
    bool outdoor = layer == kKitOutside || layer == kKitPaint;
    if (layer == kKitPlaster) {
        // Damp: brown tide-marked stains, rising from the floor and running from the ceiling.
        float damp = buildingNoise(float2(q.x / 2.3, q.y / 1.1) + world.z * 0.21 + 5.7);
        // Few and faint (Scott: the first ones looked painted on): only the noise's highest
        // tops, soft-edged, a light yellowing with a barely darker edge.
        float stain = smoothstep(0.6, 0.78, damp);
        float rim = smoothstep(0.6, 0.66, damp) - smoothstep(0.68, 0.78, damp);
        t.albedo *= mix(float3(1.0), float3(0.9, 0.85, 0.76), stain * 0.6);
        t.albedo *= 1.0 - 0.06 * rim;
        // Plaster flaked off in patches a metre or two across, more of it in some rooms than
        // others.
        float m = smoothstep(0.4, 0.62, buildingNoise(q / 1.6 + world.z * 0.37 + 3.1))
                * smoothstep(0.2, 0.5, buildingNoise(world.xy / 7.0 + 1.3));
        if (m > 0.01) {
            KitTexel p = kitLayer(albedo, detail, kKitPeeling, q, dq1, dq2, 7u);
            p.albedo *= kKitGain[kKitPeeling];
            // Height-blended: the flakes' edges follow the plaster's own relief.
            float w = saturate((m * 1.6 - 0.3) + (p.height - t.height) * 0.6);
            t.albedo = mix(t.albedo, p.albedo, w);
            t.slope = mix(t.slope, p.slope, w);
        }
    }
    if (layer == kKitPaint) {
        // A neutral texture (mid grey on average): its wear over the vertex's paint.
        t.albedo = saturate(tint * t.albedo * 2.0);
    }
    // Colour patches over metres (none repeats with the tiles): lighter and darker, warmer
    // and greyer.
    float patch = buildingNoise(world.xy / 6.5 + world.z / 9.0 + float(layer) * 4.7);
    float warm = buildingNoise(world.yx / 13.0 + 2.9);
    t.albedo *= (layer == kKitPlaster ? mix(0.95, 1.05, patch) : mix(0.86, 1.12, patch)) * mix(float3(0.97, 0.99, 1.03), float3(1.04, 1.0, 0.94), warm);
    if (wall && layer == kKitOutside) {
        // Weather heaviest low down: the moss and grime of the scan near the ground, fading
        // up the wall (unevenly) to whitewash that has kept most of its white.
        float grime = saturate(1.1 - z / 3.5 + (buildingNoise(float2(q.x / 3.0, z / 2.0) + 9.1) - 0.5) * 1.2);
        float lum = dot(t.albedo, float3(0.3, 0.59, 0.11));
        float3 clean = mix(t.albedo, lum * float3(1.04, 1.02, 0.97) * 1.35, 0.8);
        t.albedo = mix(clean, t.albedo * 0.9, grime);
    }
    if (wall && (outdoor || layer == kKitConcrete)) {
        // Rain runs down from sills and the roof in streaks.
        float streak = buildingNoise(float2(q.x / 0.3, q.y / 6.0) + 8.3);
        float runs = smoothstep(0.5, 0.8, streak) * (0.4 + 0.6 * buildingNoise(float2(q.x / 2.0, 1.7)));
        t.albedo *= 1.0 - 0.42 * runs;
        // Dirt splashed up the foot, with a ragged top.
        float top = 0.55 + 0.45 * buildingNoise(float2(q.x / 0.6, 4.2));
        float foot = 1.0 - smoothstep(0.15, 0.15 + top, z);   // from the ground floor's top
        t.albedo = mix(t.albedo, t.albedo * float3(0.5, 0.43, 0.34), foot * 0.85);
    }
    BuildingLook look;
    float2 sl = t.slope;
    look.normal = normalize(n * sqrt(saturate(1.0 - dot(sl, sl))) + tangent * sl.x + bitangent * sl.y);
    look.albedo = saturate(t.albedo);
    look.shine = layer == 4 ? 0.15 : 0.0;
    look.faceDepth = 0.0;
    look.faceWeight = 0.0;
    return look;
}

[[early_fragment_tests]]
fragment float4 buildingFragment(BuildingOut in [[stage_in]], constant Uniforms &u [[buffer(1)]],
                                 texture2d<float> skyView [[texture(0)]],
                                 texture2d<float> clouds [[texture(2)]],
                                 texture2d<float> cloudDistance [[texture(3)]],
                                 texture2d<float> cloudShadows [[texture(4)]],
                                 texture2d<float, access::read> tracedSun [[texture(5), function_constant(kRayTraced)]],
                                 texture2d<float> skyVisibility [[texture(8)]],
                                 texture2d_array<float, access::read> horizons [[texture(9)]],
                                 constant ParallaxParams &relief [[buffer(4)]],
                                 const device uchar *structures [[buffer(20)]],
                                 texture2d<half, access::read> lampLit [[texture(21), function_constant(kRayTraced)]],
                                const device LampData *lampData [[buffer(28), function_constant(kRayTraced)]],
                                const device uint *lampTiles [[buffer(29), function_constant(kRayTraced)]],
                                 texture2d_array<float> modelBase [[texture(24)]],
                                 texture2d_array<float> modelNormal [[texture(25)]],
                                 texture2d_array<float> modelMetalRough [[texture(26)]],
                                 texture2d_array<float> modelOcclusion [[texture(27)]],
                                 texture2d_array<float> modelEmissive [[texture(28)]],
                                 const device TextureSetGPU *textureSets [[buffer(16)]],
                                 constant IndoorVolumes &indoor [[buffer(17)]],
                                 texture3d<half> indoorFaces [[texture(29)]],
                                 texture3d<half> indoorUpDown [[texture(30)]],
                                 texture2d_array<float> kitAlbedo [[texture(18)]],
                                 texture2d_array<float> kitDetail [[texture(19)]]) {
    float3 n = buildingFacingNormal(in);
    // The pattern's axes on the surface, from the screen derivatives (camera-relative, so
    // they keep their precision far from the origin).
    float3 dp1 = dfdx(in.relative), dp2 = dfdy(in.relative);
    float2 duv1 = dfdx(in.pattern.xy), duv2 = dfdy(in.pattern.xy);
    float3 perp2 = cross(dp2, n), perp1 = cross(n, dp1);
    float3 tangent = perp2 * duv1.x + perp1 * duv2.x;
    float3 bitangent = perp2 * duv1.y + perp1 * duv2.y;
    float scale = rsqrt(max(max(dot(tangent, tangent), dot(bitangent, bitangent)), 1e-12));
    tangent *= scale;
    bitangent *= scale;
    float footprint = max(length(duv1), length(duv2));

    // Which building, for its eaves (the grime runs down from there).
    float eaves = 4.8;
    for (uint i = 0u; i < structureBuildingCount(structures); i++) {
        BuildingGPU g = structureBuilding(structures, i);
        if (g.c.y != 0.0) { eaves = g.b.w; break; }   // the first one with a roof
    }
    float3 l = normalize(u.sunDirection);
    // The lamps that light this pixel, and the strongest's direction for the relief's shadow.
    LampsSeen lamps = noLamps();
    if (kRayTraced) lamps = lampsSeen(u, lampLit, lampData, lampTiles, in.position.xy, in.world, n, false);
    float3 lampL = kRayTraced ? lamps.toStrongest : float3(0.0);
    bool lampRelief = kRayTraced && lamps.strongest >= 0;
    // Block walls close up: the view ray followed into the joints (the ground's
    // parallax settings: P and --parallax off switch it off too), which then shade
    // themselves from the sun, the strongest lamp and the sky.
    float3 pattern = in.pattern;
    float reliefSun = 1.0, reliefLamp = 1.0, cavity = 1.0;
    if (in.material == kBlock && relief.depthScale > 0.0) {
        // A grazing view stretches a pixel along the line of sight while it stays narrow
        // across it: judge by the geometric mean.
        float2 across = abs(duv1) + abs(duv2);
        float fade = blockReliefFade(sqrt(across.x * across.y));
        if (fade > 0.0) {
            float3 v = normalize(in.relative);
            float2 dir = float2(dot(v, tangent), dot(v, bitangent)) / max(-dot(v, n), 0.05);
            float reach = length(dir);
            if (reach > kBlockReach) dir *= kBlockReach / reach;
            // Interleaved gradient noise, stepped by the frame, as the ground's search has it.
            float2 jq = in.position.xy + 5.588238 * fmod(u.frame.z, 64.0);
            float jitter = fract(52.9829189 * fract(0.06711056 * jq.x + 0.00583715 * jq.y));
            float sunk;
            float2 shift = blockParallax(pattern.xy, dir, jitter, sunk);
            if (sunk > 0.0) {
                float ln = dot(l, n);
                if (ln > 0.0 && relief.shadow > 0.0) {
                    float2 sunDir = float2(dot(l, tangent), dot(l, bitangent)) / max(ln, 0.05);
                    float sunReach = length(sunDir);
                    if (sunReach > kBlockReach) sunDir *= kBlockReach / sunReach;
                    reliefSun = mix(1.0, blockSun(pattern.xy + shift, sunk, sunDir), relief.shadow * fade);
                }
                float lampLn = dot(lampL, n);
                if (lampRelief && lampLn > 0.0 && relief.shadow > 0.0) {
                    float2 lampDir = float2(dot(lampL, tangent), dot(lampL, bitangent)) / max(lampLn, 0.05);
                    float lampRun = length(lampDir);
                    if (lampRun > kBlockReach) lampDir *= kBlockReach / lampRun;
                    reliefLamp = mix(1.0, blockSun(pattern.xy + shift, sunk, lampDir), relief.shadow * fade);
                }
                // Little sky reaches down into a joint.
                cavity = 1.0 - 0.5 * fade * saturate((sunk - 0.002) / 0.01);
                pattern.xy += shift * fade;
            }
        }
    }
    BuildingLook look = in.material == kSurface
        ? kitSurface(kitAlbedo, kitDetail, clamp(in.textureSet, 0, 5), in.world, pattern, n, tangent, bitangent,
                     duv1, duv2, in.tint)
        : buildingLook(in.material, pattern, n, tangent, bitangent, footprint, eaves, n.z < -0.2, in.tint);
    // Textured models: their own maps. The diffuse is the base colour less the metal's.
    bool textured = in.material == kTextured;
    float2 duvTex1 = dfdx(in.uv0), duvTex2 = dfdy(in.uv0);
    TexturedSurface tex = { float3(0.0), n, 0.0, 1.0, 1.0, float3(0.0) };
    if (textured) {
        float2 uv = in.uv0;
        // A set with relief, close up: the view ray into it (the ground's parallax settings,
        // so P and --parallax off switch it off too).
        TextureSetGPU set = textureSets[max(in.textureSet, 0)];
        if (set.relief.x > 0.0 && set.layers.z >= 0 && relief.depthScale > 0.0) {
            float fade = modelReliefFade(sqrt(length(dp1) * length(dp2)));
            if (fade > 0.0) {
                float det = dot(n, cross(dp1, dp2));
                if (abs(det) > 1e-14) {
                    float3 perp2 = cross(dp2, n), perp1 = cross(n, dp1);
                    float3 gu = (perp2 * duvTex1.x + perp1 * duvTex2.x) / det;
                    float3 gv = (perp2 * duvTex1.y + perp1 * duvTex2.y) / det;
                    float2 jq = in.position.xy + 5.588238 * fmod(u.frame.z, 64.0);
                    float jitter = fract(52.9829189 * fract(0.06711056 * jq.x + 0.00583715 * jq.y));
                    ModelRelief mr = modelRelief(modelMetalRough, uint(set.layers.z), uv, gradient2d(duvTex1, duvTex2),
                                                 set.relief.x * relief.depthScale, n, gu, gv, normalize(-in.relative), l,
                                                 lampL, lampRelief, clamp(relief.steps, 8.0, 16.0), jitter, fade, relief.shadow);
                    uv = mr.uv;
                    reliefSun *= mr.sun;
                    reliefLamp *= mr.lamp;
                    cavity *= mr.cavity;
                }
            }
        }
        tex = texturedSurface(in, uv, n, dp1, dp2, duvTex1, duvTex2, textureSets, modelBase, modelNormal, modelMetalRough, modelOcclusion,
                              modelEmissive);
        look.albedo = tex.base * (1.0 - tex.metallic);
        look.normal = tex.normal;
        look.shine = 0.0;
    }
    float3 nm = look.normal;
    // The block face's grains shade its pores from a low sun, and the sky reaches less of them.
    if (look.faceWeight > 0.0 && relief.depthScale > 0.0) {
        float ln = dot(l, n);
        if (ln > 0.0 && relief.shadow > 0.0) {
            float2 sunDir = float2(dot(l, tangent), dot(l, bitangent)) / max(ln, 0.05);
            float sunReach = length(sunDir);
            if (sunReach > kBlockReach) sunDir *= kBlockReach / sunReach;
            reliefSun *= mix(1.0, blockFaceSun(pattern.xy, look.faceDepth, sunDir), relief.shadow * look.faceWeight);
        }
        float lampLn = dot(lampL, n);
        if (lampRelief && lampLn > 0.0 && relief.shadow > 0.0) {
            float2 lampDir = float2(dot(lampL, tangent), dot(lampL, bitangent)) / max(lampLn, 0.05);
            float lampRun = length(lampDir);
            if (lampRun > kBlockReach) lampDir *= kBlockReach / lampRun;
            reliefLamp *= mix(1.0, blockFaceSun(pattern.xy, look.faceDepth, lampDir), relief.shadow * look.faceWeight);
        }
        cavity *= 1.0 - 0.4 * look.faceWeight * saturate(look.faceDepth / kBlockFace);
    }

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
    sunVisibility *= cloudSun * reliefSun;
    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    float sky = saturate(skyVisibility.sample(linear, in.world.xy / u.cloudLayer.w, level(0)).r);
    // Indoors (a step off the surface along its facing normal is under the roof): only what
    // the door lets in. Outdoors, darker into the corner with the ground.
    float occlusion = buildingShelter(structures, in.world + n * 0.2);
    // Inside a building with an inside: what its windows and doors let in, and its own lamps'
    // light (IndoorLight).
    IndoorSample inside = indoorLight(indoor, indoorFaces, indoorUpDown, in.world, n);
    occlusion *= inside.sky;
    occlusion *= mix(0.55, 1.0, smoothstep(0.0, 1.2, in.pattern.z));
    occlusion *= cavity;
    if (textured) occlusion *= tex.occlusion;
    // The walker's body darkens the floors and walls beside it (not itself).
    if (in.walker == 0) occlusion *= walkerSkyOcclusion(u, in.world, n);
    float3 color = litSurface(u, look.albedo, nm, nDotL, sunVisibility, sky, occlusion, cloudSun);
    if (kRayTraced) color += lampAlbedo(u, look.albedo) * lampsOn(u, lamps, in.world, nm, n, false, reliefLamp) * cavity;
    color += look.albedo * inside.lamp * cavity;
    // A lit lamp's glass: brightest looking into it, the reflector's glow at an angle.
    // Its lamp is the nearest one: each lamp glows in its own colour.
    if (in.material == kLamp && inside.glow.w > 0.0) {
        // A building's own bulb.
        float3 v = normalize(-in.relative);
        color += inside.glow.rgb * (0.35 + 0.65 * saturate(dot(n, v)));
    } else if (kRayTraced && in.material == kLamp && lamps.count > 0) {
        float3 v = normalize(-in.relative);
        float3 world = in.relative + u.cameraPosition;
        uint nearest = lamps.tile[1];
        float best = 1e30;
        for (uint k = 0; k < lamps.count; k++) {
            uint i = lamps.tile[1 + k];
            float3 d = lamps.lamps[i].position.xyz - world;
            float d2 = dot(d, d);
            if (d2 < best) { best = d2; nearest = i; }
        }
        color += lamps.lamps[nearest].colour.rgb * u.lampGlass.x * (0.35 + 0.65 * saturate(dot(n, v)));
    }
    // The walker's LEDs, always lit (their colour times their radiance is the tint), and its
    // lenses while the headlamps are on, brightest looking into them.
    if (in.material == kWalkerLens) {
        float3 v = normalize(-in.relative);
        color += in.tint * (0.15 + 0.85 * pow(saturate(dot(n, v)), 2.0));
    }
    if (in.material == kWalkerLight) {
        float3 v = normalize(-in.relative);
        color += in.tint * (0.4 + 0.6 * saturate(dot(n, v)));
    }
    if (textured) {
        float3 v = normalize(-in.relative);
        color += texturedSpecular(u, skyView, tex, v, l, sunVisibility, sky * occlusion);
        color += tex.emissive * kTexturedEmission;
    }
    if (look.shine > 0.0) {
        float3 v = normalize(-in.relative);
        float3 hv = normalize(l + v);
        float fresnel = 0.3 + 0.7 * pow(1.0 - saturate(dot(nm, v)), 5.0);
        color += u.sunRadiance * (look.shine * fresnel * sunVisibility * pow(saturate(dot(nm, hv)), 48.0) * 6.0 * nDotL);
    }
    return finishSurface(u, skyView, clouds, cloudDistance, color, in.world, in.position.xy);
}

// ---- The walker's body (WalkerBodyRenderer) ----
// A small mesh in the body's own frame (x right, y forward, z up; feet at the origin), moved
// each frame by matrices to camera-relative space: this frame's, and last frame's to last
// frame's camera, for its own motion vectors (it moves with the camera, so the camera's
// motion alone would smear it). Shaded as a building (kWalker), its shadows traced
// against its own triangles (walkerVisibility, WalkerShadowCaster).
constant int kWalkerParts = 64;
struct WalkerDraw {
    float4x4 now[kWalkerParts];     // each part, modelled → camera-relative, this frame
    float4x4 before[kWalkerParts];  // each part, modelled → last frame's camera-relative, last frame
    float4 info;                    // opacity (1 solid, dithered out below), 1 if last frame's pose is known,
                                    // the LEDs' radiance, the lenses' radiance (the headlamps lit; 0 off)
};

struct WalkerPrepassOut {
    float4 position [[position]];
    float3 world;
    float3 relative;
    float3 normal;
    float4 now;
    float4 before;
};

vertex WalkerPrepassOut walkerPrepassVertex(uint vid [[vertex_id]],
                                            constant Uniforms &u [[buffer(1)]],
                                            const device BuildingVertex *vertices [[buffer(2)]],
                                            constant WalkerDraw &w [[buffer(15)]]) {
    BuildingVertex v = vertices[vid];
    int k = clamp(int(v.pattern.w), 0, kWalkerParts - 1);
    float4 local = float4(v.position.xyz, 1.0);
    float3 relative = (w.now[k] * local).xyz;
    WalkerPrepassOut o;
    o.position = u.viewProjection * float4(relative, 1.0);
    o.world = relative + u.cameraPosition;
    o.relative = relative;
    o.normal = (w.now[k] * float4(v.normal.xyz, 0.0)).xyz;
    o.now = o.position;
    o.before = w.info.y > 0.5 ? u.previousViewProjection * float4((w.before[k] * local).xyz, 1.0) : float4(0.0);
    return o;
}

vertex BuildingOut walkerShadeVertex(uint vid [[vertex_id]],
                                     constant Uniforms &u [[buffer(1)]],
                                     const device BuildingVertex *vertices [[buffer(2)]],
                                     constant WalkerDraw &w [[buffer(15)]]) {
    BuildingVertex v = vertices[vid];
    int k = clamp(int(v.pattern.w), 0, kWalkerParts - 1);
    float3 relative = (w.now[k] * float4(v.position.xyz, 1.0)).xyz;
    BuildingOut o;
    o.position = u.viewProjection * float4(relative, 1.0);
    o.world = relative + u.cameraPosition;
    o.relative = relative;
    o.normal = (w.now[k] * float4(v.normal.xyz, 0.0)).xyz;
    o.pattern = v.pattern.xyz;
    o.material = int(v.position.w);
    o.uv0 = v.surface.xy;
    o.textureSet = int(v.surface.z);
    uint c = uint(v.normal.w);
    o.tint = float3(float((c >> 16) & 255u), float((c >> 8) & 255u), float(c & 255u)) * (1.0 / 255.0);
    // The LEDs in their own colour at their radiance (WalkerBodyRenderer.ledRadiance).
    o.walker = 1;
    if (o.material == kWalkerLight) o.tint *= w.info.z;
    // The lenses: the headlamps' white LED light at its radiance while they are lit (Headlamps).
    if (o.material == kWalkerLens) o.tint = float3(1.414, 0.924, 0.533) * w.info.w;   // LampType.led.colour
    return o;
}

uint4 walkerSurfaceTexel(WalkerPrepassOut in) {
    float3 n = normalize(in.normal);
    if (dot(n, -in.relative) < 0.0) n = -n;
    float3 p = in.world;
    return uint4(as_type<uint>(p.x), as_type<uint>(p.y), as_type<uint>(p.z),
                 pack_float_to_snorm2x16(octEncode(n)) & ~(kTreeSurface | kImpostorSurface));
}

void walkerWriteMotion(constant Uniforms &u, WalkerPrepassOut in, texture2d<float, access::write> motion) {
    float2 m = in.before.w > 1e-3 ? clipToUV(in.before) - unjitteredUV(u, in.now) : float2(0.0);
    motion.write(float4(m.x, motionWithParity(m.y, uint(u.frame.z) & 1u), 0.0, 0.0), uint2(in.position.xy));
}

// Dithered out (the camera close to the body): a fixed screen pattern against the opacity.
bool walkerHidden(constant WalkerDraw &w, float2 pixel) {
    float d = fract(52.9829189 * fract(dot(floor(pixel), float2(0.06711056, 0.00583715))));
    return d >= w.info.x;
}

// Solid: the surface for the sun rays and the body's own motion, written by the fragments
// left in view (early depth test; the body is drawn last in the prepass but for the sea).
[[early_fragment_tests]]
fragment uint4 walkerSurfaceMotion(WalkerPrepassOut in [[stage_in]], constant Uniforms &u [[buffer(1)]],
                                   texture2d<float, access::write> motion [[texture(10)]]) {
    walkerWriteMotion(u, in, motion);
    return walkerSurfaceTexel(in);
}

[[early_fragment_tests]]
fragment void walkerMotion(WalkerPrepassOut in [[stage_in]], constant Uniforms &u [[buffer(1)]],
                           texture2d<float, access::write> motion [[texture(10)]]) {
    walkerWriteMotion(u, in, motion);
}

// Fading: dithered, no motion of its own (the camera's stands in).
fragment uint4 walkerSurfaceFade(WalkerPrepassOut in [[stage_in]], constant WalkerDraw &w [[buffer(15)]]) {
    if (walkerHidden(w, in.position.xy)) discard_fragment();
    return walkerSurfaceTexel(in);
}

fragment void walkerFade(WalkerPrepassOut in [[stage_in]], constant WalkerDraw &w [[buffer(15)]]) {
    if (walkerHidden(w, in.position.xy)) discard_fragment();
}
"""
