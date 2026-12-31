import IslandCore
import Flora

/// Metal source for the first terrain pass, compiled at runtime so `swift build` needs no
/// Xcode-only Metal toolchain step. Moves to .metal files once the app has an Xcode target.
let terrainShaderSource = """
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

""" + Look.metalPrelude + """
// True: sun shadows from rays traced against the terrain mesh. False: from the baked
// horizon map, for GPUs that can't trace rays from a fragment shader.
constant bool kRayTraced [[function_constant(0)]];
// True: the native trees cast shadows through their cascaded shadow maps (FloraRenderer).
constant bool kTreeShadows [[function_constant(1)]];
// True: buildings stand on the island (BuildingRenderer) and the sun rays trace them too.
constant bool kBuildingShadows [[function_constant(2)]];

// The streamed heightfield (TerrainStreamer) and the CDLOD layout (TerrainQuadtree).
struct TerrainParams {
    float cellMetres;       // level-0 sample spacing
    float heightOffset;     // height = offset + scale × sample
    float heightScale;
    float domainSize;       // metres across
    int levels;             // data mip levels
    int tileSize;
    int lodCount;
    int detailLods;         // CDLOD levels finer than data level 0 (TerrainDetail)
    int4 levelSize[2];      // samples per side, per data level
    int4 levelTiles[2];     // tiles per side, per data level
    int4 pageOffset[2];     // first page-table entry, per data level
    float4 morphStart[4];   // per LOD: distance where vertices start morphing to the next LOD
    float4 morphEnd[4];
};

struct TerrainNode {
    float2 origin;          // metres
    int lod;
    int quads;              // quads per side in this draw's grid
};

int at(constant int4 *a, int i) { return a[i >> 2][i & 3]; }
float at(constant float4 *a, int i) { return a[i >> 2][i & 3]; }

// A level-`level` sample, falling back to coarser levels while its tile isn't resident.
float rawHeight(constant TerrainParams &t, const device int *pages,
                texture2d_array<ushort, access::read> tiles, int level, int2 s) {
    for (int m = level; m < t.levels; m++) {
        int size = at(t.levelSize, m);
        int2 c = clamp(s, int2(0), int2(size - 1));
        int2 tile = c / t.tileSize;
        int page = pages[at(t.pageOffset, m) + tile.y * at(t.levelTiles, m) + tile.x];
        if (page >= 0) return float(tiles.read(uint2(c - tile * t.tileSize), uint(page)).r);
        s = c / 2;
    }
    return 0.0;
}

// Height in metres at a world position from data level `level`, bilinear between samples
// (sample k sits at the centre of cell k).
float levelHeight(constant TerrainParams &t, const device int *pages,
                  texture2d_array<ushort, access::read> tiles, int level, float2 xy) {
    float2 s = xy / (t.cellMetres * float(1 << level)) - 0.5;
    float2 s0 = floor(s);
    float2 f = s - s0;
    int2 i = int2(s0);
    float h00 = rawHeight(t, pages, tiles, level, i);
    float h10 = rawHeight(t, pages, tiles, level, i + int2(1, 0));
    float h01 = rawHeight(t, pages, tiles, level, i + int2(0, 1));
    float h11 = rawHeight(t, pages, tiles, level, i + int2(1, 1));
    return t.heightOffset + t.heightScale * mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

// The surface a LOD-`lod` vertex sits on: its own data level, blended into the next one
// as it morphs, so a fully morphed vertex matches the coarser neighbouring node exactly.
float terrainHeight(constant TerrainParams &t, const device int *pages,
                    texture2d_array<ushort, access::read> tiles, int lod, float morph, float2 xy) {
    int m = min(lod, t.levels - 1);
    float h = levelHeight(t, pages, tiles, m, xy);
    if (morph > 0.0 && m + 1 < t.levels) h = mix(h, levelHeight(t, pages, tiles, m + 1, xy), morph);
    return h;
}
""" + structureShaderSource + detailShaderSource + """
struct Uniforms {
    float4x4 viewProjection;
    float4x4 inverseViewProjection; // clip space → camera-relative world directions
    float3 cameraPosition;  // metres, world space
    float seaLevel;
    float3 sunDirection;    // towards the sun
    float maxHeight;
    float3 sunRadiance;     // SunLight.sun
    float exposure;
    float4 skySH[9];        // SunLight.skySH: sky irradiance for any normal (rgb)
    float4 cloudLayer;      // cloud base, inversion (m above sea), clock (s), domain size (m)
    float4 cloudWind;       // trade wind velocity xy (m/s), orographic coverage gain, the sky's hour angle (rad)
    float4x4 previousViewProjection; // last frame's, without its jitter (reprojection, motion)
    float4 previousCamera;  // last frame's camera position (xyz)
    float4 frame;           // render target width, height (px), frame number, history valid (0/1)
    float4 jitter;          // this frame's sub-pixel jitter (px, y down) in viewProjection; render scale; 1 with temporal history
    float4 lampLight;       // how many lamps are in the lamp buffer (w; 0 by day)
    float4 lampGlass;       // lit glass's radiance (x), a floodlight's intensity (y), 1 for monochromatic light (w)
    float4 walkerSpheres[3];  // the walker's body as spheres hiding the sky: centre (xyz), radius (w; 0 without one)
    float4 cirrus;          // the cirrus sheet: upper wind xy (m/s), coverage (0 off), clock (s)
};

// How much of the sky the walker's body leaves a point facing n: the analytic occlusion of
// each sphere standing in for it (its solid angle projected on n), so the ground under and
// beside the body darkens the way a contact shadow does, fading over a metre or so.
float walkerSkyOcclusion(constant Uniforms &u, float3 p, float3 n) {
    float visible = 1.0;
    for (int k = 0; k < 3; k++) {
        float4 s = u.walkerSpheres[k];
        if (s.w <= 0.0) continue;
        float3 d = s.xyz - p;
        float l2 = dot(d, d);
        if (l2 > 16.0 * s.w * s.w) continue;
        float l = sqrt(l2);
        visible *= 1.0 - saturate(saturate(dot(n, d) / l) * s.w * s.w / l2);
    }
    return visible;
}

// One lamp as the GPU sees it (Floodlights.GPULamp): every lamp whose light reaches the view
// is in one buffer, nearest the eye first.
struct LampData {
    float4 position;    // world position (m), cos of the inner cone
    float4 direction;   // aim (unit), cos of the outer cone
    float4 colour;      // colour at its output (luminance, rgb), intensity (w: irradiance at 1 m on axis)
    float4 extra;       // how far (m) its shadow rays stop short of it (x: its own housing), its reach (y),
                        // z: 1 for a building's bulb + 2 if it moved this frame + 4 for a headlamp,
                        // w: its reach grid (lampReaches)
};

// The light grid: the lamps reaching each kLampTile × kLampTile pixel tile of the view, as a
// count and up to kTileLamps indices into the lamp buffer (lampTiles fills it). The first word
// holds the count (lampTileCount) under a hash of the list.
constant uint kLampTile = \(Floodlights.tilePixels);
constant uint kTileLamps = \(Floodlights.tileLamps);   // one less than a power of two
constant uint kLampWords = \(Floodlights.maxVisibleLamps / 32);   // a bit per lamp in the buffer

uint lampTileCount(const device uint *tile) { return tile[0] & kTileLamps; }

// One of the walker's eyes (extra.z has 4 only for them).
bool lampIsHeadlamp(LampData L) { return L.extra.z > 3.5; }
// One of the floodlight that has shadow maps (FloodlightShadows).
bool lampIsMapped(LampData L) { return L.extra.w < -0.5; }

uint lampTileIndex(constant Uniforms &u, float2 pixel) {
    uint across = (uint(u.frame.x) + kLampTile - 1) / kLampTile;
    return (uint(pixel.y) / kLampTile) * across + uint(pixel.x) / kLampTile;
}

// Where a clip-space position from viewProjection falls on screen without this frame's
// jitter (UV, y down): with previousViewProjection's UV, a pixel's motion for upscaling.
float2 unjitteredUV(constant Uniforms &u, float4 clip) {
    float2 ndc = clip.xy / clip.w;
    return float2(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y) + u.jitter.xy / u.frame.xy;
}

// Sky radiance along a direction, from the sky-view LUT (Atmosphere.skyView).
float3 skyRadiance(texture2d<float> skyView, float3 dir) {
    constexpr sampler s(filter::linear, s_address::repeat, t_address::clamp_to_edge);
    float azimuth = atan2(dir.y, dir.x);
    float elevation = asin(clamp(dir.z, -1.0, 1.0));
    float w = sign(elevation) * sqrt(abs(elevation) / M_PI_2_F);
    return skyView.sample(s, float2(azimuth / (2.0 * M_PI_F), 0.5 + 0.5 * w)).rgb;
}

// Haze and reflections look along a direction lifted to the horizon at least: the sky
// below it is never seen through air in the renderer.
float3 skyAbove(texture2d<float> skyView, float3 dir) {
    return skyRadiance(skyView, normalize(float3(dir.xy, max(dir.z, 0.002 * length(dir.xy)))));
}

float3 skyIrradiance(constant Uniforms &u, float3 n) {
    float3 e = u.skySH[0].rgb * 0.282095
        + u.skySH[1].rgb * (0.488603 * n.y) + u.skySH[2].rgb * (0.488603 * n.z) + u.skySH[3].rgb * (0.488603 * n.x)
        + u.skySH[4].rgb * (1.092548 * n.x * n.y) + u.skySH[5].rgb * (1.092548 * n.y * n.z)
        + u.skySH[6].rgb * (0.315392 * (3.0 * n.z * n.z - 1.0))
        + u.skySH[7].rgb * (1.092548 * n.x * n.z) + u.skySH[8].rgb * (0.546274 * (n.x * n.x - n.y * n.y));
    return max(e, 0.0);
}
""" + cloudShaderSource + cirrusShaderSource + """
struct VOut {
    // Invariant: the depth prepass and the shading pass must produce identical depths.
    float4 position [[position, invariant]];
    float3 world;
    // xy from a whole 4 km tile near the camera: small, so interpolated in full precision (world
    // xy tens of kilometres out steps by millimetres from pixel to pixel). Wrapped every 4 km,
    // it is the world's xy wrapped the same way.
    float2 local;
    float3 normal;
    float2 light;
    // Horizon elevation (radians) in 16 azimuth sectors, for the baked shadow path.
    float4 horizon0;
    float4 horizon1;
    float4 horizon2;
    float4 horizon3;
    // How convex the ground is over ~20 m (the baked heights' Laplacian × 20 m, so about the
    // change of slope across it): > 0 on ribs and crests, < 0 in gullies and flutes.
    float ridge;
    // Bare rock and crest band (vertexRock): the ground textures, far albedo, pali mat, forest
    // shading and far grass read them.
    float2 rock;
};

// A node as the terrain draws it: TerrainNode plus the slot of the vertex pool its baked
// vertices sit in (TerrainRenderer.DrawNode).
struct TerrainDrawNode {
    float2 origin;          // metres
    int lod;
    int quads;              // quads per side in this draw's grid
    int slot;
    int pad;
};

// Vertices per pool slot: a full node's (quads + 1)² grid (a half node uses the start of one).
constant uint kBakeSlot = \(TerrainRenderer.vertexSlot);

// One vertex of a node, baked by terrainBake when the node is first drawn and again when
// the data under it changes: everything about it that doesn't depend on the camera, at
// both ends of its morph. At morph 0 the vertex sits on its own grid point on its own LOD's
// surface; fully morphed it sits on the next LOD's grid (odd rows and columns collapsed onto
// even ones) on the next LOD's surface, where it meets the coarser neighbouring node.
struct BakedVertex {
    float h0;               // height at morph 0
    float h1;               // height fully morphed
    float2 slope0;          // central differences one grid step apart, at morph 0
    float2 slope1;          // and fully morphed
    half4 shade;            // ridge at morph 0 and fully morphed, then sky visibility at each
    half4 rock;             // bare rock (vertexRock) at morph 0 and fully morphed, then the crest band
};

// How convex the ground is over ~20 m (the baked heights' Laplacian × 20 m, so about the
// change of slope across it): > 0 on ribs and crests, < 0 in gullies and flutes.
float terrainRidge(constant TerrainParams &t, const device int *pages,
                   texture2d_array<ushort, access::read> tiles, float2 xy) {
    const float r = 20.0;
    float c = levelHeight(t, pages, tiles, 0, xy);
    float around = levelHeight(t, pages, tiles, 0, xy + float2(r, 0.0)) + levelHeight(t, pages, tiles, 0, xy - float2(r, 0.0))
                 + levelHeight(t, pages, tiles, 0, xy + float2(0.0, r)) + levelHeight(t, pages, tiles, 0, xy - float2(0.0, r));
    return -(around - 4.0 * c) / r;
}

// Bare rock (RockCover) at a vertex `spacing` metres from its neighbours, for the pixels
// between them: as everything near the camera reads it (baseRock) where the vertices are no
// further apart than the 10 m samples; further out, slope over the vertices' spacing and
// crests over at least that, on the data level that holds it, so a crest between two of them
// shows in both rather than in whichever lands on it, at the share of the ground its rock
// band (~kCrestRadius) takes up.
float2 vertexRock(constant TerrainParams &t, const device int *pages, texture2d_array<ushort, access::read> tiles,
                  texture2d<float> rockMap, float2 xy, float spacing) {
    if (spacing <= 1.01 * t.cellMetres) return groundRock(t, pages, tiles, rockMap, baseSurface(t, pages, tiles, xy), xy);
    float2 maps = rockMaps(t, rockMap, xy);
    float p = maps.x;
    int m = clamp(int(round(log2(spacing / t.cellMetres))), 0, t.levels - 1);
    float e = levelHeight(t, pages, tiles, m, xy + float2(spacing, 0.0)), w = levelHeight(t, pages, tiles, m, xy - float2(spacing, 0.0));
    float n = levelHeight(t, pages, tiles, m, xy + float2(0.0, spacing)), s = levelHeight(t, pages, tiles, m, xy - float2(0.0, spacing));
    float slope = length(float2(e - w, n - s)) / (2.0 * spacing);
    float r = max(kCrestRadius, spacing);
    int k = clamp(int(floor(log2(r / (4.0 * t.cellMetres)))), 0, t.levels - 1);
    float faces = rockCover(p, slope, 0.0), crest = crestKnife(t, pages, tiles, k, xy, r);
    float share = min(1.0, kCrestRadius / r);
    float exposed = crestBand(0.0, maps.y);
    return float2(faces + (rockCover(p, slope, crest) - faces) * share, exposed + (crestBand(crest, maps.y) - exposed) * share);
}

// Height and slope (central differences one grid step apart) of the surface a LOD-`lod`
// vertex sits on at a morph of 0 or 1.
float3 surfaceSlope(constant TerrainParams &t, constant DetailParams &d, texture2d_array<float, access::read> detail,
                    const device int *pages, texture2d_array<ushort, access::read> tiles, int lod, float morph,
                    float2 xy, float spacing) {
    float h = surfaceHeight(t, d, detail, pages, tiles, lod, morph, xy);
    float hx = surfaceHeight(t, d, detail, pages, tiles, lod, morph, xy + float2(spacing, 0.0))
             - surfaceHeight(t, d, detail, pages, tiles, lod, morph, xy - float2(spacing, 0.0));
    float hy = surfaceHeight(t, d, detail, pages, tiles, lod, morph, xy + float2(0.0, spacing))
             - surfaceHeight(t, d, detail, pages, tiles, lod, morph, xy - float2(0.0, spacing));
    return float3(h, hx, hy);
}

// Bakes the vertices of the nodes listed in `nodes` into their pool slots: one thread per
// vertex, one grid layer (z) per node.
kernel void terrainBake(uint3 gid [[thread_position_in_grid]],
                        constant TerrainParams &t [[buffer(0)]],
                        constant DetailParams &d [[buffer(1)]],
                        const device int *pages [[buffer(2)]],
                        const device TerrainDrawNode *nodes [[buffer(3)]],
                        device BakedVertex *pool [[buffer(4)]],
                        texture2d_array<ushort, access::read> tiles [[texture(0)]],
                        texture2d<float> skyVisibility [[texture(1)]],
                        texture2d_array<float, access::read> detail [[texture(2)]],
                        texture2d<float> rockMap [[texture(3)]]) {
    TerrainDrawNode node = nodes[gid.z];
    uint row = uint(node.quads + 1);
    if (gid.x >= row || gid.y >= row) return;
    float2 g = float2(gid.xy);
    float spacing = ldexp(t.cellMetres, node.lod - t.detailLods);
    float2 xy = node.origin + g * spacing;
    float3 s0 = surfaceSlope(t, d, detail, pages, tiles, node.lod, 0.0, xy, spacing);
    // Where terrainVertex slides the vertex to when fully morphed.
    float2 xy1 = xy - fmod(g, 2.0) * spacing;
    float3 s1 = surfaceSlope(t, d, detail, pages, tiles, node.lod, 1.0, xy1, spacing);
    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    BakedVertex v;
    v.h0 = s0.x;
    v.h1 = s1.x;
    v.slope0 = s0.yz;
    v.slope1 = s1.yz;
    v.shade = half4(terrainRidge(t, pages, tiles, xy), terrainRidge(t, pages, tiles, xy1),
                    skyVisibility.sample(linear, xy / t.domainSize, level(0)).r,
                    skyVisibility.sample(linear, xy1 / t.domainSize, level(0)).r);
    // Fully morphed, the vertex is the next LOD's, twice as far from its neighbours.
    float2 rock0 = vertexRock(t, pages, tiles, rockMap, xy, spacing), rock1 = vertexRock(t, pages, tiles, rockMap, xy1, 2.0 * spacing);
    v.rock = half4(rock0.x, rock1.x, rock0.y, rock1.y);
    pool[uint(node.slot) * kBakeSlot + gid.y * row + gid.x] = v;
}

// One vertex of a CDLOD node's grid. Vertices near the far edge of their LOD ring slide
// onto the next LOD's grid (odd rows and columns collapse onto even ones), and the height
// blends to the next LOD's surface with them. The static part comes from the node's baked
// vertices (terrainBake); only the morph, which follows the camera, is worked out here.
// The depth prepass and the shading pass both draw with this function, so their depths
// agree.
vertex VOut terrainVertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                          constant Uniforms &u [[buffer(1)]],
                          constant TerrainParams &t [[buffer(3)]],
                          const device TerrainDrawNode *nodes [[buffer(4)]],
                          const device BakedVertex *pool [[buffer(8)]],
                          texture2d_array<float, access::read> horizons [[texture(2)]]) {
    TerrainDrawNode node = nodes[iid];
    uint row = uint(node.quads + 1);
    float2 g = float2(float(vid % row), float(vid / row));
    float spacing = ldexp(t.cellMetres, node.lod - t.detailLods);
    float2 xy = node.origin + g * spacing;
    BakedVertex v = pool[uint(node.slot) * kBakeSlot + vid];
    float ms = at(t.morphStart, node.lod), me = at(t.morphEnd, node.lod);
    float morph = saturate((distance(float3(xy, v.h0), u.cameraPosition) - ms) / max(me - ms, 1.0));
    xy -= fmod(g, 2.0) * spacing * morph;
    // Weighted so each end gives its baked value exactly (a fully morphed vertex must meet
    // the coarser neighbour's), the blend between straight in between.
    float keep = 1.0 - morph;
    float h = v.h0 * keep + v.h1 * morph;
    float2 slope = v.slope0 * keep + v.slope1 * morph;
    float4 shade = float4(v.shade);

    VOut o;
    float3 world = float3(xy, h);
    // Camera-relative: subtract before projecting so precision stays high near the viewer.
    o.position = u.viewProjection * float4(world - u.cameraPosition, 1.0);
    o.world = world;
    o.local = xy - floor(u.cameraPosition.xy / 4096.0) * 4096.0;
    o.normal = normalize(float3(-slope, 2.0 * spacing));
    o.light = float2(shade.z * keep + shade.w * morph, 1.0);
    // The horizon map's nearest cell: horizon angles don't interpolate across a ridge. Only
    // the baked shadow path reads them; with ray tracing the sun rays decide instead.
    if (!kRayTraced) {
        int side = int(horizons.get_width());
        uint2 cell = uint2(clamp(int2(xy / t.domainSize * float(side)), int2(0), int2(side - 1)));
        o.horizon0 = horizons.read(cell, 0) * M_PI_2_F;
        o.horizon1 = horizons.read(cell, 1) * M_PI_2_F;
        o.horizon2 = horizons.read(cell, 2) * M_PI_2_F;
        o.horizon3 = horizons.read(cell, 3) * M_PI_2_F;
    } else {
        o.horizon0 = o.horizon1 = o.horizon2 = o.horizon3 = float4(0.0);
    }
    o.ridge = shade.x * keep + shade.y * morph;
    o.rock = float2(v.rock.xz) * keep + float2(v.rock.yw) * morph;
    return o;
}

// Tree shadows fade out over the last stretch of their range while the canopy stand-in
// fades in, so neither pops at the edge.
constant float kTreeShadowFade = 40.0;

// The sun's disc is 0.53° across; shadows are softened over about a degree, like the
// CPU bake, which also hides the mesh's facets in shadow edges.
constant float kSunConeRadius = 0.01;

// The widest penumbra the traced sun draws (radians off the sun's centre), and as far as the
// horizon map leaves the answer to rays (sunWithoutRays).
constant float kSunConeWidest = 0.05;

// The penumbra's tails: over 1 − kSunLitTail of the disc in sight counts as all of it and
// under kSunDarkTail as none (remapped continuously between), so its edge probes stand where
// the disc above a line is those shares of it: kSunLitEdge of the cone under the sun's centre
// and kSunDarkEdge over it. Most points the wide penumbra reaches are on its lit side, which
// the wider lit tail settles in one ray. (A wider dark tail costs more than it saves: its
// exact zeros stop the buildings' shadows being shared over blocks.)
constant float kSunLitTail = 0.1;
constant float kSunLitEdge = 0.70;
constant float kSunDarkTail = 0.04;
constant float kSunDarkEdge = 0.835;

// How far along d the terrain stops a ray from `origin` (metres), or −1 if it escapes.
float terrainHit(float3 origin, float3 d, float maxHeight, primitive_acceleration_structure terrain) {
    intersector<triangle_data> isect;
    isect.accept_any_intersection(true);
    // The shadow mesh is coarser than the drawn terrain, so a valley floor can sit below
    // it. Rays only stop on faces turned towards them: from below, they pass through.
    isect.set_triangle_front_facing_winding(winding::clockwise);
    isect.set_triangle_cull_mode(triangle_cull_mode::back);
    float reach = d.z > 1e-4 ? (maxHeight + 1.0 - origin.z) / d.z : 200000.0;
    ray shadowRay(origin, d, 0.5, clamp(reach, 1.0, 200000.0));
    auto hit = isect.intersect(shadowRay, terrain);
    return hit.type == intersection_type::none ? -1.0 : hit.distance;
}

// Half-width (radians) of the penumbra an occluder draws from `distance` metres away: at
// least 0.4 of a shadow-mesh cell (`cell` metres) there. A ridge of that mesh is a row of flat
// triangles, and at low sun a much narrower penumbra draws each one's edge as a straight
// tooth, a comb along the shadow; a wider one puts more points in the penumbra, where each
// takes six rays.
float terrainPenumbra(float distance, float cell) {
    return clamp(0.4 * cell / max(distance, 1.0), kSunConeRadius, kSunConeWidest);
}

// Share of the sun the terrain leaves in sight. Terrain is a height field, so of the rays
// climbing the sky in the sun's vertical plane all below some angle meet it and all above
// escape: halving the range between them finds that horizon, and the share of the disc
// above it follows exactly. (Rays scattered over the disc give a noisy answer instead. With
// the sun on a ridge the whole scene is one wide penumbra, and the noise's pattern showed as
// diagonal stripes on everything the sun lit.)
// Most points are fully lit or fully shadowed, which rays along the penumbra's lower and
// upper edges settle first; what met the lowest ray says how wide the penumbra is.
float rayTracedSun(constant Uniforms &u, float3 p, float3 n, float3 l, float2 pixel, float maxHeight, float cell,
                   primitive_acceleration_structure terrain) {
    float3 side = normalize(cross(l, abs(l.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0)));
    float3 up = cross(side, l);
    // Leave the surface along the normal so the ray can't hit its own triangle.
    float3 origin = p + n * 1.0;
    float hit = terrainHit(origin, normalize(l - up * (kSunLitEdge * kSunConeWidest)), maxHeight, terrain);
    if (hit < 0.0) return 1.0;
    float cone = terrainPenumbra(hit, cell);
    if (terrainHit(origin, normalize(l + up * (kSunDarkEdge * cone)), maxHeight, terrain) >= 0.0) return 0.0;
    // Four rays among 16 steps across the penumbra, shifted by a fraction of a step with the
    // pixel and frame, which dithers the banding away. Without history to average the dither
    // (u.jitter.w 0) it holds still, rather than flicker.
    float noise = 52.9829189 * fract(dot(pixel, float2(0.06711056, 0.00583715)));
    float shift = fract(noise + 0.618034 * u.frame.z * u.jitter.w);
    // The horizon stands above step `below`, no higher than step `above`.
    int below = -1, above = 15;
    float width = cone;
    while (above - below > 1) {
        int step = (below + above) / 2;
        float angle = cone * ((float(step) + shift) / 8.0 - 1.0);
        hit = terrainHit(origin, normalize(l + up * angle), maxHeight, terrain);
        if (hit < 0.0) {
            above = step;
        } else {
            below = step;
            width = terrainPenumbra(hit, cell);
        }
    }
    float horizon = cone * ((0.5 * float(below + above) + shift) / 8.0 - 1.0);
    // The part of a disc above a line y radii over its centre.
    float y = clamp(horizon / width, -1.0, 1.0);
    float share = 0.5 - (asin(y) + y * sqrt(1.0 - y * y)) / M_PI_F;
    return saturate((share - kSunDarkTail) / (1.0 - kSunLitTail - kSunDarkTail));
}

// How far the sun stands above the terrain's horizon (radians), from the 16-sector
// horizon map interpolated at the sun's azimuth. `bounds` gets the margin against the
// higher and the lower of the two sectors either side: where even the higher one leaves
// the sun clear, or even the lower one hides it, the answer can't be in doubt.
float horizonMargin(float4 h0, float4 h1, float4 h2, float4 h3, float3 l, thread float2 &bounds) {
    float h[16] = {
        h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w,
        h2.x, h2.y, h2.z, h2.w, h3.x, h3.y, h3.z, h3.w };
    float azimuth = atan2(l.y, l.x);
    if (azimuth < 0.0) azimuth += 6.2831853;
    float f = azimuth / (6.2831853 / 16.0) - 0.5;
    float f0 = floor(f);
    int a = (int(f0) + 16) % 16;
    int b = (a + 1) % 16;
    float horizonAngle = mix(h[a], h[b], f - f0);
    float elevation = asin(clamp(l.z, -1.0, 1.0));
    bounds = float2(elevation - max(h[a], h[b]), elevation - min(h[a], h[b]));
    return elevation - horizonAngle;
}

// The traced sun (sunShadow): terrain visibility (r) times what the trees (g) and the
// buildings (a) let through.
float tracedSunAt(texture2d<float, access::read> traced, uint2 pixel) {
    float4 v = traced.read(pixel);
    return v.x * v.y * v.w;
}

// ---- The lamps' light in shading (FloodlightShaders: lampTiles, lampSample, lampDenoise) ----
// Every lamp reaching the view is in one buffer, and a light grid lists those reaching each
// tile of the screen. Each shading pass lights its surface with every lamp of its tile itself,
// unshadowed, with its own final normal, so parallax relief (ground textures, the paving's
// cracks, bark, block joints) shows under the lamps as it does in the sun, its self-shadow
// marched towards the strongest. The shadows come from the lamp prepass as a ratio per pixel
// (rgb): the light the buildings and the walker let through over the unshadowed light, which
// a few shadow rays per 2×2 block estimate however many lamps there are (Heitz et al. 2018,
// "Combining analytic direct illumination and stochastic shadows"), denoised over time.

// Lamp L's light on a point p before the surface's facing: its colour and intensity, the
// beam, the inverse square and the fade out past its reach; the unit direction to it and its
// distance through `toLamp` and `dist`.
float3 lampBeam(LampData L, float3 p, thread float3 &toLamp, thread float &dist) {
    float3 l = L.position.xyz - p;
    float d2 = dot(l, l);
    dist = sqrt(d2);
    toLamp = l / max(dist, 1e-4);
    // The beam, and a little spill past its edge off the reflector's rim and the glass, so
    // the ground under the pole isn't cut off black. A headlamp (the walker's
    // eyes) spills only a faint ring round its beam, nothing to the sides or behind the head.
    float c = dot(-toLamp, L.direction.xyz);
    float cone = smoothstep(L.direction.w, L.position.w, c);
    bool head = lampIsHeadlamp(L);
    cone = max(cone, head ? 0.03 * smoothstep(0.3, L.direction.w, c)
                          : 0.08 * smoothstep(-0.3, L.direction.w, c));
    float window = saturate(1.0 - pow(dist / max(L.extra.y, 1e-3), 4.0));
    // A headlamp dims what is close to it, as adaptive ones do (2 m and nearer held to about
    // what 2.8 m gets), so a wall or a stair in front of the walker isn't burnt white.
    return L.colour.rgb * (L.colour.w * cone * window * window / (head ? d2 + 4.0 : max(d2, 1.0)));
}

// How squarely a surface of normal n faces a lamp: Lambert, or wrapped like the sun's on
// leaf cards.
float lampFacing(float3 n, float3 toLamp, bool card) {
    return card ? saturate((dot(n, toLamp) + 0.6) / 1.6) : saturate(dot(n, toLamp));
}

// The geometric surface's own terminator for a lamp: relief turned towards a lamp the
// surface faces away from stays dark, faded over a few degrees so no line shows.
float lampSide(float3 nGeometric, float3 toLamp, bool card) {
    return card ? 1.0 : smoothstep(-0.1, 0.05, dot(nGeometric, toLamp));
}

// Whether lamp L's light may reach p: where a building's bulb is certainly hidden (another
// floor, a closed room) its grid's cell lacks its bit (LampVolumes: a header of four float4 per
// grid in `volumes`, the cells' bits in `cells`). Lamps without a grid reach everywhere.
bool lampReaches(LampData L, float3 p, const device float4 *volumes, const device uint *cells) {
    if (L.extra.w < 0.5) return true;
    uint slot = uint(L.extra.w) - 1u;
    uint grid = slot / 32u, bit = slot % 32u;
    float4 h0 = volumes[grid * 4u], h1 = volumes[grid * 4u + 1u], h2 = volumes[grid * 4u + 2u], h3 = volumes[grid * 4u + 3u];
    float dx = p.x - h0.x, dy = p.y - h0.y;
    float3 q = float3(dx * h1.x + dy * h1.y, dx * h1.y - dy * h1.x, p.z - h0.z);
    float3 c = (q - float3(h1.z, h1.w, h2.x)) / h0.w;
    if (any(c < 0.0) || any(c >= h2.yzw)) return false;
    uint3 i = uint3(c);
    return ((cells[uint(h3.x) + (i.z * uint(h2.z) + i.y) * uint(h2.y) + i.x] >> bit) & 1u) != 0u;
}

// The lamps lighting a pixel: its tile's lamps, the share of their light the shadows let
// through (`ratio`, rgb), and the strongest of them there (-1 for none, and by day) with the
// direction to it, which the relief's self-shadow marches towards.
struct LampsSeen {
    float3 ratio;
    int strongest;
    float3 toStrongest;
    uint count;
    const device LampData *lamps;
    const device uint *tile;
};

LampsSeen noLamps() {
    LampsSeen ls;
    ls.ratio = float3(0.0);
    ls.strongest = -1;
    ls.toStrongest = float3(0.0);
    ls.count = 0;
    ls.lamps = nullptr;
    ls.tile = nullptr;
    return ls;
}

// From the shadow ratio, the tile's list, the point p and its geometric normal n (before any
// relief), the strongest lamp found among the tile's.
LampsSeen lampsSeen(constant Uniforms &u, float3 ratio, const device LampData *lamps, const device uint *tile,
                    float3 p, float3 n, bool card) {
    LampsSeen ls = noLamps();
    if (u.lampLight.w < 0.5) return ls;
    ls.ratio = ratio;
    ls.lamps = lamps;
    ls.tile = tile;
    ls.count = lampTileCount(tile);
    float best = 1e-6;
    for (uint k = 0; k < ls.count; k++) {
        uint i = tile[1 + k];
        float3 toLamp;
        float dist;
        float3 beam = lampBeam(lamps[i], p, toLamp, dist);
        float strength = max(beam.r, max(beam.g, beam.b)) * lampFacing(n, toLamp, card);
        if (strength > best) { best = strength; ls.strongest = int(i); ls.toStrongest = toLamp; }
    }
    return ls;
}

// The same from the prepass's ratio texture and the light grid at the pixel's position: the
// strongest lamp there is the prepass's (its index + 1 in a, 0 for none), with no loop.
LampsSeen lampsSeen(constant Uniforms &u, texture2d<half, access::read> ratios, const device LampData *lamps,
                    const device uint *tiles, float2 position, float3 p, float3 n, bool card) {
    LampsSeen ls = noLamps();
    if (u.lampLight.w < 0.5) return ls;
    half4 r = ratios.read(uint2(position));
    ls.ratio = float3(r.rgb);
    ls.lamps = lamps;
    ls.tile = tiles + lampTileIndex(u, position) * (kTileLamps + 1);
    ls.count = lampTileCount(ls.tile);
    int strongest = int(r.a + 0.5h) - 1;
    if (strongest >= 0 && ls.count > 0) {
        ls.strongest = strongest;
        ls.toStrongest = normalize(lamps[strongest].position.xyz - p);
    }
    return ls;
}

// The lamps' irradiance on a surface at p: n the final shading normal (relief and all),
// nGeometric the surface's own; `relief` the light the relief lets through towards the
// strongest lamp (its self-shadow), 1 without. Shading adds lampAlbedo times this.
float3 lampsOn(constant Uniforms &u, LampsSeen ls, float3 p, float3 n, float3 nGeometric, bool card, float relief) {
    float3 e = float3(0.0);
    if (u.lampLight.w < 0.5 || ls.count == 0) return e;
    for (uint k = 0; k < ls.count; k++) {
        uint i = ls.tile[1 + k];
        float3 toLamp;
        float dist;
        float3 beam = lampBeam(ls.lamps[i], p, toLamp, dist);
        float w = lampFacing(n, toLamp, card) * lampSide(nGeometric, toLamp, card);
        if (int(i) == ls.strongest) w *= relief;
        e += beam * w;
    }
    return min(e * ls.ratio, float3(60000.0));
}

// What a surface of this albedo reflects of the lamps' light: under low-pressure sodium's
// single line (589 nm, between red and green) only that reflectance, the same for every
// channel, so the lamp's colour alone tints it.
float3 lampAlbedo(constant Uniforms &u, float3 albedo) {
    return mix(albedo, float3(dot(albedo, float3(0.55, 0.45, 0.0))), u.lampGlass.w);
}

// Sun visibility from the horizon map, with the same soft edge as the CPU bake.
float horizonSun(VOut in, float3 l) {
    float2 bounds;
    float margin = horizonMargin(in.horizon0, in.horizon1, in.horizon2, in.horizon3, l, bounds);
    return smoothstep(0.0, 1.0, saturate((margin + 0.01) / 0.02));
}

// The lighting tail shared by the terrain and the trees (FloraShaders), so the two can't
// drift apart. Sun (already scaled by its visibility, traced shadows and cloud), sky light
// from the open part of the sky, and one bounce off the surrounding terrain
// (global-illumination.md §6, cheap version): it fills the sky the terrain blocks, plus
// the ground a tilted face looks down at. Neighbours are taken to share this albedo and to
// be half in sun. `occlusion` darkens the sky and bounce light (AO inside a crown; 1 on
// the terrain). Mirrors Look.lit.
float3 litSurface(constant Uniforms &u, float3 albedo, float3 n, float nDotL, float sunVisibility,
                  float skyVisibility, float occlusion, float cloudSun) {
    float3 l = normalize(u.sunDirection);
    float3 direct = u.sunRadiance * (nDotL * sunVisibility);
    float3 ambient = skyIrradiance(u, n) * (skyVisibility * occlusion);
    float3 groundLight = u.sunRadiance * (0.5 * max(l.z, 0.0) * cloudSun) + skyIrradiance(u, float3(0.0, 0.0, 1.0));
    float terrainSeen = (1.0 - skyVisibility) * (0.5 + 0.5 * n.z) + (0.5 - 0.5 * n.z);
    float3 bounced = albedo * groundLight * (terrainSeen * occlusion);
    return albedo * (direct + ambient + bounced);
}

// Aerial perspective (haze takes the colour of the sky behind it, so it brightens towards
// the sun and warms at sunset), the clouds in front, and tone mapping. The render target is
// an _srgb format, which applies the sRGB encoding on write.
float4 finishSurface(constant Uniforms &u, texture2d<float> skyView, texture2d<float> clouds,
                     texture2d<float> cloudDistance, float3 color, float3 world, float2 pixel) {
    float3 toEye = u.cameraPosition - world;
    float dist = length(toEye);
    color = mix(color, skyAbove(skyView, -toEye), kHazeMax * (1.0 - exp(-dist / kHazeDistance)));
    color = compositeClouds(u, clouds, cloudDistance, color, pixel, dist);
    return float4(pbrNeutral(color * u.exposure), 1.0);
}

""" + oceanPreludeSource + groundCoverPreludeSource + """
// ---- Ground textures (GroundTextures; docs/flora.md §9) ----
// Near the camera the ground shows its community's tileable texture (litter, soil, sand,
// moss, rock) instead of the canopy colour seen from above, fading back to it between
// kGroundNear and kGroundFar.
constant float kGroundNear = 150.0, kGroundFar = 300.0;
// Coral, algae and rubble on a reef seen through clear water: dark olive brown.
constant float3 kReef = float3(0.060, 0.056, 0.034);   // sRGB 70, 67, 51
// Sand soaked with water, above the waterline or under it (oceanFloor): darker, a little more
// saturated, so the sea floor carries on from the wet beach without a step.
constant float3 kWetSand = float3(0.58, 0.56, 0.52);
// Metres per repeat of the two scales the texture is laid at.
constant float kGroundTile = 2.0, kGroundTileWide = 5.3;
constant int kGroundLayers = 11;    // communities; bare rock follows
constant int kGroundRock = 11;

// Value noise in 0…1 on a unit lattice.
float groundNoise(float2 q) {
    float2 i = floor(q), f = q - i;
    f = f * f * (3.0 - 2.0 * f);
    float v[4];
    for (int k = 0; k < 4; k++) {
        float2 c = i + float2(float(k & 1), float(k >> 1));
        uint h = uint(int(c.x)) * 0x8da6b343u ^ uint(int(c.y)) * 0xd8163841u;
        h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12;
        v[k] = float(h & 0xffffu) / 65535.0;
    }
    return mix(mix(v[0], v[1], f.x), mix(v[2], v[3], f.x), f.y);
}

struct GroundTexel {
    float4 albedo;          // rgb linear, a height 0…1
    float3 normal;          // tangent space: x along world x, y along world y, z out
};

// One layer at two scales, the wider one turned, switched between by a noise field tens
// of metres across, so neither repeat lines up into a grid.
// The wider scale's turn (37°).
float2 groundTurn(float2 v) { return float2(0.8 * v.x - 0.6 * v.y, 0.6 * v.x + 0.8 * v.y); }

// ---- Hex tiling (Mikkelsen 2022, "Practical Real-Time Hex-Tiling") ----
// The bare rock's texture laid without a repeat: a triangle grid whose corners each carry
// the texture turned and shifted at random, three of them blended over every point. The
// turn is about the corner itself, so no coordinate grows with the distance from the origin.
// Metres per repeat of the rock texture.
constant float kRockTile = 3.2;

struct HexTiles {
    float2 uv[3];           // texture coordinates under each corner
    float2 turn[3];         // its turn (cos, sin): uv = turn · (p − corner) + shift
    float w[3];             // weights, adding up to 1
};

uint hexHash(int2 c, uint salt) {
    uint h = uint(c.x) * 0x8da6b343u ^ uint(c.y) * 0xd8163841u ^ salt * 0x9e3779b9u;
    h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; h ^= h >> 15;
    return h;
}

// The triangle-grid corners over p (texture units, one repeat = 1) and their weights,
// sharpened so most of the ground shows one corner's texture at full contrast.
struct HexCorners {
    int2 corner[3];
    float w[3];
};

HexCorners hexCorners(float2 p) {
    // Corners about 1.4 repeats apart.
    float2 g = p * 0.8;
    float2 sk = float2(g.x - 0.57735027 * g.y, 1.15470054 * g.y);
    float2 base = floor(sk);
    float2 f = sk - base;
    float z = 1.0 - f.x - f.y;
    float s = z < 0.0 ? 1.0 : 0.0, s2 = 2.0 * s - 1.0;
    float w[3] = { -z * s2, s - f.y * s2, s - f.x * s2 };
    float2 corner[3] = { base + float2(s, s), base + float2(s, 1.0 - s), base + float2(1.0 - s, s) };
    HexCorners h;
    float total = 0.0;
    for (int k = 0; k < 3; k++) {
        float wk = w[k] * w[k] * w[k];
        h.w[k] = wk;
        total += wk;
        h.corner[k] = int2(corner[k]);
    }
    for (int k = 0; k < 3; k++) h.w[k] /= total;
    return h;
}

// How one corner lays the texture: uv = turn · (p − origin) + shift, p in texture units.
struct HexFrame {
    float2 turn;            // (cos, sin)
    float2 origin, shift;
};

HexFrame hexFrame(int2 corner) {
    uint r = hexHash(corner, 5u);
    float a = float(r & 0xffffu) / 65536.0 * 6.2831853;
    HexFrame f;
    f.turn = float2(cos(a), sin(a));
    f.shift = float2(float((r >> 16) & 0xffu), float(r >> 24)) / 256.0;
    // The corner back in p's units (the skew undone).
    float2 c = float2(corner);
    f.origin = float2(c.x + 0.5 * c.y, 0.8660254 * c.y) / 0.8;
    return f;
}

float2 hexUV(HexFrame f, float2 p) {
    float2 d = p - f.origin;
    return float2(f.turn.x * d.x - f.turn.y * d.y, f.turn.y * d.x + f.turn.x * d.y) + f.shift;
}

// One corner's turn (cos, sin) and the texture coordinates under it at p.
float2 hexCornerUV(int2 corner, float2 p, thread float2 &turn) {
    HexFrame f = hexFrame(corner);
    turn = f.turn;
    return hexUV(f, p);
}

HexTiles hexTiles(float2 p) {
    HexCorners c = hexCorners(p);
    HexTiles h;
    for (int k = 0; k < 3; k++) {
        h.w[k] = c.w[k];
        h.uv[k] = hexCornerUV(c.corner[k], p, h.turn[k]);
    }
    return h;
}

float2 hexTurn(float2 t, float2 v) { return float2(t.x * v.x - t.y * v.y, t.y * v.x + t.x * v.y); }

// The bare rock through the hex tiles: albedo (a: height) and the normal map's xy in the
// plane's axes; blended by weight and height, so the corners' joins follow the rock's own
// relief instead of fading through grey. Corners under a tenth aren't sampled (most of the
// ground then takes one or two), their share hidden by the height blend.
GroundTexel rockHexLayer(texture2d_array<float> albedo, texture2d_array<float> normal, float2 p, float tile,
                         float2 dpx, float2 dpy) {
    // Anisotropy 4, not the other layers' 8: the rock takes up to three corners' samples.
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(4));
    HexCorners h = hexCorners(p / tile);
    float4 c = 0.0;
    float2 n = 0.0;
    float wsum = 0.0;
    for (int k = 0; k < 3; k++) {
        if (h.w[k] < 0.1) continue;
        float2 turn;
        float2 uv = hexCornerUV(h.corner[k], p / tile, turn);
        gradient2d g = gradient2d(hexTurn(turn, dpx) / tile, hexTurn(turn, dpy) / tile);
        float3 col = albedo.sample(s, uv, uint(kGroundRock), g).rgb;
        float3 nm = normal.sample(s, uv, uint(kGroundRock), g).xyz;
        float2 t = nm.xy * 2.0 - 1.0;
        // OpenGL green up the image; back from the corner's turn into the plane's axes.
        t.y = -t.y;
        float wk = h.w[k] * exp2(6.0 * nm.z);
        c += wk * float4(col, nm.z);
        n += wk * float2(turn.x * t.x + turn.y * t.y, -turn.y * t.x + turn.x * t.y);
        wsum += wk;
    }
    GroundTexel o;
    o.albedo = c / max(wsum, 1e-6);
    n /= max(wsum, 1e-6);
    o.normal = float3(n, sqrt(saturate(1.0 - dot(n, n))));
    return o;
}

// The frame of the corner weighing most at p (world units, on the plane): the parallax
// marches the rock's height through that one corner, chosen once where the ray starts.
HexFrame rockHexFrame(float2 p) {
    HexCorners h = hexCorners(p / kRockTile);
    int k = h.w[0] >= h.w[1] && h.w[0] >= h.w[2] ? 0 : (h.w[1] >= h.w[2] ? 1 : 2);
    return hexFrame(h.corner[k]);
}

// The bare rock's colour over tens of metres, so no repeat shows from afar either: dense
// grey-black basalt lighter and darker in patches ~45 m across, rusty brown clinker in bands
// that follow the flows (by height), and pale grey-green lichen in spots a few metres across
// on the cleaner rock. `q`: world position. As a multiply-add on the texture's albedo
// (rgb · mul + add), worked out once a pixel for all the planes it's laid on.
void rockMacro(float3 q, thread float3 &mul, thread float3 &add) {
    float patch = groundNoise(q.xy / 45.0 + 2.3);
    float clinker = smoothstep(0.6, 0.85, groundNoise(float2(q.z / 6.5, q.x / 230.0 + q.y / 310.0)));
    float lichen = smoothstep(0.68, 0.9, groundNoise(q.xy / 3.1 + 5.7)) * smoothstep(0.35, 0.65, groundNoise(q.xy / 17.0 + 9.1));
    lichen *= 0.55 * (1.0 - clinker);
    mul = mix(0.78, 1.2, patch) * mix(float3(1.0), float3(1.45, 1.02, 0.7), 0.75 * clinker) * (1.0 - lichen);
    add = lichen * float3(0.20, 0.215, 0.18);
}

// The texture's gradients are those of the unshifted ground (dpx, dpy: world xy per pixel),
// so a parallax shift that jumps between neighbouring pixels doesn't pick a coarse mip.
GroundTexel groundLayer(texture2d_array<float> albedo, texture2d_array<float> normal, int layer, float2 p, float wide,
                        float2 dpx, float2 dpy) {
    // Bare rock: hex-tiled at one scale (its colour varies over tens of metres in rockMacro).
    if (layer == kGroundRock) return rockHexLayer(albedo, normal, p, kRockTile, dpx, dpy);
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));
    float2 a = p / kGroundTile;
    float2 b = groundTurn(p) / kGroundTileWide + 0.37;
    gradient2d ga = gradient2d(dpx / kGroundTile, dpy / kGroundTile);
    gradient2d gb = gradient2d(groundTurn(dpx) / kGroundTileWide, groundTurn(dpy) / kGroundTileWide);
    // Normal maps: OpenGL x and y in red and green, height in blue.
    // Only where the switch between them is under way does a pixel sample both.
    float3 pa = 0.0, pb = 0.0, ca = 0.0, cb = 0.0;
    if (wide < 0.99) {
        pa = normal.sample(s, a, uint(layer), ga).xyz;
        ca = albedo.sample(s, a, uint(layer), ga).rgb;
    }
    if (wide > 0.01) {
        pb = normal.sample(s, b, uint(layer), gb).xyz;
        cb = albedo.sample(s, b, uint(layer), gb).rgb;
    }
    float2 na = pa.xy * 2.0 - 1.0, nb = pb.xy * 2.0 - 1.0;
    // The wider scale's normal turned back into world axes.
    nb = float2(0.8 * nb.x + 0.6 * nb.y, -0.6 * nb.x + 0.8 * nb.y);
    GroundTexel t;
    t.albedo = float4(mix(ca, cb, wide), mix(pa.z, pb.z, wide));
    // OpenGL normals: y up the image, and v runs down it, so world y is −y.
    float2 n = mix(na, nb, wide);
    t.normal = float3(n.x, -n.y, sqrt(saturate(1.0 - dot(n, n))));
    return t;
}

// Blends b over a by `t` (0…1), letting the higher texels of each poke through the other
// over a short height band, so borders break up along stones and litter, not smoothly. A
// layer needs about a quarter share before its highest texels show through.
GroundTexel heightBlend(GroundTexel a, GroundTexel b, float t) {
    float ha = 0.5 * a.albedo.a + (1.0 - t), hb = 0.5 * b.albedo.a + t;
    float top = max(ha, hb) - 0.15;
    float wa = max(ha - top, 0.0), wb = max(hb - top, 0.0);
    float k = wb / max(wa + wb, 1e-4);
    GroundTexel o;
    o.albedo = mix(a.albedo, b.albedo, k);
    o.normal = mix(a.normal, b.normal, k);
    return o;
}

// ---- Parallax (research/parallax-ground.md) ----
// Relief depth of each layer's height map (0…1 over its 1st…99th percentile), metres:
// strand, rocky shore, marsh, dry forest, mesic, wet, riparian, cloud shrubland, bog,
// cliff, montane, bare rock.
// Litter, grass and sand show no gain for the cost (parallax-out/summary.md), so they are 0
// and skip the march.
constant float kGroundDepth[kGroundLayers + 1] = { 0.0, 0.060, 0.0, 0.060, 0.0, 0.0, 0.0,
                                                   0.0, 0.0, 0.050, 0.0, 0.130 };
// Longest shift per metre of depth the search walks (a view or sun ~7° above the ground).
constant float kParallaxReach = 8.0;

struct ParallaxParams {
    float depthScale;       // × kGroundDepth; 0 turns parallax off
    float end;              // metres from the camera where the relief has faded out
    float steps;            // most search steps (at grazing views near the camera)
    float shadow;           // self-shadow strength 0…1
};

// One layer's height (1 = top) at one of its two scales, with the unshifted gradients.
float groundHeight(texture2d_array<float> normal, int layer, float2 p, bool wide, float2 dpx, float2 dpy,
                   HexFrame rock) {
    constexpr sampler s(filter::linear, mip_filter::linear, address::repeat);
    if (layer == kGroundRock)
        return normal.sample(s, hexUV(rock, p / kRockTile), uint(kGroundRock),
                             gradient2d(hexTurn(rock.turn, dpx) / kRockTile, hexTurn(rock.turn, dpy) / kRockTile)).z;
    if (wide)
        return normal.sample(s, groundTurn(p) / kGroundTileWide + 0.37, uint(layer),
                             gradient2d(groundTurn(dpx) / kGroundTileWide, groundTurn(dpy) / kGroundTileWide)).z;
    return normal.sample(s, p / kGroundTile, uint(layer), gradient2d(dpx / kGroundTile, dpy / kGroundTile)).z;
}

// Which way a ground texture is laid: its u and v axes in world space. Flat ground takes
// them from world x and y (top down); steep ground from a vertical plane facing world ±x or
// ±y (u horizontal, v down), so walls aren't stretched. Fixed world axes, never turned by
// the pixel's normal, which would scramble coordinates tens of km from the origin.
struct GroundPlane {
    float3 u, v;
    float weight;
};

float2 planeCoords(GroundPlane g, float3 q) { return float2(dot(q, g.u), dot(q, g.v)); }

// The planes the ground at normal n is laid on: top down (p[0]) to ~41°, walls from ~53°.
// A wall takes the nearest of four fixed orientations, every 45° (blending the two nearest
// over a few degrees at the midpoint), so no face is ever more than ~25° off its plane: with
// only the ±x and ±y planes a face at 45° was stretched 40% along its run into streaks.
void groundPlanes(float3 n, thread GroundPlane *p) {
    float side = 1.0 - smoothstep(0.6, 0.75, n.z);
    p[0].u = float3(1.0, 0.0, 0.0); p[0].v = float3(0.0, 1.0, 0.0); p[0].weight = 1.0 - side;
    float a = atan2(n.y, n.x);
    if (a < 0.0) a += M_PI_F;
    float k = a / (0.25 * M_PI_F);
    float k0 = floor(k);
    float f = k - k0;
    float blend = smoothstep(0.42, 0.58, f);
    for (int j = 0; j < 2; j++) {
        int o = (int(k0) + j) % 4;
        float b = float(o) * 0.25 * M_PI_F;
        float2 d = float2(cos(b), sin(b));
        float facing = dot(n.xy, d) >= 0.0 ? 1.0 : -1.0;
        p[1 + j].u = facing * float3(d.y, -d.x, 0.0);
        p[1 + j].v = float3(0.0, 0.0, -1.0);
        p[1 + j].weight = side * (j == 0 ? 1.0 - blend : blend);
    }
}

// Parallax occlusion (linear search, then a secant step) through one layer's height map,
// laid with its top on the surface. v: from the camera to the point; n: the surface
// normal; depth: metres. p, dpx, dpy are in the plane's coordinates. Returns the shift in
// them to where the view ray meets the relief, and that point's height (0…1) through `hit`.
float2 parallaxShift(texture2d_array<float> normal, int layer, GroundPlane g, float2 p, bool wide, float2 dpx,
                     float2 dpy, float3 v, float3 n, float depth, float steps, float jitter, HexFrame rock,
                     thread float &hit) {
    float vn = max(-dot(v, n), 1e-3);
    float2 dir = planeCoords(g, (v - n * dot(v, n)) / vn);
    float reach = length(dir);
    if (reach > kParallaxReach) dir *= kParallaxReach / reach;
    // The same count of steps everywhere. Fewer of them looking straight at the surface,
    // where the shift is short, step over crests to lower hits there, and the self-shadow
    // shows every change of count as a hard-edged dark patch along the terrain's
    // triangles (rock walls at 10–20 m, parallax-out/rock/summary.md).
    int count = int(steps);
    float dt = 1.0 / float(count);
    float2 stride = dir * depth * dt;
    // Each pixel starts its search at a different fraction of a step, changing every
    // frame, so TAA averages the steps' bands away.
    float t = dt * jitter, prevT = 0.0, prevGap = -1.0;
    float gap = 0.0;
    for (int i = 0; i <= count; i++) {
        float hgt = groundHeight(normal, layer, p + stride * (t / dt), wide, dpx, dpy, rock);
        gap = (1.0 - hgt) - t;      // above the relief while positive
        if (gap <= 0.0) break;
        prevT = t; prevGap = gap;
        t += dt;
    }
    // Secant between the last step above and the first below.
    float k = prevGap / max(prevGap - gap, 1e-4);
    float tHit = gap <= 0.0 && prevGap > 0.0 ? mix(prevT, t, k) : min(t, 1.0);
    hit = 1.0 - tHit;
    return stride * (tHit / dt);
}

// How much of the sun the relief lets through at a point of height h (0…1): a short march
// towards the sun, soft by how far each sample rises over the ray and how near it is.
float parallaxShadow(texture2d_array<float> normal, int layer, GroundPlane g, float2 p, bool wide, float2 dpx,
                     float2 dpy, float3 l, float3 n, float depth, float h, float jitter, HexFrame rock) {
    float ln = dot(l, n);
    if (ln <= 0.0 || h >= 0.98) return 1.0;
    float2 dir = planeCoords(g, (l - n * ln) / ln);
    float reach = length(dir);
    if (reach > kParallaxReach) dir *= kParallaxReach / reach;
    const int count = 6;
    float rise = (1.0 - h) / float(count);
    float block = 0.0;
    for (int i = 1; i <= count; i++) {
        float s = (float(i) - 0.5 + jitter) / float(count);
        float ray = h + (1.0 - h) * s;
        float hgt = groundHeight(normal, layer, p + dir * depth * (ray - h), wide, dpx, dpy, rock);
        block = max(block, (hgt - ray) / max(rise, 0.02) * (1.0 - 0.6 * s));
    }
    return 1.0 - saturate(block);
}

// What groundTexture picked for a pixel, the same whichever way the textures are laid.
struct GroundMix {
    int first, second;
    float share;            // the second community's share
    float sand, rock;       // their shares, height-blended over the communities
    int relief;             // the layer whose height the parallax marches
    float wide;             // the wider tiling scale's share
    float3 rockMul, rockAdd; // the bare rock's colour here (rockMacro)
};

// The ground's layers laid along one plane, with parallax: albedo (rgb, height in a) and
// the shading normal in world space; the relief's sun through `sun`, and the light it lets
// through from the strongest lamp (lampL, 0 without one) through `lamp`.
GroundTexel groundOnPlane(texture2d_array<float> albedo, texture2d_array<float> normal, GroundMix m, GroundPlane g,
                          float3 q, float3 dqx, float3 dqy, float3 n, float3 v, float3 l, float3 lampL, float depth,
                          float steps, float shadow, float jitter, thread float &sun, thread float &lamp) {
    float2 p = planeCoords(g, q), dpx = planeCoords(g, dqx), dpy = planeCoords(g, dqy);
    // Parallax only where this plane carries most of the pixel: a blend of two shifted
    // planes would show both shifts.
    depth *= smoothstep(0.3, 0.7, g.weight);
    sun = 1.0;
    lamp = 1.0;
    if (depth > 1e-4) {
        bool useWide = m.wide > 0.5;
        float hit;
        HexFrame rock = m.relief == kGroundRock ? rockHexFrame(p) : HexFrame{};
        p += parallaxShift(normal, m.relief, g, p, useWide, dpx, dpy, v, n, depth, steps, jitter, rock, hit);
        if (shadow > 0.0) {
            sun = mix(1.0, parallaxShadow(normal, m.relief, g, p, useWide, dpx, dpy, l, n, depth, hit,
                                          fract(jitter + 0.5), rock), shadow);
            lamp = mix(1.0, parallaxShadow(normal, m.relief, g, p, useWide, dpx, dpy, lampL, n, depth, hit,
                                           fract(jitter + 0.5), rock), shadow);
        }
    }
    GroundTexel t = groundLayer(albedo, normal, m.first, p, m.wide, dpx, dpy);
    if (m.share > 0.02) t = heightBlend(t, groundLayer(albedo, normal, m.second, p, m.wide, dpx, dpy), m.share);
    if (m.sand > 0.01 && m.first != 0) t = heightBlend(t, groundLayer(albedo, normal, 0, p, m.wide, dpx, dpy), m.sand);
    if (m.rock > 0.01) {
        GroundTexel r = groundLayer(albedo, normal, kGroundRock, p, m.wide, dpx, dpy);
        r.albedo.rgb = r.albedo.rgb * m.rockMul + m.rockAdd;
        t = heightBlend(t, r, m.rock);
    }
    // The map's tangent-space normal into world space along the plane's axes (v runs down
    // the image; groundLayer has already turned its green to +v).
    float3 tu = normalize(g.u - n * dot(n, g.u)), tv = normalize(g.v - n * dot(n, g.v));
    // The maps' relief at 60%: at full strength the deepest crevices turn from the sun
    // into black specks.
    t.normal = normalize((tu * t.normal.x + tv * t.normal.y) * 0.6 + n * max(t.normal.z, 0.05));
    return t;
}

// The textured ground at q: the two communities weighing most there (the weights carry the
// ecotone noise already; a little more breaks the bilinear ramps between 80 m texels into
// patches), bare rock (RockCover) as in terrainAlbedo, sand at the waterline. Flat ground is
// laid top down; steep ground on the vertical planes it faces, blended over narrow bands.
// Writes the shading normal through `n`.
float3 groundTexture(texture2d_array<float> albedo, texture2d_array<float> normal, texture2d<float> w0,
                     texture2d<float> w1, texture2d<float> w2, float3 q, float uvScale, float above, float slope,
                     float2 rock, thread float3 &n, float3 dqx, float3 dqy, float3 v, float3 l, float3 lampL, float dist,
                     float jitter, constant ParallaxParams &px, thread float &sun, thread float &lamp) {
    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    float2 p = q.xy;
    float2 uv = p * uvScale;
    float4 a = w0.sample(linear, uv), b = w1.sample(linear, uv), c = w2.sample(linear, uv);
    // The wet crest band's (RockCover.crestBand) mossy cloud-shrubland ground under its ʻuki,
    // where far off the uluhe mat covers it (terrainFragment): the band stays green underfoot.
    // Taken over quickly across the band's edge, so few pixels pay for a second layer.
    coverCrestWeights(a, b, c, smoothstep(0.2, 0.55, rock.y * (1.0 - a.w)));
    float w[kGroundLayers] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z };
    GroundMix m;
    m.first = 0; m.second = 1;
    float wf = -1.0, ws = -1.0;
    // One noise value, spread over the communities by golden-ratio steps.
    float pick = groundNoise(p / 9.0);
    for (int i = 0; i < kGroundLayers; i++) {
        float x = w[i] * (0.75 + 0.5 * fract(pick + 0.618034 * float(i)));
        if (x > wf) { m.second = m.first; ws = wf; m.first = i; wf = x; }
        else if (x > ws) { m.second = i; ws = x; }
    }
    m.share = ws / max(wf + ws, 1e-4);
    m.wide = smoothstep(0.35, 0.65, groundNoise(p / 23.0 + 11.0));
    // Sand where the far albedo has it, a band just above the waterline on gentle slopes,
    // but only along the shore: dry forest on a low plain stands on its own soil.
    m.sand = (1.0 - max(smoothstep(1.0, 3.0, above), smoothstep(0.1, 0.25, slope))) * saturate(2.0 * (a.x + a.y));
    // Bare rock where RockCover puts it (the vertices' `rock`), and a little on any face
    // steeper than ~55°, where nothing roots.
    m.rock = max(rock.x, 0.3 * smoothstep(0.4, 0.7, slope));
    m.rockMul = 1.0; m.rockAdd = 0.0;
    if (m.rock > 0.01) rockMacro(q, m.rockMul, m.rockAdd);
    // The parallax marches the relief that shows most: bare rock once it outweighs the
    // community beneath, so cliffs get depth even where the community has none.
    m.relief = m.rock > 0.5 ? kGroundRock : m.first;
    float depth = px.depthScale * kGroundDepth[m.relief] * (1.0 - smoothstep(0.6 * px.end, px.end, dist));

    // Top down to ~41°, the walls' planes from ~53° (groundPlanes).
    GroundPlane planes[3];
    groundPlanes(n, planes);

    float3 colour = 0.0, normalSum = 0.0;
    float sunSum = 0.0, lampSum = 0.0, total = 0.0;
    for (int i = 0; i < 3; i++) {
        GroundPlane g = planes[i];
        if (g.weight < 0.01) continue;
        float s, k;
        GroundTexel t = groundOnPlane(albedo, normal, m, g, q, dqx, dqy, n, v, l, lampL, depth, px.steps, px.shadow,
                                      jitter, s, k);
        colour += t.albedo.rgb * g.weight;
        normalSum += t.normal * g.weight;
        sunSum += s * g.weight;
        lampSum += k * g.weight;
        total += g.weight;
    }
    colour /= max(total, 1e-4);
    sun = sunSum / max(total, 1e-4);
    lamp = lampSum / max(total, 1e-4);
    n = normalize(normalSum);
    // Brightness drifting over a few metres, as wetness and litter do.
    return colour * (0.88 + 0.24 * groundNoise(p / 3.7 + 5.0));
}

""" + swashShaderSource + """
// ---- Far forest (docs/flora.md §11) ----
// Beyond the trees drawn one by one the ground shows its plant cover as a canopy seen from
// above, not as paint. Up to a couple of kilometres, where crowns are still a few pixels
// across, a procedural pattern of domed crowns on a jittered grid (spacing from the
// community's stems per hectare, size from its cover) lit with their own normals, the
// ground showing dark between them. Further out, where a pixel spans crowns, their
// average (Bruneton & Neyret 2012's idea, in a much simpler form): the crowns' mean colour
// and the share of them in shadow, which grows as the sun drops and vanishes when the sun
// is behind the viewer (the hotspot). Steep slopes the far albedo shows green (pali walls)
// carry a dense low mat of fern and shrubs the same way.

// Per community, in the bundle's channel order: canopy and shrub-layer stems per hectare.
constant float2 kCommunityStems[11] = { \(Communities.table.map { "float2(\($0.canopy), \($0.shrubs))" }.joined(separator: ", ")) };
// Crowns' area (m²), as canopyCoverTexture takes them, and the pali mat's clumps.
constant float kTreeCrown = 25.0, kShrubCrown = 6.0, kMatSpacing = 2.0;

struct ForestCover {
    float cover;            // share of the ground under crowns
    float spacing;          // metres between crowns
    float mat;              // the pali mat's share of that cover
};

// Stands aren't even: denser clumps and gaps tens of metres across, which is what a forest
// shows from kilometres away once its crowns are too small to see.
ForestCover forestCover(float4 w0, float4 w1, float4 w2, float2 p, float slope, float vegetated) {
    float w[11] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2.x, w2.y, w2.z };
    float open = 0.0, stems = 0.0, total = 0.0;
    for (int i = 0; i < 11; i++) {
        float2 s = kCommunityStems[i];
        // Crowns placed at random leave exp(−stems × area) of the ground open.
        open += w[i] * exp(-(s.x * kTreeCrown + s.y * kShrubCrown) * 1e-4);
        stems += w[i] * (s.x + s.y);
        total += w[i];
    }
    float trees = total > 1e-3 ? 1.0 - open / total : 0.0;
    float mat = 0.97 * vegetated * smoothstep(0.12, 0.3, slope);
    float clump = 0.65 * groundNoise(p / 37.0 + 3.7) + 0.35 * groundNoise(p / 13.0 + 9.1);
    ForestCover f;
    // Stands clump; the fern mat is near-continuous, broken only a little.
    f.cover = saturate(max(trees * (0.55 + 0.9 * clump), mat * (0.85 + 0.3 * clump)));
    f.mat = mat / max(trees + mat, 1e-3);
    // In steps, never varying smoothly over the ground: a pattern whose scale drifts across
    // a surface is squeezed into rings round where it changes fastest (contour-like
    // marbling on the walls, where the mat's share follows the slope).
    float treeSpacing = 100.0 / sqrt(max(stems / max(total, 1e-3), 30.0));
    treeSpacing = exp2(round(log2(treeSpacing) * 2.0) * 0.5);
    f.spacing = mat > trees ? kMatSpacing : treeSpacing;
    return f;
}

struct CanopyTexel {
    float3 albedo;          // multiplier on the far albedo
    float3 normal;
    float sun;              // share of the sun reaching it past other crowns
    float occlusion;        // sky and bounce
};

float forestHash(float2 c, float k) {
    uint h = uint(int(c.x)) * 0x8da6b343u ^ uint(int(c.y)) * 0xd8163841u ^ uint(k * 977.0) * 0xcb1ab31fu;
    h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12;
    return float(h & 0xffffu) / 65535.0;
}

// The crown or gap at p: the highest dome over it among the jittered crowns of the 3D
// cells around (radii varying ±40%, sized so their cover is about `cover`). In 3D, not on
// a plane: any 2D layout gets squeezed into contour-like rings where a curved wall meets
// its plane at a slant, while a sphere round each crown cuts any surface into round discs.
float forestHash3(float3 c, float k) {
    uint h = uint(int(c.x)) * 0x8da6b343u ^ uint(int(c.y)) * 0xd8163841u ^ uint(int(c.z)) * 0x9e3779b9u
        ^ uint(k * 977.0) * 0xcb1ab31fu;
    h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12;
    return float(h & 0xffffu) / 65535.0;
}

CanopyTexel canopyCrowns(float3 p, ForestCover f, float3 n, float3 l) {
    float3 q = p / f.spacing;
    float3 c0 = floor(q);
    // A sphere cuts a disc of 2/3 its area on average, and a cell holds one crown in a
    // slab of the surface one cell thick: cover = 1 − exp(−(2/3)πr²).
    float radius = sqrt(-log(max(1.0 - f.cover, 0.03)) / (M_PI_F * 0.667));
    float best = -1.0;
    float3 offset = 0.0;
    float r = 1.0, shade = 1.0;
    for (int k = -1; k <= 1; k++) {
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                float3 c = c0 + float3(float(i), float(j), float(k));
                float3 centre = c + float3(forestHash3(c, 1.0), forestHash3(c, 2.0), forestHash3(c, 6.0));
                float ri = radius * (0.6 + 0.8 * forestHash3(c, 3.0));
                float3 d = q - centre;
                float e = 1.0 - dot(d, d) / (ri * ri);
                if (e <= 0.0) continue;
                float top = sqrt(e) * ri + 0.3 * forestHash3(c, 4.0);
                if (top > best) {
                    best = top;
                    offset = d;
                    r = ri;
                    shade = 0.85 + 0.3 * forestHash3(c, 5.0);
                }
            }
        }
    }
    CanopyTexel t;
    if (best < 0.0) {
        // A gap: ground in the crowns' shade unless the sun is high and the stand open.
        t.albedo = float3(0.35);
        t.normal = n;
        t.sun = saturate((l.z - 0.7) * 3.0) * (1.0 - f.cover);
        t.occlusion = 0.25;
        return t;
    }
    // The dome over the surface: the offset from the crown's centre along the surface.
    float3 along = (offset - n * dot(offset, n)) / r;
    float height = sqrt(saturate(1.0 - dot(along, along)));
    t.albedo = float3(1.2 * shade);
    // Rounder than a hemisphere's normals: crowns are lumpy, and their lit and shaded
    // sides are what make a canopy read from afar.
    t.normal = normalize(along * 1.6 + n * max(height, 0.15));
    // A crown's lower flanks sit in its neighbours' shade when the sun is low.
    t.sun = saturate(height * 1.4 + l.z - 0.25);
    t.occlusion = 0.6 + 0.4 * height;
    return t;
}

// Clumps and stands, tens of metres across: the same on the map's plane, 9 cells rather
// than 27. At their size the stretch down a steep wall barely shows.
CanopyTexel canopyClumps(float2 p, ForestCover f, float3 n, float3 l) {
    float2 q = p / f.spacing;
    float2 c0 = floor(q);
    float radius = sqrt(-log(max(1.0 - f.cover, 0.03)) / M_PI_F);
    float best = -1.0;
    float2 offset = 0.0;
    float r = 1.0, shade = 1.0;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            float2 c = c0 + float2(float(i), float(j));
            float2 centre = c + float2(forestHash(c, 1.0), forestHash(c, 2.0));
            float ri = radius * (0.6 + 0.8 * forestHash(c, 3.0));
            float2 d = q - centre;
            float e = 1.0 - dot(d, d) / (ri * ri);
            if (e <= 0.0) continue;
            float top = sqrt(e) * ri + 0.3 * forestHash(c, 4.0);
            if (top > best) {
                best = top;
                offset = d;
                r = ri;
                shade = 0.85 + 0.3 * forestHash(c, 5.0);
            }
        }
    }
    CanopyTexel t;
    if (best < 0.0) {
        t.albedo = float3(0.35);
        t.normal = n;
        t.sun = saturate((l.z - 0.7) * 3.0) * (1.0 - f.cover);
        t.occlusion = 0.25;
        return t;
    }
    float3 tx = normalize(float3(1.0, 0.0, 0.0) - n * n.x);
    float3 ty = cross(n, tx);
    float2 dome = offset / r;
    float height = sqrt(saturate(1.0 - dot(dome, dome)));
    t.albedo = float3(1.2 * shade);
    // Gentle domes: groups of crowns are lumpy in light and shade, not in shape.
    t.normal = normalize((tx * dome.x + ty * dome.y) * 0.5 + n);
    t.sun = saturate(height * 1.4 + l.z - 0.25);
    t.occlusion = 0.6 + 0.4 * height;
    return t;
}

// Value noise in 0…1 on a unit 3D lattice.
float forestNoise3(float3 q) {
    float3 i = floor(q), f = q - i;
    f = f * f * (3.0 - 2.0 * f);
    float v[8];
    for (int k = 0; k < 8; k++) v[k] = forestHash3(i + float3(float(k & 1), float((k >> 1) & 1), float(k >> 2)), 7.0);
    return mix(mix(mix(v[0], v[1], f.x), mix(v[2], v[3], f.x), f.y), mix(mix(v[4], v[5], f.x), mix(v[6], v[7], f.x), f.y), f.z);
}

// The fern and shrub mat on a pali wall: a continuous, soft cover (uluhe tangles over
// everything), so no crowns and no outlines, just lumps of light and shade at a metre or
// two, a few metres and tens of metres, each octave faded out as a pixel spans it. In 3D,
// so it doesn't stretch down the wall.
CanopyTexel canopyMat(float3 p, float3 n, float3 l, float footprint) {
    float3 tx = normalize(cross(n, abs(n.z) < 0.9 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0)));
    float3 ty = cross(n, tx);
    float v = 0.0, weight = 0.0;
    float2 slope = 0.0;
    const float scales[3] = { 1.5, 6.0, 30.0 };
    const float amps[3] = { 0.45, 0.35, 0.3 };
    for (int o = 0; o < 3; o++) {
        float k = amps[o] * (1.0 - smoothstep(0.15, 0.5, footprint / scales[o]));
        if (k <= 0.0) continue;
        float3 q = p / scales[o] + float(o) * 11.3;
        float c = forestNoise3(q);
        float e = 0.35;
        slope += k * float2(forestNoise3(q + tx * e) - c, forestNoise3(q + ty * e) - c) / e;
        v += k * (c - 0.5);
        weight += k;
    }
    CanopyTexel t;
    t.albedo = float3(1.0 + 1.1 * v);
    t.normal = normalize(n - (tx * slope.x + ty * slope.y) * 0.9);
    t.sun = saturate(0.75 + 1.5 * v + 0.3 * l.z);
    t.occlusion = saturate(0.7 + 1.2 * v);
    return t;
}

// A pali wall seen from afar (windward Koʻolau): coloured by its shape, not by noise.
// Uluhe and moss bright yellow-green on the less steep facets (rib crests, flute tops,
// ledges); wet basalt with moss dark blue-grey-green on the steepest faces and in the
// gullies; fine streaks down the fall line, a few metres across and tens long, so the wall
// reads fluted; bare rock (RockCover, `rockCover`) on its knife-edge crest and sheerest faces. Returns the albedo (linear) and, through `occlusion`, the gullies' shade.
// Albedos under the photo's light: its bright facets are ~sRGB 120–150, 150–170, 60–80 as
// seen, under overcast light the albedo is darker than that.
constant float3 kWallBright = float3(0.105, 0.150, 0.040);   // sRGB 92, 108, 56
constant float3 kWallDark = float3(0.030, 0.042, 0.030);     // sRGB 48, 57, 48
constant float3 kWallRock = float3(0.040, 0.044, 0.040);     // sRGB 56, 59, 56

float3 paliWall(float3 p, float3 n, float ridge, float rockCover, float footprint, thread float &occlusion) {
    float steep = 1.0 - n.z;
    // Streaks: noise stretched along the fall line, two scales, filtered by footprint.
    float2 down = length(n.xy) > 1e-3 ? normalize(n.xy) : float2(1.0, 0.0);
    float across = dot(p.xy, float2(-down.y, down.x));
    float streak = 0.0, weight = 0.0;
    const float widths[2] = { 2.0, 9.0 };
    for (int o = 0; o < 2; o++) {
        float k = 1.0 - smoothstep(0.2, 0.6, footprint / widths[o]);
        if (k <= 0.0) continue;
        streak += k * (groundNoise(float2(across / widths[o], p.z / (widths[o] * 10.0)) + float(o) * 7.1) - 0.5);
        weight += k;
    }
    streak = weight > 0.0 ? streak / weight : 0.0;
    // Dark where steep and where concave, bright on ribs and gentler facets.
    float dark = smoothstep(0.45, 0.85, steep) * 0.65 + saturate(-ridge * 2.5) * 0.6 - saturate(ridge * 2.5) * 0.45
               + streak * 1.1 * weight / 2.0;
    dark = saturate(dark + 0.15);
    float3 green = mix(kWallBright, kWallDark, dark);
    // Bare wet rock shows on the steepest, most concave faces.
    float rock = max(saturate((steep - 0.65) * 3.0) * saturate(0.6 - ridge * 3.0 + streak), rockCover);
    occlusion = saturate(0.85 + ridge * 1.2) * mix(1.0, 0.75, smoothstep(0.5, 0.9, steep));
    return mix(green, kWallRock, rock * 0.8);
}

// The same canopy averaged over a pixel many crowns wide: mean colour, the share of what is
// seen that the sun reaches (less at low sun, all of it looking down the sun's path), and
// mean occlusion. Matched by eye to canopyCrowns' average where the two meet.
CanopyTexel canopyAverage(ForestCover f, float3 n, float3 l, float3 toEye) {
    CanopyTexel t;
    float crownSun = saturate(0.95 + l.z - 0.25);
    float gapSun = saturate((l.z - 0.7) * 3.0) * (1.0 - f.cover);
    float hot = smoothstep(0.9, 1.0, dot(toEye, l));
    float c = f.cover;
    t.albedo = float3(mix(0.35, 1.2, c));
    t.normal = n;
    t.sun = mix(mix(gapSun, crownSun * 0.8, c), 1.0, hot);
    t.occlusion = mix(0.25, 0.8, c);
    return t;
}

// ---- Built surfaces (StructureMap zone surfaces): asphalt with its paint, mown grass ----

// Share of the pixel footprint [x − f/2, x + f/2] that falls in [lo, hi]: an exact box
// filter, so a stripe thinner than a pixel fades to its share instead of shimmering.
float paintSpan(float x, float lo, float hi, float f) {
    f = max(f, 1e-3);
    return saturate((min(x + 0.5 * f, hi) - max(x - 0.5 * f, lo)) / f);
}

float paintRect(float2 p, float2 lo, float2 hi, float2 f) {
    return paintSpan(p.x, lo.x, hi.x, f.x) * paintSpan(p.y, lo.y, hi.y, f.y);
}

// One digit (0–9) of a runway designator in a W × H box (x across, y along, metres), as
// seven strokes `kStroke` wide: block numerals like those painted on small airfields.
constant float kDigitW = 4.0, kDigitH = 9.0, kStroke = 0.9;
constant uchar kSegments[10] = { 0x3f, 0x06, 0x5b, 0x4f, 0x66, 0x6d, 0x7d, 0x07, 0x7f, 0x6f };   // bits A…G

float paintDigit(int digit, float2 p, float2 f) {
    if (p.x < -f.x || p.y < -f.y || p.x > kDigitW + f.x || p.y > kDigitH + f.y) return 0.0;
    const float W = kDigitW, H = kDigitH, t = kStroke, m = 0.5 * kDigitH;
    if (digit == 1) return paintRect(p, float2(0.5 * W - 0.5 * t, 0.0), float2(0.5 * W + 0.5 * t, H), f);
    uint s = kSegments[clamp(digit, 0, 9)];
    float c = 0.0;
    if (s & 0x01u) c = max(c, paintRect(p, float2(0.0, H - t), float2(W, H), f));            // A top
    if (s & 0x02u) c = max(c, paintRect(p, float2(W - t, m), float2(W, H), f));              // B upper right
    if (s & 0x04u) c = max(c, paintRect(p, float2(W - t, 0.0), float2(W, m), f));            // C lower right
    if (s & 0x08u) c = max(c, paintRect(p, float2(0.0, 0.0), float2(W, t), f));              // D bottom
    if (s & 0x10u) c = max(c, paintRect(p, float2(0.0, 0.0), float2(t, m), f));              // E lower left
    if (s & 0x20u) c = max(c, paintRect(p, float2(0.0, m), float2(t, H), f));                // F upper left
    if (s & 0x40u) c = max(c, paintRect(p, float2(0.0, m - 0.5 * t), float2(W, m + 0.5 * t), f));   // G middle
    return c;
}

// The markings at one end of a runway, in that end's frame: s metres in from the runway's
// end along the direction of landing, w metres to the pilot's right; f the pixel footprint
// along (s, w). Threshold bars, the designator, the aiming-point bars.
float runwayEndPaint(float s, float w, float halfWidth, int designator, float2 f) {
    if (s < -f.x || s > 360.0) return 0.0;
    float aw = abs(w);
    float paint = 0.0;
    // Threshold ("piano keys"): bars 30 m long and 1.8 m wide each side of the centreline at
    // 3.6 m pitch, as many as fit inside the edge lines (four a side on 30 m, three on 23 m);
    // their average once a pixel spans one.
    if (s > 6.0 - f.x && s < 36.0 + f.x) {
        float last = clamp(floor((halfWidth - 4.15) / 3.6), 0.0, 3.0);
        float k = clamp(floor((aw - 1.35) / 3.6), 0.0, last);
        float centre = 2.25 + 3.6 * k;
        float bars = paintSpan(aw, centre - 0.9, centre + 0.9, f.y);
        bars = mix(bars, 0.5 * paintSpan(aw, 1.35, 3.15 + 3.6 * last, f.y), smoothstep(0.9, 1.8, f.y));
        paint = max(paint, bars * paintSpan(s, 6.0, 36.0, f.x));
    }
    // Designator: two digits 9 m tall from 48 m in, the first to the pilot's left.
    if (designator > 0 && s > 48.0 - f.x && s < 48.0 + kDigitH + f.x) {
        float2 g = float2(w, s - 48.0);
        float digits = max(paintDigit(designator / 10, g - float2(-0.8 - kDigitW, 0.0), f.yx),
                           paintDigit(designator % 10, g - float2(0.8, 0.0), f.yx));
        // Strokes a pixel can't hold fade to the numbers' mean coverage (about a third).
        digits = mix(digits, 0.33 * paintRect(g, float2(-0.8 - kDigitW, 0.0), float2(0.8 + kDigitW, kDigitH), f.yx),
                     smoothstep(0.45, 0.9, max(f.x / 4.0, f.y)));
        paint = max(paint, digits);
    }
    // Aiming point: a 4 m bar 45 m long either side of the centreline, 300 m in.
    if (s > 300.0 - f.x && s < 345.0 + f.x) {
        paint = max(paint, paintSpan(s, 300.0, 345.0, f.x) * paintSpan(aw, 4.5, 8.5, f.y));
    }
    return paint;
}

// Paint over a runway at (u, v) (runway frame, metres) of half length L and half width W,
// with the designators painted at its −u and +u ends; f the pixel footprint along (u, v).
float runwayPaint(float u, float v, float L, float W, int2 designators, float2 f) {
    float paint = max(runwayEndPaint(u + L, v, W, designators.x, f), runwayEndPaint(L - u, -v, W, designators.y, f));
    float s = u + L;
    // Centreline: 30 m dashes with 20 m gaps, 0.9 m wide, between the designators; their
    // 60 % average along once a pixel spans a dash.
    if (s > 66.0 && s < 2.0 * L - 66.0 && abs(v) < 0.45 + f.y) {
        float phase = fmod(s - 66.0, 50.0);
        float dash = max(paintSpan(phase, 0.0, 30.0, f.x), paintSpan(phase - 50.0, 0.0, 30.0, f.x));
        dash = mix(dash, 0.6, smoothstep(12.0, 30.0, f.x));
        paint = max(paint, dash * paintSpan(v, -0.45, 0.45, f.y));
    }
    // Edge lines 0.6 m wide, just inside the pavement's edges.
    float aw = abs(v);
    paint = max(paint, paintSpan(aw, W - 0.9, W - 0.3, f.y) * paintSpan(u, -L, L, f.x));
    return paint;
}

constant float3 kAsphalt = float3(0.085, 0.084, 0.080);      // weathered asphalt, sRGB ~82
constant float3 kAsphaltBleached = float3(0.165, 0.160, 0.148);   // oxidised, sun-bleached asphalt, sRGB ~113
constant float3 kAsphaltBase = float3(0.115, 0.100, 0.080);  // the broken-out base course: gravel and dirt
constant float3 kRunwayPaint = float3(0.60, 0.60, 0.57);     // worn white paint
constant float3 kPaintFaded = float3(0.34, 0.33, 0.31);      // paint chalked and faded by decades of sun
constant float3 kConcrete = float3(0.40, 0.385, 0.35);        // weathered concrete, sRGB ~168
constant float3 kConcreteDirty = float3(0.22, 0.205, 0.18);   // grimed, lichen-darkened concrete
constant float3 kMownGrass = float3(0.058, 0.110, 0.032);    // mown grass, sRGB ~68, 94, 50
constant float3 kMownDry = float3(0.105, 0.110, 0.045);      // sun-dried turf, sRGB ~92, 94, 60
constant float3 kRankGreen = float3(0.050, 0.082, 0.028);    // long uncut grass in leaf
constant float3 kRankStraw = float3(0.175, 0.150, 0.080);    // standing dead grass and seed heads
constant float3 kWeeds = float3(0.045, 0.075, 0.025);        // grass in the cracks
constant float3 kCrackWall = float3(0.030, 0.026, 0.021);    // a crack's dark walls, grit and old sealant
constant float3 kCrackFloor = float3(0.060, 0.050, 0.038);   // dust and soil on its floor

// The 256 gradient directions wornNoise picks from (one per 1/256 turn, centred).
constant float2 kWornGradients[256] = { float2(0.999925, 0.012272), float2(0.999322, 0.036807), float2(0.998118, 0.061321), float2(0.996313, 0.085797), float2(0.993907, 0.110222), float2(0.990903, 0.134581), float2(0.987301, 0.158858), float2(0.983105, 0.183040), float2(0.978317, 0.207111), float2(0.972940, 0.231058), float2(0.966976, 0.254866), float2(0.960431, 0.278520), float2(0.953306, 0.302006), float2(0.945607, 0.325310), float2(0.937339, 0.348419), float2(0.928506, 0.371317), float2(0.919114, 0.393992), float2(0.909168, 0.416430), float2(0.898674, 0.438616), float2(0.887640, 0.460539), float2(0.876070, 0.482184), float2(0.863973, 0.503538), float2(0.851355, 0.524590), float2(0.838225, 0.545325), float2(0.824589, 0.565732), float2(0.810457, 0.585798), float2(0.795837, 0.605511), float2(0.780737, 0.624859), float2(0.765167, 0.643832), float2(0.749136, 0.662416), float2(0.732654, 0.680601), float2(0.715731, 0.698376), float2(0.698376, 0.715731), float2(0.680601, 0.732654), float2(0.662416, 0.749136), float2(0.643832, 0.765167), float2(0.624859, 0.780737), float2(0.605511, 0.795837), float2(0.585798, 0.810457), float2(0.565732, 0.824589), float2(0.545325, 0.838225), float2(0.524590, 0.851355), float2(0.503538, 0.863973), float2(0.482184, 0.876070), float2(0.460539, 0.887640), float2(0.438616, 0.898674), float2(0.416430, 0.909168), float2(0.393992, 0.919114), float2(0.371317, 0.928506), float2(0.348419, 0.937339), float2(0.325310, 0.945607), float2(0.302006, 0.953306), float2(0.278520, 0.960431), float2(0.254866, 0.966976), float2(0.231058, 0.972940), float2(0.207111, 0.978317), float2(0.183040, 0.983105), float2(0.158858, 0.987301), float2(0.134581, 0.990903), float2(0.110222, 0.993907), float2(0.085797, 0.996313), float2(0.061321, 0.998118), float2(0.036807, 0.999322), float2(0.012272, 0.999925), float2(-0.012272, 0.999925), float2(-0.036807, 0.999322), float2(-0.061321, 0.998118), float2(-0.085797, 0.996313), float2(-0.110222, 0.993907), float2(-0.134581, 0.990903), float2(-0.158858, 0.987301), float2(-0.183040, 0.983105), float2(-0.207111, 0.978317), float2(-0.231058, 0.972940), float2(-0.254866, 0.966976), float2(-0.278520, 0.960431), float2(-0.302006, 0.953306), float2(-0.325310, 0.945607), float2(-0.348419, 0.937339), float2(-0.371317, 0.928506), float2(-0.393992, 0.919114), float2(-0.416430, 0.909168), float2(-0.438616, 0.898674), float2(-0.460539, 0.887640), float2(-0.482184, 0.876070), float2(-0.503538, 0.863973), float2(-0.524590, 0.851355), float2(-0.545325, 0.838225), float2(-0.565732, 0.824589), float2(-0.585798, 0.810457), float2(-0.605511, 0.795837), float2(-0.624859, 0.780737), float2(-0.643832, 0.765167), float2(-0.662416, 0.749136), float2(-0.680601, 0.732654), float2(-0.698376, 0.715731), float2(-0.715731, 0.698376), float2(-0.732654, 0.680601), float2(-0.749136, 0.662416), float2(-0.765167, 0.643832), float2(-0.780737, 0.624859), float2(-0.795837, 0.605511), float2(-0.810457, 0.585798), float2(-0.824589, 0.565732), float2(-0.838225, 0.545325), float2(-0.851355, 0.524590), float2(-0.863973, 0.503538), float2(-0.876070, 0.482184), float2(-0.887640, 0.460539), float2(-0.898674, 0.438616), float2(-0.909168, 0.416430), float2(-0.919114, 0.393992), float2(-0.928506, 0.371317), float2(-0.937339, 0.348419), float2(-0.945607, 0.325310), float2(-0.953306, 0.302006), float2(-0.960431, 0.278520), float2(-0.966976, 0.254866), float2(-0.972940, 0.231058), float2(-0.978317, 0.207111), float2(-0.983105, 0.183040), float2(-0.987301, 0.158858), float2(-0.990903, 0.134581), float2(-0.993907, 0.110222), float2(-0.996313, 0.085797), float2(-0.998118, 0.061321), float2(-0.999322, 0.036807), float2(-0.999925, 0.012272), float2(-0.999925, -0.012272), float2(-0.999322, -0.036807), float2(-0.998118, -0.061321), float2(-0.996313, -0.085797), float2(-0.993907, -0.110222), float2(-0.990903, -0.134581), float2(-0.987301, -0.158858), float2(-0.983105, -0.183040), float2(-0.978317, -0.207111), float2(-0.972940, -0.231058), float2(-0.966976, -0.254866), float2(-0.960431, -0.278520), float2(-0.953306, -0.302006), float2(-0.945607, -0.325310), float2(-0.937339, -0.348419), float2(-0.928506, -0.371317), float2(-0.919114, -0.393992), float2(-0.909168, -0.416430), float2(-0.898674, -0.438616), float2(-0.887640, -0.460539), float2(-0.876070, -0.482184), float2(-0.863973, -0.503538), float2(-0.851355, -0.524590), float2(-0.838225, -0.545325), float2(-0.824589, -0.565732), float2(-0.810457, -0.585798), float2(-0.795837, -0.605511), float2(-0.780737, -0.624859), float2(-0.765167, -0.643832), float2(-0.749136, -0.662416), float2(-0.732654, -0.680601), float2(-0.715731, -0.698376), float2(-0.698376, -0.715731), float2(-0.680601, -0.732654), float2(-0.662416, -0.749136), float2(-0.643832, -0.765167), float2(-0.624859, -0.780737), float2(-0.605511, -0.795837), float2(-0.585798, -0.810457), float2(-0.565732, -0.824589), float2(-0.545325, -0.838225), float2(-0.524590, -0.851355), float2(-0.503538, -0.863973), float2(-0.482184, -0.876070), float2(-0.460539, -0.887640), float2(-0.438616, -0.898674), float2(-0.416430, -0.909168), float2(-0.393992, -0.919114), float2(-0.371317, -0.928506), float2(-0.348419, -0.937339), float2(-0.325310, -0.945607), float2(-0.302006, -0.953306), float2(-0.278520, -0.960431), float2(-0.254866, -0.966976), float2(-0.231058, -0.972940), float2(-0.207111, -0.978317), float2(-0.183040, -0.983105), float2(-0.158858, -0.987301), float2(-0.134581, -0.990903), float2(-0.110222, -0.993907), float2(-0.085797, -0.996313), float2(-0.061321, -0.998118), float2(-0.036807, -0.999322), float2(-0.012272, -0.999925), float2(0.012272, -0.999925), float2(0.036807, -0.999322), float2(0.061321, -0.998118), float2(0.085797, -0.996313), float2(0.110222, -0.993907), float2(0.134581, -0.990903), float2(0.158858, -0.987301), float2(0.183040, -0.983105), float2(0.207111, -0.978317), float2(0.231058, -0.972940), float2(0.254866, -0.966976), float2(0.278520, -0.960431), float2(0.302006, -0.953306), float2(0.325310, -0.945607), float2(0.348419, -0.937339), float2(0.371317, -0.928506), float2(0.393992, -0.919114), float2(0.416430, -0.909168), float2(0.438616, -0.898674), float2(0.460539, -0.887640), float2(0.482184, -0.876070), float2(0.503538, -0.863973), float2(0.524590, -0.851355), float2(0.545325, -0.838225), float2(0.565732, -0.824589), float2(0.585798, -0.810457), float2(0.605511, -0.795837), float2(0.624859, -0.780737), float2(0.643832, -0.765167), float2(0.662416, -0.749136), float2(0.680601, -0.732654), float2(0.698376, -0.715731), float2(0.715731, -0.698376), float2(0.732654, -0.680601), float2(0.749136, -0.662416), float2(0.765167, -0.643832), float2(0.780737, -0.624859), float2(0.795837, -0.605511), float2(0.810457, -0.585798), float2(0.824589, -0.565732), float2(0.838225, -0.545325), float2(0.851355, -0.524590), float2(0.863973, -0.503538), float2(0.876070, -0.482184), float2(0.887640, -0.460539), float2(0.898674, -0.438616), float2(0.909168, -0.416430), float2(0.919114, -0.393992), float2(0.928506, -0.371317), float2(0.937339, -0.348419), float2(0.945607, -0.325310), float2(0.953306, -0.302006), float2(0.960431, -0.278520), float2(0.966976, -0.254866), float2(0.972940, -0.231058), float2(0.978317, -0.207111), float2(0.983105, -0.183040), float2(0.987301, -0.158858), float2(0.990903, -0.134581), float2(0.993907, -0.110222), float2(0.996313, -0.085797), float2(0.998118, -0.061321), float2(0.999322, -0.036807), float2(0.999925, -0.012272) };

// gradientNoise with its gradient's angle taken to the nearest 1/256 turn from a table
// instead of a cos and sin per corner: the same pattern (within 0.7° per gradient) for a
// fraction of the cost. wornNoise runs a dozen times on every pixel of old paving.
float wornGradientNoise(float2 p, uint seed) {
    float2 i = floor(p);
    float2 f = p - i;
    int2 c = int2(i);
    float2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float4 g;
    for (int k = 0; k < 4; k++) {
        int2 o = int2(k & 1, k >> 1);
        g[k] = dot(kWornGradients[detailHash(c + o, seed) >> 24], f - float2(o));
    }
    return 1.4 * mix(mix(g.x, g.y, u.x), mix(g.z, g.w, u.x), u.y);
}

// Organic noise for worn paint and the like (−1…1, ~0.3 RMS): gradient noise in four
// octaves, each turned ~37° from the last, through coordinates warped by a fifth, so
// nothing lines up with a lattice.
float wornNoise(float2 q, uint seed) {
    float2 w = q + 0.55 * float2(wornGradientNoise(q / 1.9, seed), wornGradientNoise(q / 1.9 + 5.2, seed + 1u));
    float sum = 0.0, amp = 0.55;
    float lambda = 2.6;
    for (int o = 0; o < 4; o++) {
        sum += amp * wornGradientNoise(w / lambda, seed + 2u + uint(o));
        w = kOctaveTurn * w;
        lambda *= 0.4;
        amp *= 0.5;
    }
    return sum;
}

// Asphalt aggregate (−0.5…0.5): value noise in three octaves of unrelated scale, each on a
// frame turned its own way, so no lattice direction shows even at a grazing angle.
float aggregateGrain(float2 q) {
    float2 a = float2(0.8 * q.x - 0.6 * q.y, 0.6 * q.x + 0.8 * q.y);       // 37°
    float2 b = float2(0.454 * q.x + 0.891 * q.y, -0.891 * q.x + 0.454 * q.y); // −63°
    float2 c = float2(0.966 * q.x + 0.259 * q.y, -0.259 * q.x + 0.966 * q.y); // −15°
    return 0.4 * groundNoise(a / 0.017 + 3.1) + 0.35 * groundNoise(b / 0.029 + 5.3) + 0.25 * groundNoise(c / 0.071 + 7.7) - 0.5;
}

// Unkempt grassland at p: green and straw in drifts metres to tens of metres across, darker
// tussocks, a few bare scuffs.
float3 rankGrass(float2 p, float footprint) {
    float dry = 0.55 * groundNoise(p / 13.0 + 1.3) + 0.3 * groundNoise(p / 3.7 + 8.8) + 0.15 * groundNoise(p / 41.0 + 4.2);
    float3 c = mix(kRankGreen, kRankStraw, smoothstep(0.3, 0.75, dry));
    float tussock = mix(groundNoise(p / 0.9 + 2.7), 0.5, smoothstep(0.1, 0.5, footprint));
    return c * (0.8 + 0.4 * tussock);
}

// Concrete slabs (an apron, a taxiway): 5 m panels laid square to the zone's box, their
// sealed joints; left alone, the slabs weathered unevenly and grimed, the joints opened
// and grassed, some slabs cracked across or broken at a corner, the edges crumbled back
// into the grass (only the sides of paving whose ends meet other paving). p: world xy;
// q: the structure's ageing coordinates; f: the pixel's footprint along and across.
float3 concreteSurface(StructureSample s, StructureZoneGPU z, float2 p, float2 q, float2 f, float footprint,
                       float neglect, float distance, thread float3 &n) {
    float2 g = (s.uv + z.b.xy) / kConcretePanel;     // the slabs' grid
    int2 slab = int2(floor(g));
    uint sh = structureHash(slab + int2(z.a.xy * 0.1), 61u);
    // Each slab its own shade (cement batch, curing), grime tens of metres across.
    // Each slab its own shade (cement batch, curing): faint, and gone once several slabs share
    // a pixel's worth of view, so the apron doesn't read as a checkerboard from a distance.
    float tint = 1.0 + 0.06 * (structureUnit(sh) - 0.5) * (1.0 - smoothstep(0.01, 0.05, footprint));
    // Grime and water staining in organic drifts (warped noise, nothing oval or repeating),
    // gathering towards the joints where water ran.
    float drift = wornNoise(q / 9.0, 111u);
    float grime = neglect * smoothstep(-0.15, 0.35, drift + 0.25 * wornNoise(q / 1.7, 113u));
    float3 albedo = mix(kConcrete, kConcreteDirty, 0.2 * neglect + 0.45 * grime) * tint;
    // Dark lichen spots, in colonies.
    // (Only looked up where the drift lets it grow: most of a kept or clean slab skips it.)
    float colonies = neglect * smoothstep(-0.1, 0.3, drift);
    if (colonies > 0.0) albedo *= 1.0 - 0.3 * colonies * smoothstep(0.25, 0.45, wornNoise(q / 0.6, 117u));
    // The surface weathered down to its aggregate: pale and dark stones a few millimetres to
    // a couple of centimetres across in the cement, close up only.
    float grainShows = 1.0 - smoothstep(0.006, 0.04, max(f.x, f.y));
    if (grainShows > 0.0) {
        float stones = aggregateGrain(q * 0.8) + 0.6 * aggregateGrain(groundTurn(q) * 2.3 + 1.7);
        float pits = smoothstep(0.32, 0.42, groundNoise(groundTurn(q) / 0.006 + 2.2));
        albedo *= (1.0 + (0.35 + 0.25 * neglect) * stones * grainShows) * (1.0 - 0.35 * pits * grainShows);
    }

    // Joints: distance (m) to the nearest panel edge inside the box.
    float2 c = abs(fract(g) - 0.5);
    float open;
    float joint = concreteJoint(s.uv, z.b.xy, structureSeed(z), s.upkeep, open);
    float seam = paintSpan(joint, -open, open, footprint);
    // Cracks across some of the old slabs, and corners broken off.
    float crack = 0.0;
    if (neglect > 0.0 && structureUnit(sh * 0x27d4eb2fu) < 0.45 * neglect) {
        int2 cell;
        float pair;
        float2 w = q + 0.25 * (float2(structureNoise(q / 0.7 + 1.3), structureNoise(q / 0.7 + 7.7)) - 0.5);
        float b = voronoiBorder(w / 2.3, 63u, cell, pair) * 2.3;
        if (pair < 0.5) crack = paintSpan(b, -0.6 * open, 0.6 * open, footprint);
    }
    float far = smoothstep(0.08, 0.6, footprint);
    float lines = mix(max(seam, crack), 0.02 + 0.03 * neglect, far);
    // Grit and weeds in the joints, spreading a few centimetres onto the slab.
    float weedy = neglect * smoothstep(0.35, 0.65, groundNoise(q / 2.6 + 3.3));
    float tufts = paintSpan(joint, -open - 0.04, open + 0.04, footprint)
                * mix(smoothstep(0.5, 0.75, groundNoise(q / 0.25 + 9.4)), 0.35, smoothstep(0.05, 0.3, footprint));
    albedo = mix(albedo, kCrackWall * 1.3, lines);
    albedo = mix(albedo, kWeeds, 0.6 * weedy * tufts);
    // Spalled slab corners: the slab's corner chipped out, showing aggregate.
    float corner = length(0.5 - c) * kConcretePanel;
    if (neglect > 0.0 && structureUnit(sh * 0x165667b1u) < 0.3 * neglect) {
        float chip = 1.0 - smoothstep(0.15, 0.3, corner + 0.1 * groundNoise(q / 0.06));
        albedo = mix(albedo, kAsphaltBase * 1.4, chip * (1.0 - far));
    }

    // The edges crumbled back and grassed over: all round, or only the sides (−1 marks).
    float lost = concreteEdgeLoss(s.uv, structureSeed(z), z, s.upkeep);
    if (lost > -0.3) albedo = mix(albedo, rankGrass(p, footprint), smoothstep(-0.12, 0.12, lost));
    // A faint brushed grain in the normal near the camera.
    float near = 1.0 - smoothstep(5.0, 25.0, distance);
    if (near > 0.0) {
        float2 bump = float2(groundNoise(q / 0.2) - 0.5, groundNoise(q / 0.2 + 31.0) - 0.5);
        n = normalize(n + float3(0.03 * near * bump, 0.0));
    }
    return albedo;
}

// How deep (m) the paving is broken in at q (the structure's ageing coordinates): cracks
// as narrow U-shaped slots, deeper the wider they open, and potholes down to the base course.
float pavementDepth(PavementCracks k) {
    float slot = 0.0;
    if (k.halfWidth > 0.0) {
        float deep = min(0.012 + 1.6 * k.halfWidth, 0.05);
        slot = deep * (1.0 - smoothstep(0.55 * k.halfWidth, k.halfWidth, k.distance));
    }
    return max(slot, 0.07 * k.pothole);
}
// The depth alone needs no hairlines (they are painted, not cut).
float pavementDepth(float2 q, float upkeep, float footprint) { return pavementDepth(pavementCracks(q, upkeep, footprint, false)); }

// The cracks `offset` from where k was looked up (with slopes): its crack and pothole followed
// along their slopes, a few centimetres being too short for them to bend or another crack to
// take over, mostly (PavementReliefTests). What the depth march and the sun in the cracks
// step through, and what shades the point the march finds, instead of a look-up of the whole
// crack pattern each time. The rest (width, hairlines) stays as it was at k.
PavementCracks pavementCracksAlong(PavementCracks k, float2 offset) {
    k.side += dot(k.slope, offset);
    if (k.halfWidth > 0.0) k.distance = abs(k.side);
    if (k.pit > 0.0) {
        k.edge += dot(k.edgeSlope, offset);
        k.pothole = k.edge > 0.0 ? smoothstep(0.02, 0.12, k.edge) : 0.0;
    }
    return k;
}
float pavementDepth(PavementCracks k, float2 offset) { return pavementDepth(pavementCracksAlong(k, offset)); }

// Parallax through the paving's cracks and potholes near the camera. dir: the view ray's
// run across the paving per metre it drops, in the structure's (along, across) axes;
// returns the shift of q to where the ray meets the broken paving, and through `depthOut`
// how deep that is (m). A point not over an opening stays put, so only the openings pay
// for the search; `start` is the cracks where the ray enters, which shading reuses there.
constant float kPavementDepth = 0.07;
// The longest run across the paving per metre down: past it, grazing rays step so far between
// samples that slot edges stair-step.
constant float kPavementReach = 6.0;
float2 pavementParallax(float2 q, float2 dir, float upkeep, float footprint, float jitter, thread float &depthOut,
                        thread PavementCracks &start) {
    depthOut = 0.0;
    start = pavementCracks(q, upkeep, footprint, true, true);
    float d0 = pavementDepth(start);
    if (d0 <= 0.0) return 0.0;
    // Down through the opening in even drops to the deepest the paving goes (cheap steps:
    // the crack followed along its slope).
    const int count = 16;
    float dt = kPavementDepth / float(count);
    float t = dt * jitter, prevT = 0.0, prevGap = d0;
    float gap = d0 - t;
    for (int i = 0; i < count && gap > 0.0; i++) {
        prevT = t; prevGap = gap;
        t += dt;
        gap = pavementDepth(start, dir * t) - t;   // the ray above the paving while positive
    }
    if (gap > 0.0) { depthOut = t; return dir * t; }
    float hitT = mix(prevT, t, prevGap / max(prevGap - gap, 1e-5));
    depthOut = hitT;
    return dir * hitT;
}

// Sun on a point `depth` metres down in an opening, `shift` from where `start` was looked up
// (pavementParallax's): blocked where the paving beside it rises over the ray towards the sun
// (sunDir: run per metre risen, in the structure's axes).
float pavementSun(PavementCracks start, float2 shift, float depth, float2 sunDir) {
    if (depth <= 0.002) return 1.0;
    float block = 0.0;
    const int count = 6;
    for (int i = 1; i <= count; i++) {
        float rise = depth * (float(i) - 0.5) / float(count);
        float above = depth - rise;                        // the ray's depth there
        float ground = pavementDepth(start, shift + sunDir * rise);
        // A few millimetres' allowance, so the wall the point sits on doesn't shade itself.
        block = max(block, saturate((above - ground - 0.003) / 0.006));
    }
    return 1.0 - block;
}

// The albedo of a built surface at `world` (StructureSample `s`, its zone `z`), with the
// pixel's footprint along the structure's axes from the world-space derivatives; `n`
// (the mesh's normal) gets a faint grain on asphalt near the camera. How it has aged
// follows the structure's upkeep: bleached, cracked and broken paving with faded, flaking
// paint and grass in the cracks and over the edges, and the grass strip gone to seed.
//
// Abandoned paving near the camera has depth: the view ray is followed down into the cracks
// and potholes (v: from the camera to the point, l: towards the sun, `relief` the ground
// parallax's settings, so P and --parallax off switch this off too), their walls hide their
// floors at a glance and the sun reaches into them only partway, through `sun`; the strongest
// lamp's light the same through `lamp` (lampL: towards it, 0 without one).
float3 builtSurface(int surface, StructureSample s, StructureZoneGPU z, float3 world, float3 dx, float3 dy, float distance,
                    float3 v, float3 l, float3 lampL, float jitter, ParallaxParams relief, thread float3 &n,
                    thread float &sun, thread float &lamp) {
    sun = 1.0;
    lamp = 1.0;
    float2 axis = z.a.zw, across = float2(axis.y, -axis.x);
    float2 f = float2(abs(dot(dx.xy, axis)) + abs(dot(dy.xy, axis)), abs(dot(dx.xy, across)) + abs(dot(dy.xy, across)));
    float2 p = world.xy;
    float neglect = 1.0 - s.upkeep;
    // Ageing patterns in the structure's own frame, offset per structure.
    float2 q = s.uv + structureSeed(z);
    float footprint = 0.7 * length(f);
    // How far down into a crack or pothole the view ray reaches before it meets the paving.
    float sunk = 0.0;
    // The cracks at q, once the parallax has looked them up there and left q where it was
    // (most pixels: those not over an opening), so shading needn't look them up again.
    PavementCracks cracksAtQ;
    bool haveCracks = false;
    // A grazing view stretches a pixel along the line of sight while it stays narrow across it,
    // where a slot's depth still shows: judge by their geometric mean, not the longer one.
    float slotFootprint = sqrt(f.x * f.y);
    if (surface == kSurfacePaved && neglect > 0.0 && relief.depthScale > 0.0 && slotFootprint < 0.035) {
        float fade = 1.0 - smoothstep(0.6 * relief.end, relief.end, distance);
        if (fade > 0.0) {
            float2 local = float2(dot(v.xy, axis), dot(v.xy, across));
            float2 dir = local / max(-v.z, 0.05);
            float reach = length(dir);
            if (reach > kPavementReach) dir *= kPavementReach / reach;
            // Fades out as a pixel grows towards a slot's width, before the depth reads as a dark line.
            fade *= 1.0 - smoothstep(0.012, 0.035, slotFootprint);
            float2 shift = fade * pavementParallax(q, dir, s.upkeep, footprint, jitter, sunk, cracksAtQ);
            // Shaded where the march came out: the cracks there followed from here.
            cracksAtQ = pavementCracksAlong(cracksAtQ, shift);
            haveCracks = true;
            sunk *= fade;
            q += shift;
            s.uv += shift;
            p += axis * shift.x + across * shift.y;
            if (sunk > 0.0 && l.z > 0.02) {
                float2 sunDir = float2(dot(l.xy, axis), dot(l.xy, across)) / l.z;
                float sunReach = length(sunDir);
                if (sunReach > kPavementReach) sunDir *= kPavementReach / sunReach;
                sun = mix(1.0, pavementSun(cracksAtQ, 0.0, sunk, sunDir), relief.shadow);
            }
            if (sunk > 0.0 && lampL.z > 0.02) {
                float2 lampDir = float2(dot(lampL.xy, axis), dot(lampL.xy, across)) / lampL.z;
                float lampRun = length(lampDir);
                if (lampRun > kPavementReach) lampDir *= kPavementReach / lampRun;
                lamp = mix(1.0, pavementSun(cracksAtQ, 0.0, sunk, lampDir), relief.shadow);
            }
        }
    }
    if (surface == kSurfacePaved) {
        // Patching and wear tens of metres across, slabs of resurfacing, the aggregate's speckle
        // (fading once a pixel spans it), rubber from tyres in the touchdown zones; abandoned,
        // the binder oxidised pale and uneven, with stains.
        float patches = 0.75 * groundNoise(p / 37.0 + 4.1) + 0.25 * groundNoise(p / 9.0 + 1.7);
        float bleach = neglect * smoothstep(0.15, 0.85, 0.6 * groundNoise(p / 17.0 + 3.3) + 0.4 * patches);
        float3 albedo = mix(kAsphalt, kAsphaltBleached, 0.55 * neglect + 0.45 * bleach) * (0.82 + 0.36 * patches);
        float stain = neglect * smoothstep(0.62, 0.8, groundNoise(p / 6.1 + 12.4));
        albedo *= 1.0 - 0.3 * stain;
        // Aggregate: stones a centimetre or two across (local coordinates: the world's lose
        // their centimetres to float precision this far from the origin).
        float grainShows = 1.0 - smoothstep(0.008, 0.05, max(f.x, f.y));
        if (grainShows > 0.0) {
            albedo *= 1.0 + (0.45 + 0.35 * neglect) * aggregateGrain(q) * grainShows;
        }
        float L = z.b.x, W = z.b.y;
        float fromEnd = L - abs(s.uv.x);
        float rubber = (1.0 - 0.7 * neglect) * smoothstep(150.0, 260.0, fromEnd) * (1.0 - smoothstep(550.0, 750.0, fromEnd))
                     * (1.0 - smoothstep(3.0, 8.0, abs(s.uv.y))) * (0.6 + 0.4 * groundNoise(float2(s.uv.x / 25.0, s.uv.y / 1.5)));
        albedo *= 1.0 - 0.45 * rubber;

        // Cracks: dark open lines, a pixel's share of them once thinner than it, their mean
        // darkening once a pixel spans the blocks; grass in many of them.
        PavementCracks k = haveCracks ? cracksAtQ : pavementCracks(q, s.upkeep, footprint);
        float crack = 0.0, weeds = 0.0;
        if (neglect > 0.0) {
            crack = paintSpan(k.distance, -k.halfWidth, k.halfWidth, footprint);
            // The crack's lips ravelled: a frayed band either side, chipped out (spalled) in places.
            float lipWidth = 2.5 * k.halfWidth + 0.012;
            float lips = paintSpan(k.distance, -lipWidth, lipWidth, footprint) - crack;
            if (lips > 0.0) {
                albedo *= 1.0 + 0.12 * lips * (groundNoise(groundTurn(q) / 0.04 + 1.3) - 0.3);
                // Spalls: the lip broken out in chips, showing the paler, rougher aggregate below.
                if (footprint < 0.06) {
                    float chipNoise = 0.6 * groundNoise(groundTurn(q) / 0.05 + 2.9) + 0.4 * groundNoise(groundTurn(groundTurn(q)) / 0.019 + 7.1);
                    float chips = smoothstep(0.62, 0.7, chipNoise) * (1.0 - smoothstep(0.02, 0.06, footprint));
                    albedo = mix(albedo, kAsphaltBase * (0.85 + 0.3 * groundNoise(groundTurn(q) / 0.008)), lips * chips);
                }
            }
            // Hairline branches off the main cracks, close up only.
            if (k.hairline < 1.0) crack = max(crack, 0.6 * paintSpan(k.hairline, -0.0015, 0.0015, footprint));
            // Moss and seedlings in tufts along some of the cracks (the blades stand in them).
            float near = paintSpan(k.distance, -k.halfWidth - 0.025, k.halfWidth + 0.025, footprint);
            if (near > 0.0) {
                float grown = smoothstep(0.35, 0.6, groundNoise(q / 2.9 + 6.6)) * (0.5 + 0.5 * k.heavy);
                float tufts = mix(smoothstep(0.55, 0.75, groundNoise(q / 0.3 + 4.9)), 0.3, smoothstep(0.05, 0.3, footprint));
                weeds = grown * tufts * near;
            }
            float mean = neglect * (0.03 + 0.15 * k.heavy);
            float far = smoothstep(0.08, 0.6, footprint);
            crack = mix(crack, mean, far);
            weeds = mix(weeds, 0.4 * mean, far);
            // Potholes: the base course's loose gravel and dirt.
            if (k.pothole > 0.0) albedo = mix(albedo, kAsphaltBase * (0.75 + 0.9 * aggregateGrain(q * 0.6) * grainShows + 0.15 * groundNoise(groundTurn(q) / 0.3)), k.pothole);
            // Grit and dust in the crack, a little lighter on its floor than at its walls.
            float floorShare = paintSpan(k.distance, -0.35 * k.halfWidth, 0.35 * k.halfWidth, footprint);
            float3 fill = mix(kCrackWall, kCrackFloor, floorShare / max(crack, 1e-3));
            albedo = mix(albedo, fill, crack * (1.0 - far));
            albedo *= 1.0 - 0.6 * crack * far;
            albedo = mix(albedo, kWeeds, 0.55 * weeds);
            // Down in a slot: dust and grit on the walls and floor rather than the crack's dark
            // sealant line (the depth now does the darkening), a little dimmer the deeper.
            float inSlot = smoothstep(0.002, 0.012, sunk);
            albedo = mix(albedo, kCrackFloor * (0.9 + 0.3 * groundNoise(groundTurn(q) / 0.02 + 5.1)), 0.6 * inSlot);
            albedo *= 1.0 - 0.25 * smoothstep(0.01, 0.05, sunk);
        }

        // Paint: its edges eroded a few centimetres; worn through in irregular chips with crisp
        // edges (softening only as a pixel grows), more in the wheel tracks and along cracks,
        // small flakes lifting near the bigger losses; chalky by the metre.
        int2 designators = int2(int(z.d.z) / 100, int(z.d.z) % 100);
        float paint = runwayPaint(s.uv.x, s.uv.y, L, W, designators, f + 0.08 * neglect);
        if (paint > 0.0 && neglect > 0.0) {
            // Within reach of the paint: its edges eroded by a few centimetres.
            float2 ragged = neglect * 0.03 * float2(gradientNoise(q / 0.09, 71u), gradientNoise(q / 0.09 + 3.7, 72u));
            paint = runwayPaint(s.uv.x + ragged.x, s.uv.y + ragged.y, L, W, designators, f);
        }
        if (paint > 0.0) {
            float speckle = mix(groundNoise(groundTurn(q) / 0.21 + 3.7), 0.5, smoothstep(0.03, 0.12, max(f.x, f.y)));
            float wear = (0.6 + 0.4 * groundNoise(groundTurn(p) / 2.3 + 9.1)) * (0.8 + 0.3 * speckle);
            if (neglect > 0.0) {
                float tracks = smoothstep(2.0, 3.5, abs(s.uv.y)) * (1.0 - smoothstep(5.5, 7.5, abs(s.uv.y)));
                float byCrack = (1.0 - smoothstep(0.03, 0.2, k.distance + 0.12 * gradientNoise(q / 0.23, 73u)
                                                              + 0.05 * gradientNoise(q / 0.06, 78u)))
                              * smoothstep(-0.3, 0.3, gradientNoise(q / 0.5, 79u));
                float n = wornNoise(q, 81u);
                // Higher threshold: more of the paint gone.
                float gone = mix(-0.7, -0.17, neglect) + 0.22 * tracks + 0.35 * byCrack;
                float edge = 0.015 + 2.0 * footprint;
                float keep = smoothstep(-edge, edge, n - gone);
                // Flakes: small irregular cells lifting off near the edges of the bigger losses.
                float flakeZone = 1.0 - smoothstep(0.0, 0.07, n - gone);
                if (flakeZone > 0.0 && footprint < 0.03) {
                    int2 cell;
                    float pair;
                    float2 fq = q / 0.045 + 0.4 * float2(gradientNoise(q / 0.05, 74u), gradientNoise(q / 0.05 + 9.1, 75u));
                    float border = voronoiBorder(fq, 76u, cell, pair) * 0.045;
                    float lifted = structureUnit(structureHash(cell, 77u)) < 0.4 * flakeZone ? 1.0 : 0.0;
                    keep *= 1.0 - lifted * smoothstep(0.0, 0.004 + footprint, border);
                }
                float chalk = 0.5 + 0.5 * wornNoise(q / 2.5, 91u);
                wear *= mix(1.0, keep * (0.75 + 0.25 * chalk), neglect);
            }
            float3 paintColour = mix(kRunwayPaint, kPaintFaded, neglect * mix(0.5, 0.85, saturate(0.5 + gradientNoise(q / 3.1, 92u))));
            albedo = mix(albedo, paintColour, paint * wear * (1.0 - 0.6 * rubber) * (1.0 - min(1.0, 1.5 * crack)) * (1.0 - k.pothole));
        }

        // The edges crumbled back and grassed over.
        float lost = pavementEdgeLoss(s.uv, structureSeed(z), W, L, s.upkeep);
        if (lost > -0.3) albedo = mix(albedo, rankGrass(p, footprint), smoothstep(-0.15, 0.15, lost));
        // A faint grain in the surface's normal near the camera; otherwise flat.
        float near = 1.0 - smoothstep(5.0, 25.0, distance);
        if (near > 0.0) {
            float2 bump = float2(groundNoise(q / 0.13) - 0.5, groundNoise(q / 0.13 + 31.0) - 0.5);
            n = normalize(n + float3((0.04 + 0.08 * k.pothole) * near * bump, 0.0));
        }
        return albedo;
    }
    if (surface == kSurfaceConcrete) return concreteSurface(s, z, p, q, f, footprint, neglect, distance, n);
    // Mown grass: faint light and dark bands along the runway where the mower turned, and
    // a drift in colour tens of metres across; left alone, long unkempt grass instead.
    float band = sin(3.14159265 * s.uv.y / 4.5);
    float bands = mix(smoothstep(-0.25, 0.25, band), 0.5, smoothstep(1.5, 3.0, f.y));
    float drift = groundNoise(p / 23.0 + 7.3);
    float3 albedo = kMownGrass * (0.9 + 0.2 * drift) * (0.94 + 0.12 * bands);
    albedo *= float3(1.0 + 0.12 * (groundNoise(p / 5.0) - 0.5), 1.0, 1.0);
    // Drier, straw-tinted patches where the sun burns the turf, tens of metres across.
    float dry = smoothstep(0.55, 0.85, 0.65 * groundNoise(p / 41.0 + 2.9) + 0.35 * groundNoise(p / 11.0 + 6.1));
    albedo = mix(albedo, kMownDry, 0.55 * dry);
    return mix(albedo, rankGrass(p, footprint), neglect);
}

// Mirrors Look.lit and GroundView.shade; constants come from Look.metalPrelude, the sun
// and sky from SunLight through the uniforms.
fragment float4 terrainFragment(VOut in [[stage_in]], constant Uniforms &u [[buffer(1)]],
                                texture2d<float> skyView [[texture(0)]],
                                texture2d<float> cloudMap [[texture(1)]],
                                texture2d<float> clouds [[texture(2)]],
                                texture2d<float> cloudDistance [[texture(3)]],
                                texture2d<float> cloudShadows [[texture(4)]],
                                texture2d<float, access::read> tracedSun [[texture(5), function_constant(kRayTraced)]],
                                texture2d<float> canopyMap [[texture(6)]],
                                texture2d<float> canopyCover [[texture(7)]],
                                texture2d_array<float> groundAlbedo [[texture(12)]],
                                texture2d_array<float> groundNormal [[texture(13)]],
                                texture2d<float> groundWeights0 [[texture(14)]],
                                texture2d<float> groundWeights1 [[texture(15)]],
                                texture2d<float> groundWeights2 [[texture(16)]],
                                constant float4 &floraRange [[buffer(2)]],
                                constant float4 *farStands [[buffer(5)]],
                                constant float4 *farViews [[buffer(6)]],
                                constant float4 &coverRange [[buffer(3)]],
                                constant OceanParams &ocean [[buffer(7)]],
                                constant ParallaxParams &parallax [[buffer(4)]],
                                texture2d<float> shore [[texture(9)]],
                                texture2d<float> surfWaves [[texture(10)]],
                                const device uchar *structures [[buffer(20)]],
                                texture2d<half, access::read> lampLit [[texture(21), function_constant(kRayTraced)]],
                                const device LampData *lampData [[buffer(28), function_constant(kRayTraced)]],
                                const device uint *lampTiles [[buffer(29), function_constant(kRayTraced)]],
                                constant IndoorVolumes &indoor [[buffer(17)]],
                                texture3d<half> indoorFaces [[texture(29)]],
                                texture3d<half> indoorUpDown [[texture(30)]]) {
    float3 n = normalize(in.normal);
    float slope = 1.0 - n.z;
    float h = in.world.z - u.seaLevel;
    // The height's change across the pixel for the swash's edges, here where every pixel runs.
    float heightWidth = fwidth(h);
    // The ground's footprint per pixel, for the ground textures' mips under parallax.
    float3 groundDx = dfdx(in.world), groundDy = dfdy(in.world);
    // Sun let through by the ground textures' relief (parallax self-shadowing), and the
    // strongest lamp's light the same.
    float groundSun = 1.0, groundLamp = 1.0;
    float3 l = normalize(u.sunDirection);
    // The lamps that light this pixel, from the mesh's normal; lit below with the final one.
    float3 nGeometric = n;
    LampsSeen lamps = noLamps();
    if (kRayTraced) lamps = lampsSeen(u, lampLit, lampData, lampTiles, in.position.xy, in.world, n, false);

    float3 albedo;
    float3 surface = in.world;
    // Ground under the trees drawn around the camera (out to floraRange.x): the crowns hide
    // half its sky, by the stand's canopy cover. They block its sun too: within their
    // shadow maps' range (floraRange.y, 0 without) the maps do that, and beyond
    // it the cover stands in for them, fading in where those fade out. Further out the
    // terrain colour is the canopy itself, seen from above.
    float underCanopy = 0.0, sunCover = 0.0;
    // Far forest: how much of it shows (0 near the camera), its crowns and its average.
    float forest = 0.0, crownDetail = 0.0, clumpDetail = 0.0, matGreen = 0.0, wallMix = 0.0;
    // Past the stand patches: how much their stand-in shows, and their colour and AO there.
    float farShare = 0.0;
    float4 farStand = float4(0.0), farLeaves = float4(0.0);
    float3 wallAlbedo = 0.0;
    CanopyTexel crowns, clumps, average;
    // The far ground cover (coverFarLayer): how much of the ground it shows over, its colour.
    float coverShown = 0.0;
    float coverSunlit = 1.0;
    float3 coverAlbedo = 0.0, canopyBase = 0.0;
    if (h < 0.0) {
        // The sea floor: the water shades it itself (oceanFloor), so it only shows here where
        // it peeks out at the waterline.
        albedo = kSand;
    } else {
        constexpr sampler linear(filter::linear, address::clamp_to_edge);
        float4 canopy = canopyMap.sample(linear, in.world.xy / u.cloudLayer.w);
        // A structure's zone here (StructureMap): its own surface, and no forest shading where
        // only grass may grow.
        StructureSample built = structureAt(structures, in.world.xy);
        float mown = structureMownShare(built, in.world.xy);
        bool builtGround = structurePaved(built.surface) || mown > 0.999;
        bool wooded = built.plants == kPlantsUntouched;
        // A 1×1 weight map: no communities in the bundle, so no ground textures.
        bool communities = groundWeights0.get_width() > 1;
        // The waterline's sand band only along the shore (strand and rocky shore weights),
        // as groundTexture has it: dry forest on a low plain stands on its own soil.
        float shore = communities ? saturate(2.0 * dot(groundWeights0.sample(linear, in.world.xy / u.cloudLayer.w).xy, float2(1.0))) : 1.0;
        albedo = terrainAlbedo(in.world.xy, max(h, 3.0 * (1.0 - shore)), slope, u.maxHeight, canopy, in.rock.x);
        float d = distance(u.cameraPosition, in.world);
        float near = communities && !builtGround ? 1.0 - smoothstep(kGroundNear, kGroundFar, d) : 0.0;
        if (near > 0.0) {
            float3 textured = n;
            // Interleaved gradient noise, stepped by the frame, for the parallax searches' starts.
            float2 q = in.position.xy + 5.588238 * fmod(u.frame.z, 64.0);
            float jitter = fract(52.9829189 * fract(0.06711056 * q.x + 0.00583715 * q.y));
            float reliefSun = 1.0, reliefLamp = 1.0;
            float3 ground = groundTexture(groundAlbedo, groundNormal, groundWeights0, groundWeights1, groundWeights2,
                                          in.world, 1.0 / u.cloudLayer.w, h, slope, in.rock, textured,
                                          groundDx, groundDy, normalize(in.world - u.cameraPosition), l,
                                          lamps.toStrongest, d, jitter, parallax, reliefSun, reliefLamp);
            groundSun = mix(1.0, reliefSun, near);
            groundLamp = mix(1.0, reliefLamp, near);
            albedo = mix(albedo, ground, near);
            n = normalize(mix(n, textured, near));
        }
        if (structurePaved(built.surface) || mown > 0.0) {
            int surface = structurePaved(built.surface) ? built.surface : kSurfaceMownGrass;
            float3 meshNormal = normalize(in.normal);
            // Interleaved gradient noise, stepped by the frame, for the crack search's start.
            float2 jq = in.position.xy + 5.588238 * fmod(u.frame.z, 64.0);
            float jitter = fract(52.9829189 * fract(0.06711056 * jq.x + 0.00583715 * jq.y));
            float crackSun = 1.0, crackLamp = 1.0;
            float3 surfaceAlbedo = builtSurface(surface, built, structureZones(structures)[built.zone], in.world,
                                                groundDx, groundDy, d, normalize(in.world - u.cameraPosition), l,
                                                lamps.toStrongest, jitter, parallax, meshNormal, crackSun, crackLamp);
            float share = structurePaved(surface) ? 1.0 : mown;
            groundSun = mix(groundSun, crackSun, share);
            groundLamp = mix(groundLamp, crackLamp, share);
            albedo = mix(albedo, surfaceAlbedo, share);
            n = normalize(mix(n, meshNormal, share));
        }
        if (communities && d > 30.0 && wooded) {
            float2 uv = in.world.xy / u.cloudLayer.w;
            // The share of the far albedo that is plants: terrainAlbedo's soil and rock aren't.
            // Ferns and shrubs grow over nearly all of the soil streaks on a pali wall and most
            // of what the far albedo shows as rock: the Koʻolau's walls are green nearly to the
            // crest, bare red showing in a few slides, the rock (RockCover) on the knife-edges
            // and sheerest faces left bare.
            float bare = exposure(in.world.xy);
            float soil = smoothstep(0.15, 0.35, slope) * (0.12 + 0.65 * bare);
            float rock = in.rock.x, band = in.rock.y;
            float4 weights0 = groundWeights0.sample(linear, uv);
            ForestCover f = forestCover(weights0, groundWeights1.sample(linear, uv),
                                        groundWeights2.sample(linear, uv), in.world.xy, slope,
                                        (1.0 - 0.15 * soil) * (1.0 - rock));
            // The crest band (RockCover.crestBand) has no trees: where it is wet, the summits'
            // low uluhe fern mat closes over it (its ʻuki among the blades); dry crests keep
            // their ʻaʻaliʻi shrubs and grass, about half the cover, over soil and rock.
            float dryBand = band * weights0.w, wetBand = band - dryBand;
            f.mat = max(f.mat, wetBand);
            f.cover = mix(f.cover, 0.92 * (1.0 - rock), wetBand) * (1.0 - 0.5 * dryBand);
            if (wetBand > 0.5) f.spacing = kMatSpacing;
            // Past the slope no canopy tree stands on (40°, FloraRenderer.params) the ground is
            // the wall's, whatever community the weights name.
            f.mat = max(f.mat, smoothstep(0.2, 0.28, slope));
            f.cover = max(f.cover, 0.9 * smoothstep(0.2, 0.28, slope) * (1.0 - rock));
            // Under the trees drawn one by one (to floraRange.x) the canopy is theirs; the
            // pali mat has no meshes past the ground textures.
            float treesEnd = floraRange.x > 0.0 ? smoothstep(floraRange.x - 100.0, floraRange.x, d) : 1.0;
            // On pali the mat covers the ground wherever plants grow at all (the canopy shading
            // draws its own gaps); only thin cover lets the far albedo's soil and rock through.
            // Open woodland on gentle ground keeps its soil between stands, by crown cover.
            forest = mix(f.cover, smoothstep(0.05, 0.3, f.cover), f.mat)
                * mix(treesEnd, smoothstep(30.0, 120.0, d), f.mat);
            // Nothing grows on the bare rock: the trees and patches give way to it too.
            forest *= 1.0 - smoothstep(0.2, 0.9, rock);
            // The mat is the pali's fern green, whatever soil the far albedo shows beneath.
            matGreen = f.mat;
            if (forest > 0.0) {
                float3 toEyeDir = normalize(u.cameraPosition - in.world);
                // Crowns while they span a few pixels, their average once a pixel spans them. A
                // surface seen at a grazing angle spans more of it per pixel: without that, the
                // walls' crowns alias into marbled bands.
                float footprint = d * 1.1547 / u.frame.y / max(abs(dot(n, toEyeDir)), 0.25);
                crownDetail = 1.0 - smoothstep(0.1, 0.3, footprint / f.spacing);
                // A pali wall: coloured by its shape (paliWall) over the mat's soft lumps; the
                // forest at its foot keeps its crowns, blended across where the mat takes over.
                wallMix = smoothstep(0.35, 0.65, f.mat);
                if (wallMix > 0.0) {
                    float wallOcclusion;
                    wallAlbedo = paliWall(in.world, n, in.ridge, rock, footprint, wallOcclusion);
                    CanopyTexel m = canopyMat(in.world, n, l, footprint);
                    m.albedo = 0.85 + 0.3 * (m.albedo - 1.0);
                    m.occlusion *= wallOcclusion;
                    if (wallMix < 1.0 && crownDetail > 0.0) {
                        CanopyTexel c = canopyCrowns(in.world, f, n, l);
                        crowns.albedo = mix(c.albedo, m.albedo, wallMix);
                        crowns.normal = normalize(mix(c.normal, m.normal, wallMix));
                        crowns.sun = mix(c.sun, m.sun, wallMix);
                        crowns.occlusion = mix(c.occlusion, m.occlusion, wallMix);
                        crownDetail = mix(crownDetail, 1.0, wallMix);
                    } else {
                        crowns = m;
                        crownDetail = 1.0;
                    }
                } else if (crownDetail > 0.0) crowns = canopyCrowns(in.world, f, n, l);
                // Groups of crowns four times as far apart, domed and shaded the same way,
                // carry the canopy's relief out to where single crowns are long gone.
                ForestCover g = f;
                g.spacing = 4.0 * f.spacing;
                g.cover = 0.85;
                clumpDetail = f.mat > 0.65 ? 0.0 : (1.0 - smoothstep(0.35, 0.65, f.mat)) * 1.0 - smoothstep(0.1, 0.3, footprint / g.spacing);
                if (clumpDetail > 0.0) clumps = canopyClumps(in.world.xy + 17.0, g, n, l);
                average = canopyAverage(f, n, l, toEyeDir);
                // Where the stand patches thin out and end (floraRange.z; FloraShaders' floraPatches
                // drops each cell somewhere in the last quarter), the canopy takes over their look:
                // their communities' mean colour and occlusion, lit as their leaves are.
                float R = floraRange.z;
                farShare = R > 0.0 ? saturate((d / R - 0.75) / 0.25) : 1.0;
                if (farShare > 0.0) {
                    float4 g0 = groundWeights0.sample(linear, uv), g1 = groundWeights1.sample(linear, uv),
                           g2 = groundWeights2.sample(linear, uv);
                    float w[11] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w, g2.x, g2.y, g2.z };
                    // The coarsest level's stands as seen from here: its views either side
                    // of the direction to the eye (FloraRenderer.patchViewStats).
                    float3 e = max(toEyeDir, float3(-1.0, -1.0, 0.0));
                    float3 a = e / max(abs(e.x) + abs(e.y) + e.z, 1e-6);
                    float2 gv = (float2(a.x + a.y, a.x - a.y) * 0.5 + 0.5) * float(\(FloraRenderer.impostorGrid - 1));
                    int2 c0 = clamp(int2(floor(gv)), int2(0), int2(\(FloraRenderer.impostorGrid - 2)));
                    float2 fv = saturate(gv - float2(c0));
                    float total = 0.0;
                    for (int i = 0; i < 11; i++) {
                        float k = w[i] * farStands[11 + i].x;
                        if (k < 1e-3) continue;
                        float4 colour = 0.0, leaves = 0.0;
                        for (int q = 0; q < 4; q++) {
                            int2 c = c0 + int2(q & 1, q >> 1);
                            float b = (q & 1 ? fv.x : 1.0 - fv.x) * (q & 2 ? fv.y : 1.0 - fv.y);
                            int at = 2 * (i * \(FloraRenderer.impostorViews) + c.x + \(FloraRenderer.impostorGrid) * c.y);
                            colour += b * farViews[at];
                            leaves += b * farViews[at + 1];
                        }
                        farStand += k * colour;
                        farLeaves += k * leaves;
                        total += k;
                    }
                    if (total > 1e-4) farLeaves /= total;
                    if (total > 1e-4) farStand /= total;
                    else farShare = 0.0;
                }
                // Stands and gaps ~100 m across (sixteen crowns), which still show as a
                // velvety mottle on a wall many kilometres off.
                ForestCover st = f;
                st.spacing = 16.0 * f.spacing;
                st.cover = 0.85;
                float standDetail = f.mat > 0.65 ? 0.0 : (1.0 - smoothstep(0.35, 0.65, f.mat)) * 1.0 - smoothstep(0.1, 0.3, footprint / st.spacing);
                if (standDetail > 0.0) {
                    CanopyTexel stands = canopyClumps(in.world.xy + 53.0, st, n, l);
                    float k = 0.6 * standDetail;
                    average.normal = normalize(mix(average.normal, stands.normal, k));
                    average.sun *= mix(1.0, stands.sun, k);
                    average.albedo *= mix(1.0, stands.albedo.x / 1.2, k);
                }
                if (clumpDetail > 0.0) {
                    float k = 0.6 * clumpDetail;
                    average.normal = normalize(mix(average.normal, clumps.normal, k));
                    average.sun *= mix(1.0, clumps.sun, k);
                    average.albedo *= mix(1.0, clumps.albedo.x / 1.2, k);
                    average.occlusion *= mix(1.0, clumps.occlusion, k);
                }
            }
        }
        // The canopy's own colour (below) comes from the ground's far albedo, not the grass's.
        canopyBase = albedo;
        // The ground cover past its blades, out to the horizon (coverFarLayer): where the
        // blades thin out (coverRange: their full-density distance, their end, 1 if drawn) the
        // ground takes on what they hide of it, more the more slanting the view.
        // (Not where the far forest's canopy hides the ground altogether.)
        if (communities && forest < 0.995 && built.plants != kPlantsNone) {
            float2 uv = in.world.xy / u.cloudLayer.w;
            // Exactly as the blades thin out (coverCull's keep), so the two add up to the full
            // field: started sooner, the layer brightens the ground between still-dense blades.
            float handoff = smoothstep(coverRange.x, 0.94 * coverRange.y, d);
            if (coverRange.z <= 0.0) handoff = smoothstep(17.5, 50.0, d);
            if (handoff > 0.0) {
                float3 toEyeDir = (u.cameraPosition - in.world) / max(d, 1e-3);
                float cosZenith = saturate(dot(nGeometric, toEyeDir));
                float slopeTan = sqrt(max(1.0 - nGeometric.z * nGeometric.z, 0.0)) / max(nGeometric.z, 0.05);
                float footprint = d * 1.1547 / u.frame.y / max(cosZenith, 0.1);
                float shade = canopyCover.sample(linear, uv).r;
                float grassUpkeep;
                float grass = structureGrassShare(structures, in.world.xy, grassUpkeep);
                float4 cw0 = groundWeights0.sample(linear, uv), cw1 = groundWeights1.sample(linear, uv);
                float4 cw2 = groundWeights2.sample(linear, uv);
                // The crest band's ʻuki and the bare rock's gaps, as the blades and clusters have them.
                if (built.structure < 0) coverCrestWeights(cw0, cw1, cw2, in.rock.y * (1.0 - cw0.w));
                CoverLayer c = coverFarLayer(in.world.xy, cw0, cw1, cw2, mown, built.structure >= 0 ? built.upkeep : grassUpkeep,
                                             grass, slopeTan, shade, h, cosZenith, footprint);
                if (built.structure < 0) c.cover *= 1.0 - grassCleared(in.rock.x);
                if (c.cover > 0.0) {
                    float3 grass = coverFarDetail(c, in.world.xy, cosZenith, footprint, u.cloudWind, u.cloudLayer.z,
                                                 -toEyeDir, l, u.cameraPosition.z - in.world.z);
                    coverShown = c.cover * handoff;
                    coverAlbedo = grass * c.occlusion;
                    coverSunlit = c.sunlit;
                    albedo = mix(albedo, coverAlbedo, coverShown);
                    // The soil's relief and its self-shadowing are under the grass, and the
                    // blades stand upright whatever the slope: lit as the blades are, mostly
                    // from above, not as the ground they stand on.
                    n = normalize(mix(n, normalize(mix(nGeometric, float3(0.0, 0.0, 1.0), 0.75)), coverShown));
                    groundSun = mix(groundSun, 1.0, coverShown);
                    groundLamp = mix(groundLamp, 1.0, coverShown);
                }
            }
        }
        float nearby = 1.0 - smoothstep(floraRange.x - 100.0, floraRange.x, d);
        if (nearby > 0.0 && wooded) underCanopy = nearby * canopyCover.sample(linear, in.world.xy / u.cloudLayer.w).r;
        sunCover = underCanopy * smoothstep(floraRange.y - kTreeShadowFade, floraRange.y, d);
    }

    // Swash (swashSand): the sheet of water running up the sand and draining back, sand it
    // covered lately darker, foam stranded along the highest line. Beyond ~150 m a pixel spans
    // many swashes: an even wet band with a thin white line at its top.
    float stranded = 0.0, sheet = 0.0, lace = 0.0, sheetDepth = 0.0;
    float2 sheetRipple = 0.0;
    if (h < 2.0) {
        constexpr sampler bilinear(filter::linear, address::clamp_to_edge);
        float4 shoreTexel = shoreAt(shore, in.world.xy / u.cloudLayer.w);
        if (shoreTexel.r > -kSwashReach && shoreTexel.r < 40.0) {
            // The waves' clock and height where they reach the sand, and up-beach (the water's
            // vertices read the same, oceanSwash).
            float hs;
            float2 up;
            float3 clock = swashClockAt(ocean, shore, surfWaves, u.cloudLayer.w, in.world.xy, shoreTexel, hs, up);
            float d = distance(u.cameraPosition, in.world);
            float far = smoothstep(150.0, 300.0, d);
            float front = 0.0, runup = 0.0;
            float drift = surfSetDrift(in.world.xy);
            // The swash's edges are contours of the sand's height, which is planar over each of
            // the mesh's triangles: on a nearly flat one a centimetre of the front's rise swept
            // the edge across the whole triangle within a frame or two (flickering facets). A few
            // centimetres of micro-relief keep the edges ragged and moving smoothly.
            float2 relief = in.local - floor(in.local / 4096.0) * 4096.0;
            float hSwash = h + 0.05 * (swashNoise(relief / 0.9 + 4.4) - 0.5) + 0.04 * (swashNoise(relief / 3.3 + 1.7) - 0.5);
            float4 sand = far < 1.0 ? swashSand(ocean, hs, clock.x, clock.y, in.world.xy, hSwash, ocean.time.x, drift, front, runup)
                                    : float4(0.0);
            float band = swashRunup(ocean, hs, clock.y, in.world.xy, 0.0, drift) / 0.55;    // the highest typical run-up
            // A swash runs a few metres up a sloping beach, not across a flat near sea level: spent
            // by a few tens of metres inland of the (smoothed, overview-scale) shoreline. Not from
            // the slope: per triangle, that would show the mesh's facets.
            float reach = 1.0 - smoothstep(25.0, 60.0, -shoreTexel.r);
            // What the waves wash is bare sediment (no litter, no cover) on gentle slopes,
            // the same sand the water shows beneath it (oceanFloor).
            float washed = reach * (1.0 - smoothstep(0.5 * band, band + 0.3, h)) * (1.0 - smoothstep(0.1, 0.25, slope));
            albedo = mix(albedo, kSand, washed);
            float meanWet = 1.0 - smoothstep(0.5 * band, band, h);
            float wet = reach * mix(sand.x, 0.7 * meanWet, far);
            albedo *= mix(float3(1.0), kWetSand, wet);
            // The sheet rolling up the beach and back (swashSheet): its leading bore, the foam it
            // carries, its thickness and moving ripples, up-beach.
            float footprint = d * 1.1547 / u.frame.y;
            float4 water = far < 1.0 ? swashSheet(ocean, hs, clock.y, in.world.xy, in.local - floor(in.local / 4096.0) * 4096.0, sand.z, front, runup, sand.w, up, footprint,
                                                  ocean.time.x, heightWidth, sheetRipple) : float4(0.0);
            sheet = reach * (1.0 - far) * water.x;
            lace = sheet * max(water.y, water.z);
            sheetDepth = water.w;
            // Strands 0.6 m across, faded to their mean (~0.4) well before a pixel spans them, so
            // they don't alias into blotches; the far line soft, as the mesh's heights are there.
            // Close up, a ragged lace of bubbles through them (a soft band of white a
            // quarter metre wide, as before, read as a smear on the sand at one's feet).
            // (Only where there is stranded foam, and near enough to see it.)
            float bubbles = 0.45;
            if (sand.y > 0.002 && d < 8.0) {
                float2 wobble = float2(swashNoise(relief / 0.4), swashNoise(relief / 0.4 + 7.7));
                float web = 1.0 - smoothstep(0.3, 0.55, foamCells(relief / 0.14 + 2.3 + 0.6 * wobble));
                bubbles = mix(web * smoothstep(0.15, 0.45, swashNoise(relief / 0.35 + 5.1)), 0.45, smoothstep(2.0, 8.0, d));
            }
            float strands = mix(smoothstep(0.35, 0.7, groundNoise(in.world.xy / 0.6 + 8.1)) * bubbles, 0.4, smoothstep(15.0, 60.0, d));
            stranded = reach * (0.8 * sand.y * strands * (1.0 - far) + 0.2 * far * (1.0 - smoothstep(0.0, 0.08, abs(h - band))));

        }
    }

    float skyVisibility = saturate(in.light.x);
    float nDotL = saturate(dot(n, l));
    // Grass lit as a layer: its leaves face every way, wrapped as the blades are (coverFragment).
    if (coverShown > 0.0) nDotL = mix(nDotL, saturate((dot(n, l) + 0.4) / 1.4), coverShown);
    // Cloud shadows drifting over the terrain; under thick cloud no ray is worth tracing.
    float cloudSun = cloudSunlight(u, cloudShadows, surface);
    float sunVisibility = 0.0;
    if (nDotL > 0.0 && l.z > -0.01 && cloudSun > 0.01) {
        // Traced per pixel by sunShadow, over the surface this pixel shows.
        if (kRayTraced) {
            sunVisibility = tracedSunAt(tracedSun, uint2(in.position.xy));
        } else {
            sunVisibility = horizonSun(in, l);
        }
    }
    sunVisibility *= cloudSun * groundSun;
    sunVisibility *= mix(1.0, coverSunlit, coverShown);
    // Sunflecks get through gaps in the crowns; the sky is half hidden by them.
    sunVisibility *= 1.0 - 0.85 * sunCover;
    // Under a building's roof, only the light its door lets in.
    float shelter = buildingShelter(structures, in.world + float3(0.0, 0.0, 0.2));
    shelter *= walkerSkyOcclusion(u, in.world, n);
    float3 color = litSurface(u, albedo, n, nDotL, sunVisibility, skyVisibility, (1.0 - 0.5 * underCanopy) * shelter, cloudSun);
    float3 lamp = float3(0.0);
    if (kRayTraced) lamp = lampsOn(u, lamps, in.world, n, nGeometric, false, groundLamp);
    color += lampAlbedo(u, albedo) * lamp;
    // The light of a building's own lamps spilling out of its doors and windows (IndoorLight).
    color += albedo * indoorLight(indoor, indoorFaces, indoorUpDown, in.world, n).lamp;
    if (coverShown > 0.0) {
        // Sun through the grass looking towards a low sun, as through the blades' tips
        // (coverFragment), over the share of the view they fill.
        float back = saturate(dot(normalize(in.world - u.cameraPosition), l));
        float low = 1.0 - smoothstep(0.2, 0.7, l.z);
        color += coverAlbedo * u.sunRadiance * (0.35 * sunVisibility * back * back * low * coverShown);
    }
    if (forest > 0.0) {
        // Foliage colour: the community's canopy, and on pali the fern green outright,
        // whatever soil the far albedo shows beneath; hue drifting over tens of metres.
        float drift = groundNoise(in.world.xy / 61.0 + 2.3);
        float3 fern = kCliffGreen * float3(0.9 + 0.25 * drift, 1.0, 0.9 + 0.2 * (1.0 - drift));
        float3 plants = mix(canopyBase, fern, saturate(2.0 * matGreen)) * (0.9 + 0.2 * drift);
        plants = mix(plants, wallAlbedo, wallMix);
        // The canopy lit like the ground beneath, with its crowns' normals, colour, shade and
        // occlusion; crowns and their average blended by how many fit in a pixel.
        float3 canopy = litSurface(u, plants * average.albedo, average.normal, saturate(dot(average.normal, l)),
                                   sunVisibility * average.sun, skyVisibility, average.occlusion, cloudSun);
        if (crownDetail > 0.0) {
            float3 detail = litSurface(u, plants * crowns.albedo, crowns.normal, saturate(dot(crowns.normal, l)),
                                       sunVisibility * crowns.sun, skyVisibility, crowns.occlusion, cloudSun);
            canopy = mix(canopy, detail, crownDetail);
        }
        // Past the stand patches, their stand-in: the patches' colour, with the crowns' relief
        // and shade, lit with the leaves' wrap and the sun shining through them toward the eye
        // (floraImpostorFragment). The pali mat keeps its own look.
        float far = farShare * (1.0 - wallMix);
        if (far > 0.0) {
            // As a voxel of canopy: how the leaves the eye's rays meet face (their mean
            // normal, tilted with the ground, shorter the more they vary). A spread of
            // normals lights more evenly than one; their mean turns with the view, so the
            // sunlit and shaded sides of the crowns show as they would.
            float3 stand = farStand.rgb * average.albedo;
            float spread = length(farLeaves.xyz);
            float3 leafNormal = normalize(farLeaves.xyz / max(spread, 1e-3) + average.normal - float3(0.0, 0.0, 1.0));
            // Leaves facing every way over the sky's half: on average half as turned to the sun
            // as the ground.
            float diffuse = saturate((0.5 * dot(average.normal, l) + 0.6) / 1.6);
            float wrap = mix(diffuse, saturate((dot(leafNormal, l) + 0.6) / 1.6), saturate(spread));
            float lit = sunVisibility * mix(1.0, average.sun, 0.5);
            float ao = farLeaves.w * sqrt(average.occlusion);
            float3 shaded = litSurface(u, stand, leafNormal, wrap, lit, skyVisibility, ao, cloudSun);
            float back = saturate(dot(normalize(in.world - u.cameraPosition), l));
            shaded += stand * u.sunRadiance * (0.25 * lit * back * back * ao);
            canopy = mix(canopy, shaded, far);
        }
        if (kRayTraced) canopy += lampAlbedo(u, plants * average.albedo)
                                  * lampsOn(u, lamps, in.world, average.normal, nGeometric, false, 1.0);
        color = mix(color, canopy, forest);
    }

    if (sheet > 0.0) {
        // The sand through a few centimetres of water: tinted and dimmed by its thickness (the
        // sea's absorption), the sky reflected off the moving ripples (Fresnel), and the sun's
        // glint on them.
        float3 v = normalize(u.cameraPosition - in.world);
        float3 film = normalize(float3(-sheetRipple, 1.0));
        float nv = saturate(dot(film, v));
        float fresnel = waterFresnel(nv);
        float3 path = ocean.absorption.rgb * (2.0 * sheetDepth / max(nv, 0.2));
        float3 under = color * exp(-path) + float3(0.02, 0.06, 0.06) * (1.0 - exp(-8.0 * sheetDepth)) * skyIrradiance(u, film);
        float3 sky = skyAbove(skyView, reflect(-v, film));
        float3 hv = normalize(l + v);
        float glint = pow(saturate(dot(hv, film)), 300.0) * 30.0 * fresnel;
        float3 water = under * (1.0 - fresnel) + sky * fresnel + u.sunRadiance * (glint * sunVisibility);
        color = mix(color, water, sheet);
    }
    float foamy = max(stranded, lace);
    if (foamy > 0.0) {
        float3 white = 0.85 * (u.sunRadiance * (saturate(l.z) * sunVisibility) + skyIrradiance(u, float3(0.0, 0.0, 1.0)));
        color = mix(color, white, saturate(foamy));
    }
    return finishSurface(u, skyView, clouds, cloudDistance, color, in.world, in.position.xy);
}

// Depth prepass with ray-traced shadows: the surface each pixel shows (world position,
// and its normal as a packed octahedral pair) for sunShadow. The ocean draws over the
// sea floor's (oceanSurface).
// The normal's lowest bit marks tree pixels (FloraShaders), which stand above the ground
// the horizon map describes.
constant uint kTreeSurface = 1u;
// Bit 16 (the y component's lowest) marks impostor pixels, whose flat quads stand inside
// their own tree's crown.
constant uint kImpostorSurface = 1u << 16;
float2 octEncode(float3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    float2 o = n.xy;
    if (n.z < 0.0) o = (1.0 - abs(n.yx)) * select(float2(-1.0), float2(1.0), n.xy >= 0.0);
    return o;
}

float3 octDecode(float2 o) {
    float3 n = float3(o, 1.0 - abs(o.x) - abs(o.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * select(float2(-1.0), float2(1.0), n.xy >= 0.0);
    return normalize(n);
}

fragment uint4 terrainSurface(VOut in [[stage_in]], constant Uniforms &u [[buffer(1)]]) {
    float3 n = normalize(in.normal);
    float3 p = in.world;
    return uint4(as_type<uint>(p.x), as_type<uint>(p.y), as_type<uint>(p.z), pack_float_to_snorm2x16(octEncode(n)) & ~(kTreeSurface | kImpostorSurface));
}

// Sun visibility (without cloud) for every terrain pixel, traced in a compute pass over the
// prepass surface rather than in the shading pass: there, tiny distant triangles leave
// most of each 2×2 quad as helper lanes that trace rays too.
struct SunSurface {
    float3 p;
    float3 n;
    bool sky;
    bool tree;
    bool impostor;
};

SunSurface sunSurface(texture2d<uint, access::read> surface, depth2d<float, access::read> depth, uint2 g) {
    SunSurface s;
    s.sky = depth.read(g) >= 1.0;
    uint4 v = surface.read(g);
    s.p = float3(as_type<float>(v.x), as_type<float>(v.y), as_type<float>(v.z));
    s.n = octDecode(unpack_snorm2x16_to_float(v.w));
    s.tree = (v.w & kTreeSurface) != 0;
    s.impostor = (v.w & kImpostorSurface) != 0;
    return s;
}

// Height under xy of the overview mesh the rays are traced against: vertices at cell
// centres, each quad split along its (i, j)–(i+1, j+1) diagonal (Grid.meshHeight).
float shadowMeshHeight(texture2d<float, access::read> heights, float2 xy, float domain) {
    int2 size = int2(heights.get_width(), heights.get_height());
    float2 uv = clamp(xy / domain * float2(size) - 0.5, float2(0.0), float2(size - 1));
    int2 c = min(int2(uv), max(size - 2, int2(0)));
    int2 c1 = min(c + 1, size - 1);
    float2 f = uv - float2(c);
    float a = heights.read(uint2(c)).r, b = heights.read(uint2(c1.x, c.y)).r;
    float e = heights.read(uint2(c.x, c1.y)).r, d = heights.read(uint2(c1)).r;
    return f.x >= f.y ? a + f.x * (b - a) + f.y * (d - b) : a + f.y * (e - a) + f.x * (d - e);
}

// ---- Tree shadows: cascaded shadow maps (FloraRenderer.renderShadows) ----

// One cascade, as ShadowCascades.Cascade: clip-space rows for a camera-relative point
// (x, y across the map, Metal clip space; z its depth, 0 nearest the sun), and its sizes.
struct TreeCascade {
    float4 x;
    float4 y;
    float4 z;
    float4 info;            // texel (m), depth range (m), split distance (m), half-width (m)
};

constant int kTreeCascades = 3;

struct TreeShadows {
    TreeCascade cascades[kTreeCascades];
    float4 range;           // shadow range (m), then each cascade's side over the map array's
};

// A lamp's shadow map (BeamUniforms): a perspective view from the middle of the walker's two
// eyes (HeadlampShadows), or one side of a floodlight's surroundings (FloodlightShadows).
struct BeamShadow {
    float4x4 matrix;        // camera-relative → the map's clip space
    float4 origin;          // camera-relative; w: 1 if the map was drawn
    float4 axis;            // along the beams; w: the map's half width at 1 m
    float4 right;           // across the map; w: the light's half width (m)
    float4 up;              // up the map; w: the light's half height (m)
    float4 range;           // near, far (m), the map's side (texels)
    float4 offsets;         // how near a blocker is searched for; how far towards the lamp a tree's
                            // pixel and a far tree's picture are looked up (m; 0: picture unshadowed);
                            // how dark the floodlight's grass map shades
};

// The floodlight's (FloodlightShadows.Uniforms): four sides and down, and the grass near the
// camera.
struct FloodShadow {
    BeamShadow faces[5];
    BeamShadow grass;
};

// Half the sun's disc (0.53° across), radians.
constant float kSunRadius = 0.00463;
// Occluders further than this above a receiver are not searched for (metres along the sun).
constant float kBlockerReach = 30.0;
// Light that still gets through a crown's shadow: leaves pass ~10% (green) and the LOD
// meshes' cluster cards close gaps a real crown has.
constant float kCrownLeak = 0.15;
// Penumbrae this many times the sun disc's (1: as wide as the disc makes them).
constant float kPenumbraScale = 1.0;

constant float2 kPoisson[16] = {
    float2(-0.94201624, -0.39906216), float2(0.94558609, -0.76890725), float2(-0.09418410, -0.92938870),
    float2(0.34495938, 0.29387760), float2(-0.91588581, 0.45771432), float2(-0.81544232, -0.87912464),
    float2(-0.38277543, 0.27676845), float2(0.97484398, 0.75648379), float2(0.44323325, -0.97511554),
    float2(0.53742981, -0.47373420), float2(-0.26496911, -0.41893023), float2(0.79197514, 0.19090188),
    float2(-0.24188840, 0.99706507), float2(-0.81409955, 0.91437590), float2(0.19984126, 0.78641367),
    float2(0.14383161, -0.14100790) };

// Sun the trees let through at camera-relative p in cascade c: a blocker search finds how
// far above the receiver the leaves are, which sets the penumbra (PCSS), then a rotated
// Poisson disc of hardware-filtered comparisons. Trunks meeting the ground stay sharp, the
// shadow of a crown 15 m up softens over ~0.2 m. `offset`: the normal offset's direction;
// `share`: the cascade's side over the map array's (it draws into that corner).
float cascadeSun(depth2d_array<float> maps, TreeCascade k, uint c, float share, float3 p, float3 offset, float2x2 spin) {
    float texel = k.info.x, range = k.info.y, width = 2.0 * k.info.w / share;
    p += offset * (1.5 * texel);
    float3 q = float3(dot(k.x.xyz, p) + k.x.w, dot(k.y.xyz, p) + k.y.w, dot(k.z.xyz, p) + k.z.w);
    float2 uv = float2(0.5 + 0.5 * q.x, 0.5 - 0.5 * q.y) * share;
    float depth = q.z - texel / range;  // constant bias: one texel
    constexpr sampler nearest(filter::nearest, address::clamp_to_edge);
    float search = max(kSunRadius * kBlockerReach, 1.5 * texel) / width;
    float blockers = 0.0, found = 0.0;
    for (int i = 0; i < 8; i++) {
        float d = maps.sample(nearest, uv + spin * kPoisson[2 * i] * search, c, level(0));
        if (d < depth) {
            blockers += d;
            found += 1.0;
        }
    }
    if (found == 0.0) return 1.0;
    float gap = (depth - blockers / found) * range;  // metres from the leaves to the receiver
    float radius = max(gap * kSunRadius * kPenumbraScale, 0.75 * texel) / width;
    // Deep in shadow: every tap of the search found leaves over an area wider than the
    // penumbra. Most of a closed forest's floor, which then skips the filter.
    if (found == 8.0 && radius < 0.7 * search) return 0.0;
    constexpr sampler compare(filter::linear, compare_func::less_equal, address::clamp_to_edge);
    float lit = 0.0;
    for (int i = 0; i < 16; i++) lit += maps.sample_compare(compare, uv + spin * kPoisson[i] * radius, c, depth, level(0));
    return lit / 16.0;
}

// Sun the trees let through at world point p, `distance` from the camera: the cascade by
// distance, blending into the next over the last fifth of each, and fading out over the
// last kTreeShadowFade metres of the range, where the canopy stand-in takes over.
float treeSunlight(constant Uniforms &u, constant TreeShadows &t, depth2d_array<float> maps, float3 p, float3 offset,
                   float distance, float2 pixel) {
    float range = t.range.x;
    if (distance >= range) return 1.0;
    float a = 6.2831853 * fract(52.9829189 * fract(dot(pixel, float2(0.06711056, 0.00583715))));
    float2x2 spin = float2x2(float2(cos(a), sin(a)), float2(-sin(a), cos(a)));
    float3 rel = p - u.cameraPosition;
    uint c = distance < t.cascades[0].info.z ? 0u : (distance < t.cascades[1].info.z ? 1u : 2u);
    float v = cascadeSun(maps, t.cascades[c], c, t.range[c + 1u], rel, offset, spin);
    if (c + 1u < uint(kTreeCascades)) {
        float split = t.cascades[c].info.z;
        float next = saturate((distance - 0.8 * split) / (0.2 * split));
        if (next > 0.0) v = mix(v, cascadeSun(maps, t.cascades[c + 1u], c + 1u, t.range[c + 2u], rel, offset, spin), next);
    }
    v = kCrownLeak + (1.0 - kCrownLeak) * v;
    return mix(v, 1.0, smoothstep(range - kTreeShadowFade, range, distance));
}

// −1 where only rays can tell; otherwise the answer (sky, facing away, under thick cloud,
// or decided by the horizon map). `crown`: a tree pixel standing clear above the shadow mesh.
float sunWithoutRays(constant Uniforms &u, SunSurface s, bool crown, float3 l,
                     texture2d_array<float, access::read> horizons, texture2d<float> cloudShadows) {
    if (s.sky) return 1.0;
    // Leaves are two-sided and pass light through: a tree pixel facing away still counts.
    if ((!s.tree && dot(s.n, l) <= 0.0) || l.z <= -0.01 || cloudSunlight(u, cloudShadows, s.p) <= 0.01) return 0.0;
    // The horizon map comes from the same mesh the rays trace, so where it puts the sun
    // well clear of every nearby horizon, or well below them all, the rays would only
    // agree with it; the slack covers the drawn surface sitting off the coarse mesh.
    int side = int(horizons.get_width());
    uint2 cell = uint2(clamp(int2(s.p.xy / u.cloudLayer.w * float(side)), int2(0), int2(side - 1)));
    float2 bounds;
    horizonMargin(horizons.read(cell, 0) * M_PI_2_F, horizons.read(cell, 1) * M_PI_2_F,
                  horizons.read(cell, 2) * M_PI_2_F, horizons.read(cell, 3) * M_PI_2_F, l, bounds);
    if (bounds.x > kSunConeWidest) return 1.0;
    // A crown 15–25 m up can still see a sun the ground's horizon already hides. Below the
    // shadow mesh (a valley floor the coarse mesh bridges over) a ray would start under the
    // ridges and pass out through their backs, so trunks and low leaves there count as ground.
    if (bounds.y < -kSunConeWidest && !crown) return 0.0;
    return -1.0;
}

// How far a ray from s towards the sun can still meet a building: until it has climbed above
// the tallest one. 0 when the pixel is out of reach of every building's shadow at this sun.
float buildingRayLength(const device uchar *structures, SunSurface s, float3 l) {
    uint count = structureBuildingCount(structures);
    bool close = false;
    float highest = 0.0;
    float run = length(l.xy) / max(l.z, 0.03);
    for (uint i = 0u; i < count; i++) {
        BuildingGPU g = structureBuilding(structures, i);
        float top = g.b.z + g.b.w + g.c.x;
        highest = max(highest, top);
        float reach = min(max(top - s.p.z, 0.0) * run, 800.0);
        float2 q = buildingLocal(g, s.p.xy);
        close = close || length(max(abs(q) - g.b.xy - 1.0, 0.0)) <= reach + 1.0;
    }
    if (!close) return 0.0;
    // Along the ray rather than straight up, with slack for the rays across the sun's disc.
    return min(1.1 * (highest - s.p.z + 1.0) / max(l.z, 0.03) + 1.0, 2000.0);
}

// Sun through the buildings (BuildingRenderer's acceleration structure) for a pixel within
// `length` of one along the sun (buildingRayLength). Two rays across the sun's disc, like the
// terrain's, leaving 2 cm off the surface.
float buildingSun(primitive_acceleration_structure buildings, float3 buildingOrigin,
                  SunSurface s, float3 l, float length, float2 pixel) {
    float3 t = normalize(cross(l, abs(l.z) < 0.9 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0)));
    float3 b = cross(l, t);
    float spin = 6.2831853 * fract(52.9829189 * fract(dot(pixel, float2(0.06711056, 0.00583715))));
    // The buildings' triangles are stored relative to buildingOrigin, where floats keep
    // their millimetres (world coordinates tens of kilometres out only keep 4 mm).
    float3 origin = s.p - buildingOrigin + s.n * 0.02;
    intersector<triangle_data> isect;
    isect.accept_any_intersection(true);
    float lit = 0.0;
    for (int k = 0; k < 2; k++) {
        float a = float(k) * M_PI_F + spin;
        float3 d = normalize(l + (t * cos(a) + b * sin(a)) * kSunConeRadius);
        ray shadowRay(origin, d, 0.005, length);
        if (isect.intersect(shadowRay, buildings).type == intersection_type::none) lit += 1.0;
    }
    return 0.5 * lit;
}

// sunShadow's blue for a pixel whose terrain ray was skipped because a building hides the sun.
constant float kTerrainSkipped = 0.25;

// The buildings' sun at a pass 1 pixel from the pass 0 pixels of the 2×2 blocks touching it
// (buildingSunPass's), or −1 where they don't settle it: one of them with no building near,
// on another surface, or the four disagreeing or in a penumbra (a shadow's edge, which the
// pixel traces for itself).

float sharedBuildingSun(texture2d<uint, access::read> surface, depth2d<float, access::read> depth,
                        texture2d<float, access::read_write> out, SunSurface s, uint2 g, uint2 size, float distance,
                        uint spacing) {
    uint2 base = g & ~(spacing - 1u);
    uint2 off = select(uint2(0u), uint2(spacing), (g & (spacing - 1u)) != 0u);
    uint2 last = (size - 1u) & ~(spacing - 1u);
    uint2 corners[4] = { min(base, last), min(base + uint2(off.x, 0u), last), min(base + uint2(0u, off.y), last),
                         min(base + off, last) };
    float first = -1.0;
    for (int k = 0; k < 4; k++) {
        float c = out.read(corners[k]).r;
        if (c < 0.0 || (c > 0.0 && c < 1.0)) return -1.0;
        if (k == 0) first = c;
        else if (c != first) return -1.0;
        SunSurface t = sunSurface(surface, depth, corners[k]);
        // (Not by normal: the kit's bumpy walls and the ground's relief would trace nearly
        // every pixel, and the buildings' shadow doesn't depend on it; the corners agreeing
        // already keeps a shadow's edge.)
        if (t.sky || length(t.p - s.p) > 0.01 * distance + 0.05 || dot(t.n, s.n) < 0.0) return -1.0;
    }
    // From the 4×4 grid, the twelve around those must agree too: in a wide penumbra the two
    // rays' dither leaves runs of four alike, which would spread into dark 4×4 blotches.
    if (spacing == 4u) {
        int2 hi = int2(last);
        for (int j = -1; j <= 2; j++) {
            for (int i = -1; i <= 2; i++) {
                uint2 q = uint2(clamp(int2(base) + int2(i, j) * 4, int2(0), hi));
                if (out.read(q).r != first) return -1.0;
            }
        }
    }
    return first;
}

// The buildings' sun for every pixel near one (buildingRayLength), before sunShadow reads it:
// −1 where no building is near, else the share of the sun's disc they let through. A kernel
// of its own because a ray in sunShadow cost as much without geometry as with (9 ms inside
// the research hut at 1440p): that kernel's terrain march and tree maps leave room for few
// threads, too few to hide the wait for each ray. One pixel per 2×2 block first (pass 0),
// then the rest shared from those where the four around agree (sharedBuildingSun).
kernel void buildingSunPass(constant Uniforms &u [[buffer(0)]],
                            primitive_acceleration_structure buildings [[buffer(4)]],
                            const device uchar *structures [[buffer(20)]],
                            constant packed_float3 &buildingOrigin [[buffer(5)]],
                            constant uint &pass [[buffer(2)]],
                            texture2d<uint, access::read> surface [[texture(0)]],
                            depth2d<float, access::read> depth [[texture(1)]],
                            texture2d<float, access::read_write> out [[texture(2)]],
                            texture2d_array<float, access::read> horizons [[texture(3)]],
                            texture2d<float> cloudShadows [[texture(4)]],
                            texture2d<float, access::read> meshHeights [[texture(5)]],
                            uint2 gid [[thread_position_in_grid]]) {
    // Pass 0 one pixel per 4×4 block, pass 1 the rest of the 2×2 grid, pass 2 the rest.
    uint step = 4u >> pass;
    uint2 g = gid * step;
    uint2 size = uint2(out.get_width(), out.get_height());
    if (any(g >= size)) return;
    if (pass > 0u && all((g & (2u * step - 1u)) == 0u)) return;
    SunSurface s = sunSurface(surface, depth, g);
    float3 l = normalize(u.sunDirection);
    // Not where sunShadow's cheap test already puts it in shadow (facing away, under thick
    // cloud, behind a ridge): it never asks there. Those count as unknown to neighbours.
    bool crown = s.tree && !s.sky && s.p.z > shadowMeshHeight(meshHeights, s.p.xy, u.cloudLayer.w) + 1.0;
    float reach = s.sky || sunWithoutRays(u, s, crown, l, horizons, cloudShadows) == 0.0 ? 0.0
        : buildingRayLength(structures, s, l);
    if (reach <= 0.0) {
        out.write(float4(-1.0), g);
        return;
    }
    float shared = pass > 0u ? sharedBuildingSun(surface, depth, out, s, g, size, length(u.cameraPosition - s.p), 2u * step) : -1.0;
    out.write(float4(shared >= 0.0 ? shared : buildingSun(buildings, float3(buildingOrigin), s, l, reach, float2(g) + 0.5)), g);
}

// ---- The walker's body in the sun and the lamps (WalkerShadowCaster) ----
// Its own triangles: one acceleration structure per rigid part, built once, placed this frame
// by an instance acceleration structure round them (relative to `origin`, where floats keep
// their millimetres). A sphere round the posed parts skips nearly every pixel, and clips the
// ray of those it doesn't to the few metres inside it.
struct WalkerRays {
    float4 origin;   // the world point the instances stand relative to (xyz)
    float4 bounds;   // a sphere round the posed parts, relative to origin: centre (xyz), radius (w; 0 without a body)
};

// 0 where the body stands between p and a light along d (within tmax), else 1. p is offset off
// its surface by the caller (on the body itself too: its parts shade one another, and the
// ground right under it stays in its shadow).
float walkerVisibility(instance_acceleration_structure body, constant WalkerRays &w, float3 p, float3 d, float tmax) {
    float r = w.bounds.w;
    if (r <= 0.0) return 1.0;
    float3 o = p - w.origin.xyz;
    float3 c = w.bounds.xyz - o;
    float along = dot(c, d);
    float3 miss = c - d * along;
    float m2 = dot(miss, miss);
    if (m2 >= r * r) return 1.0;
    float half_chord = sqrt(r * r - m2);
    float t0 = max(along - half_chord, 0.0), t1 = min(along + half_chord, tmax);
    if (t0 >= t1) return 1.0;
    intersector<instancing> isect;
    isect.accept_any_intersection(true);
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    ray rr(o, d, t0, t1);
    return isect.intersect(rr, body).type == intersection_type::none ? 1.0 : 0.0;
}

// This frame's instances for the walker's instance acceleration structure, copied from the
// bytes the CPU set into the buffer the build reads (in the frame's own order on the GPU: a
// snapshot encodes many frames before any runs). MTLAccelerationStructureInstanceDescriptor.
struct WalkerInstance {
    packed_float3 transform[4];   // columns: body part's modelled frame → relative to WalkerRays.origin
    uint options;
    uint mask;
    uint intersectionFunctionTableOffset;
    uint accelerationStructureIndex;
};

kernel void walkerInstances(constant WalkerInstance *in [[buffer(0)]],
                            device WalkerInstance *out [[buffer(1)]],
                            constant uint &count [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    if (i < count) out[i] = in[i];
}

// ---- Near-field terrain sun shadows (research/pali-rock.md, option D) ----
// The traced rays meet only the 78 m shadow mesh, so nothing smaller (flow ledges, joints,
// dikes, the 10 m flutes, boulders) cast a sun shadow. Within kNearSunEnd of the camera a
// short march towards the sun through the detail clipmap adds them: 12 steps spread
// geometrically from 25 cm to 60 m, each reading the clipmap level with samples about an
// eighth of its distance along apart (never finer than the level drawn at the pixel's distance, so the march
// meets the surface the pixel shows rather than one finer than it). Faded out from
// kNearSunStart to kNearSunEnd; the mesh's own rays take over beyond.
constant float kNearSunStart = 160.0, kNearSunEnd = 300.0;
constant int kNearSunSteps = 12;
constant float kNearSunFirst = 0.25, kNearSunReach = 60.0;

// The sun a point on `g`'s surface gets past the ground near it (1 lit … 0 shadowed). p: the
// point; n: its normal; l: towards the sun; distance: from the camera; jitter: 0…1, a different
// start each pixel and frame, which TAA averages. `Ground` gives height(xy, level) on level
// `level` of spacing(level) metres, of levels() levels from fine to coarse.
template <typename Ground>
float nearSunVisibility(Ground g, float3 p, float3 n, float3 l, float distance, float jitter) {
    float fade = 1.0 - smoothstep(kNearSunStart, kNearSunEnd, distance);
    if (fade <= 0.0 || l.z <= 0.0) return 1.0;
    int levels = g.levels();
    // The level the terrain is drawn with here (CDLOD keeps ~280 samples to the ring's edge).
    int base = 0;
    while (base < levels - 1 && g.spacing(base) * 200.0 < distance) base++;
    // Off the surface along its normal, further on steep ground: a wall drawn between two
    // samples stands up to half a spacing off the bilinear surface the march reads, which
    // would otherwise shadow it in blotches. The first step is no shorter than a spacing.
    float near = g.spacing(base);
    float3 o = p + n * (0.03 + 0.0005 * distance + 0.6 * near * (1.0 - n.z));
    float first = max(kNearSunFirst, near);
    // Once the ray is 15 m over where it started, only relief the shadow mesh's own rays
    // see could still reach it: above a low sun the march stops short of kNearSunReach,
    // and its steps stay close enough together to meet a fin a metre thick.
    float reach = min(kNearSunReach, 15.0 / l.z);
    float ratio = log2(max(reach, 2.0 * first) / first);
    float visible = 1.0;
    for (int i = 0; i < kNearSunSteps; i++) {
        float t = first * exp2(ratio * (float(i) + jitter) / float(kNearSunSteps));
        float3 q = o + l * t;
        int level = base;
        while (level < levels - 1 && g.spacing(level) < 0.12 * t) level++;
        float spacing = g.spacing(level);
        // Above the ground by `gap`: the penumbra widens with distance (the sun's disc, and
        // some slack for coarser levels' bilinear surfaces).
        float gap = q.z - g.height(q.xy, level);
        float soft = 0.015 * t + 0.06 * spacing;
        visible = min(visible, smoothstep(-soft, soft, gap + 0.03 * spacing));
        if (visible <= 0.0) break;
    }
    return mix(1.0, visible, fade);
}

// The game's ground for nearSunVisibility: the detail clipmap's levels (a level that doesn't
// hold the point yet hands it to coarser ones, then to the streamed data).
struct ClipmapGround {
    constant TerrainParams *t;
    constant DetailParams *d;
    texture2d_array<float, access::read> detail;
    const device int *pages;
    texture2d_array<ushort, access::read> tiles;
    float height(float2 xy, int level) const { return chainHeight(*t, *d, detail, pages, tiles, level, xy); }
    float spacing(int level) const { return d->level[level].spacing; }
    int levels() const { return d->levels; }
};

// Whether a pixel takes the near-field march: ground, rock or a building facing the sun
// (not a tree's leaves or an impostor, not the sky), within its reach.
bool nearSunApplies(SunSurface s, float3 l, float distance) {
    return !s.sky && !s.tree && !s.impostor && distance < kNearSunEnd && l.z > 0.0 && dot(s.n, l) > 0.0;
}

// The near-field march at one pixel per 4×4 block, into a quarter-resolution texture: a small
// kernel of its own keeps many threads in flight to hide the clipmap reads, which inside
// sunShadow (heavy with its rays) cost several times more; at one pixel per 2×2 block it
// still cost 1–1.6 ms on cliffs at low sun. The shadows it finds are soft and a few metres
// long, so sunShadow's upsampling (nearSunAt) loses little.
kernel void nearSunMarch(constant Uniforms &u [[buffer(0)]],
                         constant TerrainParams &terrainParams [[buffer(1)]],
                         const device int *pages [[buffer(2)]],
                         constant DetailParams &detailParams [[buffer(3)]],
                         texture2d<uint, access::read> surface [[texture(0)]],
                         depth2d<float, access::read> depth [[texture(1)]],
                         texture2d_array<ushort, access::read> tiles [[texture(2)]],
                         texture2d_array<float, access::read> detail [[texture(3)]],
                         texture2d<float, access::write> out [[texture(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (any(gid >= uint2(out.get_width(), out.get_height()))) return;
    uint2 g = min(gid * 4u, uint2(depth.get_width(), depth.get_height()) - 1u);
    float3 l = normalize(u.sunDirection);
    SunSurface s = sunSurface(surface, depth, g);
    float distance = length(u.cameraPosition - s.p);
    float near = 1.0;
    if (nearSunApplies(s, l, distance)) {
        ClipmapGround ground = { &terrainParams, &detailParams, detail, pages, tiles };
        float jitter = fract(52.9829189 * fract(dot(float2(g) + 0.5, float2(0.06711056, 0.00583715))) + 0.618034 * u.frame.z);
        near = nearSunVisibility(ground, s.p, s.n, l, distance, jitter);
    }
    // With the marched point's distance, for nearSunAt to keep to one surface.
    out.write(float4(near, s.sky ? -1.0 : distance, 0.0, 0.0), gid);
}

// The near-field sun at a full-resolution pixel from the quarter-resolution march: the
// marched pixels at the corners of its 4×4 cell, bilinear, but only those about as far from
// the camera as it is (on its own surface; 1 where none is: a silhouette's edge, where a lit
// sliver costs less than a march).
float nearSunAt(texture2d<float, access::read> near, uint2 g, float distance) {
    uint2 cell = g / 4u;
    float2 f = float2(g & 3u) / 4.0;
    uint2 last = uint2(near.get_width(), near.get_height()) - 1u;
    float sum = 0.0, total = 0.0;
    for (int k = 0; k < 4; k++) {
        float w = (k & 1 ? f.x : 1.0 - f.x) * (k >> 1 ? f.y : 1.0 - f.y);
        if (w <= 0.0) continue;
        float2 c = near.read(min(cell + uint2(k & 1, k >> 1), last)).rg;
        if (abs(c.y - distance) > 0.03 * distance + 0.1) continue;
        sum += w * c.x;
        total += w;
    }
    return total > 0.0 ? sum / total : 1.0;
}

// Two passes over the prepass surface. Pass 0 traces the terrain at one pixel per 2×2
// block (crowns per 4×4). Pass 1 fills in the rest: where the traced pixels around one agree (all lit
// or all shadowed, on the same surface) it takes their answer, crowns among tree pixels
// take their mean whatever the depths (foliage being noisy anyway), and at shadow edges
// and penumbrae it traces its own rays. Each pixel then looks up the trees' shadow maps
// for itself. Writes the terrain's visibility (r) and the sun the trees let through (g);
// shading multiplies them. Impostors take no tree shadows: their flat quads stand inside
// their own tree's crown.
kernel void sunShadow(constant Uniforms &u [[buffer(0)]],
                      primitive_acceleration_structure terrain [[buffer(1)]],
                      constant uint &pass [[buffer(2)]],
                      texture2d<uint, access::read> surface [[texture(0)]],
                      depth2d<float, access::read> depth [[texture(1)]],
                      texture2d_array<float, access::read> horizons [[texture(2)]],
                      texture2d<float> cloudShadows [[texture(3)]],
                      texture2d<float, access::read_write> out [[texture(4)]],
                      texture2d<float, access::read> meshHeights [[texture(5)]],
                      constant TreeShadows &trees [[buffer(3), function_constant(kTreeShadows)]],
                      depth2d_array<float> treeMaps [[texture(6), function_constant(kTreeShadows)]],
                      texture2d<float, access::read> buildingSuns [[texture(8), function_constant(kBuildingShadows)]],
                      constant WalkerRays &walker [[buffer(7)]],
                      instance_acceleration_structure walkerBody [[buffer(8)]],
                      texture2d<float, access::read> nearSun [[texture(7)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint2 g = pass == 0u ? gid * 2u : gid;
    uint2 size = uint2(out.get_width(), out.get_height());
    if (any(g >= size)) return;
    // Pass 1 skips the pixels pass 0 traced, but not the crowns it left (blue set).
    if (pass == 1u && all((g & 1u) == 0u) && out.read(g).b < 0.5) return;
    float3 l = normalize(u.sunDirection);
    SunSurface s = sunSurface(surface, depth, g);
    float meshHeight = s.sky ? 0.0 : shadowMeshHeight(meshHeights, s.p.xy, u.cloudLayer.w);
    bool crown = s.tree && !s.sky && s.p.z > meshHeight + 1.0;
    float distance = length(u.cameraPosition - s.p);
    float visibility = sunWithoutRays(u, s, crown, l, horizons, cloudShadows);
    // Crowns trace the terrain at one pixel per 4×4 block: at low sun, when the horizon
    // map can't tell, every crown pixel needs rays, and crowns cover much of a forest view.
    // Foliage is noisy anyway; the rest take their 4×4 neighbours' mean in pass 1.
    if (visibility < 0.0 && crown && pass == 0u && any((g & 3u) != 0u)) {
        out.write(float4(0.0, 1.0, 1.0, 1.0), g);
        return;
    }
    if (visibility < 0.0 && crown && pass == 1u) {
        uint2 base = g & ~3u;
        uint2 off = select(uint2(0u), uint2(4u), (g & 3u) != 0u);
        uint2 last = (size - 1u) & ~3u;
        uint2 corners[4] = { min(base, last), min(base + uint2(off.x, 0u), last), min(base + uint2(0u, off.y), last),
                             min(base + off, last) };
        float sum = 0.0;
        bool foliage = true;
        for (int k = 0; k < 4; k++) {
            SunSurface t = sunSurface(surface, depth, corners[k]);
            float4 c = out.read(corners[k]);
            foliage = foliage && t.tree && !t.sky && c.b < 0.125;
            sum += c.r;
        }
        if (foliage) visibility = 0.25 * sum;
    }
    if (visibility < 0.0 && pass == 1u) {
        // The traced pixels of the 2×2 blocks touching this one.
        uint2 base = g & ~1u;
        uint2 off = (g & 1u) * 2u;
        uint2 last = (size - 1u) & ~1u;
        uint2 corners[4] = { min(base, last), min(base + uint2(off.x, 0u), last), min(base + uint2(0u, off.y), last),
                             min(base + off, last) };
        float sum = 0.0, near = 0.0, count = 0.0;
        bool foliage = crown;
        for (int k = 0; k < 4; k++) {
            SunSurface t = sunSurface(surface, depth, corners[k]);
            float4 c = out.read(corners[k]);
            // A crown pass 0 left has no answer yet.
            bool known = c.b < 0.125 && !t.sky;
            foliage = foliage && known && t.tree;
            sum += c.r;
            // Corners on this pixel's own surface.
            if (known && length(t.p - s.p) < 0.02 * distance + 2.0) {
                near += c.r;
                count += 1.0;
            }
        }
        // The mean of those on its surface, if two or more (grass blades against the ground
        // behind have fewer than four): penumbrae are many pixels wide, so they vary smoothly
        // across two.
        if (foliage) visibility = 0.25 * sum;
        else if (count >= 2.0) visibility = near / count;
    }
    // Indoors (and in any building's shadow) the building's own short ray answers first: where
    // it blocks the whole sun disc the terrain's long low-sun ray can't change the product, so
    // it is skipped (most of an indoor frame at 17:30). Such pixels mark blue 0.25: their red
    // is no terrain answer, so neighbours don't share it, but the buildings' zero is shared.
    float built = -1.0;
    float buildingsSun = kBuildingShadows && !s.sky ? buildingSuns.read(g).r : -1.0;
    if (visibility < 0.0 && buildingsSun >= 0.0) {
        built = buildingsSun;
        if (built <= 0.0) {
            out.write(float4(0.0, 1.0, kTerrainSkipped, 0.0), g);
            return;
        }
    }
    if (visibility < 0.0) {
        // Crown pixels leave towards the sun: a card's normal may face away from it. Anything
        // else starts no lower than the shadow mesh: from under it (a valley floor the coarse
        // mesh bridges over) a ray would pass out through the backs of the ridges around it.
        float3 origin = crown ? s.p : float3(s.p.xy, max(s.p.z, meshHeight));
        visibility = rayTracedSun(u, origin, crown ? l : s.n, l, float2(g) + 0.5, u.maxHeight,
                                  u.cloudLayer.w / float(meshHeights.get_width()), terrain);
    }
    // The ground's own small relief (nearSunMarch, at quarter resolution), multiplied into the
    // trees' share (green) for shading: red stays the mesh's, which pass 1 shares by its rule.
    float near = 1.0;
    if (visibility > 0.0 && nearSunApplies(s, l, distance))
        near = nearSunAt(nearSun, g, distance);
    // Leaves offset towards the sun (cards are two-sided), the ground along its normal.
    float leaves = 1.0;
    if (kTreeShadows && visibility > 0.0 && !s.sky && !s.impostor) {
        leaves = treeSunlight(u, trees, treeMaps, s.p, s.tree ? l : s.n, distance, float2(g) + 0.5);
    }
    // The buildings' own shadows (buildingSunPass), where the terrain lets the sun through.
    if (built < 0.0 && visibility > 0.0) built = buildingsSun;
    built = max(built, 0.0) + (built < 0.0 ? 1.0 : 0.0);
    // The walker's body, per pixel (with the trees' share: the buildings' is shared over blocks).
    if (visibility > 0.0 && !s.sky) leaves *= walkerVisibility(walkerBody, walker, s.p + s.n * 0.02, l, 300.0);
    out.write(float4(visibility, leaves * near, 0.0, built), g);
}

// Night sky: procedural stars and a Milky Way (not real star positions), on a celestial
// sphere that turns about the pole at Oʻahu's latitude with the hour (u.cloudWind.w).
constant float kLatitude = 21.4 * M_PI_F / 180.0;
// The galaxy's frame in celestial coordinates (x towards the sun's hour circle, y 90° east
// of it, z the pole): its centre at declination −29°, 135° east of the sun, so in autumn
// it stands over the south early in the evening; its pole at +27°, 61° east.
constant float3 kGalacticCentre = float3(-0.618450, 0.618450, -0.484810);
constant float3 kGalacticL90 = float3(-0.660051, -0.074027, 0.747564);
constant float3 kGalacticPole = float3(0.426442, 0.782330, 0.453991);
// The baked glow covers galactic latitudes within this (radians); it is dark beyond.
constant float kGalaxyLatitude = 48.0 * M_PI_F / 180.0;
// Radiance of the glow's brightest parts per baked unit, of a magnitude 0 star (as a
// pixel's sum), and of airglow at the zenith: at night's exposure the band comes out
// near linear 0.008, the galactic centre brighter (Scott: a quarter of the first tuning), and a
// magnitude 6 star's centre near 0.03.
constant float kGalaxyRadiance = 0.0016;
constant float kStarFlux = 1.7;
constant float kAirglow = 0.0004;

// Stars come out as the sun sinks from 4° to 12.5° below the horizon.
float nightStarVisibility(float sinSun) { return 1.0 - smoothstep(-0.22, -0.07, sinSun); }

uint nightHash(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
float nightRandom(uint x) { return float(nightHash(x) >> 8) * (1.0 / 16777216.0); }
float nightRandom3(int3 p) {
    return nightRandom(uint(p.x) ^ nightHash(uint(p.y) ^ nightHash(uint(p.z) + 0x9e3779b9u)));
}
float nightNoise(float3 p) {
    int3 i = int3(floor(p));
    float3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float x00 = mix(nightRandom3(i), nightRandom3(i + int3(1, 0, 0)), f.x);
    float x10 = mix(nightRandom3(i + int3(0, 1, 0)), nightRandom3(i + int3(1, 1, 0)), f.x);
    float x01 = mix(nightRandom3(i + int3(0, 0, 1)), nightRandom3(i + int3(1, 0, 1)), f.x);
    float x11 = mix(nightRandom3(i + int3(0, 1, 1)), nightRandom3(i + int3(1, 1, 1)), f.x);
    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}
// Sum of octaves, 0–1 with mean ~0.5.
float nightFbm(float3 p, int octaves) {
    float sum = 0.0, amplitude = 0.5, total = 0.0;
    for (int k = 0; k < octaves; k++) {
        sum += amplitude * nightNoise(p);
        total += amplitude;
        p = p * 2.03 + 17.1;
        amplitude *= 0.5;
    }
    return sum / total;
}
// Smooth noise over time, 0–1.
float nightNoise1(float t, uint seed) {
    float i = floor(t);
    float f = t - i;
    uint k = uint(int(i));
    return mix(nightRandom(k ^ seed), nightRandom((k + 1u) ^ seed), f * f * (3.0 - 2.0 * f));
}

// A world direction on the celestial sphere at hour angle `hourAngle` (radians, of the
// sun's hour circle).
float3 celestialFromWorld(float hourAngle, float3 d) {
    float3 meridian = float3(0.0, -sin(kLatitude), cos(kLatitude));
    float3 east = float3(1.0, 0.0, 0.0);
    float3 pole = float3(0.0, cos(kLatitude), sin(kLatitude));
    float3 x = cos(hourAngle) * meridian - sin(hourAngle) * east;
    float3 y = sin(hourAngle) * meridian + cos(hourAngle) * east;
    return float3(dot(d, x), dot(d, y), dot(d, pole));
}

float nightSquare(float x) { return x * x; }

// How densely stars crowd the galaxy's plane (0–1), smooth so it can decide which
// candidate stars exist; the baked glow adds the clumps and dust.
float galaxyDensity(float lDeg, float bDeg) {
    float disk = (0.30 + 0.70 * exp(-nightSquare(lDeg / 55.0)) + 0.30 * exp(-nightSquare((lDeg - 75.0) / 20.0)))
        * exp(-0.5 * nightSquare(bDeg / 6.5));
    float bulge = exp(-0.5 * (nightSquare(lDeg / 11.0) + nightSquare(bDeg / 8.0)));
    return saturate(disk + 0.8 * bulge);
}

// The galaxy's glow over galactic longitude (x, −180°…180°) and latitude (y, +48° at the
// top to −48°), rgb in units of kGalaxyRadiance; alpha is how much of the faint stars'
// light the dust lets through.
kernel void bakeGalaxy(texture2d<float, access::write> out [[texture(0)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint2 size = uint2(out.get_width(), out.get_height());
    if (any(gid >= size)) return;
    float2 uv = (float2(gid) + 0.5) / float2(size);
    float l = (uv.x - 0.5) * 2.0 * M_PI_F;
    float b = (0.5 - uv.y) * 2.0 * kGalaxyLatitude;
    float lDeg = l * 57.29578, bDeg = b * 57.29578;
    float3 g = float3(cos(b) * cos(l), cos(b) * sin(l), sin(b));
    float disk = (0.30 + 0.70 * exp(-nightSquare(lDeg / 55.0)) + 0.30 * exp(-nightSquare((lDeg - 75.0) / 20.0)))
        * exp(-0.5 * nightSquare(bDeg / 6.5));
    float bulge = 1.1 * exp(-0.5 * (nightSquare(lDeg / 11.0) + nightSquare(bDeg / 8.0)));
    float halo = 0.10 * exp(-0.5 * nightSquare(bDeg / 18.0));
    // Star clouds: the band breaks into bright patches and gaps.
    float clouds = nightFbm(g * 7.0, 6);
    float clump = nightSquare(saturate(0.2 + 1.4 * clouds));
    float fine = nightFbm(g * 40.0 + 5.3, 3);
    float stars = disk * clump * (0.7 + 0.6 * fine);
    float core = bulge * (0.6 + 0.8 * clouds);
    // Dust: a rift just above the plane from the centre to l ≈ 80°, wandering, plus dark
    // patches scattered along the band.
    float dust = nightFbm(g * 18.0 + 3.7, 5);
    float wander = 5.0 * (nightFbm(g * 5.0 + 11.0, 4) - 0.5);
    float rift = exp(-0.5 * nightSquare((bDeg - 1.2 + wander) / 2.2))
        * smoothstep(-40.0, -15.0, lDeg) * (1.0 - smoothstep(60.0, 95.0, lDeg));
    float tau = 2.2 * rift * saturate(1.6 * dust - 0.15)
        + 7.5 * exp(-0.5 * nightSquare(bDeg / 7.0)) * saturate(dust - 0.58);
    float3 diskColour = float3(0.80, 0.86, 1.00);
    float3 coreColour = float3(1.00, 0.86, 0.68);
    float3 colour = mix(diskColour, coreColour, saturate(core / (core + stars + 1e-4)));
    colour *= (stars + core + halo) * exp(-tau * float3(0.75, 1.0, 1.3));
    // Unresolved stars give the glow a fine grain.
    colour *= 0.8 + 0.4 * nightRandom(gid.x * 7919u + gid.y * 104729u);
    out.write(float4(colour, saturate(clump * exp(-0.8 * tau))), gid);
}

// One layer of stars: at most one per cell of an equal-angle cube map over the celestial
// sphere (`cells` per face edge), kept with `probability`, magnitudes following the
// naked-eye counts (ten times more for every 2.2 fainter) down to `faintest`. Each lights
// the pixels within about two pixels (`pixel` is a pixel's angle) and twinkles by
// `scintillation`, in colour near the horizon (`chroma`).
float3 starLayer(float3 c, float cells, uint seed, float probability, float faintest,
                 float pixel, float clock, float scintillation, float chroma) {
    float3 a = abs(c);
    uint face;
    float2 uv;
    if (a.x >= a.y && a.x >= a.z) { face = c.x > 0.0 ? 0u : 1u; uv = c.yz / a.x; }
    else if (a.y >= a.z) { face = c.y > 0.0 ? 2u : 3u; uv = c.xz / a.y; }
    else { face = c.z > 0.0 ? 4u : 5u; uv = c.xy / a.z; }
    float2 q = (atan(uv) * (2.0 / M_PI_F) + 0.5) * cells - 0.5;
    int2 base = int2(floor(q));
    float3 sum = 0.0;
    for (int k = 0; k < 4; k++) {
        int2 cell = clamp(base + int2(k & 1, k >> 1), int2(0), int2(int(cells) - 1));
        uint h = nightHash(seed * 0x9e3779b9u ^ nightHash(face * 0x85ebca6bu ^ nightHash(uint(cell.x) | (uint(cell.y) << 16))));
        if (float(h >> 8) * (1.0 / 16777216.0) >= probability) continue;
        float r1 = nightRandom(h ^ 0x68e31da4u), r2 = nightRandom(h ^ 0xb5297a4du);
        float r3 = nightRandom(h ^ 0x1b56c4e9u), r4 = nightRandom(h ^ 0x2f1e7a63u), r5 = nightRandom(h ^ 0x7c3b5f21u);
        float2 s = tan(((float2(cell) + float2(r1, r2)) / cells - 0.5) * (M_PI_F / 2.0));
        float3 d = face < 2u ? float3(face == 0u ? 1.0 : -1.0, s.x, s.y)
                 : face < 4u ? float3(s.x, face == 2u ? 1.0 : -1.0, s.y)
                             : float3(s.x, s.y, face == 4u ? 1.0 : -1.0);
        float r = length(c - normalize(d)) / pixel;
        if (r > 4.5) continue;
        float magnitude = max(faintest + log10(max(r3, 1e-7)) / 0.45, -1.5);
        float flux = kStarFlux * exp2(-1.3288 * magnitude);
        // Colour from the star's temperature: mostly white, some blue, some orange.
        float3 tint = r4 < 0.2 ? mix(float3(0.72, 0.82, 1.0), float3(1.0), r4 * 5.0)
                    : r4 < 0.75 ? mix(float3(1.0), float3(1.0, 0.92, 0.80), (r4 - 0.2) / 0.55)
                                : mix(float3(1.0, 0.92, 0.80), float3(1.0, 0.76, 0.55), (r4 - 0.75) * 4.0);
        // Scintillation: brightness flickering a few times a second, the colours apart
        // where the light crosses more air.
        float t = clock * (2.0 + 4.0 * r5) + r1 * 97.0;
        float n = nightNoise1(t, h);
        float3 twinkle = 1.0 + scintillation * (2.0 * mix(float3(n),
            float3(n, nightNoise1(t + 31.7, h), nightNoise1(t + 63.1, h)), chroma) - 1.0);
        // A filtered point (σ 0.6 px) holding the star's light, and a faint glow around it.
        float core = exp(-0.5 * r * r / 0.36) * (1.0 / (2.0 * M_PI_F * 0.36));
        float glow = 0.08 * exp(-0.5 * r * r / 2.25) * (1.0 / (2.0 * M_PI_F * 2.25));
        sum += tint * twinkle * (flux * (core + glow));
    }
    return sum;
}

// The night sky's light along `dir` (world, unit), before clouds: airglow, the galaxy's
// glow and the stars, dimmed by the air towards the horizon.
float3 nightSky(constant Uniforms &u, texture2d<float> galaxy, float3 dir, float pixel) {
    float visible = nightStarVisibility(u.sunDirection.z);
    float above = smoothstep(0.0, 0.01, dir.z);
    if (visible <= 0.0 || above <= 0.0) return 0.0;
    float h = saturate(dir.z);
    // Air mass (Kasten & Young) and extinction, the blue lost first.
    float airmass = 1.0 / (h + 0.50572 * pow(asin(h) * 57.29578 + 6.07995, -1.6364));
    float3 extinction = exp(-airmass * float3(0.11, 0.17, 0.28));
    float3 c = celestialFromWorld(u.cloudWind.w, dir);
    float3 g = float3(dot(c, kGalacticCentre), dot(c, kGalacticL90), dot(c, kGalacticPole));
    float l = atan2(g.y, g.x), b = asin(clamp(g.z, -1.0, 1.0));
    float4 glow = float4(0.0, 0.0, 0.0, 1.0);
    if (abs(b) < kGalaxyLatitude) {
        constexpr sampler s(filter::linear, s_address::repeat, t_address::clamp_to_edge);
        glow = galaxy.sample(s, float2(0.5 + l / (2.0 * M_PI_F), 0.5 - 0.5 * b / kGalaxyLatitude), level(0.0));
    }
    // The galaxy's glow needs a darker sky than the brighter stars.
    float3 light = glow.rgb * (kGalaxyRadiance * (1.0 - smoothstep(-0.31, -0.20, u.sunDirection.z)));
    float clock = fmod(u.cloudLayer.z, 997.0);
    float scintillation = 0.15 + 0.5 * pow(1.0 - h, 3.0);
    float chroma = pow(1.0 - h, 4.0);
    light += starLayer(c, 200.0, 1u, 0.03, 6.3, pixel, clock, scintillation, chroma);
    // Fainter stars crowd the galaxy's band, behind its dust.
    float density = galaxyDensity(l * 57.29578, b * 57.29578);
    light += glow.a * starLayer(c, 400.0, 2u, 0.25 * density, 8.0, pixel, clock, scintillation, chroma);
    // Airglow brightens towards the horizon, where the line of sight crosses more of it.
    float3 air = kAirglow * float3(0.55, 0.70, 1.0) * (1.0 + 2.5 * pow(1.0 - h, 4.0));
    return (light * extinction + air) * (visible * above);
}

// Sky: one full-screen triangle at the far plane, drawn after the terrain's depth prepass
// so it shades only where no terrain covers it.
struct SkyOut {
    float4 position [[position]];
    float2 ndc;
};

vertex SkyOut skyVertex(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2) * 2.0 - 1.0;
    SkyOut o;
    o.position = float4(p, 1.0, 1.0);
    o.ndc = p;
    return o;
}

fragment float4 skyFragment(SkyOut in [[stage_in]], constant Uniforms &u [[buffer(1)]],
                            texture2d<float> skyView [[texture(0)]],
                            texture2d<float> clouds [[texture(2)]],
                            texture2d<float> cloudDistance [[texture(3)]],
                            constant OceanParams &ocean [[buffer(7)]],
                            texture2d<float> environment [[texture(8)]],
                            texture2d<float> reflection [[texture(14)]],
                            texture2d<float> galaxy [[texture(20)]],
                            texture2d<float> cirrusNoise [[texture(22)]],
                            texture2d<float> cirrusSun [[texture(23)]]) {
    float4 far = u.inverseViewProjection * float4(in.ndc, 1.0, 1.0);
    float3 dir = normalize(far.xyz / far.w);
    // Stars are drawn where they'd fall without this frame's jitter: they're filtered
    // points already, so they hold still for the TAA (which passes the night sky through).
    float2 still = in.ndc + float2(-2.0 * u.jitter.x / u.frame.x, 2.0 * u.jitter.y / u.frame.y);
    float4 starFar = u.inverseViewProjection * float4(still, 1.0, 1.0);
    float3 starDir = normalize(starFar.xyz / starFar.w);
    float pixel = length(fwidth(starDir)) * 0.7071;
    float3 color = skyRadiance(skyView, dir) + nightSky(u, galaxy, starDir, pixel);
    if (dir.z < 0.0) {
        // The sea past the ocean mesh (beyond the far plane, just under the horizon): the
        // ocean's own shading with every wave turned to slope variance, so the two meet.
        float height = max(u.cameraPosition.z - u.seaLevel, 1.0);
        float dist = height / max(-dir.z, 1e-5);
        float3 water = oceanShade(u, ocean, environment, reflection, u.cameraPosition + dir * dist, 0,
                                  float3(0.0, 0.0, 1.0), float2(0.0), oceanFlatVariance(ocean),
                                  -dir, float3(0.0), 1e5, 1.0, 0.0, float2(0.0), 0.0);
        color = mix(water, skyAbove(skyView, dir), kHazeMax * (1.0 - exp(-dist / kHazeDistance)));
    }
    // The sun's disc (0.53°), far brighter than anything else; the tone mapper clips it.
    float cosSun = dot(dir, normalize(u.sunDirection));
    color += u.sunRadiance * (2000.0 * smoothstep(cos(0.0050), cos(0.0042), cosSun));
    // The cirrus sheet far above, over the sky, sun and stars (none past the sea's horizon).
    if (dir.z > -0.1) {
        CirrusSample cirrus = cirrusLayer(u.cirrus, cirrusNoise, cirrusSun, u.cameraPosition, dir, pixel,
                                          u.sunDirection, skyIrradiance(u, float3(0.0, 0.0, 1.0)));
        color = compositeCirrus(cirrus, color, skyAbove(skyView, dir), dir);
    }
    // Below the horizon the view ends on the sea; clouds in between still count.
    color = compositeClouds(u, clouds, cloudDistance, color, in.position.xy, skyViewEnd(u, dir));
    return float4(pbrNeutral(color * u.exposure), 1.0);
}
// Upscaling (TerrainRenderer.upscaler): each pixel's motion since the last frame, for the
// MetalFX temporal scaler. From the pixel's depth, under this frame's jittered projection,
// back to its camera-relative position; then where the unjittered projections of this
// frame and the last put it, as the last frame's UV minus this frame's (y down). The scene
// is static, so the camera's motion is all there is; the sky's depth (the far plane, 150 km
// out) gives the rotation alone.
struct MotionParams {
    float4x4 inverseJittered;   // this frame's jittered clip space → camera-relative
    float4x4 current;           // this frame's unjittered view-projection
    float4x4 previous;          // the last frame's unjittered view-projection
    float4 cameraStep;          // this frame's camera minus the last frame's (xyz), frame parity (w)
};

// Motion carries the frame's parity in the lowest bit of y's half float, so the camera's motion
// can tell the pixels geometry moving on its own already wrote this frame (the sea's prepass)
// from last frame's leftovers.
float motionWithParity(float y, uint parity) {
    ushort bits = as_type<ushort>(half(y));
    return float(as_type<half>(ushort((bits & 0xFFFEu) | parity)));
}

bool motionWrittenThisFrame(float y, uint parity) {
    return (as_type<ushort>(half(y)) & 1u) == parity;
}

float2 clipToUV(float4 c) {
    float2 ndc = c.xy / max(c.w, 1e-6);
    return float2(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y);
}

kernel void motionVectors(constant MotionParams &m [[buffer(0)]],
                          depth2d<float, access::read> depth [[texture(0)]],
                          texture2d<float, access::read_write> out [[texture(1)]],
                          uint2 g [[thread_position_in_grid]]) {
    uint2 size = uint2(out.get_width(), out.get_height());
    if (any(g >= size)) return;
    // Geometry that moves on its own (the sea) wrote its motion in the prepass.
    uint parity = uint(m.cameraStep.w);
    if (motionWrittenThisFrame(out.read(g).y, parity)) return;
    float2 uv = (float2(g) + 0.5) / float2(size);
    float4 p = m.inverseJittered * float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth.read(g), 1.0);
    float3 rel = p.xyz / p.w;
    float4 now = m.current * float4(rel, 1.0);
    float4 before = m.previous * float4(rel + m.cameraStep.xyz, 1.0);
    // Behind the last frame's camera: no history to point at.
    float2 motion = before.w > 1e-3 ? clipToUV(before) - clipToUV(now) : float2(0.0);
    out.write(float4(motion.x, motionWithParity(motion.y, parity), 0.0, 0.0), g);
}

// The upscaled frame into the drawable (or a snapshot's target), which applies its sRGB
// encoding on write. Dithered by about one 8-bit step first, so dark smooth gradients
// (night clouds and sky) don't break into flat bands.
float3 toSrgb(float3 c) {
    return select(1.055 * pow(c, 1.0 / 2.4) - 0.055, 12.92 * c, c <= 0.0031308);
}
float3 fromSrgb(float3 c) {
    return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045);
}
// Temporal antialiasing at the output size (TerrainRenderer.Antialiasing.temporal): the
// jittered frame blended into the history at the place each pixel's motion says it was.
// The history is first clipped to this frame's neighbourhood (mean ± 1.25 σ in YCoCg), so
// what was disoccluded or changed doesn't trail, and fetched with Catmull-Rom so it stays
// sharp. Motion comes from the nearest of five neighbours, so silhouettes move with what's
// in front.
float3 toYCoCg(float3 c) {
    return float3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

float3 fromYCoCg(float3 c) {
    return float3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

float3 historyCatmullRom(texture2d<float> tex, float2 uv, float2 size) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float2 pos = uv * size;
    float2 t1 = floor(pos - 0.5) + 0.5;
    float2 f = pos - t1;
    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    float2 w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2;
    float2 t0 = (t1 - 1.0) / size, t3 = (t1 + 2.0) / size, t12 = (t1 + w2 / w12) / size;
    float3 r = tex.sample(s, float2(t0.x, t0.y)).rgb * (w0.x * w0.y)
             + tex.sample(s, float2(t12.x, t0.y)).rgb * (w12.x * w0.y)
             + tex.sample(s, float2(t3.x, t0.y)).rgb * (w3.x * w0.y)
             + tex.sample(s, float2(t0.x, t12.y)).rgb * (w0.x * w12.y)
             + tex.sample(s, float2(t12.x, t12.y)).rgb * (w12.x * w12.y)
             + tex.sample(s, float2(t3.x, t12.y)).rgb * (w3.x * w12.y)
             + tex.sample(s, float2(t0.x, t3.y)).rgb * (w0.x * w3.y)
             + tex.sample(s, float2(t12.x, t3.y)).rgb * (w12.x * w3.y)
             + tex.sample(s, float2(t3.x, t3.y)).rgb * (w3.x * w3.y);
    return max(r, 0.0);
}
// The finished frame copied into the drawable with sRGB dither. Drawn smaller than the drawable
// (a Retina screen past TerrainRenderer.maxDrawnPixels), it is upscaled with Catmull-Rom.
fragment float4 presentFragment(SkyOut in [[stage_in]], texture2d<float> frame [[texture(0)]],
                                constant float2 &outputSize [[buffer(0)]]) {
    float2 size = float2(frame.get_width(), frame.get_height());
    float3 c = all(size == outputSize)
        ? frame.read(uint2(in.position.xy)).rgb
        : historyCatmullRom(frame, in.position.xy / outputSize, size);
    c = max(c, 0.0);
    // Triangular noise (−1…1 steps) from two interleaved-gradient patterns.
    float2 p = in.position.xy;
    float a = fract(52.9829189 * fract(dot(p, float2(0.06711056, 0.00583715))));
    float b = fract(52.9829189 * fract(dot(p + float2(47.0, 17.0), float2(0.06711056, 0.00583715))));
    float3 srgb = saturate(toSrgb(c) + (a + b - 1.0) / 255.0);
    return float4(fromSrgb(srgb), 1.0);
}

// Share of this frame in the blend: about the last ten frames count when still; more of
// this frame the faster a pixel moves (up to half at 25 px a frame), since every frame of
// resampled history blurs it a little more.
constant float kTaaBlend = 0.1;

kernel void taaResolve(constant float &historyValid [[buffer(0)]],
                       constant float &sunHeight [[buffer(1)]],
                       texture2d<float, access::read> current [[texture(0)]],
                       texture2d<float, access::read> motion [[texture(1)]],
                       depth2d<float, access::read> depth [[texture(2)]],
                       texture2d<float> history [[texture(3)]],
                       texture2d<float, access::write> out [[texture(4)]],
                       uint2 g [[thread_position_in_grid]]) {
    uint2 size = uint2(out.get_width(), out.get_height());
    if (any(g >= size)) return;
    int2 last = int2(size) - 1;
    float3 c = current.read(g).rgb;
    float3 m1 = 0.0, m2 = 0.0;
    float nearest = 2.0;
    int2 nearestPixel = int2(g);
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int2 q = clamp(int2(g) + int2(dx, dy), int2(0), last);
            float3 v = toYCoCg(current.read(uint2(q)).rgb);
            m1 += v;
            m2 += v * v;
            if (dx == 0 || dy == 0) {
                float z = depth.read(uint2(q));
                if (z < nearest) { nearest = z; nearestPixel = q; }
            }
        }
    }
    if (historyValid < 0.5) {
        out.write(float4(c, 1.0), g);
        return;
    }
    float2 moved = motion.read(uint2(nearestPixel)).xy;
    float2 uv = (float2(g) + 0.5) / float2(size) + moved;
    if (any(uv < 0.0) || any(uv > 1.0)) {
        out.write(float4(c, 1.0), g);
        return;
    }
    m1 /= 9.0;
    float3 sigma = sqrt(max(m2 / 9.0 - m1 * m1, 0.0));
    float3 h = toYCoCg(historyCatmullRom(history, uv, float2(size)));
    h = clamp(h, m1 - 1.25 * sigma, m1 + 1.25 * sigma);
    float blend = mix(kTaaBlend, 0.5, saturate(length(moved * float2(size)) / 25.0));
    // Where only sky surrounds the pixel at night, this frame as it is: the stars hold still
    // and are filtered already (skyFragment), and their twinkle is faster than the history.
    if (nearest >= 1.0) blend = mix(blend, 1.0, nightStarVisibility(sunHeight));
    out.write(float4(mix(fromYCoCg(h), c, blend), 1.0), g);
}
"""
