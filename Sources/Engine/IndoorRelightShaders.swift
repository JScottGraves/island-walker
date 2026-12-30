import IslandCore

/// The indoor light's probes worked out on the GPU (IndoorRelight): IndoorLight's bake, stage by
/// stage, each over a range of the probes so that it can be spread over frames. A library of its
/// own. A probe's light is 12 floats: the daylight's share from ±u, ±v and ±z, then the lamps'.
let indoorRelightShaderSource = """
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

constant uint kRays = \(IndoorRelight.rays);
constant uint kRaysAThread = \(IndoorRelight.raysAThread);
constant float kOffset = \(IndoorLight.offset);
constant float kAlbedo = \(IndoorLight.albedo);
constant float kReachSteps = \(IndoorLight.reachSteps);
constant uint kInsideBit = \(IndoorLight.insideBit)u;
// What a ray met: the open air, a surface the light of which no probe holds (outside the grid),
// or the probe its light is read at, with the surface's normal (7 bits each way, octahedral) and
// whether it was met from behind.
constant uint kSky = 0xffffffffu, kNothing = 0xfffffffeu;
constant uint kCellBits = 17;

struct Volume {
    float4 centre;      // the building's centre and floor height, relative to the rays' origin (m); cell (m)
    float4 axis;        // its axis (+u) x, y; its doors
    float4 origin;      // the grid's corner in the building's frame (m)
    uint4 size;         // probes along u, v, z; lamps
    float4 weightA;     // the rays' summed weights for each way: +u, −u, +v, −v
    float4 weightB;     // +z, −z; how much of the way to the new light to show; the atlas's daylight width
    uint4 work;         // first probe; swept boxes, 0 to trace every ray; the fill's ring; first slice in the atlas
};
struct Lamp { float4 position; float4 direction; };     // cos inner cone, cos outer cone
struct Box { float4 lo, hi; };
// A door's leaf as it stands: its hinge and the way it points from it (x, y; relative to the rays'
// origin), how far along and up it runs, a little past the gaps round it (IndoorRelight.seal), and
// how far off the hinge's line.
struct Leaf { float4 hinge, extent, off; };

float3 toWorld(constant Volume &v, float3 d) {
    return float3(d.x * v.axis.x + d.y * v.axis.y, d.x * v.axis.y - d.y * v.axis.x, d.z);
}
float3 toFrame(constant Volume &v, float3 d) { return toWorld(v, d); }  // its own inverse
uint3 cellAt(constant Volume &v, uint c) {
    return uint3(c % v.size.x, c / v.size.x % v.size.y, c / (v.size.x * v.size.y));
}
uint cellIndex(constant Volume &v, uint3 c) { return c.x + v.size.x * (c.y + v.size.y * c.z); }
// The probes in a scattered order, a threadgroup's 64 together (their rays go alike): a prime step
// through the groups, so that each frame's share holds as many near the door as any other's. Past
// the last probe in the last group.
uint scattered(constant Volume &v, uint i) {
    uint groups = (v.size.x * v.size.y * v.size.z + 63u) / 64u, k = v.work.x + i;
    return k / 64u * (groups % 379u == 0 ? 383u : 379u) % groups * 64u + k % 64u;
}
float3 centreOf(constant Volume &v, uint c) { return v.origin.xyz + (float3(cellAt(v, c)) + 0.5) * v.centre.w; }

// IndoorLight.sees.
bool sees(uint reach, float3 d) {
    if (reach & kInsideBit) return false;
    for (uint a = 0; a < 3; a++) {
        float steps = float(reach >> (10u * a + (d[a] >= 0.0 ? 0u : 5u)) & 31u);
        if (steps < 31.0 && abs(d[a]) * kReachSteps > steps + 1.5) return false;
    }
    return true;
}

uint packNormal(float3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    float2 e = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * select(float2(-1.0), float2(1.0), n.xy >= 0.0);
    uint2 q = uint2(round(clamp(e, -1.0, 1.0) * 63.0) + 63.0);
    return q.x | q.y << 7;
}
float3 unpackNormal(uint q) {
    float2 e = (float2(q & 127u, q >> 7 & 127u) - 63.0) / 63.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * select(float2(-1.0), float2(1.0), n.xy >= 0.0);
    return normalize(n);
}

// Whether a door stands aslant to its building's walls (by 2° or more), and whether a point is of one
// that does, its handles too.
bool ajar(constant Volume &v, constant Leaf &leaf) {
    float2 e = abs(float2(dot(leaf.hinge.zw, v.axis.xy), dot(leaf.hinge.zw, float2(-v.axis.y, v.axis.x))));
    return min(e.x, e.y) > 0.035;
}
bool ofAjar(constant Volume &v, constant Leaf *leaves, float3 p) {
    for (uint k = 0; k < uint(v.axis.z); k++) {
        if (!ajar(v, leaves[k])) continue;
        float2 e = leaves[k].hinge.zw, q = p.xy - leaves[k].hinge.xy;
        float s = dot(q, e), off = dot(q, float2(-e.y, e.x));
        if (abs(off - leaves[k].off.x) < 0.1 && s > leaves[k].extent.x && s < leaves[k].extent.y
            && p.z > leaves[k].extent.z && p.z < leaves[k].extent.w) return true;
    }
    return false;
}

// How far along a ray (in the rays' own space) a door's leaf stands, its gaps sealed, or infinity; `n`
// its normal; with `shut` only of the doors that aren't ajar. The odd ray through a gap, of so few, lights a whole patch of the next room.
float leafHit(constant Volume &v, constant Leaf *leaves, float3 p, float3 d, thread float3 &n, bool shut = false) {
    float best = INFINITY;
    for (uint k = 0; k < uint(v.axis.z); k++) {
        if (shut && ajar(v, leaves[k])) continue;
        float2 e = leaves[k].hinge.zw, across = float2(-e.y, e.x);
        float2 q = p.xy - leaves[k].hinge.xy;
        float t = (leaves[k].off.x - dot(q, across)) / dot(d.xy, across);
        if (!(t > 1e-4 && t < best)) continue;
        float s = dot(q + d.xy * t, e), z = p.z + d.z * t;
        if (s < leaves[k].extent.x || s > leaves[k].extent.y || z < leaves[k].extent.z || z > leaves[k].extent.w) continue;
        best = t;
        n = float3(across, 0.0);
    }
    return best;
}

// How far each probe sees along the axes (IndoorLight.reaches).
kernel void relightReach(constant Volume &v [[buffer(0)]],
                         device uint *reach [[buffer(1)]],
                         primitive_acceleration_structure scene [[buffer(2)]],
                         constant Leaf *leaves [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    uint c = v.work.x + i;
    if (c >= v.size.x * v.size.y * v.size.z) return;
    float3 p = centreOf(v, c);
    uint bits = 0;
    intersector<triangle_data> isect;
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    for (uint f = 0; f < 6; f++) {
        float3 d = float3(1e-4, 1.7e-4, 2.3e-4);
        d[f / 2] = f % 2 == 0 ? 1.0 : -1.0;
        ray r(v.centre.xyz + toWorld(v, p - d * 0.002), toWorld(v, d), 1e-4, 4.0 * v.centre.w);
        auto hit = isect.intersect(r, scene);
        // Through a door standing ajar: `sees` tells along the axes, for walls square to them.
        for (uint tries = 0; tries < 8 && hit.type != intersection_type::none
             && ofAjar(v, leaves, r.origin + r.direction * hit.distance); tries++) {
            r.min_distance = hit.distance + 1e-4;
            hit = isect.intersect(r, scene);
        }
        float3 n;
        float t = min(hit.type == intersection_type::none ? INFINITY : hit.distance,
                      leafHit(v, leaves, r.origin, r.direction, n, true)) - 0.002;
        if (t < 0.001) { bits |= kInsideBit; continue; }
        bits |= uint(min(t / v.centre.w * kReachSteps, 31.0)) << (5 * f);
    }
    reach[c] = bits;
}

// The probe standing for the light at g (in cells) off a surface at s (IndoorLight.nearest).
uint nearestProbe(constant Volume &v, const device uint *reach, float3 g, float3 s) {
    uint own = cellIndex(v, uint3(g));
    if (sees(reach[own], s - floor(g) - 0.5)) return own;
    uint best = own;
    float least = INFINITY;
    float3 low = floor(g - 0.5);
    for (uint n = 0; n < 8; n++) {
        float3 at = low + float3(n & 1, n >> 1 & 1, n >> 2);
        if (any(at < 0.0) || any(at >= float3(v.size.xyz))) continue;
        uint c = cellIndex(v, uint3(at));
        float away = length_squared(g - at - 0.5);
        if (away < least && sees(reach[c], s - at - 0.5)) { best = c; least = away; }
    }
    return best;
}

// Each probe's rays, a few a thread (one with them all takes longest of anything in the frame):
// what each meets. With swept boxes only those that pass one (a door moved in it).
kernel void relightTrace(constant Volume &v [[buffer(0)]],
                         const device uint *reach [[buffer(1)]],
                         primitive_acceleration_structure scene [[buffer(2)]],
                         constant float4 *directions [[buffer(3)]],
                         device uint *hits [[buffer(4)]],
                         constant Box *boxes [[buffer(5)]],
                         const device packed_float3 *positions [[buffer(6)]],
                         const device float4 *vertices [[buffer(7)]],     // BuildingRenderer.Vertex: four each
                         const device uint *indices [[buffer(8)]],
                         constant Leaf *leaves [[buffer(9)]],
                         uint2 at [[thread_position_in_grid]]) {
    uint c = scattered(v, at.x);
    if (c >= v.size.x * v.size.y * v.size.z) return;
    float3 p = centreOf(v, c);
    float3 grid = float3(v.size.xyz);
    intersector<triangle_data> isect;
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    for (uint k = at.y * kRaysAThread; k < (at.y + 1) * kRaysAThread; k++) {
        float3 d = directions[k].xyz;
        if (v.work.y > 0) {
            bool passes = false;
            for (uint b = 0; b < v.work.y && !passes; b++) {
                float3 t0 = (boxes[b].lo.xyz - p) / d, t1 = (boxes[b].hi.xyz - p) / d;
                float3 a = min(t0, t1), z = max(t0, t1);
                passes = max(max3(a.x, a.y, a.z), 0.0) <= min3(z.x, z.y, z.z);
            }
            if (!passes) continue;
        }
        ray r(v.centre.xyz + toWorld(v, p), toWorld(v, d), 1e-4, INFINITY);
        auto hit = isect.intersect(r, scene);
        float3 n = 0.0;
        float far = leafHit(v, leaves, r.origin, r.direction, n);
        bool leaf = far < (hit.type == intersection_type::none ? INFINITY : hit.distance);
        uint out = kSky;
        if (leaf || hit.type != intersection_type::none) {
            if (leaf) {
                n = toFrame(v, dot(n, r.direction) > 0.0 ? -n : n);
            } else {
                far = hit.distance;
                uint3 t = uint3(indices[3 * hit.primitive_id], indices[3 * hit.primitive_id + 1], indices[3 * hit.primitive_id + 2]);
                float3 a = positions[t.x];
                n = normalize(cross(float3(positions[t.y]) - a, float3(positions[t.z]) - a));
                float3 facing = vertices[4 * t.x + 1].xyz + vertices[4 * t.y + 1].xyz + vertices[4 * t.z + 1].xyz;
                n = toFrame(v, dot(n, facing) < 0.0 ? -n : n);
            }
            bool behind = dot(n, d) > 0.0;
            if (behind) n = -n;
            float3 met = p + d * far;
            float3 g = (met + n * kOffset - v.origin.xyz) / v.centre.w;
            uint probe = all(g >= 0.0) && all(g < grid) ? nearestProbe(v, reach, g, (met - v.origin.xyz) / v.centre.w) : kNothing & 0x1ffffu;
            out = probe | packNormal(n) << kCellBits | (behind ? 1u << 31 : 0u);
        }
        hits[c * kRays + k] = out;
    }
}

float weight(float3 d, uint f) { return max(f & 1 ? -d[f / 2] : d[f / 2], 0.0); }
float total(constant Volume &v, uint f) { return f < 4 ? v.weightA[f] : v.weightB[f - 4]; }

// The light straight from outside and from the lamps, and which probes are inside walls (ring 255:
// they see the backs of their faces).
kernel void relightDirect(constant Volume &v [[buffer(0)]],
                          device uint *reach [[buffer(1)]],
                          primitive_acceleration_structure scene [[buffer(2)]],
                          constant float4 *directions [[buffer(3)]],
                          const device uint *hits [[buffer(4)]],
                          constant Lamp *lamps [[buffer(5)]],
                          device float *direct [[buffer(6)]],
                          device uchar *rings [[buffer(7)]],
                          constant Leaf *leaves [[buffer(8)]],
                          uint i [[thread_position_in_grid]]) {
    uint c = scattered(v, i);
    if (c >= v.size.x * v.size.y * v.size.z) return;
    float out[12] = { 0 };
    uint back = 0;
    for (uint k = 0; k < kRays; k++) {
        uint h = hits[c * kRays + k];
        if (h == kSky) { for (uint f = 0; f < 6; f++) out[f] += weight(directions[k].xyz, f); }
        else back += h >> 31;
    }
    for (uint f = 0; f < 6; f++) out[f] /= total(v, f);
    bool inside = back * 10 > kRays * 6 || (reach[c] & kInsideBit) != 0;
    if (inside) reach[c] |= kInsideBit;
    rings[c] = inside ? 255 : 0;
    float3 p = centreOf(v, c);
    intersector<triangle_data> isect;
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    isect.accept_any_intersection(true);
    for (uint k = 0; k < v.size.w; k++) {
        float3 d = lamps[k].position.xyz - p;
        float r = length(d);
        if (r <= 1e-3) continue;
        float3 to = d / r;
        float t = saturate((dot(-to, lamps[k].direction.xyz) - lamps[k].direction.w)
                           / max(lamps[k].position.w - lamps[k].direction.w, 1e-4));
        float light = t * t * (3.0 - 2.0 * t) / max(r * r, \(IndoorLight.Lamp.near * IndoorLight.Lamp.near));
        if (light <= 0.0) continue;
        ray ray(v.centre.xyz + toWorld(v, p), toWorld(v, to), 1e-4, max(r - 0.02, 2e-4));
        if (isect.intersect(ray, scene).type != intersection_type::none) continue;
        float3 n;
        if (leafHit(v, leaves, ray.origin, ray.direction, n) < r) continue;
        for (uint f = 0; f < 6; f++) out[6 + f] += weight(to, f) * light;
    }
    for (uint f = 0; f < 12; f++) direct[c * 12 + f] = out[f];
}

// Probes inside walls, ring by ring from the ones outside them, take the darkest of their
// neighbours a ring nearer the open (IndoorLight.fillInside). The first time round they learn
// their rings (`light` is then the direct light).
kernel void relightFill(constant Volume &v [[buffer(0)]],
                        device float *light [[buffer(1)]],
                        device uchar *rings [[buffer(2)]],
                        uint c [[thread_position_in_grid]]) {
    uint ring = v.work.z;
    if (rings[c] == 0 || (rings[c] != 255 && rings[c] != ring)) return;
    int3 at = int3(cellAt(v, c));
    float least[12];
    for (uint f = 0; f < 12; f++) least[f] = f < 6 ? 2.0 : INFINITY;
    bool found = false;
    for (uint n = 0; n < 6; n++) {
        int3 b = at;
        b[n / 2] += n & 1 ? 1 : -1;
        if (any(b < 0) || any(b >= int3(v.size.xyz))) continue;
        uint k = cellIndex(v, uint3(b));
        if (rings[k] >= ring) continue;
        found = true;
        for (uint f = 0; f < 12; f++) least[f] = min(least[f], light[k * 12 + f]);
    }
    if (found) rings[c] = uchar(ring);
    else if (ring < \(IndoorRelight.fillRings)) return;
    for (uint f = 0; f < 12; f++) light[c * 12 + f] = found ? least[f] : 0.0;
}

// One bounce: every surface the rays met gives back part of what reached it.
kernel void relightBounce(constant Volume &v [[buffer(0)]],
                          constant float4 *directions [[buffer(1)]],
                          const device uint *hits [[buffer(2)]],
                          const device float *direct [[buffer(3)]],
                          const device float *before [[buffer(4)]],
                          device float *after [[buffer(5)]],
                          const device uchar *rings [[buffer(6)]],
                          uint i [[thread_position_in_grid]]) {
    uint c = v.work.x + i;
    if (c >= v.size.x * v.size.y * v.size.z) return;
    float got[12] = { 0 };
    if (rings[c] == 0) {
        for (uint k = 0; k < kRays; k++) {
            uint h = hits[c * kRays + k];
            uint probe = h & 0x1ffffu;
            if (h == kSky || probe == (kNothing & 0x1ffffu)) continue;
            float3 n = unpackNormal(h >> kCellBits & 0x3fffu), n2 = n * n;
            const device float *e = before + 12 * probe;
            uint x = n.x >= 0.0 ? 0 : 1, y = n.y >= 0.0 ? 2 : 3, z = n.z >= 0.0 ? 4 : 5;
            float sky = kAlbedo * (n2.x * e[x] + n2.y * e[y] + n2.z * e[z]);
            float lamp = kAlbedo * (n2.x * e[6 + x] + n2.y * e[6 + y] + n2.z * e[6 + z]);
            for (uint f = 0; f < 6; f++) {
                float w = weight(directions[k].xyz, f);
                got[f] += w * sky;
                got[6 + f] += w * lamp;
            }
        }
    }
    for (uint f = 0; f < 6; f++) {
        after[c * 12 + f] = min(1.0, direct[c * 12 + f] + got[f] / total(v, f));
        after[c * 12 + 6 + f] = direct[c * 12 + 6 + f] + got[6 + f] / total(v, f);
    }
}

// The new light as it is drawn (the daylight lifted, only what bounces of the lamps'), and how far
// the probes see, straight into the atlas (IndoorLightVolumes).
kernel void relightFinish(constant Volume &v [[buffer(0)]],
                          const device uint *reach [[buffer(1)]],
                          const device float *direct [[buffer(2)]],
                          const device float *light [[buffer(3)]],
                          device float *target [[buffer(4)]],
                          texture3d<half, access::write> faces [[texture(0)]],
                          uint c [[thread_position_in_grid]]) {
    for (uint f = 0; f < 6; f++) {
        target[c * 12 + f] = pow(max(light[c * 12 + f], 0.0), \(IndoorLight.lift));
        target[c * 12 + 6 + f] = max(light[c * 12 + 6 + f] - direct[c * 12 + 6 + f], 0.0);
    }
    uint3 at = cellAt(v, c);
    uint r = reach[c];
    bool clear = true;
    for (uint n = 0; n < 8 && clear; n++) {
        uint3 o = uint3(n & 1, n >> 1 & 1, n >> 2);
        clear = sees(reach[cellIndex(v, min(at + o, v.size.xyz - 1))], 1.0 - 2.0 * float3(o));
    }
    faces.write(half4(half(r & 1023u), half(r >> 10 & 1023u), half(r >> 20 & 1023u), r & kInsideBit ? 1.0h : clear ? 2.0h : 0.0h),
                uint3(at.x + 2 * uint(v.weightB.w), at.y, at.z + v.work.w));
}

// The light shown goes part of the way to the new light.
kernel void relightShow(constant Volume &v [[buffer(0)]],
                        const device float *target [[buffer(1)]],
                        device float *shown [[buffer(2)]],
                        texture3d<half, access::write> faces [[texture(0)]],
                        texture3d<half, access::write> upDown [[texture(1)]],
                        uint c [[thread_position_in_grid]]) {
    float s[12];
    for (uint f = 0; f < 12; f++) {
        float to = target[c * 12 + f];
        s[f] = v.weightB.z >= 1.0 ? to : mix(shown[c * 12 + f], to, v.weightB.z);
        shown[c * 12 + f] = s[f];
    }
    uint3 at = cellAt(v, c) + uint3(0, 0, v.work.w);
    faces.write(half4(half(s[0]), half(s[1]), half(s[2]), half(s[3])), at);
    faces.write(half4(half(s[6]), half(s[7]), half(s[8]), half(s[9])), at + uint3(uint(v.weightB.w), 0, 0));
    upDown.write(half4(half(s[4]), half(s[5]), half(s[10]), half(s[11])), at);
}
"""
