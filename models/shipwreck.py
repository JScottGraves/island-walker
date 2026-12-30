"""Builds the beached shipwreck from a Meshy model, saves it as models/shipwreck.blend and exports
it for the engine (Sources/IslandCore/Models/shipwreck.glb).

    blender -b --factory-startup --python models/shipwreck.py -- --source ~/Downloads/MESHY.glb ~/JScottGraves/meshy/shipwreck/hull-ultra.blend
    blender -b --factory-startup --python models/shipwreck.py -- ~/JScottGraves/meshy/shipwreck/hull-ultra.blend [--out DIR]

The source is Meshy's textured export at its highest settings (meshy-7.5 Ultra geometry at 4k,
no remesh: 1,367,710 triangles; meshy-7 texture at 8K: an 8192² base colour, 4096² metal-rough
and normal): a small rusted coastal freighter, a raised forecastle, one open hold amidships,
and aft a deckhouse under a boat deck, a wheelhouse on it (windows all round, a doorway in its
aft wall) and a funnel behind that. Then:

  1. `fit()`: its UV-split vertices merged, turned bow to +X, scaled to LOA metres long and
     stood so its keel is KEEL metres under z = 0, the beach's sand (the hull is sunk that deep;
     the structure's elevation is the sand's height at its middle).
  2. `decimate()`: the game's copy reduced to TRIS triangles (Meshy's flat plating merged, then
     collapsed); the full model kept to bake from.
  3. `unwrap()`, `bake()`: new UVs projected in metres, CHUNK-metre islands, in SHEETS (the
     hull's two sides, the decks, the superstructure, the hold), each packed into its own
     2048² maps, and the full model's maps baked onto them (hangar.py's bake: base colour,
     metal-rough with the relief's height in red, tangent-space normal), after shading by
     angle and flat_walls (the normal map is baked against the final normals).
  4. `breach()`: a torn hole through the starboard (-Y) side into the hold, its edges the
     engine's rusted steel, and a plate peeled out of it down onto the sand: the way in.
  5. `wheelhouse()`: its aft doorway widened for the walker, its inside (Meshy's is smeared,
     never seen in the texturing) repainted with the kit's surfaces: chalky paint on the walls
     and ceiling, rusted plate underfoot.
  6. `stairs()`: one steel flight up the hold's starboard side, climbing aft, to a landing over
     the aft bulkhead at the boat deck's open front; aft along the deck past the wheelhouse to
     its door, between it and the funnel.
  7. `colliders()`: WALL_ boxes round the hull (a gap at the breach), the bulkheads, the boat
     deck's railings, the funnel and the wheelhouse; FLOOR_ for the hold, the decks and the
     wheelhouse; RAMP_ for the plate and the stair.
  8. Props from models/wreck_props.py's library (Hunyuan3D on the Spark, and a few built
     here), placed by PROPS.
  9. `door()`: a rusted steel door still on its hinges in the wheelhouse doorway (kit.door),
     left ajar into it; the walker pushes it.

A full build rebakes the hull's maps (they come out a little different each time), so the door
can be hung on the saved model instead, keeping its maps, and exported again:

    blender -b models/shipwreck.blend --python models/shipwreck.py -- --add-door

Frame (docs/models.md): metres, +Z up, the origin on the sand at the hull's middle, the bow
towards +X (the structure's heading), the starboard side and the breach towards -Y (+v).
"""

import math
import os
import random
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.expanduser(
    "~/JScottGraves/island-walker/models")
sys.path.insert(0, HERE)
import export  # noqa: E402
import hangar  # noqa: E402
import kit as K  # noqa: E402
from avgas_tank import box, collection, cylinder, material, obj_from_bmesh, pipe  # noqa: E402
from extinguisher_cart import load_high, source, tris  # noqa: E402

NAME = "shipwreck"
LOA = 34.0           # metres, stem to stern (a small 1960s coaster)
TURN = 180.0         # degrees about +Z: Meshy's bow looks along -X
KEEL = 2.4           # metres of hull under the sand
ANGLE = 30.0         # shading: edges sharper than this are hard (plating seams, coamings)
SIZE = 2048
CHUNK = 6.0
SHEETS = ("hull_port", "hull_starboard", "decks", "superstructure", "hold")
TEX = os.path.join(HERE, "textures")
# Fitted places (metres, the frame above), read off sections and ray casts of the fitted hull.
HOLD = (-8.95, 5.54, -3.3, 3.3)      # the hold's inside faces, x0 x1 y0 y1 (its sides dished to ±3.5)
SUPER_X = -9.3                       # the deckhouse's front; the superstructure is aft of it
WHEELHOUSE = (-11.92, -9.40, -1.64, 1.64)  # its walls' inside faces, x0 x1 y0 y1 (0.12 m thick)
WALL_T = 0.12
FUNNEL = (-14.3, 0.75)               # the funnel abaft the wheelhouse: its centre, radius
BOAT = (-15.85, -9.65)               # the boat deck's aft and front edges (it tapers aft, BOAT_EDGE)
DOOR = (-0.55, 0.6)                  # the widened doorway in the wheelhouse's aft wall, y0 y1 (Meshy's is 0.7 m)
STAIR = (-2.85, -1.75, -8.25)         # the hold stair: its outer and inner sides, its head (a landing aft of it)
BREACH_X = (-1.9, 1.7)               # the hole's ends along the hull
TRIS = 150_000                       # the game's copy of Meshy's 1.37M (its maps baked from the full model)


# The boat deck's half-width (its edge; Meshy's railing 12 cm in from it), measured every 0.5 m.
BOAT_EDGE = [(-15.6, 1.82), (-15.1, 1.95), (-14.6, 2.1), (-14.1, 2.25), (-13.6, 2.37), (-13.1, 2.52),
             (-12.6, 2.67), (-12.1, 2.77), (-11.6, 2.87), (-11.1, 2.95), (-10.6, 3.0), (-10.1, 3.1), (-9.6, 3.15)]


def boat_edge(x):
    """The boat deck's half-width at x."""
    return float(np.interp(x, [a for a, _ in BOAT_EDGE], [b for _, b in BOAT_EDGE]))


# ---- Fit ----

def fit(ob):
    """Merges the seam-split vertices, turns, scales and stands the hull with its keel KEEL under z = 0."""
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bm.transform(Matrix.Rotation(math.radians(TURN), 4, "Z") @ ob.matrix_world)
    lo = Vector([min(v.co[i] for v in bm.verts) for i in range(3)])
    hi = Vector([max(v.co[i] for v in bm.verts) for i in range(3)])
    s = LOA / (hi.x - lo.x)
    bm.transform(Matrix.Translation((0, 0, -KEEL)) @ Matrix.Scale(s, 4)
                 @ Matrix.Translation(-Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))))
    bm.to_mesh(me)
    bm.free()
    ob.matrix_world = Matrix.Identity(4)
    if me.has_custom_normals:
        with bpy.context.temp_override(object=ob, active_object=ob):
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
    print(f"fit: scale {s:.3f}, {(hi.x - lo.x) * s:.2f} x {(hi.y - lo.y) * s:.2f} x {(hi.z - lo.z) * s:.2f} m, "
          f"{len(me.polygons)} faces")


def decimate(ob, tris=TRIS):
    """Meshy's flat plating merged (planar, under half a degree), then collapsed to `tris`."""
    def apply(mod):
        with bpy.context.temp_override(object=ob, active_object=ob):
            bpy.ops.object.modifier_apply(modifier=mod.name)
    mod = ob.modifiers.new("planar", "DECIMATE")
    mod.decimate_type, mod.angle_limit = "DISSOLVE", math.radians(0.5)
    apply(mod)
    mod = ob.modifiers.new("tri", "TRIANGULATE")
    apply(mod)
    n = len(ob.data.polygons)
    if n > tris:
        mod = ob.modifiers.new("collapse", "DECIMATE")
        mod.ratio = tris / n
        apply(mod)
    print(f"decimate: {n} after the planar pass, {len(ob.data.polygons)} faces")


def shade(ob):
    """Smooth, hard over ANGLE: set before the bake, never after (docs/models.md)."""
    me = ob.data
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(ANGLE))


# The superstructure's flat walls, roofs and decks: Meshy's plating there is lumpy (triangles
# leaning up to 50° off the wall), and shaded smooth over the lumps the walls lit up in
# triangular wedges in the game. Each flat panel is shaded by its own plane instead.
FLAT_LEAN = 45.0     # degrees: a face this near a wall's axis (±x, ±y, up) belongs to it
FLAT_AREA = 0.3      # m²: smaller patches (sills, ledges, window posts) keep their shading
FLAT_REACH = 0.35   # metres: how far round a corner the rest of its faces are blended
FLAT_TURN = 50.0     # degrees: faces turned further than this from a face aren't blended into it
FLAT_HALF = 3.1      # metres either side of the centre line: the hull's own sides stay as they are


def flat_walls(ob, above):
    """Shades every flat panel of the superstructure (aft of SUPER_X, over `above`) by its
    plane: its corners all take the panel's mean normal. Set before the bake, so the normal
    map is baked against it. Returns the number of panels."""
    me = ob.data
    axes = [Vector(a) for a in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1))]
    lean = math.cos(math.radians(FLAT_LEAN))
    label = {}
    for p in me.polygons:
        c = p.center
        if c.x > SUPER_X + 0.3 or c.z < above or abs(c.y) > FLAT_HALF:
            continue
        k = max(range(len(axes)), key=lambda i: p.normal.dot(axes[i]))
        if p.normal.dot(axes[k]) > lean:
            label[p.index] = k
    by_edge = {}
    for p in me.polygons:
        if p.index in label:
            for e in p.edge_keys:
                by_edge.setdefault(e, []).append(p.index)
    normals = [Vector(n.vector) for n in me.corner_normals]
    seen, panels = set(), 0
    for start in label:
        if start in seen:
            continue
        group, todo = [], [start]
        seen.add(start)
        while todo:
            f = todo.pop()
            group.append(f)
            for e in me.polygons[f].edge_keys:
                for g in by_edge[e]:
                    if g not in seen and label[g] == label[start]:
                        seen.add(g)
                        todo.append(g)
        area = sum(me.polygons[f].area for f in group)
        if area < FLAT_AREA:
            continue
        n = sum((me.polygons[f].normal * me.polygons[f].area for f in group), Vector()).normalized()
        for f in group:
            for li in me.polygons[f].loop_indices:
                normals[li] = n
        panels += 1
    # The rest (rounded corners, the funnel, coamings): each corner the mean of the faces
    # round it within FLAT_REACH that face its own way, so the lumps blend out smoothly.
    from mathutils.kdtree import KDTree
    own = {}                                  # a panel's faces blend in as the panel
    for f in seen:
        n = normals[me.polygons[f].loop_indices[0]]
        if n != Vector(me.corner_normals[me.polygons[f].loop_indices[0]].vector):
            own[f] = n
    flat = set(own)
    rest = [p for p in me.polygons if p.index not in flat and p.center.x < SUPER_X + 0.3
            and p.center.z > above and abs(p.center.y) < FLAT_HALF]
    tree = KDTree(len(me.polygons))
    for p in me.polygons:
        tree.insert(p.center, p.index)
    tree.balance()
    turn = math.cos(math.radians(FLAT_TURN))
    for p in rest:
        for li, vi in zip(p.loop_indices, p.vertices):
            n = Vector()
            for _, j, _ in tree.find_range(me.vertices[vi].co, FLAT_REACH):
                q = me.polygons[j]
                qn = own.get(j, q.normal)
                if qn.dot(p.normal) > turn:
                    n += qn * q.area
            if n.length > 0:
                normals[li] = n.normalized()
    me.normals_split_custom_set(normals)
    print(f"flat walls: {panels} panels, {len(flat)} faces; {len(rest)} faces blended")
    return panels


# ---- UVs and bake ----

def sheet_of(c, n):
    """Which sheet a face belongs to, by its centre and normal."""
    if c.x < SUPER_X and c.z > 2.8 and abs(c.y) < 3.0:
        return SHEETS.index("superstructure")
    outward = n.y * (1 if c.y > 0 else -1) > 0.25 or n.z < -0.4 or (abs(c.x) > 14 and n.x * c.x > 0.3)
    inside_hold = HOLD[0] - 0.2 < c.x < HOLD[1] + 0.2 and abs(c.y) < HOLD[3] + 0.3 and c.z > 1.0
    if outward and not inside_hold and n.z < 0.6:
        return SHEETS.index("hull_port" if c.y > 0 else "hull_starboard")
    return SHEETS.index("hold" if inside_hold else "decks")


def unwrap(ob):
    """UVs in metres: every face projected on the plane its normal is closest to, cut into
    CHUNK-metre islands, packed sheet by sheet (hangar.py's unwrap without the roof)."""
    me = ob.data
    while me.uv_layers:
        me.uv_layers.remove(me.uv_layers[0])
    me.uv_layers.new(name="UVMap")
    bm = bmesh.new()
    bm.from_mesh(me)
    uv = bm.loops.layers.uv.active
    sheet = bm.faces.layers.int.new("sheet")
    for f in bm.faces:
        n, c = f.normal, f.calc_center_median()
        f[sheet] = f.material_index = sheet_of(c, n)
        a = max(range(3), key=lambda i: abs(n[i]))
        side = 1 if n[a] > 0 else 0
        qc = {0: (c.y, c.z), 1: (c.x, c.z), 2: (c.x, c.y)}[a]
        gap = (math.floor(qc[0] / CHUNK), math.floor(qc[1] / CHUNK))
        off = 2 * a + side
        for loop in f.loops:
            p = loop.vert.co
            q = {0: (p.y, p.z), 1: (p.x, p.z), 2: (p.x, p.y)}[a]
            loop[uv].uv = (q[0] + 200 * off + gap[0], q[1] + gap[1])
    bm.to_mesh(me)
    bm.free()
    for _ in SHEETS:
        if len(me.materials) < len(SHEETS):
            me.materials.append(None)
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.scene.objects:
        o.select_set(o == ob)
    bpy.context.scene.tool_settings.use_uv_select_sync = True
    bpy.context.scene.tool_settings.mesh_select_mode = (False, False, True)
    hangar.sheets(ob)
    bpy.ops.object.mode_set(mode="EDIT")
    for k in range(len(SHEETS)):
        bm = bmesh.from_edit_mesh(me)
        for f in bm.faces:
            f.select_set(f.material_index == k)
        bm.select_flush_mode()
        bmesh.update_edit_mesh(me)
        bpy.ops.uv.pack_islands(rotate=True, scale=True, margin=0.002)
    bpy.ops.object.mode_set(mode="OBJECT")
    return hangar.density(ob)


def use_hangar_bake():
    """hangar.py's bake, density and relief read these module names."""
    hangar.SHEETS, hangar.NAME, hangar.SIZE, hangar.TEX = SHEETS, NAME, SIZE, TEX


def materials(lo_ob, paths, depth):
    lo_ob.data.materials.clear()
    for sheet in SHEETS:
        m = hangar.material(sheet, paths[sheet])
        m.name = f"meshy_{NAME}_{sheet}"
        m["reliefDepth"] = round(depth, 4)
        lo_ob.data.materials.append(m)
    hangar.sheets(lo_ob)
    lo_ob.data.attributes.remove(lo_ob.data.attributes["sheet"])


# ---- Measuring the fitted hull ----

class Probe:
    """Ray casts against the hull."""

    def __init__(self, ob):
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        self.bvh = BVHTree.FromBMesh(bm)
        bm.free()

    def down(self, x, y, z=20.0):
        hit = self.bvh.ray_cast(Vector((x, y, z)), Vector((0, 0, -1)))
        return hit[0].z if hit[0] else None

    def out(self, x, y0, z, sign):
        """The first surface from (x, y0, z) along ±y."""
        hit = self.bvh.ray_cast(Vector((x, y0, z)), Vector((0, sign, 0)))
        return hit[0].y if hit[0] else None

    def half_width(self, x, z):
        """The hull's outside half-width at (x, z): from far out, inwards."""
        a = self.bvh.ray_cast(Vector((x, 10, z)), Vector((0, -1, 0)))
        b = self.bvh.ray_cast(Vector((x, -10, z)), Vector((0, 1, 0)))
        return max(a[0].y if a[0] else 0.0, -(b[0].y) if b[0] else 0.0)


# ---- The breach and the plate ----

def jagged(x0, x1, z0, z1, seed, step=0.18, rough=0.22):
    """A torn outline in (x, z): flat along its sill, ragged up the sides and over the top."""
    rnd = random.Random(seed)
    pts = []
    # Up the aft side, over the top, down the forward side (the sill stays straight).
    n = int((z1 - z0) / step)
    for k in range(n + 1):
        z = z0 + (z1 - z0) * k / n
        pts.append((x0 + rnd.uniform(-rough, rough) * (0.3 if k == 0 else 1), z))
    m = int((x1 - x0) / step)
    for k in range(1, m):
        x = x0 + (x1 - x0) * k / m
        bulge = math.sin(math.pi * k / m) * 0.35
        pts.append((x, z1 + bulge + rnd.uniform(-rough, rough)))
    for k in range(n, -1, -1):
        z = z0 + (z1 - z0) * k / n
        pts.append((x1 + rnd.uniform(-rough, rough) * (0.3 if k == 0 else 1), z))
    return pts


def breach(ob, probe, steel):
    """Cuts the hole through the starboard side over the hold floor; returns its sill height."""
    floor = probe.down(0.0, 0.0)
    sill = floor + 0.10          # a lip of plate left along the floor's edge
    top = sill + 1.55            # a strip of the side left over it, under the sheer strake
    outline = jagged(BREACH_X[0], BREACH_X[1], sill, top, seed=11)
    bm = bmesh.new()
    a = [bm.verts.new((x, -6.0, z)) for x, z in outline]
    b = [bm.verts.new((x, HOLD[2] + 0.15, z)) for x, z in outline]
    bm.faces.new(a)
    bm.faces.new(list(reversed(b)))
    for k in range(len(outline)):
        k1 = (k + 1) % len(outline)
        bm.faces.new((a[k], b[k], b[k1], a[k1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    cutter = obj_from_bmesh("breach_cutter", bm, [steel], bpy.context.scene.collection)
    mod = ob.modifiers.new("breach", "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.solver = "EXACT"
    mod.object = cutter
    mod.material_mode = "TRANSFER"
    with bpy.context.temp_override(object=ob, active_object=ob):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter)
    print(f"breach: x {BREACH_X[0]}..{BREACH_X[1]}, sill {sill:.2f} m, top {top:.2f} m, {len(ob.data.polygons)} faces")
    return sill


def plate(coll, sill, outside, steel):
    """The plate torn out of the breach and fallen outwards onto the sand, from the sill at
    the hull's skin: a ramp up into the hold. Returns its RAMP_'s ends."""
    x0, x1 = -1.25, 1.25
    thick = 0.03
    y_top, y_end = -outside + 0.05, -outside - 4.2
    # Along the plate: a slight sag under its own weight, buckled a few centimetres where it
    # tore, ragged at the far edge where it dug into the sand.
    prof = []
    for t in np.linspace(0.0, 1.0, 8):
        y = y_top + (y_end - y_top) * t
        z = sill + (-0.08 - sill) * t - 0.12 * math.sin(math.pi * t)
        prof.append((t, y, z))
    bm = bmesh.new()
    rnd = random.Random(5)
    rows = []
    for (t, y, z) in prof:
        row = []
        far = t > 0.99
        for k, x in enumerate(np.linspace(x0, x1, 9)):
            dz = 0.035 * math.sin(4.1 * x + 7 * t) * math.sin(math.pi * t) + rnd.uniform(-0.015, 0.015) * (t > 0)
            dy = rnd.uniform(-0.14, 0.1) if far else 0.0
            dx = rnd.uniform(-0.05, 0.05) if far else 0.0
            # The edges curl up a little where the plate bent across its width.
            curl = 0.05 * (abs(x) / x1) ** 3 * math.sin(math.pi * t)
            row.append((x + dx, y + dy, z + dz + curl))
        rows.append(row)
    top_v = [[bm.verts.new(p) for p in row] for row in rows]
    bot_v = [[bm.verts.new((p[0], p[1], p[2] - thick)) for p in row] for row in rows]
    for r in range(len(rows) - 1):
        for k in range(len(rows[r]) - 1):
            bm.faces.new((top_v[r][k], top_v[r][k + 1], top_v[r + 1][k + 1], top_v[r + 1][k]))
            bm.faces.new((bot_v[r][k], bot_v[r + 1][k], bot_v[r + 1][k + 1], bot_v[r][k + 1]))
    for r in range(len(rows) - 1):
        for side in (0, -1):
            bm.faces.new((top_v[r][side], top_v[r + 1][side], bot_v[r + 1][side], bot_v[r][side]))
    for edge in (0, -1):
        row_t, row_b = top_v[edge], bot_v[edge]
        for k in range(len(row_t) - 1):
            bm.faces.new((row_t[k], row_b[k], row_b[k + 1], row_t[k + 1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj_from_bmesh("hull_plate", bm, [steel], coll, smooth_angle=40)
    return (x0 + 0.15, x1 - 0.15), (y_end + 0.2, y_top), sill


# ---- The wheelhouse ----

def wheelhouse(ob, deck_z, paint, rust):
    """Widens the doorway in the aft wall and repaints the inside."""
    wx0, wx1, wy0, wy1 = WHEELHOUSE
    # The doorway: a box through the aft wall from the floor to 2.1 m.
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = wx0 - WALL_T - 0.3 if v.co.x < 0 else wx0 + 0.06
        v.co.y = DOOR[0] if v.co.y < 0 else DOOR[1]
        v.co.z = deck_z + 0.02 if v.co.z < 0 else deck_z + 2.1
    cutter = obj_from_bmesh("door_cutter", bm, [paint], bpy.context.scene.collection)
    mod = ob.modifiers.new("door", "BOOLEAN")
    mod.operation, mod.solver, mod.object, mod.material_mode = "DIFFERENCE", "EXACT", cutter, "TRANSFER"
    with bpy.context.temp_override(object=ob, active_object=ob):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter)

    # The inside: faces within the walls, looking into the room.
    me = ob.data
    slots = {m.name: i for i, m in enumerate(me.materials)}
    for m in (paint, rust):
        if m.name not in slots:
            me.materials.append(m)
            slots[m.name] = len(me.materials) - 1
    centre = Vector(((wx0 + wx1) / 2, (wy0 + wy1) / 2, deck_z + 1.1))
    n_in = 0
    for p in me.polygons:
        c = p.center
        if not (wx0 - 0.05 < c.x < wx1 + 0.05 and wy0 - 0.05 < c.y < wy1 + 0.05 and deck_z - 0.1 < c.z < deck_z + 2.1):
            continue
        n = p.normal
        if n.z > 0.7 and c.z < deck_z + 0.3:
            p.material_index = slots[rust.name]
        elif n.dot(centre - c) > 0:
            p.material_index = slots[paint.name]
        else:
            continue
        n_in += 1
    print(f"wheelhouse: doorway {DOOR[1] - DOOR[0]:.2f} m, {n_in} faces repainted")


# ---- Stairs ----

def steel_stair(kit, coll, axis, a_low, a_high, b0, b1, z0, z1, treads, rail_side=None):
    """An open steel stair (two plate stringers, chequer-plate treads, pipe handrails) along
    `axis` ('x' or 'y') from a_low (its foot, at z0) to a_high (its head, at z1), across b0..b1.
    The walker walks it as a RAMP_ through the middle of the treads and stands on a FLOOR_
    over the last going at its head."""
    M = kit.M
    s = 1 if a_high > a_low else -1
    run = abs(a_high - a_low)
    going, rise = run / treads, (z1 - z0) / treads

    def bx(name, a0, a1, c0, c1, h0, h1, mat):
        a0, a1 = min(a0, a1), max(a0, a1)
        if axis == "x":
            return box(kit.unique(name), a0, a1, c0, c1, h0, h1, mat, coll)
        return box(kit.unique(name), c0, c1, a0, a1, h0, h1, mat, coll)

    # Treads: 8 mm plate on a 40 mm angle under its nosing.
    for i in range(1, treads + 1):
        a = a_low + s * (i - 0.5) * going
        h = z0 + i * rise
        if i == treads:
            break
        bx(f"{coll.name}_step", a - going / 2 - 0.02, a + going / 2 + 0.02, b0 + 0.02, b1 - 0.02, h - 0.012, h, M["steel"])
        bx(f"{coll.name}_nosing", a - s * going / 2 - 0.03, a - s * going / 2 + 0.03, b0 + 0.02, b1 - 0.02,
           h - 0.05, h - 0.012, M["steel"])
    # Stringers: plates along each side, from the foot to the head, 0.25 m deep.
    for c0, c1 in ((b0, b0 + 0.012), (b1 - 0.012, b1)):
        bm = bmesh.new()
        prof = [(a_low, z0 - 0.02), (a_low, z0 + 0.25), (a_high, z1 + 0.05), (a_high, z1 - 0.25)]
        vs0, vs1 = [], []
        for (a, h) in prof:
            p0 = (a, c0, h) if axis == "x" else (c0, a, h)
            p1 = (a, c1, h) if axis == "x" else (c1, a, h)
            vs0.append(bm.verts.new(p0))
            vs1.append(bm.verts.new(p1))
        bm.faces.new(vs0)
        bm.faces.new(list(reversed(vs1)))
        for k in range(4):
            k1 = (k + 1) % 4
            bm.faces.new((vs0[k], vs1[k], vs1[k1], vs0[k1]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        obj_from_bmesh(kit.unique(f"{coll.name}_stringer"), bm, [M["steel"]], coll)
    # Handrails: a pipe on posts along the open side(s), 0.9 m over the nosings.
    for side in (("low", "high") if rail_side == "both" else (rail_side,) if rail_side else ()):
        c = b0 + 0.03 if side == "low" else b1 - 0.03
        for a, h in ((a_low + s * 0.1, z0), (a_low + s * run * 0.5, z0 + (z1 - z0) * 0.5), (a_high - s * 0.05, z1)):
            bx(f"{coll.name}_post", a - 0.02, a + 0.02, c - 0.02, c + 0.02, h, h + 0.95, M["steel"])
        # The rail: a thin box along the slope (a parallelogram prism).
        bm = bmesh.new()
        r = 0.022
        pts = []
        for a, h in ((a_low + s * 0.1, z0 + 0.95), (a_high - s * 0.05, z1 + 0.95)):
            for dc, dh in ((-r, -r), (r, -r), (r, r), (-r, r)):
                pts.append(bm.verts.new((a, c + dc, h + dh) if axis == "x" else (c + dc, a, h + dh)))
        bm.faces.new(pts[:4])
        bm.faces.new(list(reversed(pts[4:])))
        for k in range(4):
            k1 = (k + 1) % 4
            bm.faces.new((pts[k], pts[4 + k], pts[4 + k1], pts[k1]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        obj_from_bmesh(kit.unique(f"{coll.name}_rail"), bm, [M["steel"]], coll)
        w0, w1 = (c - 0.05, c + 0.05)
        lo_a, hi_a = sorted((a_low, a_high))
        if axis == "x":
            kit.collider("WALL", lo_a, hi_a, w0, w1, z0, z1 + 1.0)
        else:
            kit.collider("WALL", w0, w1, lo_a, hi_a, z0, z1 + 1.0)
    # The walking surface: a wedge from half a going before the foot to the head.
    aa, ab = a_low - s * going / 2, a_high - s * going / 2
    bm = bmesh.new()

    def v(a, c, h):
        return bm.verts.new((a, c, h) if axis == "x" else (c, a, h))
    lo = [v(aa, c, z0) for c in (b0, b1)]
    hi = [v(ab, c, z0) for c in (b0, b1)]
    up = [v(ab, c, z1) for c in (b0, b1)]
    bm.faces.new((lo[0], lo[1], hi[1], hi[0]))
    bm.faces.new((hi[0], hi[1], up[1], up[0]))
    bm.faces.new((lo[0], up[0], up[1], lo[1]))
    bm.faces.new((lo[0], hi[0], up[0]))
    bm.faces.new((lo[1], up[1], hi[1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ramp = obj_from_bmesh(kit.unique("RAMP_"), bm, [M["concrete"]], kit.colliders)
    ramp.display_type, ramp.hide_render = "WIRE", True
    lo_h, hi_h = sorted((ab, a_high))
    if axis == "x":
        kit.collider("FLOOR", lo_h, hi_h, b0, b1, z1 - 0.25, z1)
    else:
        kit.collider("FLOOR", b0, b1, lo_h, hi_h, z1 - 0.25, z1)


def stairs(kit, coll, levels):
    """One long flight up the hold's starboard side, climbing aft, to a landing over the aft
    bulkhead at the boat deck's height, which steps off onto the boat deck's open front by
    the wheelhouse's starboard side."""
    hold, boat = levels["hold"], levels["boat"]
    steel = kit.M["steel"]
    y0, y1, head = STAIR
    rise = boat - hold
    foot = head + rise / math.tan(math.radians(33))
    steel_stair(kit, coll, "x", foot, head, y0, y1, hold, boat, 16, rail_side="high")
    # The landing: from the flight's head back over the bulkhead to the boat deck's edge.
    box(kit.unique("wreck_landing"), BOAT[1] - 0.1, head, y0, y1, boat - 0.04, boat, steel, coll)
    kit.collider("FLOOR", BOAT[1] - 0.25, head + 0.06, y0, y1, boat - 0.25, boat)
    K.railing(kit, coll, [(head, y1 - 0.03), (BOAT[1] + 0.05, y1 - 0.03)], boat, mat=steel)
    K.railing(kit, coll, [(head, y0 + 0.03), (BOAT[1] + 0.05, y0 + 0.03)], boat, mat=steel)
    # Its legs: square posts down onto the bulkhead's top.
    for y in (y0 + 0.1, y1 - 0.1):
        box(kit.unique("wreck_post"), -9.1, -9.0, y - 0.04, y + 0.04, levels["coaming"], boat - 0.04, steel, coll)
    return foot


# ---- Colliders ----

def colliders(kit, probe, levels, sill, plate_ramp, foot):
    hold, coaming, deck, boat, wheel = levels["hold"], levels["coaming"], levels["deck"], levels["boat"], levels["wheel"]
    top = levels["side"]
    t = 0.12
    # Round the hull: thin boxes along each side every 1.5 m, out to its widest between the sand
    # and the deck edge (nobody walks under the flare), a gap in the starboard side at the breach.
    xs = np.arange(-17.0, 17.01, 1.5)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        w = max(probe.half_width(x, z) for x in (x0, (x0 + x1) / 2, x1) for z in (0.2, 1.0, 2.0, 3.0, 3.8))
        if w < 0.3:
            continue
        inner = max(w - 0.6, 0.0)
        for sign in (1, -1):
            if sign < 0 and x1 > BREACH_X[0] + 0.5 and x0 < BREACH_X[1] - 0.5:
                if x0 < BREACH_X[0] + 0.5:
                    kit.collider("WALL", x0, BREACH_X[0] + 0.5, -w - t, -inner, -0.5, top)
                if x1 > BREACH_X[1] - 0.5:
                    kit.collider("WALL", BREACH_X[1] - 0.5, x1, -w - t, -inner, -0.5, top)
                continue
            y0, y1 = (inner, w + t) if sign > 0 else (-w - t, -inner)
            kit.collider("WALL", x0, x1, y0, y1, -0.5, top)
    # Stem and stern: the narrow ends closed off.
    kit.collider("WALL", 16.6, 17.2, -0.6, 0.6, -0.5, top + 3)
    kit.collider("WALL", -17.2, -16.4, -1.5, 1.5, -0.5, top + 1)
    # The breach's sill is the hold floor; the plate up to it.
    xr, yr, _ = plate_ramp
    bm = bmesh.new()
    y_lo, y_hi = yr
    lo = [bm.verts.new((x, y_lo, -0.3)) for x in xr]
    hi = [bm.verts.new((x, y_hi, -0.3)) for x in xr]
    up = [bm.verts.new((x, y_hi, sill)) for x in xr]
    bm.faces.new((lo[0], lo[1], hi[1], hi[0]))
    bm.faces.new((hi[0], hi[1], up[1], up[0]))
    bm.faces.new((lo[0], up[0], up[1], lo[1]))
    bm.faces.new((lo[0], hi[0], up[0]))
    bm.faces.new((lo[1], up[1], hi[1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ramp = obj_from_bmesh(kit.unique("RAMP_"), bm, [kit.M["concrete"]], kit.colliders)
    ramp.display_type, ramp.hide_render = "WIRE", True
    # Through the breach (the hull wall's thickness) onto the hold floor.
    kit.collider("FLOOR", BREACH_X[0] + 0.5, BREACH_X[1] - 0.5, y_hi - 0.05, HOLD[2] + 0.05, sill - 0.3, sill)
    # The hold. (Floors run on under the walls round them: a floor's edge at a wall's face reads
    # as a ledge to drop off before the wall is met.)
    kit.collider("FLOOR", HOLD[0] - 0.3, HOLD[1] + 0.5, HOLD[2] - 0.3, HOLD[3] + 0.3, hold - 0.3, hold)
    kit.collider("WALL", HOLD[1], HOLD[1] + 0.5, HOLD[2] - 0.3, HOLD[3] + 0.3, hold - 0.3, top + 0.5)   # forward bulkhead
    kit.collider("WALL", HOLD[0] - 0.35, HOLD[0], HOLD[2] - 0.3, HOLD[3] + 0.3, hold - 0.3, coaming)   # aft bulkhead
    # The open side decks outboard of the deckhouse, and the stern's deck abaft it.
    for sign in (1, -1):
        y0, y1 = (2.9, 3.6) if sign > 0 else (-3.6, -2.9)
        kit.collider("FLOOR", -15.6, SUPER_X, y0, y1, deck - 0.25, deck)
    kit.collider("FLOOR", -16.6, -15.6, -2.9, 2.9, deck - 0.25, deck)
    # The deckhouse (closed): its walls from the deck to the boat deck, tapering aft with it.
    for x0 in np.arange(BOAT[0], SUPER_X - 0.01, 0.5):
        x1 = min(x0 + 0.5, SUPER_X)
        h = boat_edge(x0) - 0.25
        kit.collider("WALL", x0, x1, -h, h, deck - 0.25, boat - 0.05)
    # The boat deck: its floor, railed round its sides and aft edge (Meshy's rails) and along
    # its open front but where the landing comes in.
    for x0 in np.arange(BOAT[0], BOAT[1] - 0.01, 0.25):
        x1 = min(x0 + 0.25, BOAT[1])
        e = max(boat_edge(x0), boat_edge(x1))
        kit.collider("FLOOR", x0, x1, -e, e, boat - 0.25, boat)
        for sign in (1, -1):
            a, b = sorted((sign * (min(boat_edge(x0), boat_edge(x1)) - 0.04), sign * (e + 0.05)))   # Meshy's rails are 12 cm in: the walker may lean on them
            kit.collider("WALL", x0, x1, a, b, boat - 0.25, boat + 1.1)
    kit.collider("WALL", BOAT[0] - 0.25, BOAT[0], -boat_edge(BOAT[0]), boat_edge(BOAT[0]), boat - 0.25, boat + 1.1)
    y0, y1, head = STAIR
    kit.collider("WALL", BOAT[1] - 0.05, BOAT[1] + 0.2, y1, boat_edge(BOAT[1]), boat - 0.25, boat + 1.1)
    kit.collider("WALL", BOAT[1] - 0.05, BOAT[1] + 0.2, -boat_edge(BOAT[1]), y0, boat - 0.25, boat + 1.1)
    # The funnel abaft the wheelhouse.
    fx, fr = FUNNEL
    kit.collider("WALL", fx - fr, fx + fr, -fr, fr, boat - 0.25, boat + 3.3)
    # The wheelhouse: its floor, its walls (the doorway a gap in the aft one).
    wx0, wx1, wy0, wy1 = WHEELHOUSE
    w = WALL_T
    kit.collider("FLOOR", wx0 - w, wx1 + w, wy0 - w, wy1 + w, wheel - 0.25, wheel)
    kit.collider("WALL", wx1, wx1 + w, wy0 - w, wy1 + w, boat - 0.25, wheel + 2.15)
    kit.collider("WALL", wx0, wx1, wy1, wy1 + w, boat - 0.25, wheel + 2.15)
    kit.collider("WALL", wx0, wx1, wy0 - w, wy0, boat - 0.25, wheel + 2.15)
    kit.collider("WALL", wx0 - w, wx0, DOOR[1], wy1 + w, boat - 0.25, wheel + 2.15)
    kit.collider("WALL", wx0 - w, wx0, wy0 - w, DOOR[0], boat - 0.25, wheel + 2.15)


def rooms(kit, lv):
    """The ROOM_ boxes and PORTAL_ openings (docs/models.md) of the two places with an inside: the
    hold, open to the sky and to the beach through the breach, and the wheelhouse, windowed all
    round, its door aft. Everything else of the wreck is outside."""
    hold, wheel = lv["hold"], lv["wheel"]
    x0, x1, y0, y1 = HOLD
    hatch = 3.7                              # just under the sides' lowest edge
    # Its sides are dished: up to 20 cm wider than the measured faces.
    kit.room("hold", x0, x1, y0, y1, hold, hatch - 0.05, into=0.25)
    kit.portal("hatch", x0, x1, y0, y1, hatch, hatch + 0.2)
    kit.portal("breach", BREACH_X[0] - 0.3, BREACH_X[1] + 0.3, y0 - 0.8, y0, hold, hatch - 0.1)
    x0, x1, y0, y1 = WHEELHOUSE
    w = WALL_T
    sill, head = wheel + 1.05, wheel + 1.85  # the windows' band
    kit.room("wheelhouse", x0, x1, y0, y1, wheel, wheel + 2.1)
    kit.portal("front", x1, x1 + w, y0 + 0.1, y1 - 0.1, sill, head)
    for a, b in ((y0 + 0.1, DOOR[0]), (DOOR[1], y1 - 0.1)):
        kit.portal("back", x0 - w, x0, a, b, sill, head)
    kit.portal("doorway", x0 - w, x0, DOOR[0], DOOR[1], wheel, wheel + 2.05)
    for a, b in ((y0 - w, y0), (y1, y1 + w)):
        kit.portal("side", x0 + 0.1, x1 - 0.1, a, b, sill, head)


# ---- The wheelhouse door ----

DOOR_OPEN = -70.0                    # left ajar into the wheelhouse (degrees, counter-clockwise from above)


def door(kit, coll, wheel, mat):
    """The wheelhouse's steel door (kit.door), hung in the aft doorway on its starboard jamb (as
    far in from it as the tower's, so its handles clear the wall): it swings in along the aft
    wall, or out towards the funnel; rusted."""
    x = WHEELHOUSE[0] - WALL_T / 2
    return K.door(kit, coll, "wheelhouse", "y", x, DOOR[0] + 0.09, DOOR[1] - 0.02, wheel,
                  swing=(-90, 90), opened=DOOR_OPEN, mat=mat)


def add_door():
    """Hangs the door on the saved model (models/shipwreck.blend, open) and exports it again."""
    lo_ob = bpy.data.objects[f"meshy_{NAME}"]
    boat = levels_of(Probe(lo_ob))["wheel"]
    for ob in [o for o in bpy.data.objects if o.name.startswith("DOOR_")]:
        bpy.data.objects.remove(ob)

    class Parts:
        M = {"door": bpy.data.materials["surface_rust"]}
    ob = door(Parts, bpy.data.collections["wreck"], boat, bpy.data.materials["surface_rust"])
    mod = ob.modifiers.new("chamfer", "BEVEL")
    mod.width, mod.segments, mod.limit_method, mod.use_clamp_overlap = 0.01, 1, "ANGLE", True
    bpy.ops.wm.save_mainfile()
    glb = os.path.join(HERE, "..", "Sources", "IslandCore", "Models", f"{NAME}.glb")
    export.export(os.path.normpath(glb))
    print(f"door hung at z {boat:.2f}; wrote {bpy.data.filepath} and {glb}")


def levels_of(probe):
    lv = {
        "hold": probe.down(0.0, 0.0),
        "coaming": probe.down(HOLD[0] - 0.05, 0.0, 4.5),       # the aft bulkhead's top
        "deck": probe.down(-12.0, -3.2, 4.9),                   # the side decks by the deckhouse
        "boat": probe.down(-10.5, -2.3, 6.9),
        "wheel": probe.down((WHEELHOUSE[0] + WHEELHOUSE[1]) / 2, 0.0, 6.9),
        "side": probe.down(0.0, HOLD[2] - 0.25, 6.0),           # the sides' top
    }
    print("levels: " + ", ".join(f"{k} {v:.2f}" for k, v in lv.items()))
    return lv


# ---- Props ----

# Where the loose gear lies: (prop, x, y, level, yaw, tip, collide). The level is a name in
# levels_of(), "sand" (z = 0) or a number; props from models/wreck-props.blend (Hunyuan3D) and
# models/tower-props.blend (the drum). The walk (the plate, the hold
# from the breach to its stair, the stairs, the landing, the walkway, the doorway) stays clear.
PROPS = [
    # The hold: drums stood in its forward starboard corner, one fallen and rolled aft; crates
    # to port, one aft; a toolbox left mid-hold.
    ("drum", 4.8, -2.8, "hold", 10, 0, True),
    ("drum", 4.1, -2.95, "hold", 50, 0, True),
    ("drum", 4.6, -2.15, "hold", 0, 0, True),
    ("drum", 2.6, -1.0, "hold", 35, 90, True),
    ("crate", 4.5, 2.75, "hold", 8, 0, True),
    ("crate", 3.2, 2.9, "hold", -12, 0, True),
    ("crate", -7.6, 2.6, "hold", -24, 0, True),
    ("toolbox", -4.6, 1.6, "hold", 15, 0, True),
    # The side deck to port, and the wheelhouse's starboard side.
    ("drum", -11.9, 3.25, "deck", 0, 0, True),
    ("drum", -12.6, 3.2, "deck", 30, 0, True),
    ("lifering", -10.6, -1.97, "wheel+0.7", 0, -90, False),
    # The wheelhouse (the wheel and the telegraph are helm()'s): a lantern and a toolbox on
    # the floor.
    ("lantern", -9.75, 1.35, "wheel", 20, 0, False),
    ("toolbox", -11.55, 1.3, "wheel", 80, 0, True),
    # The foredeck's windlass.
    ("winch", 7.6, 0.0, "fore", -90, 0, True),
    # The beach: what washed out of the breach.
    ("crate", -5.8, -7.9, "sand", 68, 0, True),
    ("drum", 6.8, -7.2, "sand", -20, 90, True),
    ("lifering", 3.6, -8.6, "sand", 40, 0, False),
]


def helm(kit, coll, x, y, z):
    """The steering stand at the wheelhouse's front windows: a painted pedestal, the wheel on
    its aft face (rusted steel: rim, eight spokes run out into handles, a hub), and the engine
    telegraph to port of it on a column of its own."""
    grey, steel = kit.M["grey"], kit.M["steel"]
    box(kit.unique("wreck_pedestal"), x - 0.14, x + 0.14, y - 0.17, y + 0.17, z, z + 1.0, grey, coll)
    box(kit.unique("wreck_pedestal_cap"), x - 0.17, x + 0.17, y - 0.2, y + 0.2, z + 0.98, z + 1.04, grey, coll)
    hub = (x - 0.14, y, z + 1.12)
    cylinder(kit.unique("wreck_hub"), (hub[0] - 0.16, y, hub[2]), "x", 0.075, 0.16, steel, coll, segments=12)
    wx = hub[0] - 0.1
    ring = [(wx, y + 0.42 * math.cos(2 * math.pi * k / 24), hub[2] + 0.42 * math.sin(2 * math.pi * k / 24))
            for k in range(25)]
    pipe(kit.unique("wreck_rim"), ring, 0.024, steel, coll)
    for k in range(8):
        a = 2 * math.pi * (k + 0.5) / 8
        c, s_ = math.cos(a), math.sin(a)
        pipe(kit.unique("wreck_spoke"), [(wx, y + 0.07 * c, hub[2] + 0.07 * s_), (wx, y + 0.56 * c, hub[2] + 0.56 * s_)],
             0.016 if k % 2 else 0.018, steel, coll)
    kit.collider("COL", wx - 0.1, x + 0.17, y - 0.6, y + 0.6, z, z + 1.0)
    # The telegraph: a column, its dial's drum across the ship, its lever.
    ty = y + 0.95
    cylinder(kit.unique("wreck_telegraph_column"), (x, ty, z), "z", 0.075, 0.95, grey, coll, segments=12)
    cylinder(kit.unique("wreck_telegraph_head"), (x - 0.07, ty, z + 1.13), "x", 0.19, 0.14, grey, coll, segments=20)
    pipe(kit.unique("wreck_telegraph_lever"), [(x - 0.1, ty, z + 1.13), (x - 0.1, ty + 0.12, z + 1.36)], 0.014, steel, coll)
    kit.collider("COL", x - 0.2, x + 0.1, ty - 0.2, ty + 0.2, z, z + 1.0)


def props(kit, coll, probe, lv):
    lib = {}
    for path in ("wreck-props.blend", "tower-props.blend"):
        full = os.path.join(HERE, path)
        if os.path.exists(full):
            lib.update(K.props(full))
    levels = dict(lv, sand=0.0, fore=probe.down(7.6, 0.0))
    placed = 0
    for name, x, y, level, yaw, tip, collide in PROPS:
        if name not in lib:
            print(f"props: no {name} in the libraries")
            continue
        base, _, extra = level.partition("+") if isinstance(level, str) else (None, None, None)
        z = levels[base] + float(extra or 0) if base else float(level)
        K.place(kit, coll, lib, name, x, y, z, yaw=yaw, tip=tip, collide=collide)
        placed += 1
    for ob in list(bpy.data.objects):     # the libraries' own objects: only their copies stay
        if ob.name.startswith("meshy_") and ob.users_collection == () and ob.name != f"meshy_{NAME}":
            bpy.data.objects.remove(ob)
    print(f"props: {placed} placed")


# ---- Build ----

def build(meshy_blend, out=None):
    global TEX
    if out:
        TEX = os.path.join(out, "textures")
    use_hangar_bake()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    hi_ob = load_high(meshy_blend)
    fit(hi_ob)
    lo_ob = hi_ob.copy()
    lo_ob.data = hi_ob.data.copy()
    lo_ob.name = lo_ob.data.name = f"meshy_{NAME}"
    bpy.context.scene.collection.objects.link(lo_ob)
    decimate(lo_ob)
    shade(hi_ob)
    shade(lo_ob)
    # Both: baked from Meshy's lumpy normals, the normal map would carry the lumps back in.
    deck = levels_of(Probe(lo_ob))["deck"]
    flat_walls(hi_ob, deck - 0.3)
    flat_walls(lo_ob, deck - 0.3)
    texel = unwrap(lo_ob)
    paths, depth = hangar.bake(hi_ob, lo_ob, texel, cage=0.05)
    materials(lo_ob, paths, depth)
    hm = hi_ob.data
    bpy.data.objects.remove(hi_ob)
    bpy.data.meshes.remove(hm)
    bpy.data.orphans_purge(do_recursive=True)

    kit = K.Kit(NAME)
    coll = collection("wreck")
    probe = Probe(lo_ob)
    lv = levels_of(probe)
    outside = probe.half_width(0.0, lv["hold"] - 0.3)
    sill = breach(lo_ob, probe, kit.M["steel"])
    plate_ramp = plate(coll, sill, outside, kit.M["steel"])
    wheelhouse(lo_ob, lv["wheel"], kit.M["trim"], kit.M["steel"])
    flat_walls(lo_ob, lv["deck"] - 0.3)      # again: the doorway's cut faces lost theirs
    foot = stairs(kit, coll, lv)
    colliders(kit, Probe(lo_ob), lv, sill, plate_ramp, foot)
    gear = collection("gear")
    helm(kit, gear, WHEELHOUSE[1] - 0.5, 0.0, lv["wheel"])
    props(kit, gear, Probe(lo_ob), lv)
    rooms(kit, lv)
    door(kit, gear, lv["wheel"], kit.M["steel"])
    kit.finish()
    for im in bpy.data.images:
        im.filepath = bpy.path.relpath(im.filepath, start=out or HERE)
    print(f"low: {tris(lo_ob)} triangles in the hull")
    return lo_ob


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if argv and argv[0] == "--add-door":
        add_door()
        sys.exit(0)
    if argv and argv[0] == "--source":
        source(os.path.expanduser(argv[1]), os.path.expanduser(argv[2]))
        sys.exit(0)
    out = None
    if "--out" in argv:
        out = os.path.expanduser(argv[argv.index("--out") + 1])
        del argv[argv.index("--out"):argv.index("--out") + 2]
        os.makedirs(out, exist_ok=True)
    build(os.path.expanduser(argv[0]), out)
    blend = os.path.join(out or HERE, f"{NAME}.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    problems = export.check()
    if problems:
        print(problems)
        sys.exit(1)
    glb = os.path.join(out, f"{NAME}.glb") if out else os.path.join(HERE, "..", "Sources", "IslandCore", "Models", f"{NAME}.glb")
    export.export(glb)
    print(f"wrote {blend} and {glb}")
