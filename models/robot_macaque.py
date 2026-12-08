"""Builds the walker's robot macaque, saves it as models/robot-macaque.blend.

    blender -b --factory-startup --python models/robot_macaque.py

A man-sized robot macaque, weathered industrial: about 1.0 m at the shoulder on all fours
and about 1.7 m stood up. Macaque proportions (arms a little longer than legs, a compact
torso, no tail, a rounded skull with a faceted breathing mask for a muzzle, a bar of work
lights for a brow over deep-set eyes, small round ears, hands with a thumb and four fingers, feet with a grasping
big toe), built as painted steel armour panels over a dark gunmetal frame, with exposed
hydraulic pistons and cable bundles at the big joints, rubber pads on palms and soles and a
battery pack with a vent on its back.

Every part that will follow one bone is its own object, its origin at that bone's joint, and
parented down the chain (pelvis → abdomen → chest → neck → head; chest → upper arm →
forearm → hand → fingers; pelvis → thigh → shank → foot → toes), so it
can be rigidly skinned later. It is built in its walking stance: palms flat, hind feet flat.

Frame: metres, +Z up, origin on the ground under the body's centre, facing +Y (the walker's
body frame). Materials follow docs/models.md (`paint_…`, `steel`, `galvanised`, `rubber`);
`look_materials()` adds procedural wear (paint worn through to stainless, rust on the carbon-steel
frame, grime) for the look renders only: the engine draws its own. The brow lamps use
`lamp_light`, an emissive material: LIGHT_COLOUR and LIGHT_STRENGTH set it.

Built step by step (each a function below) so it can be run piece by piece in an open
Blender through the MCP server: `setup()`, `torso()`, `head()`, `arms()`, `legs()`,
`details()`, then `look_materials()`, `stage()`, `render_round(n)` and `render_night(path)`.
"""

import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.expanduser(
    "~/JScottGraves/island-walker-macaque/models")
sys.path.insert(0, HERE)

NAME = "robot-macaque"

# ---- Colours ----
# Faded safety orange armour over a gunmetal frame: industrial heritage (lifting gear, hazard
# paint), readable against the island's greens and the bluish sky, and orange chalks and
# rusts convincingly.
ORANGE = (0.50, 0.12, 0.016)
GUNMETAL = (0.075, 0.08, 0.085)
# Brow work lights: cool white, about 5500 K (linear RGB). Strength is the emission strength of
# the lamp faces (and scales the night render's projected light).
LIGHT_COLOUR = (1.0, 0.84, 0.75)
LIGHT_STRENGTH = 12.0

# ---- Stance: joints (x right, y forward, z up), left side; the right mirrors x ----
SHOULDER = Vector((0.20, 0.28, 0.94))
ELBOW = Vector((0.22, 0.20, 0.54))
WRIST = Vector((0.21, 0.30, 0.13))
HIP = Vector((0.16, -0.26, 0.80))
KNEE = Vector((0.19, -0.10, 0.46))
ANKLE = Vector((0.18, -0.34, 0.13))
NECK_BASE = Vector((0, 0.36, 1.00))
HEAD_JOINT = Vector((0, 0.47, 1.07))

M = {}
C = {}
PARTS = {}


# ---- Scene ----

def setup():
    """Empty scene (in the open Blender too: data cleared, add-ons kept)."""
    if bpy.app.background:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    else:
        for ob in list(bpy.data.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        for coll in list(bpy.data.collections):
            bpy.data.collections.remove(coll)
        for block in (bpy.data.meshes, bpy.data.materials, bpy.data.curves, bpy.data.lights,
                      bpy.data.cameras, bpy.data.worlds, bpy.data.images):
            for item in list(block):
                block.remove(item)
    bpy.context.scene.unit_settings.system = "METRIC"
    M.clear()
    C.clear()
    PARTS.clear()
    for key, colour, rough, metal in [
        ("orange", ORANGE, 0.55, 0.0),
        ("frame", GUNMETAL, 0.45, 0.6),
        ("steel", (0.30, 0.16, 0.08), 0.75, 0.6),
        ("galv", (0.62, 0.63, 0.64), 0.25, 1.0),
        ("rubber", (0.025, 0.025, 0.025), 0.9, 0.0),
        ("lens", (0.01, 0.012, 0.015), 0.05, 0.0),
        ("cable", (0.03, 0.03, 0.03), 0.6, 0.0),
        ("light", (0.8, 0.8, 0.8), 0.1, 0.0),
    ]:
        name = {"orange": "paint_orange", "frame": "paint_gunmetal", "steel": "steel", "galv": "galvanised",
                "rubber": "rubber", "lens": "paint_lens", "cable": "rubber_cable",
                "light": "lamp_light"}[key]
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = metal
        m.diffuse_color = (*colour, 1.0)
        M[key] = m
    set_light(LIGHT_COLOUR, LIGHT_STRENGTH)
    for name in ["body", "head", "arms", "legs", "details"]:
        c = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(c)
        C[name] = c


# ---- Mesh helpers ----

def mesh_object(name, bm, mats, coll, origin=Vector((0, 0, 0)), smooth=35):
    """An object from bm (world coordinates), its origin moved to `origin`."""
    bmesh.ops.translate(bm, verts=bm.verts, vec=-origin)
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(smooth))
    ob = bpy.data.objects.new(name, me)
    ob.location = origin
    coll.objects.link(ob)
    return ob


def frame_to(a, b, roll_hint=Vector((0, 1, 0))):
    """A rotation taking local +Z to the direction a→b, local +Y as near roll_hint as it goes."""
    z = (b - a).normalized()
    x = roll_hint.cross(z)
    if x.length < 1e-6:
        x = Vector((1, 0, 0)).cross(z)
    x.normalize()
    y = z.cross(x)
    return Matrix((x, y, z)).transposed()


def rounded_box(bm, half, centre=Vector((0, 0, 0)), bevel=0.02, rot=None, segments=2, mat=0):
    """A box with bevelled edges added to bm."""
    geom = bmesh.ops.create_cube(bm, size=1.0)
    verts = geom["verts"]
    for v in verts:
        v.co = Vector((v.co.x * 2 * half[0], v.co.y * 2 * half[1], v.co.z * 2 * half[2]))
    edges = list({e for v in verts for e in v.link_edges})
    if bevel > 0:
        res = bmesh.ops.bevel(bm, geom=verts + edges, offset=min(bevel, min(half) * 0.9), segments=segments,
                              affect="EDGES", profile=0.5)
        verts = list({v for f in res["faces"] for v in f.verts} | set(verts) - set(res["verts"]) | set(res["verts"]))
        verts = [v for v in verts if v.is_valid]
    faces = list({f for v in verts for f in v.link_faces})
    for f in faces:
        f.material_index = mat
    if rot is not None:
        bmesh.ops.rotate(bm, verts=verts, cent=(0, 0, 0), matrix=rot)
    bmesh.ops.translate(bm, verts=verts, vec=centre)
    return verts


def hull(bm, points, mat=0):
    """A faceted convex solid through the given points, added to bm."""
    verts = [bm.verts.new(Vector(p)) for p in points]
    res = bmesh.ops.convex_hull(bm, input=verts)
    for g in res["geom_interior"] + res["geom_unused"]:
        if isinstance(g, bmesh.types.BMVert) and g.is_valid:
            bm.verts.remove(g)
    faces = [g for g in res["geom"] if isinstance(g, bmesh.types.BMFace)]
    for f in faces:
        f.material_index = mat
    return faces


def light_bar(bm, centre, rot):
    """The brow: a work-light bar in place of a brow ridge, the same mass so it still shades
    the eyes. A gunmetal housing under an orange-painted cap, seven rectangular lamp modules
    set into its face, each in a steel bezel, and a guard of two rods across the front on end
    brackets."""
    L = lambda x, y, z: centre + rot @ Vector((x, y, z))
    rounded_box(bm, (0.104, 0.026, 0.024), centre, bevel=0.008, rot=rot, mat=1)            # housing
    rounded_box(bm, (0.110, 0.032, 0.009), L(0, 0.0, 0.024), bevel=0.007, rot=rot, mat=0)  # painted cap
    for i in range(7):
        x = -0.081 + 0.027 * i
        rounded_box(bm, (0.0125, 0.004, 0.0145), L(x, 0.025, -0.002), bevel=0.002, segments=1, rot=rot, mat=6)
        rounded_box(bm, (0.0100, 0.003, 0.0120), L(x, 0.028, -0.002), bevel=0.0015, segments=1, rot=rot, mat=7)
    for z in (0.006, -0.010):
        cylinder(bm, L(-0.100, 0.040, z), L(0.100, 0.040, z), 0.0024, segments=6, mat=3)   # guard rods
    for x in (-0.100, 0.100):
        rounded_box(bm, (0.004, 0.008, 0.015), L(x, 0.033, -0.002), bevel=0.0015, segments=1, rot=rot, mat=3)


def respirator(bm, skull):
    """The muzzle: no mouth, a hard faceted breathing mask instead. A gunmetal wedge that
    narrows to a point at the chin, a raised ridge down its centre, a triangle of steel
    slats on the front and a round filter can low on each cheek."""
    o = skull
    P = lambda x, y, z: o + Vector((x, y, z))
    hull(bm, [P(0.075, 0.075, -0.025), P(-0.075, 0.075, -0.025),      # top, against the face
              P(0.045, 0.145, -0.04), P(-0.045, 0.145, -0.04),        # front shoulders
              P(0, 0.168, -0.045),                                    # nose ridge
              P(0.062, 0.06, -0.115), P(-0.062, 0.06, -0.115),        # lower back corners
              P(0.03, 0.125, -0.125), P(-0.03, 0.125, -0.125),        # lower front corners
              P(0, 0.15, -0.14)], mat=1)                              # chin point
    # Centre ridge, a raised galvanised spine from the nose to the chin.
    hull(bm, [P(0.006, 0.166, -0.04), P(-0.006, 0.166, -0.04), P(0, 0.175, -0.05),
              P(0.005, 0.152, -0.135), P(-0.005, 0.152, -0.135), P(0, 0.158, -0.13)], mat=3)
    # Vent: vertical slots either side of the ridge, shortening outwards so the grille
    # makes a downward-pointing triangle; each lies on the mask's front facets.
    def front(x, z):
        """A point just proud of the mask's front at (x, z)."""
        t = (-0.045 - z) / 0.095
        y = (0.168 - 0.5 * abs(x)) * (1 - t) + (0.15 - 0.83 * abs(x)) * t
        return P(x, y + 0.002, z)
    for i in range(3):
        x = 0.012 + 0.0095 * i
        top, bottom = -0.058 - 0.008 * i, -0.125 + 0.018 * i
        for s in (1, -1):
            tapered(bm, front(s * x, bottom), front(s * x, top), 0.0028, 0.0035, 0.0028, 0.0035,
                    bevel=0.0012, mat=6, roll=Vector((0, 1, 0)))
    # Cheek plates: angular slabs hugging the jaw line, flaring slightly at the back.
    for s in (1, -1):
        hull(bm, [P(0.062 * s, 0.095, -0.040), P(0.058 * s, 0.075, -0.112), P(0.086 * s, 0.010, -0.050),
                  P(0.084 * s, -0.005, -0.098), P(0.072 * s, 0.090, -0.044), P(0.068 * s, 0.072, -0.108),
                  P(0.098 * s, 0.008, -0.056), P(0.100 * s, -0.012, -0.102)], mat=1)
    # Filter cans, small, low on the mask's lower corners, angled down and out.
    for s in (1, -1):
        a = P(0.045 * s, 0.105, -0.11)
        b = a + Vector((0.02 * s, 0.012, -0.022))
        cylinder(bm, a, b, 0.021, 0.02, segments=16, mat=1)
        cylinder(bm, b, b + Vector((0.004 * s, 0.0025, -0.0045)), 0.016, segments=16, mat=6)
        for k in range(2):
            t = 0.35 + 0.3 * k
            cylinder(bm, a.lerp(b, t) - Vector((0.0015 * s, 0, 0.0015)), a.lerp(b, t) + Vector((0.0015 * s, 0, 0.0015)),
                     0.023, segments=16, mat=3)


def tapered(bm, a, b, w0, d0, w1, d1, bevel=0.025, roll=Vector((0, 1, 0)), mat=0, inset=(0.0, 0.0)):
    """A tapered bevelled box from joint a to joint b: w (x) and d (y) half sizes at each end."""
    length = (b - a).length
    geom = bmesh.ops.create_cube(bm, size=1.0)
    verts = geom["verts"]
    for v in verts:
        t = 0.5 + v.co.z  # 0 at a, 1 at b
        w = w0 + (w1 - w0) * t
        d = d0 + (d1 - d0) * t
        z0, z1 = inset
        v.co = Vector((math.copysign(w, v.co.x), math.copysign(d, v.co.y), z0 + t * (length - z0 - z1)))
    edges = list({e for v in verts for e in v.link_edges})
    res = bmesh.ops.bevel(bm, geom=verts + edges, offset=min(bevel, w1 * 0.9, d1 * 0.9, w0 * 0.9, d0 * 0.9),
                          segments=2, affect="EDGES", profile=0.5)
    allv = [v for v in set(verts) | set(res["verts"]) if v.is_valid]
    for f in {f for v in allv for f in v.link_faces}:
        f.material_index = mat
    bmesh.ops.rotate(bm, verts=allv, cent=(0, 0, 0), matrix=frame_to(a, b, roll))
    bmesh.ops.translate(bm, verts=allv, vec=a)
    return allv


def cylinder(bm, a, b, r0, r1=None, segments=12, mat=0, caps=True):
    """A cylinder (or cone) from a to b."""
    r1 = r0 if r1 is None else r1
    length = (b - a).length
    geom = bmesh.ops.create_cone(bm, cap_ends=caps, cap_tris=False, segments=segments, radius1=r0, radius2=r1,
                                 depth=length)
    verts = geom["verts"]
    bmesh.ops.translate(bm, verts=verts, vec=(0, 0, length / 2))
    bmesh.ops.rotate(bm, verts=verts, cent=(0, 0, 0), matrix=frame_to(a, b, Vector((0, 0, 1)) if abs((b - a).normalized().z) < 0.9 else Vector((0, 1, 0))))
    bmesh.ops.translate(bm, verts=verts, vec=a)
    for f in {f for v in verts for f in v.link_faces}:
        f.material_index = mat
    return verts


def sphere(bm, centre, radii, segments=16, rings=10, mat=0, rot=None):
    geom = bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=rings, radius=1.0)
    verts = geom["verts"]
    for v in verts:
        v.co = Vector((v.co.x * radii[0], v.co.y * radii[1], v.co.z * radii[2]))
    if rot is not None:
        bmesh.ops.rotate(bm, verts=verts, cent=(0, 0, 0), matrix=rot)
    bmesh.ops.translate(bm, verts=verts, vec=centre)
    for f in {f for v in verts for f in v.link_faces}:
        f.material_index = mat
    return verts


def bolts(bm, points, normal, r=0.008, h=0.006, mat=1):
    """Hex bolt heads standing on a surface."""
    n = Vector(normal).normalized()
    for p in points:
        cylinder(bm, Vector(p), Vector(p) + n * h, r, r * 0.9, segments=6, mat=mat)


def mirror(v):
    return Vector((-v.x, v.y, v.z))


def part(name, bm, mats, coll, origin, parent=None):
    ob = mesh_object(name, bm, mats, coll, origin)
    PARTS[name] = ob
    if parent is not None:
        p = PARTS[parent]
        bpy.context.view_layer.update()
        ob.parent = p
        ob.matrix_parent_inverse = p.matrix_world.inverted()
    return ob


def piston(bm, a, b, mat_body=1, mat_rod=3, r=0.018):
    """A hydraulic ram from a to b: a painted barrel half the way, a bright rod the rest, eyes at the ends."""
    mid = a.lerp(b, 0.55)
    cylinder(bm, a, mid, r, segments=10, mat=mat_body)
    cylinder(bm, mid - (b - a).normalized() * 0.01, b, r * 0.5, segments=8, mat=mat_rod)
    for p in (a, b):
        sphere(bm, p, (r * 0.9, r * 0.9, r * 0.9), segments=8, rings=5, mat=mat_body)


def slotted(bm, shell, rams, travel=0.035, clearance=0.007, mat=3):
    """Adds the armour shell (its own bmesh, world coordinates) to bm with a slot cut through
    it for each ram (a, b, r) that runs past it, so the ram passes through the plate instead
    of into it. Each slot is a rounded stadium a little wider than the barrel, running the
    ram's length plus `travel` at each end so it still clears as the joint bends, and its
    walls are bare steel (the `mat` slot): a steel-lined opening."""
    scene = bpy.context.scene
    me = bpy.data.meshes.new("_shell")
    shell.to_mesh(me)
    shell.free()
    for m in slots():
        me.materials.append(m)
    ob = bpy.data.objects.new("_shell", me)
    scene.collection.objects.link(ob)
    cutters = []
    for a, b, r in rams:
        d = (b - a).normalized()
        w = r + clearance
        cb = bmesh.new()
        tapered(cb, a - d * travel, b + d * travel, w, w, w, w, bevel=w * 0.85, mat=mat)
        cm = bpy.data.meshes.new("_cutter")
        cb.to_mesh(cm)
        cb.free()
        for m in slots():
            cm.materials.append(m)
        co = bpy.data.objects.new("_cutter", cm)
        scene.collection.objects.link(co)
        mod = ob.modifiers.new("slot", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.solver = "EXACT"
        mod.material_mode = "TRANSFER"
        mod.object = co
        cutters.append(co)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    cut = bpy.data.meshes.new_from_object(ob.evaluated_get(depsgraph))
    bm.from_mesh(cut)
    for o in [ob] + cutters:
        data = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.meshes.remove(data)
    bpy.data.meshes.remove(cut)


def cable(bm, points, r=0.012, mat=5, segments=6):
    """A cable through points (straight runs between them, small joints at the bends)."""
    pts = [Vector(p) for p in points]
    for a, b in zip(pts, pts[1:]):
        cylinder(bm, a, b, r, segments=segments, mat=mat, caps=False)
    for p in pts[1:-1]:
        sphere(bm, p, (r, r, r), segments=segments, rings=4, mat=mat)


# Material slots used by the parts: 0 orange armour, 1 gunmetal frame, 2 rubber, 3 galvanised
# (piston rods, bolts), 4 lens, 5 cable, 6 rusty steel.
def slots():
    return [M["orange"], M["frame"], M["rubber"], M["galv"], M["lens"], M["cable"], M["steel"], M["light"]]


def set_light(colour=None, strength=None):
    """The brow lamps' colour and emission strength (one place to change them)."""
    global LIGHT_COLOUR, LIGHT_STRENGTH
    LIGHT_COLOUR = colour or LIGHT_COLOUR
    LIGHT_STRENGTH = LIGHT_STRENGTH if strength is None else strength
    bsdf = M["light"].node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*LIGHT_COLOUR, 1.0)
    bsdf.inputs["Emission Color"].default_value = (*LIGHT_COLOUR, 1.0)
    bsdf.inputs["Emission Strength"].default_value = LIGHT_STRENGTH
    M["light"].diffuse_color = (*LIGHT_COLOUR, 1.0)


# ---- Body ----

def torso():
    """Pelvis, abdomen (an exposed spine between armour) and the chest with its shoulder yoke."""
    pelvis_c = Vector((0, -0.27, 0.82))
    bm = bmesh.new()
    rounded_box(bm, (0.17, 0.12, 0.12), pelvis_c, bevel=0.05, mat=1)
    rounded_box(bm, (0.15, 0.13, 0.05), pelvis_c + Vector((0, -0.01, 0.10)), bevel=0.035, mat=0,
                rot=Matrix.Rotation(math.radians(-6), 3, "X"))          # rump plate
    for s in (1, -1):
        cylinder(bm, Vector((0.13 * s, -0.27, 0.80)), Vector((0.19 * s, -0.27, 0.80)), 0.06, segments=14, mat=1)  # hip sockets
        rounded_box(bm, (0.012, 0.09, 0.08), Vector((0.175 * s, -0.27, 0.84)), bevel=0.01, mat=0)  # hip guards
    bolts(bm, [(x, -0.33, 0.925) for x in (-0.11, 0.11)] + [(x, -0.19, 0.935) for x in (-0.11, 0.11)], (0, 0, 1))
    part("pelvis", bm, slots(), C["body"], pelvis_c)

    abdomen_c = Vector((0, -0.04, 0.86))
    bm = bmesh.new()
    # The spine: three vertebra blocks on a central tube, cables and rams on either side.
    cylinder(bm, Vector((0, -0.17, 0.86)), Vector((0, 0.09, 0.90)), 0.045, segments=12, mat=1)
    for k, y in enumerate((-0.13, -0.05, 0.03)):
        rounded_box(bm, (0.11, 0.025, 0.07), Vector((0, y, 0.87 + 0.012 * k)), bevel=0.015, mat=1)
        rounded_box(bm, (0.14, 0.035, 0.03), Vector((0, y, 0.95 + 0.012 * k)), bevel=0.015, mat=0)  # dorsal plates
    for s in (1, -1):
        piston(bm, Vector((0.135 * s, -0.17, 0.83)), Vector((0.135 * s, 0.09, 0.85)))  # clear of the vertebrae
        cable(bm, [(0.05 * s, -0.18, 0.92), (0.07 * s, -0.04, 0.90), (0.06 * s, 0.10, 0.94)], r=0.014)
    rounded_box(bm, (0.12, 0.13, 0.03), Vector((0, -0.04, 0.76)), bevel=0.02, mat=1,
                rot=Matrix.Rotation(math.radians(-4), 3, "X"))          # belly pan
    part("abdomen", bm, slots(), C["body"], Vector((0, -0.17, 0.86)), parent="pelvis")

    chest_c = Vector((0, 0.24, 0.93))
    bm = bmesh.new()
    rounded_box(bm, (0.17, 0.15, 0.15), chest_c, bevel=0.05, mat=1)          # frame
    rounded_box(bm, (0.19, 0.16, 0.05), chest_c + Vector((0, 0.0, 0.14)), bevel=0.04, mat=0,
                rot=Matrix.Rotation(math.radians(4), 3, "X"))           # back armour
    rounded_box(bm, (0.15, 0.05, 0.12), chest_c + Vector((0, 0.15, -0.02)), bevel=0.035, mat=0,
                rot=Matrix.Rotation(math.radians(-12), 3, "X"))         # breast plate
    rounded_box(bm, (0.13, 0.12, 0.03), chest_c + Vector((0, 0.0, -0.15)), bevel=0.02, mat=0)  # sternum pan
    for s in (1, -1):
        # Shoulder sockets and pauldrons.
        cylinder(bm, Vector((0.12 * s, 0.28, 0.94)), Vector((0.19 * s, 0.28, 0.94)), 0.075, segments=16, mat=1)
        rounded_box(bm, (0.035, 0.11, 0.10), Vector((0.20 * s, 0.27, 1.00)), bevel=0.03, mat=0,
                    rot=Matrix.Rotation(math.radians(-14 * s), 3, "Y"))
        bolts(bm, [(0.235 * s, y, 1.05) for y in (0.20, 0.34)], (s, 0, 0.5))
        # Side panel with seams.
        rounded_box(bm, (0.012, 0.12, 0.09), Vector((0.175 * s, 0.20, 0.88)), bevel=0.01, mat=0)
    bolts(bm, [(x, y, 1.085) for x in (-0.15, 0.15) for y in (0.13, 0.35)], (0, 0, 1))
    part("chest", bm, slots(), C["body"], Vector((0, 0.09, 0.90)), parent="abdomen")


def head():
    """Neck (a ram and cables round a column), the skull with brow, deep-set lens eyes and
    small round ears, and a faceted respirator muzzle in place of a mouth."""
    bm = bmesh.new()
    cylinder(bm, NECK_BASE, HEAD_JOINT, 0.05, 0.045, segments=12, mat=1)
    for k in range(3):
        t = (k + 0.5) / 3
        p = NECK_BASE.lerp(HEAD_JOINT, t)
        cylinder(bm, p - Vector((0, 0.015, 0.012)), p + Vector((0, 0.015, 0.012)), 0.065, segments=12, mat=1)
    piston(bm, Vector((0, 0.386, 0.915)), Vector((0, 0.546, 1.017)), r=0.015)  # under the column, clear of its rings
    for s in (1, -1):
        cable(bm, [(0.06 * s, 0.33, 1.03), (0.07 * s, 0.42, 1.08), (0.05 * s, 0.50, 1.10)], r=0.011)
    part("neck", bm, slots(), C["head"], NECK_BASE, parent="chest")

    skull = Vector((0, 0.56, 1.13))
    bm = bmesh.new()
    sphere(bm, skull + Vector((0, -0.01, 0.01)), (0.12, 0.12, 0.11), segments=24, rings=14, mat=0)  # cranium
    light_bar(bm, skull + Vector((0, 0.095, 0.035)), Matrix.Rotation(math.radians(-10), 3, "X"))  # brow
    respirator(bm, skull)
    for s in (1, -1):
        # Eyes: dark sockets under the brow, a lens with a bright ring.
        eye = skull + Vector((0.045 * s, 0.095, 0.005))
        cylinder(bm, eye - Vector((0, 0.03, 0)), eye + Vector((0, 0.008, 0)), 0.026, segments=14, mat=1)
        cylinder(bm, eye, eye + Vector((0, 0.012, 0)), 0.018, segments=14, mat=4)
        cylinder(bm, eye + Vector((0, 0.008, 0)), eye + Vector((0, 0.013, 0)), 0.021, 0.019, segments=14, mat=3, caps=False)
        # Ears: small round discs set back on the sides.
        ear = skull + Vector((0.115 * s, -0.02, 0.035))
        cylinder(bm, ear, ear + Vector((0.025 * s, -0.005, 0.005)), 0.035, 0.03, segments=12, mat=0)
        cylinder(bm, ear + Vector((0.02 * s, 0, 0)), ear + Vector((0.03 * s, 0, 0)), 0.022, segments=12, mat=1)
    # Crest seam and a sensor stub on the crown.
    rounded_box(bm, (0.006, 0.09, 0.01), skull + Vector((0, -0.01, 0.10)), bevel=0.004, mat=1)
    cylinder(bm, skull + Vector((0.04, -0.04, 0.085)), skull + Vector((0.05, -0.05, 0.14)), 0.006, segments=6, mat=3)
    part("head", bm, slots(), C["head"], HEAD_JOINT, parent="neck")


def hand(side, wrist, prefix):
    """Palm flat on the ground with a rubber pad, four two-jointed fingers and a thumb."""
    s = side
    bm = bmesh.new()
    palm_c = Vector((wrist.x + 0.005 * s, wrist.y + 0.06, 0.05))
    rounded_box(bm, (0.055, 0.065, 0.025), palm_c + Vector((0, 0, 0.012)), bevel=0.018, mat=0)
    rounded_box(bm, (0.05, 0.06, 0.008), palm_c + Vector((0, 0, -0.02)), bevel=0.006, mat=2)   # palm pad
    cylinder(bm, wrist, palm_c + Vector((0, -0.03, 0.03)), 0.03, segments=10, mat=1)          # wrist joint
    bolts(bm, [palm_c + Vector((0.03, -0.02, 0.038)), palm_c + Vector((-0.03, -0.02, 0.038))], (0, 0, 1), r=0.006)
    ob = part(f"{prefix}hand", bm, slots(), C["arms"], wrist, parent=f"{prefix}forearm")

    bm = bmesh.new()
    for i in range(4):
        x = palm_c.x + (-0.039 + 0.026 * i) * s
        base = Vector((x, palm_c.y + 0.065, 0.035))
        knuckle = base + Vector((0, 0.04, -0.008))
        tip = knuckle + Vector((0, 0.035 - 0.004 * abs(i - 1.5), -0.012))
        sphere(bm, base, (0.012, 0.012, 0.012), segments=8, rings=5, mat=1)
        tapered(bm, base, knuckle, 0.011, 0.011, 0.010, 0.010, bevel=0.005, mat=0, roll=Vector((0, 0, 1)))
        sphere(bm, knuckle, (0.010, 0.010, 0.010), segments=8, rings=5, mat=1)
        tapered(bm, knuckle, tip, 0.010, 0.009, 0.008, 0.007, bevel=0.004, mat=0, roll=Vector((0, 0, 1)))
        rounded_box(bm, (0.009, 0.014, 0.003), tip + Vector((0, -0.012, -0.008)), bevel=0.002, mat=2)  # finger pad
    # Thumb, on the inside, angled in.
    tb = palm_c + Vector((-0.05 * s, 0.03, 0.01))
    tm = tb + Vector((-0.02 * s, 0.035, -0.01))
    tt = tm + Vector((0.005 * s, 0.03, -0.012))
    sphere(bm, tb, (0.014, 0.014, 0.014), segments=8, rings=5, mat=1)
    tapered(bm, tb, tm, 0.012, 0.012, 0.011, 0.011, bevel=0.005, mat=0, roll=Vector((0, 0, 1)))
    tapered(bm, tm, tt, 0.011, 0.010, 0.009, 0.008, bevel=0.004, mat=0, roll=Vector((0, 0, 1)))
    part(f"{prefix}fingers", bm, slots(), C["arms"], Vector((palm_c.x, palm_c.y + 0.065, 0.035)), parent=f"{prefix}hand")
    return ob


def arms():
    """Upper arm and forearm (armour shells over a frame, a ram across the elbow, cables from the
    shoulder) and the hands, both sides."""
    for s, prefix in ((1, "l_"), (-1, "r_")):
        sh = Vector((SHOULDER.x * s, SHOULDER.y, SHOULDER.z))
        el = Vector((ELBOW.x * s, ELBOW.y, ELBOW.z))
        wr = Vector((WRIST.x * s, WRIST.y, WRIST.z))
        bm = bmesh.new()
        tapered(bm, sh, el, 0.035, 0.035, 0.03, 0.03, bevel=0.012, mat=1)                 # bone
        shell = bmesh.new()
        tapered(shell, sh, el, 0.08, 0.075, 0.055, 0.052, bevel=0.035, mat=0, inset=(0.06, 0.07))
        ram = (sh + Vector((0.0, -0.07, -0.05)), el + Vector((0.0, -0.06, 0.02)), 0.018)
        slotted(bm, shell, [ram])
        cylinder(bm, el + Vector((-0.05 * s, 0, 0)), el + Vector((0.05 * s, 0, 0)), 0.045, segments=14, mat=1)  # elbow
        piston(bm, *ram[:2], r=ram[2])
        cable(bm, [sh + Vector((-0.06 * s, 0.03, 0.02)), sh.lerp(el, 0.5) + Vector((-0.055 * s, 0.05, 0)),
                   el + Vector((-0.04 * s, 0.05, 0.02))], r=0.011)
        bolts(bm, [sh.lerp(el, t) + Vector((0.06 * s, 0, 0)) for t in (0.3, 0.7)], (s, 0, 0), r=0.007)
        part(f"{prefix}upper_arm", bm, slots(), C["arms"], sh, parent="chest")

        bm = bmesh.new()
        tapered(bm, el, wr, 0.03, 0.03, 0.025, 0.025, bevel=0.01, mat=1)
        shell = bmesh.new()
        tapered(shell, el, wr, 0.065, 0.062, 0.045, 0.042, bevel=0.025, mat=0, inset=(0.06, 0.09),
                roll=Vector((0, -1, 0)))
        ram = (el + Vector((0.0, 0.05, -0.04)), wr + Vector((0.0, 0.04, 0.08)), 0.014)
        slotted(bm, shell, [ram])
        cylinder(bm, wr + Vector((-0.04 * s, 0, 0)), wr + Vector((0.04 * s, 0, 0)), 0.032, segments=12, mat=1)  # wrist
        piston(bm, *ram[:2], r=ram[2])
        cable(bm, [el + Vector((-0.045 * s, -0.03, -0.02)), el.lerp(wr, 0.6) + Vector((-0.05 * s, -0.02, 0)),
                   wr + Vector((-0.03 * s, -0.01, 0.05))], r=0.009)
        part(f"{prefix}forearm", bm, slots(), C["arms"], el, parent=f"{prefix}upper_arm")
        hand(s, wr, prefix)


def foot(side, ankle, prefix):
    """A long sole flat on the ground with a rubber pad, three toes ahead and a big toe set
    apart on the inside (grasping)."""
    s = side
    bm = bmesh.new()
    heel = Vector((ankle.x, ankle.y - 0.05, 0.04))
    ball = Vector((ankle.x + 0.005 * s, ankle.y + 0.12, 0.035))
    tapered(bm, heel, ball, 0.045, 0.03, 0.055, 0.025, bevel=0.015, mat=0, roll=Vector((0, 0, 1)))
    rounded_box(bm, (0.05, 0.10, 0.006), heel.lerp(ball, 0.5) + Vector((0, 0, -0.03)), bevel=0.004, mat=2)  # sole
    cylinder(bm, ankle, heel.lerp(ball, 0.25) + Vector((0, 0, 0.03)), 0.032, segments=10, mat=1)          # ankle
    part(f"{prefix}foot", bm, slots(), C["legs"], ankle, parent=f"{prefix}shank")

    bm = bmesh.new()
    for i in range(3):
        x = ball.x + (0.032 - 0.022 * i) * s
        b = Vector((x, ball.y + 0.01, 0.03))
        t = b + Vector((0, 0.055 - 0.008 * i, -0.012))
        sphere(bm, b, (0.012, 0.012, 0.012), segments=8, rings=5, mat=1)
        tapered(bm, b, t, 0.011, 0.010, 0.009, 0.008, bevel=0.004, mat=0, roll=Vector((0, 0, 1)))
    # Big toe: opposable, angled inwards.
    bb = ball + Vector((-0.045 * s, -0.03, 0.0))
    bt = bb + Vector((-0.04 * s, 0.05, -0.01))
    sphere(bm, bb, (0.015, 0.015, 0.015), segments=8, rings=5, mat=1)
    tapered(bm, bb, bt, 0.014, 0.012, 0.011, 0.010, bevel=0.005, mat=0, roll=Vector((0, 0, 1)))
    part(f"{prefix}toes", bm, slots(), C["legs"], Vector((ball.x, ball.y + 0.01, 0.03)), parent=f"{prefix}foot")


def legs():
    """Thigh and shank (shells, a ram behind the knee, cables from the hip) and the feet."""
    for s, prefix in ((1, "l_"), (-1, "r_")):
        hp = Vector((HIP.x * s, HIP.y, HIP.z))
        kn = Vector((KNEE.x * s, KNEE.y, KNEE.z))
        an = Vector((ANKLE.x * s, ANKLE.y, ANKLE.z))
        bm = bmesh.new()
        tapered(bm, hp, kn, 0.04, 0.04, 0.032, 0.032, bevel=0.012, mat=1)
        shell = bmesh.new()
        tapered(shell, hp, kn, 0.085, 0.085, 0.058, 0.055, bevel=0.035, mat=0, inset=(0.05, 0.07))
        ram = (hp + Vector((0.0, -0.08, -0.02)), kn + Vector((0.0, -0.06, -0.02)), 0.018)
        slotted(bm, shell, [ram])
        cylinder(bm, kn + Vector((-0.055 * s, 0, 0)), kn + Vector((0.055 * s, 0, 0)), 0.048, segments=14, mat=1)  # knee
        rounded_box(bm, (0.04, 0.015, 0.05), kn + Vector((0, 0.05, 0.0)), bevel=0.012, mat=0)      # kneecap
        piston(bm, *ram[:2], r=ram[2])
        cable(bm, [hp + Vector((-0.05 * s, -0.04, 0.03)), hp.lerp(kn, 0.5) + Vector((-0.06 * s, -0.04, 0)),
                   kn + Vector((-0.045 * s, -0.04, 0.0))], r=0.011)
        bolts(bm, [hp.lerp(kn, t) + Vector((0.07 * s, 0, 0)) for t in (0.35, 0.7)], (s, 0, 0), r=0.007)
        part(f"{prefix}thigh", bm, slots(), C["legs"], hp, parent="pelvis")

        bm = bmesh.new()
        tapered(bm, kn, an, 0.03, 0.03, 0.025, 0.025, bevel=0.01, mat=1)
        shell = bmesh.new()
        tapered(shell, kn, an, 0.058, 0.055, 0.04, 0.04, bevel=0.025, mat=0, inset=(0.06, 0.07), roll=Vector((0, -1, 0)))
        ram = (kn + Vector((0.0, -0.06, -0.03)), an + Vector((0.0, -0.05, 0.06)), 0.014)
        slotted(bm, shell, [ram])
        piston(bm, *ram[:2], r=ram[2])
        cable(bm, [kn + Vector((-0.04 * s, 0.0, -0.04)), kn.lerp(an, 0.6) + Vector((-0.045 * s, 0.01, 0)),
                   an + Vector((-0.03 * s, 0.0, 0.05))], r=0.009)
        part(f"{prefix}shank", bm, slots(), C["legs"], kn, parent=f"{prefix}thigh")
        foot(s, an, prefix)


def details():
    """The battery pack with its vent on the back, and a hazard stencil plate."""
    bm = bmesh.new()
    pack = Vector((0, 0.17, 1.12))
    rounded_box(bm, (0.12, 0.09, 0.045), pack, bevel=0.02, mat=1)
    rounded_box(bm, (0.10, 0.06, 0.01), pack + Vector((0, 0.0, 0.045)), bevel=0.006, mat=0)
    for i in range(6):
        rounded_box(bm, (0.085, 0.004, 0.006), pack + Vector((0, -0.05 + 0.02 * i, 0.058)), bevel=0.0, mat=6)  # vent slats
    for x in (-0.11, 0.11):
        cylinder(bm, pack + Vector((x, -0.09, 0.0)), pack + Vector((x, 0.09, 0.0)), 0.012, segments=8, mat=3)  # rails
    bolts(bm, [pack + Vector((x, y, 0.047)) for x in (-0.1, 0.1) for y in (-0.07, 0.07)], (0, 0, 1), r=0.006)
    # Main power cables from the pack down into the chest.
    for s in (1, -1):
        cable(bm, [pack + Vector((0.08 * s, -0.09, -0.01)), pack + Vector((0.12 * s, -0.12, -0.08)),
                   Vector((0.16 * s, 0.06, 0.98))], r=0.013)
    part("battery", bm, slots(), C["details"], pack, parent="chest")


def build():
    setup()
    torso()
    head()
    arms()
    legs()
    details()


def triangles():
    n = 0
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            n += sum(len(p.vertices) - 2 for p in ob.data.polygons)
    return n


# ---- Look renders ----

def look_materials():
    """Procedural wear for the look renders. The armour is orange paint over brushed stainless
    steel, so where the paint is gone (chipped edges, scuffed tops of the back, brow and
    shoulders, a scatter of random chips) bright stainless shows, and it never rusts. The
    gunmetal frame and fasteners are carbon steel: they get a little rust in their hollows.
    Grime collects in recesses everywhere. Only for these renders: the engine draws its own
    wear."""
    for key in ("orange", "frame", "steel", "galv"):
        m = M[key]
        nt = m.node_tree
        nodes, links = nt.nodes, nt.links
        bsdf = nodes.get("Principled BSDF")
        base = tuple(bsdf.inputs["Base Color"].default_value)
        rough = bsdf.inputs["Roughness"].default_value
        metal = bsdf.inputs["Metallic"].default_value
        painted = key == "orange"
        carbon = key == "frame"

        def node(kind, x, y, **inputs):
            n = nodes.new(kind)
            n.location = (x, y)
            for k, v in inputs.items():
                n.inputs[k].default_value = v
            return n

        def math_node(op, x, y, a=None, b=None):
            n = node("ShaderNodeMath", x, y)
            n.operation = op
            for i, v in enumerate((a, b)):
                if v is None:
                    continue
                if isinstance(v, (int, float)):
                    n.inputs[i].default_value = v
                else:
                    links.new(v, n.inputs[i])
            return n.outputs[0]

        def ramp(value, lo, hi, x, y, top=1.0):
            n = node("ShaderNodeMapRange", x, y)
            n.inputs["From Min"].default_value = lo
            n.inputs["From Max"].default_value = hi
            n.inputs["To Max"].default_value = top
            links.new(value, n.inputs["Value"])
            return n.outputs[0]

        def mix_rgba(x, y, blend="MIX"):
            n = nodes.new("ShaderNodeMix")
            n.location = (x, y)
            n.data_type = "RGBA"
            n.blend_type = blend
            return n, n.inputs[0], n.inputs[6], n.inputs[7], n.outputs[2]

        def mix_float(x, y):
            n = nodes.new("ShaderNodeMix")
            n.location = (x, y)
            n.data_type = "FLOAT"
            return n, n.inputs[0], n.inputs[2], n.inputs[3], n.outputs[0]

        coord = node("ShaderNodeTexCoord", -1600, 0)
        geometry = node("ShaderNodeNewGeometry", -1600, 200)
        ao = node("ShaderNodeAmbientOcclusion", -1400, 400, Distance=0.04)
        ao.inside = False
        bevel = node("ShaderNodeBevel", -1600, 400, Radius=0.012)
        facing = node("ShaderNodeVectorMath", -1400, 200)
        facing.operation = "DOT_PRODUCT"
        links.new(bevel.outputs["Normal"], facing.inputs[0])
        links.new(geometry.outputs["Normal"], facing.inputs[1])
        up = node("ShaderNodeSeparateXYZ", -1400, 0)
        links.new(geometry.outputs["Normal"], up.inputs[0])

        def noise(scale, detail, rough_, x, y, stretch=None):
            n = node("ShaderNodeTexNoise", x, y, Scale=scale, Detail=detail, Roughness=rough_)
            if stretch:
                mp = node("ShaderNodeMapping", x - 200, y)
                mp.inputs["Scale"].default_value = stretch
                links.new(coord.outputs["Object"], mp.inputs["Vector"])
                links.new(mp.outputs["Vector"], n.inputs["Vector"])
            else:
                links.new(coord.outputs["Object"], n.inputs["Vector"])
            return n

        fine = noise(38.0, 8.0, 0.65, -1400, -200)
        blotch = noise(5.0, 6.0, 0.6, -1400, -400)
        chips_n = noise(14.0, 10.0, 0.7, -1400, -600)
        streak = noise(6.0, 4.0, 0.5, -1400, -800, stretch=(14.0, 14.0, 1.6))

        # Edges: where the bevelled normal turns from the true one, broken up by fine noise.
        convex = math_node("SUBTRACT", -1200, 200, 1.0, facing.outputs["Value"])
        edge = ramp(math_node("MULTIPLY", -1050, 200, convex, fine.outputs["Fac"]), 0.005, 0.012, -900, 200)
        # Scuffs: broad worn-through patches on surfaces facing up (top of the back, brow,
        # shoulders, tops of the thighs), where things rub and the sun cooks the paint.
        upness = math_node("MAXIMUM", -1200, 0, up.outputs["Z"], 0.0)
        scuff = ramp(math_node("MULTIPLY", -1050, 0, upness, blotch.outputs["Fac"]), 0.44, 0.48, -900, 0)
        scuff = math_node("MULTIPLY", -750, 0, scuff, ramp(fine.outputs["Fac"], 0.42, 0.52, -900, -150))
        # Chips: a scatter of small sharp-edged flakes anywhere.
        chips = ramp(chips_n.outputs["Fac"], 0.665, 0.68, -900, -300)
        loss = math_node("MAXIMUM", -600, 100, edge, math_node("MAXIMUM", -750, -200, scuff, chips))
        if not painted:
            loss = math_node("MULTIPLY", -450, 100, edge, 0.6)
        # Hollows (low outside AO): grime everywhere; rust only on the carbon-steel frame.
        hollow = ramp(ao.outputs["AO"], 0.9, 0.4, -1200, 400)
        rust = ramp(math_node("MULTIPLY", -900, -700, hollow, streak.outputs["Fac"]), 0.18, 0.45, -750, -700,
                    top=0.8 if carbon else 0.0)

        # Paint, faintly mottled and chalked on the tops.
        _, f, a, b, paint = mix_rgba(-450, 500, "MULTIPLY")
        f.default_value = 0.15
        a.default_value = base
        links.new(fine.outputs["Color"], b)
        _, f, a, b, chalked = mix_rgba(-300, 500)
        links.new(paint, a)
        b.default_value = (0.60, 0.36, 0.24, 1.0) if painted else base
        links.new(ramp(math_node("MULTIPLY", -600, 650, upness, blotch.outputs["Fac"]), 0.3, 0.6, -450, 650, 0.35), f)
        # Bare metal where the paint is lost: brushed stainless under the orange, worn steel elsewhere.
        _, f, a, b, bare = mix_rgba(-150, 400)
        links.new(chalked, a)
        b.default_value = (0.62, 0.61, 0.59, 1.0) if painted else (0.32, 0.31, 0.30, 1.0)
        links.new(loss, f)
        _, f, a, b, rusty = mix_rgba(0, 400)
        links.new(bare, a)
        b.default_value = (0.20, 0.06, 0.018, 1.0)
        links.new(rust, f)
        _, f, a, b, grimy = mix_rgba(150, 400, "MULTIPLY")
        links.new(rusty, a)
        b.default_value = (0.30, 0.26, 0.21, 1.0)
        links.new(hollow, f)
        links.new(grimy, bsdf.inputs["Base Color"])
        _, f, a, b, r = mix_float(150, 100)
        a.default_value = rough
        b.default_value = 0.3 if painted else 0.4
        links.new(loss, f)
        links.new(r, bsdf.inputs["Roughness"])
        _, f, a, b, mt = mix_float(150, -100)
        a.default_value = metal
        b.default_value = 1.0
        links.new(loss, f)
        links.new(mt, bsdf.inputs["Metallic"])
        if painted:
            # Brushing: anisotropic highlights along the panel's long axis.
            _, f, a, b, an = mix_float(150, -300)
            a.default_value = 0.0
            b.default_value = 0.6
            links.new(loss, f)
            links.new(an, bsdf.inputs["Anisotropic"])


def stage():
    """Ground, sun and sky, and the cameras for the four views."""
    scene = bpy.context.scene
    coll = bpy.data.collections.get("stage") or bpy.data.collections.new("stage")
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    for ob in list(coll.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    me = bpy.data.meshes.new("ground")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=12)
    bm.to_mesh(me)
    bm.free()
    g = bpy.data.materials.get("stage_ground") or bpy.data.materials.new("stage_ground")
    g.use_nodes = True
    gb = g.node_tree.nodes.get("Principled BSDF")
    gb.inputs["Base Color"].default_value = (0.16, 0.145, 0.12, 1.0)
    gb.inputs["Roughness"].default_value = 0.95
    me.materials.append(g)
    ground = bpy.data.objects.new("stage_ground", me)
    coll.objects.link(ground)

    sun_data = bpy.data.lights.new("sun", "SUN")
    sun_data.energy = 3.0
    sun_data.angle = math.radians(1.5)
    sun = bpy.data.objects.new("sun", sun_data)
    sun.rotation_euler = (math.radians(50), 0, math.radians(-35))
    coll.objects.link(sun)

    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    sky = nt.nodes.new("ShaderNodeTexSky")
    try:
        sky.sky_type = "NISHITA"
    except TypeError:
        pass
    sky.sun_elevation = math.radians(40)
    sky.sun_rotation = math.radians(125)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.25
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(sky.outputs[0], bg.inputs[0])
    nt.links.new(bg.outputs[0], out.inputs[0])

    def camera(name, loc, target, lens=50):
        cd = bpy.data.cameras.new(name)
        cd.lens = lens
        cam = bpy.data.objects.new(name, cd)
        cam.location = loc
        direction = Vector(target) - Vector(loc)
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        coll.objects.link(cam)
        return cam

    camera("cam_front34", (1.9, 2.6, 1.35), (0, 0.05, 0.62))
    camera("cam_side", (3.3, 0.0, 0.85), (0, 0.0, 0.62))
    camera("cam_back34", (-1.9, -2.5, 1.55), (0, -0.05, 0.62))
    camera("cam_head", (0.55, 1.25, 1.22), (0, 0.6, 1.1), lens=70)
    camera("cam_face", (0.32, 1.45, 1.16), (0, 0.62, 1.08), lens=85)
    camera("cam_night", (2.5, 2.2, 0.8), (0, 1.25, 0.4), lens=26)
    camera("cam_forearm", (0.75, 0.95, 0.55), (0.22, 0.27, 0.33), lens=55)   # left forearm's ram slot
    camera("cam_ankle", (0.75, -0.95, 0.5), (0.19, -0.25, 0.28), lens=55)    # left shank's ram slot

    scene.render.engine = "CYCLES"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 960
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = -0.9
    scene.view_settings.look = "AgX - Medium High Contrast" if "AgX - Medium High Contrast" in [
        i.identifier for i in scene.view_settings.bl_rna.properties["look"].enum_items] else "None"


def render_round(n, out_dir=os.path.expanduser("~/JScottGraves/macaque-out/model")):
    """The four views rendered and put side by side in one JPG: roundN.jpg."""
    os.makedirs(out_dir, exist_ok=True)
    scene = bpy.context.scene
    paths = []
    for cam in ("cam_front34", "cam_side", "cam_back34", "cam_head"):
        scene.camera = bpy.data.objects[cam]
        p = os.path.join(out_dir, f"round{n}-{cam}.png")
        scene.render.filepath = p
        scene.render.image_settings.file_format = "PNG"
        bpy.ops.render.render(write_still=True)
        paths.append(p)
    return paths


def render_night(path, samples=64):
    """Dusk: the sun down, a dim blue sky, and the brow lamps throwing a spot of their colour
    on the ground ahead. Puts the day lighting back afterwards."""
    scene = bpy.context.scene
    coll = bpy.data.collections["stage"]
    sun = bpy.data.objects["sun"]
    bg = scene.world.node_tree.nodes["Background"]
    day = (sun.data.energy, bg.inputs["Strength"].default_value, scene.view_settings.exposure,
           scene.cycles.samples)
    sun.data.energy = 0.0
    bg.inputs["Strength"].default_value = 0.0
    dusk = scene.world.node_tree.nodes.new("ShaderNodeBackground")
    dusk.inputs["Color"].default_value = (0.018, 0.028, 0.06, 1.0)
    dusk.inputs["Strength"].default_value = 1.0
    out = scene.world.node_tree.nodes["World Output"]
    sky_link = out.inputs[0].links[0].from_socket
    scene.world.node_tree.links.new(dusk.outputs[0], out.inputs[0])
    brow = Vector((0, 0.70, 1.165))  # just ahead of the lamp faces
    ld = bpy.data.lights.new("brow_beam", "SPOT")
    ld.energy = 28.0 * LIGHT_STRENGTH
    ld.color = LIGHT_COLOUR
    ld.spot_size = math.radians(90)
    ld.spot_blend = 0.6
    ld.shadow_soft_size = 0.05
    beam = bpy.data.objects.new("brow_beam", ld)
    beam.location = brow
    beam.rotation_euler = (Vector((0, 2.0, 0.0)) - brow).to_track_quat("-Z", "Y").to_euler()
    coll.objects.link(beam)
    scene.view_settings.exposure = 0.0
    scene.cycles.samples = samples
    scene.camera = bpy.data.objects["cam_night"]
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(beam, do_unlink=True)
    bpy.data.lights.remove(ld)
    scene.world.node_tree.links.new(sky_link, out.inputs[0])
    scene.world.node_tree.nodes.remove(dusk)
    sun.data.energy, bg.inputs["Strength"].default_value, scene.view_settings.exposure, scene.cycles.samples = day


def save(path=os.path.join(HERE, f"{NAME}.blend")):
    bpy.ops.wm.save_as_mainfile(filepath=path)


def export_engine(path):
    """The model as the engine reads it (docs/models.md): a fresh build, without the look
    renders' procedural wear or their stage, one glTF node per part (its origin at its joint,
    parented down the chain), written to `path`."""
    sys.path.insert(0, HERE)
    import export as engine_export
    build()
    engine_export.export(path)


if __name__ == "__main__" and bpy.app.background:
    # blender -b --python models/robot_macaque.py                 (the .blend, for renders)
    # blender -b --python models/robot_macaque.py -- export OUT.glb (the engine's model)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if argv[:1] == ["export"] and len(argv) == 2:
        export_engine(argv[1])
    else:
        build()
        look_materials()
        stage()
        save()
        print("triangles", triangles())
