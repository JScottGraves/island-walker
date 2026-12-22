"""Builds the walker's robot macaque, saves it as models/robot-macaque.blend.

    blender -b --factory-startup --python models/robot_macaque.py

A man-sized robot macaque, weathered industrial: about 1.0 m at the shoulder on all fours
and about 1.7 m stood up. Macaque proportions (arms a little longer than legs, a compact
torso, no tail, hands with a thumb and four fingers, feet with a grasping big toe), built as
construction-yellow steel armour panels over a dark gunmetal frame, with exposed hydraulic
pistons and cable bundles at the big joints, rubber pads on palms and soles and a battery
pack with a vent on its back. The head is chunky bolted plates: a segmented crown with a
raised ridge and a hazard band, grey temple plates, a dark steel goggle mask round two big
camera-lens eyes with tiny indicator LEDs, a long blocky muzzle and round ear housings, on
an exposed mechanical neck. Black stencils (UNIT 04) and red warning labels, sparingly.

Every part that will follow one bone is its own object, its origin at that bone's joint, and
parented down the chain (pelvis → abdomen → chest → neck → head; chest → upper arm →
forearm → hand → each finger's bones; pelvis → thigh → shank → foot → each toe's), so it
can be rigidly skinned later. It is built in its walking stance: palms flat, hind feet flat.

Frame: metres, +Z up, origin on the ground under the body's centre, facing +Y (the walker's
body frame). Materials follow docs/models.md (`paint_…`, `steel`, `galvanised`, `rubber`);
`look_materials()` adds procedural wear (paint worn through to stainless, rust on the carbon-steel
frame, grime) for the look renders only: the engine draws its own. The eye LEDs use
`lamp_red` and `lamp_blue`, emissive materials.

Built step by step (each a function below) so it can be run piece by piece in an open
Blender through the MCP server: `setup()`, `torso()`, `head()`, `arms()`, `legs()`,
`details()`, then `look_materials()`, `stage()`, and `render_round(n)`.
"""

import json
import math
import os
import sys

import bpy     # before bmesh, which it brings when run as a Python module
import bmesh
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.expanduser(
    "~/JScottGraves/island-walker-macaque/models")
sys.path.insert(0, HERE)

NAME = "robot-macaque"

# ---- Colours ----
# Construction-equipment yellow armour (warm, not lemon) over a dark steel frame, with black
# stencils and hazard stripes and little red warning labels: readable against the island's
# greens and the bluish sky.
YELLOW = (0.78, 0.50, 0.004)
GUNMETAL = (0.075, 0.08, 0.085)
STENCIL = (0.035, 0.035, 0.035)   # just above the engine's lens-glass cut (0.03)
WARNING = (0.45, 0.025, 0.02)
# The eyes' indicator LEDs (linear RGB) and their emission strength.
LED_RED = (1.0, 0.04, 0.02)
LED_BLUE = (0.05, 0.25, 1.0)
LED_STRENGTH = 8.0
# The Meshy head's lens rings (linear RGB, lit like the LEDs) and its darkest frame plates.
LED_ORANGE = (1.0, 0.35, 0.03)
GUNMETAL_DARK = (0.04, 0.042, 0.045)   # above the engine's lens-glass cut (0.03)

# The head: the Meshy-generated one (models/meshy-head.blend, flat colours from its texture),
# or the procedural one below when False.
MESHY_HEAD = True
# The torso (pelvis, abdomen, chest): the Meshy-generated one (models/meshy-torso.blend), cut at
# the old joints, or the procedural one when False.
MESHY_TORSO = True
# The arms: one Meshy arm (models/meshy-arms.blend) cut at the elbow, wrist and knuckles and
# mirrored, or the procedural ones when False.
MESHY_ARMS = True
# The legs: one Meshy hind leg (models/meshy-legs.blend) cut at the knee, ankle and toes and
# mirrored, or the procedural ones when False.
MESHY_LEGS = True
# The battery pack on the chest's back (left off with the Meshy torso for now).
BATTERY = False

# ---- Stance: joints (x right, y forward, z up), left side; the right mirrors x ----
SHOULDER = Vector((0.20, 0.28, 0.94))
ELBOW = Vector((0.22, 0.20, 0.54))
WRIST = Vector((0.21, 0.30, 0.13))
HIP = Vector((0.16, -0.26, 0.80))
KNEE = Vector((0.19, -0.10, 0.46))
ANKLE = Vector((0.18, -0.34, 0.13))
NECK_BASE = Vector((0, 0.36, 1.00))
# The Meshy arms' shoulder joint: the centre of the round socket on the Meshy chest's side
# (circle fitted to its rim, about 1 cm out from the rim's face), where the arm's ball
# (r 5 cm) sits and turns. 5 cm behind and 2.6 cm above SHOULDER, the procedural joint.
SOCKET = Vector((0.20, 0.230, 0.966))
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
        ("yellow", YELLOW, 0.55, 0.0),
        ("frame", GUNMETAL, 0.45, 0.6),
        ("steel", (0.30, 0.16, 0.08), 0.75, 0.6),
        ("galv", (0.62, 0.63, 0.64), 0.25, 1.0),
        ("rubber", (0.025, 0.025, 0.025), 0.9, 0.0),
        ("lens", (0.01, 0.012, 0.015), 0.05, 0.0),
        ("cable", (0.025, 0.025, 0.025), 0.85, 0.0),
        ("led_red", LED_RED, 0.1, 0.0),
        ("stencil", STENCIL, 0.6, 0.0),
        ("warning", WARNING, 0.55, 0.0),
        ("led_blue", LED_BLUE, 0.1, 0.0),
        ("led_orange", LED_ORANGE, 0.1, 0.0),
        ("frame_dark", GUNMETAL_DARK, 0.45, 0.6),
    ]:
        name = {"yellow": "paint_yellow", "frame": "paint_gunmetal", "steel": "steel", "galv": "galvanised",
                "rubber": "rubber", "lens": "paint_lens", "cable": "rubber_cable",
                "led_red": "lamp_red", "stencil": "paint_stencil", "warning": "paint_warning",
                "led_blue": "lamp_blue", "led_orange": "lamp_orange",
                "frame_dark": "paint_gunmetal_dark"}[key]
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = metal
        m.diffuse_color = (*colour, 1.0)
        if key.startswith("led"):
            bsdf.inputs["Emission Color"].default_value = (*colour, 1.0)
            bsdf.inputs["Emission Strength"].default_value = LED_STRENGTH
        M[key] = m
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


def plated(bm, points, mat=0, bevel=0.006):
    """A faceted convex solid through the points with its edges chamfered: a bolted plate."""
    faces = hull(bm, points, mat=mat)
    edges = list({e for f in faces if f.is_valid for e in f.edges})
    verts = list({v for e in edges for v in e.verts})
    # Merge the hull's coplanar triangles into flat plates first, so only real edges bevel.
    res = bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(2), verts=verts, edges=edges)
    faces = res["region"]
    edges = list({e for f in faces if f.is_valid for e in f.edges})
    res = bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=1, affect="EDGES", profile=0.5,
                          clamp_overlap=True)
    for f in res["faces"]:
        f.material_index = mat
    return faces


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


def tube(bm, a, b, r_out, r_in, segments=20, mat=0):
    """A hollow tube from a to b (open through its middle): outer and inner walls and an
    annulus at each end."""
    rot = frame_to(a, b, Vector((0, 0, 1)) if abs((b - a).normalized().z) < 0.9 else Vector((0, 1, 0)))
    rings = []
    for end in (a, b):
        for r in (r_out, r_in):
            rings.append([bm.verts.new(end + rot @ Vector((r * math.cos(2 * math.pi * k / segments),
                                                           r * math.sin(2 * math.pi * k / segments), 0)))
                          for k in range(segments)])
    ao, ai, bo, bi = rings
    for k in range(segments):
        j = (k + 1) % segments
        for quad in ((ao[k], ao[j], bo[j], bo[k]), (bi[k], bi[j], ai[j], ai[k]),   # outer, inner walls
                     (ai[k], ai[j], ao[j], ao[k]), (bo[k], bo[j], bi[j], bi[k])):  # back, front annulus
            bm.faces.new(quad).material_index = mat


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


# Material slots used by the parts: 0 yellow armour, 1 gunmetal frame, 2 rubber, 3 galvanised
# (piston rods, bolts), 4 lens, 5 cable, 6 rusty steel, 7 red LED, 8 black stencil paint,
# 9 red warning paint, 10 blue LED.
def slots():
    return [M["yellow"], M["frame"], M["rubber"], M["galv"], M["lens"], M["cable"], M["steel"], M["led_red"],
            M["stencil"], M["warning"], M["led_blue"]]


# ---- Body ----

def torso():
    """Pelvis, abdomen (an exposed spine between armour) and the chest with its shoulder yoke."""
    if MESHY_TORSO:
        meshy_torso()
        return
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


def stencil(bm, text, centre, along, normal, size, mat=8):
    """Stencilled lettering: flat letters `size` tall lying on a surface (facing `normal`,
    reading along `along`), just proud of it."""
    n = Vector(normal).normalized()
    t = Vector(along)
    t = (t - n * t.dot(n)).normalized()
    rot = Matrix((t, n.cross(t), n)).transposed()
    cu = bpy.data.curves.new("_stencil", "FONT")
    cu.body = text
    cu.size = size * 1.4
    cu.align_x = "CENTER"
    cu.align_y = "CENTER"
    cu.resolution_u = 2
    cu.fill_mode = "FRONT"
    ob = bpy.data.objects.new("_stencil", cu)
    bpy.context.scene.collection.objects.link(ob)
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    tmp = bmesh.new()
    tmp.from_mesh(me)
    bmesh.ops.triangulate(tmp, faces=tmp.faces)
    vmap = {}
    for v in tmp.verts:
        vmap[v] = bm.verts.new(Vector(centre) + rot @ Vector((v.co.x, v.co.y, 0.0012)))
    for f in tmp.faces:
        try:
            nf = bm.faces.new([vmap[v] for v in f.verts])
            nf.material_index = mat
        except ValueError:
            pass
    tmp.free()
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.curves.remove(cu)
    bpy.data.meshes.remove(me)


def flat_poly(bm, centre, rot, points, lift, mat):
    """A flat polygon (2D points in the frame `rot`, x along and y up the surface) lifted
    `lift` off the surface at `centre`."""
    vs = [bm.verts.new(centre + rot @ Vector((x, y, lift))) for x, y in points]
    f = bm.faces.new(vs)
    f.material_index = mat
    return f


def clip(poly, w, h):
    """The polygon clipped to the rectangle |x| ≤ w, |y| ≤ h (Sutherland–Hodgman)."""
    for axis, limit, sign in ((0, w, 1), (0, w, -1), (1, h, 1), (1, h, -1)):
        out = []
        for i, p in enumerate(poly):
            q = poly[i - 1]
            pin, qin = sign * p[axis] <= limit, sign * q[axis] <= limit
            if pin != qin:
                t = (sign * limit - q[axis]) / (p[axis] - q[axis])
                out.append((q[0] + (p[0] - q[0]) * t, q[1] + (p[1] - q[1]) * t))
            if pin:
                out.append(p)
        poly = out
        if not poly:
            break
    return poly


def hazard(bm, centre, along, normal, length, height, pitch=0.03, mat_plate=0, mat_stripe=8):
    """A hazard-stripe band: diagonal black stripes on a yellow plate, flat on a surface."""
    n = Vector(normal).normalized()
    t = Vector(along)
    t = (t - n * t.dot(n)).normalized()
    rot = Matrix((t, n.cross(t), n)).transposed()
    c = Vector(centre)
    rounded_box(bm, (length / 2, height / 2, 0.003), c + n * 0.001, bevel=0.0015, segments=1, rot=rot, mat=mat_plate)
    w, h = length / 2 - 0.002, height / 2 - 0.002
    x = -w - 2 * h
    while x < w:
        poly = clip([(x, -h), (x + pitch / 2, -h), (x + pitch / 2 + 2 * h, h), (x + 2 * h, h)], w, h)
        if len(poly) >= 3:
            flat_poly(bm, c, rot, poly, 0.0045, mat_stripe)
        x += pitch


def label(bm, centre, along, normal, w, h, mat=9):
    """A small warning label: a thin painted plate (red), lettered in black."""
    n = Vector(normal).normalized()
    t = Vector(along)
    t = (t - n * t.dot(n)).normalized()
    rot = Matrix((t, n.cross(t), n)).transposed()
    rounded_box(bm, (w / 2, h / 2, 0.0015), Vector(centre) + n * 0.0005, bevel=0.0008, segments=1, rot=rot, mat=mat)
    for k in range(2):
        rounded_box(bm, (w * 0.36 - 0.004 * k * 3, h * 0.08, 0.0006), Vector(centre) + n * 0.0022 + rot @ Vector((0, h * (0.12 - 0.3 * k), 0)),
                    bevel=0, rot=rot, mat=8)


def spur_gear(bm, centre, axis, r, width, teeth=14, mat=6):
    """A spur gear on `axis` through `centre`."""
    a = Vector(axis).normalized()
    c = Vector(centre)
    cylinder(bm, c - a * width / 2, c + a * width / 2, r, segments=teeth * 2, mat=mat)
    rot = frame_to(c, c + a)
    for k in range(teeth):
        ang = 2 * math.pi * k / teeth
        d = rot @ Vector((math.cos(ang), math.sin(ang), 0))
        side = a.cross(d)
        R = Matrix((side, a, d)).transposed()
        rounded_box(bm, (r * 0.11, width / 2, r * 0.09), c + d * (r + r * 0.07), bevel=r * 0.03, segments=1, rot=R, mat=mat)
    cylinder(bm, c - a * (width / 2 + 0.006), c + a * (width / 2 + 0.006), r * 0.3, segments=8, mat=3)  # hub


def head():
    """Exposed mechanical neck (a steel column, a spur gear on a yellow housing at its base,
    rams and braided hoses), and a chunky faceted head of bolted yellow plates: a segmented
    crown with a raised ridge and a hazard band, grey temple plates, a dark steel goggle mask
    with two big exposed camera eyes and tiny indicator LEDs, a long blocky muzzle with a
    hose port, and round ear housings."""
    bm = bmesh.new()
    nb, hj = NECK_BASE, HEAD_JOINT
    d = (hj - nb).normalized()
    # Column of vertebra blocks round a steel spine.
    cylinder(bm, nb - d * 0.03, hj + d * 0.01, 0.028, segments=10, mat=6)
    for k in range(4):
        p = nb.lerp(hj, (k + 0.3) / 4)
        tapered(bm, p - d * 0.011, p + d * 0.011, 0.048, 0.042, 0.048, 0.042, bevel=0.008, mat=1)
    # The gear at the base, on a yellow housing across the shoulders.
    housing = nb + Vector((0, -0.02, 0.0))
    rounded_box(bm, (0.075, 0.045, 0.035), housing, bevel=0.012, mat=0,
                rot=Matrix.Rotation(math.radians(-25), 3, "X"))
    bolts(bm, [housing + Vector((x, 0.01, 0.036)) for x in (-0.055, 0.055)], (0, -0.4, 1), r=0.006)
    spur_gear(bm, housing + Vector((0.085, 0.0, 0.01)), (1, 0, 0), 0.042, 0.016, teeth=16)
    cylinder(bm, housing + Vector((-0.09, 0, 0.0)), housing + Vector((-0.07, 0, 0.0)), 0.028, segments=12, mat=3)  # drive cap
    # Rams either side and under, clear of the column.
    for s in (1, -1):
        piston(bm, nb + Vector((0.055 * s, 0.0, -0.02)), hj + Vector((0.05 * s, 0.03, -0.035)), r=0.012)
    piston(bm, Vector((0, 0.386, 0.915)), Vector((0, 0.546, 1.017)), r=0.014)
    # Braided hoses from the head down into the chest.
    for s, dx in ((1, 0.03), (1, 0.075), (-1, 0.03), (-1, 0.07)):
        cable(bm, [(dx * s, 0.50, 1.05), (dx * s * 1.2, 0.43, 1.0), (dx * s * 1.1, 0.36, 0.96), (dx * s, 0.30, 0.95)],
              r=0.008)
    part("neck", bm, slots(), C["head"], NECK_BASE, parent="chest")
    if MESHY_HEAD:
        meshy_head()
        return

    S = Vector((0, 0.56, 1.13))
    P = lambda x, y, z: S + Vector((x, y, z))
    bm = bmesh.new()
    # Cranium: a chunky faceted shell of flat plates, square sides, a rounded crown.
    pts = []
    for s in (1, -1):
        pts += [(0.085 * s, -0.115, -0.06), (0.06 * s, -0.13, 0.03), (0.05 * s, -0.12, 0.09),
                (0.112 * s, -0.08, -0.05), (0.112 * s, -0.08, 0.06), (0.112 * s, 0.05, -0.05), (0.112 * s, 0.05, 0.06),
                (0.075 * s, -0.08, 0.115), (0.075 * s, 0.04, 0.115), (0.03 * s, -0.10, 0.132), (0.03 * s, 0.05, 0.135),
                (0.10 * s, 0.085, 0.055), (0.05 * s, 0.10, 0.08), (0.075 * s, 0.07, -0.06)]
    hull(bm, [P(*p) for p in pts], mat=0)
    # Crown plates: a raised ridge plate front to back, plates either side, dark seams between.
    arc = [(0.05, 0.13), (0.0, 0.142), (-0.05, 0.138), (-0.095, 0.11), (-0.125, 0.06)]
    for (y0, z0), (y1, z1) in zip(arc, arc[1:]):
        a, b = P(0, y0, z0), P(0, y1, z1)
        tapered(bm, a, b, 0.022, 0.012, 0.022, 0.012, bevel=0.006, mat=0, roll=Vector((0, 0, 1)))
    for y in (-0.035, 0.02):
        tapered(bm, P(-0.11, y, 0.07), P(0.11, y, 0.07), 0.003, 0.004, 0.003, 0.004, bevel=0.001, mat=1,
                roll=Vector((0, 0, 1)), inset=(0.0, 0.0))
    for s in (1, -1):
        hull(bm, [P(0.025 * s, -0.09, 0.136), P(0.025 * s, 0.045, 0.139), P(0.072 * s, -0.08, 0.121),
                  P(0.072 * s, 0.04, 0.121), P(0.027 * s, -0.09, 0.128), P(0.027 * s, 0.045, 0.13),
                  P(0.07 * s, -0.08, 0.113), P(0.07 * s, 0.04, 0.113)], mat=0)
        bolts(bm, [P(0.05 * s, y, 0.133) for y in (-0.07, 0.03)], (0.25 * s, 0, 1), r=0.005, h=0.004)
    # Temple plates: grey steel over the sides, warning text and a little red label.
    for s in (1, -1):
        hull(bm, [P(0.11 * s, 0.05, 0.045), P(0.11 * s, -0.008, 0.05), P(0.11 * s, -0.004, -0.048),
                  P(0.11 * s, 0.052, -0.044), P(0.13 * s, 0.045, 0.04), P(0.13 * s, -0.003, 0.044),
                  P(0.13 * s, 0.001, -0.042), P(0.13 * s, 0.047, -0.038)], mat=1)
        stencil(bm, "DANGER", P(0.1305 * s, 0.022, 0.024), (0, s, 0), (s, 0, 0), 0.0065, mat=0)
        stencil(bm, "HIGH PRESSURE", P(0.1305 * s, 0.022, 0.011), (0, s, 0), (s, 0, 0), 0.0032, mat=0)
        label(bm, P(0.1305 * s, 0.022, -0.012), (0, s, 0), (s, 0, 0), 0.03, 0.014)
        bolts(bm, [P(0.13 * s, y, z) for y in (0.004, 0.042) for z in (-0.033, 0.035)], (s, 0, 0), r=0.004, h=0.003)
    # Proportions from Japanese macaque crania (Yano et al. 2018, bioRxiv 10.1101/467456, their
    # Fig. 1), with L the length from the back of the skull to the muzzle tip (here 0.41 m):
    # height from the crown to the tooth row 0.61 L; the muzzle 0.3 L long ahead of the orbits;
    # the nasal line falling about 58° from between the eyes to the tip at the tooth row; the
    # muzzle 0.33 L wide at the canines, flaring into the cheeks; orbits each 0.22 L wide either
    # side of a bridge only 0.03 L wide, their centres 0.23 L below the crown.
    EYE_Z, EYE_X, EYE_R = 0.04, 0.052, 0.028
    TOOTH = -0.118          # the tooth row: the muzzle's underside and the jaw's seam
    # The goggle mask: a faceted dark steel plate across the face from cheek to cheek, its top
    # edge dipping to a shallow V between the eyes like a furrowed brow (two halves meeting
    # at the middle, so the V can be concave).
    for s in (1, -1):
        mask = [(0.035 * s, 0.128, 0.05), (0.1 * s, 0.112, 0.048), (0.128 * s, 0.075, 0.028),
                (0.128 * s, 0.06, -0.04), (0.1 * s, 0.1, -0.055), (0.035 * s, 0.12, -0.05),
                (0.112 * s, 0.02, 0.03), (0.112 * s, 0.02, -0.045), (0.04 * s, 0.06, 0.07),
                (0, 0.131, 0.032), (0, 0.122, -0.05), (0, 0.06, 0.055), (0, 0.06, -0.05)]   # the middle: the V's point
        hull(bm, [P(x, y, z + EYE_Z) for x, y, z in mask], mat=1)
    bolts(bm, [P(0.115 * s, 0.08, z + EYE_Z) for s in (1, -1) for z in (0.02, -0.03)], (0, 1, 0), r=0.004, h=0.003)
    # The eyes: big camera lenses, close set either side of the nasal bridge, deep in round
    # housings, LEDs round them.
    for s in (1, -1):
        e = P(EYE_X * s, 0.115, EYE_Z)
        y = Vector((0, 1, 0))
        R = EYE_R
        tube(bm, e - y * 0.02, e + y * 0.025, R, 0.775 * R, segments=24, mat=1)            # housing, open at the front
        cylinder(bm, e - y * 0.018, e - y * 0.012, 0.775 * R, segments=24, mat=6)         # back plate
        cylinder(bm, e - y * 0.012, e + y * 0.012, 0.7 * R, segments=24, mat=6)           # lens barrel, clear of the housing
        tube(bm, e + y * 0.012, e + y * 0.015, 0.7 * R, 0.55 * R, segments=24, mat=3)     # bezel
        cylinder(bm, e + y * 0.0115, e + y * 0.0142, 0.545 * R, segments=24, mat=4)       # glass, inside the bezel
        for ang, m in ((40, 7), (62, 7), (-35, 10)):
            a = math.radians(ang if s > 0 else 180 - ang)
            p = e + Vector((0.8875 * R * math.cos(a), 0.0262, 0.8875 * R * math.sin(a)))  # on the housing's front ring
            sphere(bm, p, (0.0019, 0.0019, 0.0019), segments=6, rings=4, mat=m)
    # The muzzle: a deep faceted snout of bolted plates, its top a narrow ridge falling
    # steeply from between the eyes to a low, broad tip at the tooth row, its sides flaring
    # back into the cheeks under the eyes. No nose: clean plates. A dark seam along the tooth
    # row splits it from the jaw block below; a hose port on its left cheek.
    # Profile: the top ridge runs down from under the goggle plate, then creases and turns
    # straight down into a vertical front plate to the tooth row. Nothing rises in front of
    # the lenses. Its upper plates run back under the cheeks into the skull's sides, so the
    # head reads as one shell.
    snout = []
    for s in (1, -1):
        snout += [(0.02 * s, 0.112, -0.022), (0.03 * s, 0.245, -0.07),                        # top ridge, the crease
                  (0.05 * s, 0.245, TOOTH), (0.07 * s, 0.2, TOOTH),                          # vertical front plate, canines
                  (0.076 * s, 0.06, TOOTH), (0.09 * s, 0.06, -0.045), (0.082 * s, 0.13, -0.03),  # cheeks
                  (0.062 * s, 0.215, -0.075),
                  (0.108 * s, 0.035, -0.042), (0.104 * s, -0.04, -0.058), (0.08 * s, -0.04, -0.1)]  # flowing back into the skull
    plated(bm, [P(*p) for p in snout], mat=0, bevel=0.006)
    seam = []
    for s in (1, -1):
        seam += [(0.048 * s, 0.246, TOOTH + 0.001), (0.072 * s, 0.06, TOOTH + 0.001),
                 (0.046 * s, 0.243, TOOTH - 0.007), (0.07 * s, 0.06, TOOTH - 0.007)]
    hull(bm, [P(*p) for p in seam], mat=1)
    jaw = []
    for s in (1, -1):
        jaw += [(0.046 * s, 0.242, TOOTH - 0.006), (0.042 * s, 0.236, TOOTH - 0.05), (0.07 * s, 0.11, TOOTH - 0.006),
                (0.066 * s, 0.13, TOOTH - 0.058), (0.07 * s, 0.0, TOOTH - 0.006), (0.066 * s, 0.0, TOOTH - 0.05),
                (0.072 * s, -0.02, -0.06), (0.074 * s, 0.03, -0.06)]                             # ramus up to the hinge
    plated(bm, [P(*p) for p in jaw], mat=0, bevel=0.005)
    # Bolts down the ridge and along the jaw; the hose port and its two braided hoses looping
    # back down into the neck.
    tree = BVHTree.FromBMesh(bm)
    for x, y in ((0.012, 0.165), (0.016, 0.2)):
        for s in (1, -1):
            hit = tree.ray_cast(P(x * s, y, 0.0), Vector((0, 0, -1)))
            bolts(bm, [hit[0]], hit[1], r=0.004, h=0.003)
    bolts(bm, [P(0.067 * s, y, TOOTH - 0.03) for s in (1, -1) for y in (0.08, 0.18)], (1, 0, 0), r=0.004, h=0.003)
    tree = BVHTree.FromBMesh(bm)
    hit = tree.ray_cast(P(0.3, 0.165, -0.075), Vector((-1, 0, 0)))
    port, normal = hit[0], hit[1].normalized()
    cylinder(bm, port - normal * 0.004, port + normal * 0.012, 0.016, segments=12, mat=3)
    cylinder(bm, port + normal * 0.012, port + normal * 0.016, 0.012, segments=12, mat=6)
    for k, (dz, dy) in enumerate(((0.005, 0.0), (-0.006, -0.009))):
        h0 = port + normal * 0.016 + Vector((0, dy, dz))
        cable(bm, [h0, h0 + Vector((0.012, -0.012, -0.006)), h0 + Vector((0.02 + 0.004 * k, -0.045, -0.03)),
                   P(0.092 + 0.006 * k, 0.04 + dy, -0.15), P(0.09, -0.03 + dy, -0.15 + 0.008 * k),
                   P(0.045 - 0.01 * k, -0.09, -0.12)], r=0.0065, segments=8)
    # Ears: round C-shaped yellow housings with bolts, mechanism inside.
    for s in (1, -1):
        c = P(0.124 * s, -0.065, 0.0)
        ax = Vector((s, 0, 0))
        cylinder(bm, c - ax * 0.01, c + ax * 0.012, 0.03, segments=16, mat=1)
        spur_gear(bm, c + ax * 0.014, ax, 0.018, 0.006, teeth=10, mat=6)
        R = Matrix.Rotation(math.radians(-90 * s), 3, "Y")
        for k in range(9):
            a0 = math.radians(-60 + 33 * k)
            mid = c + ax * 0.012 + Vector((0, 0.042 * math.cos(a0), 0.042 * math.sin(a0)))
            radial = Vector((0, math.cos(a0), math.sin(a0)))
            tang = Vector((0, -math.sin(a0), math.cos(a0)))
            rounded_box(bm, (0.012, 0.0125, 0.0115), mid, bevel=0.004, segments=1,
                        rot=Matrix((ax, tang, radial)).transposed(), mat=0)
            if k in (1, 4, 7):
                bolts(bm, [mid + ax * 0.0125], ax, r=0.0035, h=0.003)
    part("head", bm, slots(), C["head"], HEAD_JOINT, parent="neck")


def meshy_part(blend, name, origin, parent=None):
    """A part made in Meshy: mesh `meshy_<name>` from `blend` (models/), modelled about its
    joint, textured with Meshy's own maps where its UVs are Meshy's, the faces added since
    (the eyes, the neck cap) in the walker's flat materials (by name)."""
    with bpy.data.libraries.load(os.path.join(HERE, blend)) as (src, dst):
        dst.meshes = [f"meshy_{name}"]
    me = dst.meshes[0]
    keys = {"paint_yellow": "yellow", "paint_gunmetal": "frame", "paint_gunmetal_dark": "frame_dark",
            "lamp_orange": "led_orange", "paint_lens": "lens"}
    # Meshy's own textures (meshy_GROUP, models/meshy_textures.py) stay as they are: the engine
    # draws them from their maps. The flat colours left (the eyes, the neck cap) map to the
    # walker's materials.
    # One material per Meshy group, however many parts load it (each load appends a copy).
    mats = [(bpy.data.materials.get(m.name.split(".")[0]) or m) if m.name.startswith("meshy_")
            else M[keys[m.name.split(".")[0]]] for m in me.materials]
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.translate(bm, verts=bm.verts, vec=origin)
    bpy.data.meshes.remove(me)
    group = ("head" if name == "head" else "legs" if any(k in name for k in ("thigh", "shank", "foot", "toe"))
             else "arms" if name[:2] in ("l_", "r_") else "body")
    return part(name, bm, mats, C[group], origin, parent=parent)


def joint(name, origin, parent):
    """A joint with nothing drawn: the engine reads where it is (StructureModel.joints)."""
    ob = bpy.data.objects.new(name, None)
    ob.empty_display_size = 0.02
    ob.location = origin
    C["arms" if "fingers" in name else "legs"].objects.link(ob)
    bpy.context.view_layer.update()
    ob.parent = PARTS[parent]
    ob.matrix_parent_inverse = PARTS[parent].matrix_world.inverted()
    PARTS[name] = ob


def meshy_digits(blend, which, side, prefix, origin):
    """The fingers and thumb of a hand, or a foot's toes (`which`): a part for each bone, cut
    by models/walker_digits.py, about its joint and hung from the bone before it."""
    with open(os.path.join(HERE, "walker_digits.json")) as f:
        joints = json.load(f)[which]
    for name, at in joints.items():
        digit, bone = name.split("_")
        before = f"{digit}_{int(bone) - 1}" if bone != "1" else which
        meshy_part(blend, f"{prefix}{name}", origin + Vector((at[0] * side, at[1], at[2])), parent=f"{prefix}{before}")


def meshy_head():
    """The head generated in Meshy (a round-skulled robot macaque, 6,304 triangles), fitted in
    ~/JScottGraves/meshy/parts/walker-parts.blend: turned to face +Y, scaled to the old head's
    size, its origin at the head joint (the oval socket under the cranium sits on the neck).
    Its texture is split into flat colours per face: yellow armour, gunmetal and darker
    gunmetal frame, and in each eye a near-black lens in an orange ring lit like the LEDs."""
    meshy_part("meshy-head.blend", "head", HEAD_JOINT, parent="neck")


def meshy_torso():
    """The torso generated in Meshy in one piece (a barrel chest with the neck and shoulder
    sockets, a waist of armoured rings, a pelvis with the hip sockets; 9,070 triangles),
    fitted in walker-parts.blend: turned to face +Y, scaled (0.98) so its shoulder and hip
    sockets sit on the old shoulder and hip joints, pitched 10 degrees nose up to match, then
    cut across the body's axis at gaps between its rings near the old waist and back joints
    into pelvis, abdomen and chest, each about its old joint, so the gait is unchanged."""
    meshy_part("meshy-torso.blend", "pelvis", Vector((0, -0.27, 0.82)))
    meshy_part("meshy-torso.blend", "abdomen", Vector((0, -0.17, 0.86)), parent="pelvis")
    meshy_part("meshy-torso.blend", "chest", Vector((0, 0.09, 0.90)), parent="abdomen")


def meshy_arms():
    """One left arm generated in Meshy, hanging straight (a ball at the shoulder, a round hub at
    the elbow, a wrist ball, a hand with separate fingers; 6,597 triangles), scaled 1.1 and cut
    at the elbow and wrist centres and across the knuckles; each piece turned onto its old bone
    (elbow hinge along x, palm down, fingers forward on the ground) about its old joint, and
    mirrored for the right arm. Then the whole arm moved back 5 cm, with the shoulder joint, to
    the chest socket (SOCKET), and the upper arm's shaft lengthened 1.4 cm so the ball's centre
    is the socket's: the ball turns in it about its own centre, and the arm keeps its slant
    and reach (the hands land 5 cm further back). The hand stands on its fingers, each cut into
    its bones (models/walker_digits.py); `fingers`, undrawn, is the joint the hand's weight
    rolls over as it lifts."""
    back = Vector((0, SOCKET.y - SHOULDER.y, 0))
    for s, prefix in ((1, "l_"), (-1, "r_")):
        sh = Vector((SOCKET.x * s, SOCKET.y, SOCKET.z))
        el = Vector((ELBOW.x * s, ELBOW.y, ELBOW.z)) + back
        wr = Vector((WRIST.x * s, WRIST.y, WRIST.z)) + back
        fg = Vector((0.215 * s, WRIST.y + 0.125, 0.035)) + back
        meshy_part("meshy-arms.blend", f"{prefix}upper_arm", sh, parent="chest")
        meshy_part("meshy-arms.blend", f"{prefix}forearm", el, parent=f"{prefix}upper_arm")
        meshy_part("meshy-arms.blend", f"{prefix}hand", wr, parent=f"{prefix}forearm")
        joint(f"{prefix}fingers", fg, f"{prefix}hand")
        meshy_digits("meshy-arms.blend", "hand", s, prefix, wr)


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
    if MESHY_ARMS:
        meshy_arms()
        return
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


def meshy_legs():
    """One hind leg generated in Meshy, standing straight (a ball at the hip, a round hub at the
    knee, an ankle ball, a long foot with five toes; 6,622 triangles), cut at the knee and ankle
    centres and across the toes' roots. Thigh and shank are turned onto their old bones at full
    size (knee hinge along x, kneecap forward), the foot and toes scaled 0.85 so the ankle sits
    at its old height with the sole flat on the ground and the toes forward; the big toe on the
    inner side, the right leg mirrored for the left. Each toe is cut into two bones
    (models/walker_digits.py); `toes`, undrawn, is the ball of the foot."""
    for s, prefix in ((1, "l_"), (-1, "r_")):
        hp = Vector((HIP.x * s, HIP.y, HIP.z))
        kn = Vector((KNEE.x * s, KNEE.y, KNEE.z))
        an = Vector((ANKLE.x * s, ANKLE.y, ANKLE.z))
        toes = Vector((an.x + 0.005 * s, an.y + 0.13, 0.03))
        meshy_part("meshy-legs.blend", f"{prefix}thigh", hp, parent="pelvis")
        meshy_part("meshy-legs.blend", f"{prefix}shank", kn, parent=f"{prefix}thigh")
        meshy_part("meshy-legs.blend", f"{prefix}foot", an, parent=f"{prefix}shank")
        joint(f"{prefix}toes", toes, f"{prefix}foot")
        meshy_digits("meshy-legs.blend", "foot", s, prefix, an)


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
    if MESHY_LEGS:
        meshy_legs()
        return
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
    if not BATTERY:
        return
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



def markings():
    """Stencils on the body, sparingly, each found on its part's surface by a ray and added
    to that part: the unit number on both flanks of the chest, a hazard band across the rump
    and small red warning labels on the left thigh and the right upper arm."""
    bpy.context.view_layer.update()

    def surface(name, origin, direction):
        ob = PARTS[name]
        inv = ob.matrix_world.inverted()
        hit, loc, normal, _ = ob.ray_cast(inv @ Vector(origin), inv.to_3x3() @ Vector(direction))
        assert hit, f"no {name} surface from {origin}"
        return ob, ob.matrix_world @ loc, (ob.matrix_world.to_3x3() @ normal).normalized()

    def add(ob, draw):
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        o = ob.matrix_world.translation
        draw(bm, o)
        bm.normal_update()
        bm.to_mesh(ob.data)
        bm.free()
        ob.data.set_sharp_from_angle(angle=math.radians(35))

    for s in (1, -1) if not MESHY_TORSO else ():   # the procedural torso's own markings
        ob, p, n = surface("chest", (0.5 * s, 0.21, 0.885), (-s, 0, 0))
        add(ob, lambda bm, o, p=p, n=n, s=s: stencil(bm, "UNIT 04", p - o, (0, s, 0), n, 0.032))
        ob, p, n = surface("chest", (0.5 * s, 0.21, 0.835), (-s, 0, 0))
        add(ob, lambda bm, o, p=p, n=n, s=s: stencil(bm, "MAC-100", p - o, (0, s, 0), n, 0.012))
    S = Vector((0, 0.56, 1.13))
    if not MESHY_HEAD:   # the procedural head's own markings
        ob, p, n = surface("head", S + Vector((0, -0.5, 0.075)), (0, 1, 0))
        add(ob, lambda bm, o: hazard(bm, p - o, (1, 0, 0), n, 0.085, 0.026, pitch=0.022))
        for s in (1, -1):
            ob, p, n = surface("head", S + Vector((0.05 * s, -0.025, 0.4)), (0, 0, -1))
            add(ob, lambda bm, o, p=p, n=n, s=s: stencil(bm, "UNIT 04", p - o, (0, s, 0), n, 0.011))
        ob, p, n = surface("head", S + Vector((-0.09, 0.5, -0.005)), (0, -1, 0))
        add(ob, lambda bm, o: stencil(bm, "MAC-100", p - o, (-1, 0, 0), n, 0.0065, mat=0))
    if not MESHY_TORSO:
        ob, p, n = surface("pelvis", (0, -0.9, 0.84), (0, 1, 0))
        add(ob, lambda bm, o: hazard(bm, p - o, (1, 0, 0), n, 0.26, 0.05, pitch=0.04))
    if not MESHY_LEGS:
        ob, p, n = surface("l_thigh", (0.6, -0.19, 0.66), (-1, 0, 0))
        add(ob, lambda bm, o: label(bm, p - o, (0, 1, 0), n, 0.05, 0.022))
    if not MESHY_ARMS:
        ob, p, n = surface("r_upper_arm", (-0.6, 0.255, 0.80), (1, 0, 0))
        add(ob, lambda bm, o: label(bm, p - o, (0, -1, 0), n, 0.045, 0.02))

def build():
    setup()
    torso()
    head()
    arms()
    legs()
    details()
    markings()


def triangles():
    n = 0
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            n += sum(len(p.vertices) - 2 for p in ob.data.polygons)
    return n


# ---- Look renders ----

def look_materials():
    """Procedural wear for the look renders. The armour is yellow paint over brushed stainless
    steel, so where the paint is gone (chipped edges, scuffed tops of the back, brow and
    shoulders, a scatter of random chips) bright stainless shows, and it never rusts. The
    gunmetal frame and fasteners are carbon steel: they get a little rust in their hollows.
    Grime collects in recesses everywhere. Only for these renders: the engine draws its own
    wear."""
    for key in ("yellow", "stencil", "warning", "frame", "steel", "galv"):
        m = M[key]
        nt = m.node_tree
        nodes, links = nt.nodes, nt.links
        bsdf = nodes.get("Principled BSDF")
        base = tuple(bsdf.inputs["Base Color"].default_value)
        rough = bsdf.inputs["Roughness"].default_value
        metal = bsdf.inputs["Metallic"].default_value
        painted = key in ("yellow", "stencil", "warning")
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
        scuff = ramp(math_node("MULTIPLY", -1050, 0, upness, blotch.outputs["Fac"]), 0.6, 0.62, -900, 0)
        scuff = math_node("MULTIPLY", -750, 0, scuff, ramp(fine.outputs["Fac"], 0.42, 0.52, -900, -150))
        # Chips: a scatter of small sharp-edged flakes anywhere.
        chips = ramp(chips_n.outputs["Fac"], 0.71, 0.72, -900, -300)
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
        b.default_value = (0.74, 0.58, 0.30, 1.0) if key == "yellow" else base
        links.new(ramp(math_node("MULTIPLY", -600, 650, upness, blotch.outputs["Fac"]), 0.3, 0.6, -450, 650, 0.2), f)
        # Bare metal where the paint is lost: brushed stainless under the paint, worn steel elsewhere.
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
    camera("cam_eye", (0.15, 1.11, 1.25), (0.02, 0.69, 1.14), lens=100)       # the eyes, close
    for name, loc, target, scale in (("cam_profile", (2, 0.63, 1.13), (0, 0.63, 1.13), 0.6),   # true side of the head
                                     ("cam_front", (0, 2.56, 1.13), (0, 0.56, 1.13), 0.45)):   # straight at the face
        cam = camera(name, loc, target)
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = scale

    scene.render.engine = "CYCLES"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 960
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    # Khronos PBR Neutral keeps the paint's hue and saturation (AgX bleached the yellow to cream).
    scene.view_settings.view_transform = "Khronos PBR Neutral"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.7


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
