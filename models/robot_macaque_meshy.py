"""The walker's robot macaque from Scott's Meshy body (a single 14k-triangle mesh, stood upright),
cut into the walker's 22 rigid parts and laid on its skeleton, saved as models/robot-macaque.blend.

    blender -b --factory-startup --python models/robot_macaque_meshy.py -- SOURCE.glb
    blender -b --factory-startup --python models/robot_macaque_meshy.py -- SOURCE.glb export OUT.glb

The Meshy body stands upright, facing −Y, ~1.9 m tall. The walker walks on all fours, its parts
rotated about the joints of models/robot_macaque.py (the stance: SHOULDER, ELBOW … below), and its
standing clips (robot-macaque-clips.json) are rigid transforms of those parts from that stance,
so the new parts must hang from exactly the same joints.

1. `joints()`: where the Meshy body's own joints are (measured on its mesh by hand).
2. `assign()`: every face goes to the part whose bone it's nearest (distance over the bone's
   radius), torso and limb segments split by planes through the joints; stray islands join the
   part round them.
3. `place()`: each part moved rigidly (with a small stretch along its bone) from its joint on
   the Meshy body to its joint in the walking stance: the torso turned from upright to level,
   the limbs and head turned 180° (face forward, +Y) and swung to their bones.
4. `joint_caps()`: a gunmetal ball or barrel at each joint on the parent part, so no gap
   shows when a joint bends.
5. `paint()`: faces sorted into the engine's paint materials (docs/models.md): construction
   yellow plates, gunmetal frame and joints, black stencils; the engine draws wear.

Frame of the result: metres, +Z up, facing +Y, origin on the ground under the body's centre
(the walker's body frame), one object per part, its origin at its joint, parented down the
chain like models/robot_macaque.py.
"""

import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.expanduser(
    "~/JScottGraves/island-walker-meshybody/models")
sys.path.insert(0, HERE)

SOURCE = os.path.expanduser("~/JScottGraves/meshy/macaque-robot-body-lowpoly.glb")

# ---- The walking stance (models/robot_macaque.py): left side (+x), the right mirrors x ----
SHOULDER = Vector((0.20, 0.28, 0.94))
ELBOW = Vector((0.22, 0.20, 0.54))
WRIST = Vector((0.21, 0.30, 0.13))
KNUCKLE = Vector((0.215, 0.425, 0.035))     # the fingers' joint
HIP = Vector((0.16, -0.26, 0.80))
KNEE = Vector((0.19, -0.10, 0.46))
ANKLE = Vector((0.18, -0.34, 0.13))
BALL = Vector((0.185, -0.21, 0.03))         # the toes' joint
NECK_BASE = Vector((0, 0.36, 1.00))
HEAD_JOINT = Vector((0, 0.47, 1.07))
PELVIS = Vector((0, -0.27, 0.82))
ABDOMEN = Vector((0, -0.17, 0.86))
CHEST = Vector((0, 0.09, 0.90))
BATTERY = Vector((0, 0.17, 1.12))

PARENT = {"pelvis": None, "abdomen": "pelvis", "chest": "abdomen", "neck": "chest", "head": "neck",
          "battery": "chest"}
for _s in ("l_", "r_"):
    PARENT.update({_s + "thigh": "pelvis", _s + "shank": _s + "thigh", _s + "foot": _s + "shank",
                   _s + "toes": _s + "foot", _s + "upper_arm": "chest", _s + "forearm": _s + "upper_arm",
                   _s + "hand": _s + "forearm", _s + "fingers": _s + "hand"})
# The order models/robot_macaque.py makes them in (the glTF node order the clips were keyed on).
ORDER = ["pelvis", "abdomen", "chest", "neck", "head", "l_upper_arm", "l_forearm", "l_hand", "l_fingers",
         "r_upper_arm", "r_forearm", "r_hand", "r_fingers", "l_thigh", "l_shank", "l_foot", "l_toes",
         "r_thigh", "r_shank", "r_foot", "r_toes", "battery"]


def mirror(v):
    return Vector((-v.x, v.y, v.z))


def target_joints():
    """Each part's joint in the stance, and the far end of its bone."""
    t = {"pelvis": (PELVIS, ABDOMEN), "abdomen": (ABDOMEN, CHEST), "chest": (CHEST, NECK_BASE),
         "neck": (NECK_BASE, HEAD_JOINT), "head": (HEAD_JOINT, HEAD_JOINT + Vector((0, 0.09, 0.06))),
         "battery": (BATTERY, BATTERY + Vector((0, 0.1, 0)))}
    for s, f in (("l_", lambda v: v), ("r_", mirror)):
        t[s + "upper_arm"] = (f(SHOULDER), f(ELBOW))
        t[s + "forearm"] = (f(ELBOW), f(WRIST))
        t[s + "hand"] = (f(WRIST), f(KNUCKLE))
        t[s + "fingers"] = (f(KNUCKLE), f(KNUCKLE + Vector((0, 0.06, -0.035))))
        t[s + "thigh"] = (f(HIP), f(KNEE))
        t[s + "shank"] = (f(KNEE), f(ANKLE))
        t[s + "foot"] = (f(ANKLE), f(BALL))
        t[s + "toes"] = (f(BALL), f(BALL + Vector((0, 0.06, -0.025))))
    return t


# ---- The Meshy body's joints (its own frame: facing −Y, +Z up, centred) ----
# Its +X side becomes the walker's −x (right) side once it's turned to face +Y.

def joints():
    """Bones on the Meshy body: name → (joint, far end, radius), measured on its mesh."""
    J = {}
    J["pelvis"] = (Vector((0, 0.05, -0.20)), Vector((0, 0.05, -0.013)), 0.15)
    J["abdomen"] = (Vector((0, 0.05, -0.013)), Vector((0, 0.05, 0.24)), 0.15)
    J["chest"] = (Vector((0, 0.05, 0.24)), Vector((0, 0.05, 0.47)), 0.17)
    J["neck"] = (Vector((0.0, 0.05, 0.47)), Vector((0.02, 0.02, 0.55)), 0.06)
    J["head"] = (Vector((0.02, 0.02, 0.55)), Vector((0.03, -0.06, 0.78)), 0.15)
    # Meshy +X side → walker r_; −X side → l_.
    sides = {
        "r_": dict(shoulder=(0.28, 0.06, 0.42), elbow=(0.36, 0.14, -0.03), wrist=(0.44, 0.02, -0.45),
                   knuckle=(0.43, 0.0, -0.60), tip=(0.40, -0.02, -0.70),
                   hip=(0.12, 0.05, -0.10), knee=(0.21, 0.0, -0.45), ankle=(0.15, 0.2, -0.78),
                   ball=(0.22, -0.08, -0.9), toe=(0.28, -0.25, -0.93)),
        "l_": dict(shoulder=(-0.28, 0.06, 0.42), elbow=(-0.34, -0.10, -0.03), wrist=(-0.33, -0.2, -0.42),
                   knuckle=(-0.32, -0.22, -0.55), tip=(-0.3, -0.24, -0.66),
                   hip=(-0.12, 0.05, -0.10), knee=(-0.25, -0.05, -0.45), ankle=(-0.32, 0.05, -0.78),
                   ball=(-0.36, -0.08, -0.9), toe=(-0.42, -0.22, -0.93)),
    }
    for s, d in sides.items():
        d = {k: Vector(v) for k, v in d.items()}
        J[s + "upper_arm"] = (d["shoulder"], d["elbow"], 0.08)
        J[s + "forearm"] = (d["elbow"], d["wrist"], 0.07)
        J[s + "hand"] = (d["wrist"], d["knuckle"], 0.06)
        J[s + "fingers"] = (d["knuckle"], d["tip"], 0.05)
        J[s + "thigh"] = (d["hip"], d["knee"], 0.10)
        J[s + "shank"] = (d["knee"], d["ankle"], 0.08)
        J[s + "foot"] = (d["ankle"], d["ball"], 0.07)
        J[s + "toes"] = (d["ball"], d["toe"], 0.05)
    return J


def seg_dist(p, a, b):
    ab = b - a
    t = max(0.0, min(1.0, (p - a).dot(ab) / ab.length_squared))
    return (p - (a + ab * t)).length


def source_object():
    ob = bpy.data.objects.get("meshy_source")
    if ob is None:
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=SOURCE)
        ob = [o for o in bpy.data.objects if o not in before and o.type == "MESH"][0]
        ob.name = "meshy_source"
    return ob


def assign(ob=None, J=None):
    """Face index → part name, by nearest bone (distance / radius), cleaned of stray islands."""
    ob = ob or source_object()
    J = J or joints()
    me = ob.data
    names = list(J)
    part = []
    for f in me.polygons:
        c = f.center
        best, bn = 1e9, None
        for n in names:
            a, b, r = J[n]
            d = seg_dist(c, a, b) / r
            if d < best:
                best, bn = d, n
        part.append(bn)
    # The Meshy body is a soup of ~1,500 small loose plates: each goes whole to the part most of
    # its area is nearest, so the cuts fall in the gaps between plates. A plate split nearly
    # evenly across a joint goes by its centre.
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    seen = [False] * len(bm.faces)
    for f in bm.faces:
        if seen[f.index]:
            continue
        stack, run = [f], []
        seen[f.index] = True
        while stack:
            g = stack.pop()
            run.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if not seen[h.index]:
                        seen[h.index] = True
                        stack.append(h)
        votes = {}
        area = 0.0
        centre = Vector((0, 0, 0))
        for g in run:
            a = g.calc_area()
            votes[part[g.index]] = votes.get(part[g.index], 0) + a
            centre += g.calc_center_median() * a
            area += a
        q = max(votes, key=votes.get)
        if votes[q] < 0.6 * area and area > 0:
            c = centre / area
            q = min(names, key=lambda n: seg_dist(c, J[n][0], J[n][1]) / J[n][2])
        c = centre / area if area > 0 else run[0].calc_center_median()
        side = q[:2]
        if q.endswith(("hand", "fingers", "foot", "toes")):
            # Hands and feet are often one plate with their digits: cut the plate at the
            # knuckles (the ball of the foot), across the bone.
            fore = q.endswith(("hand", "fingers"))
            root, tip = (side + "hand", side + "fingers") if fore else (side + "foot", side + "toes")
            a, k, t = J[root][0], J[tip][0], J[tip][1]
            d = (t - a).normalized()
            for g in run:
                part[g.index] = tip if (g.calc_center_median() - k).dot(d) > 0 else root
            continue
        if q.endswith("thigh") and c.z > J[q][0].z + 0.03:
            # Above the hip joint: hip plates, they stay with the pelvis (the thigh swings
            # forward 90° from upright to all fours and would carry them up past the back).
            q = "pelvis"
        if q in ("head", "chest") and 0.44 < c.z < 0.60 and abs(c.x) < 0.14 and c.y > -0.02:
            q = "neck"     # the cables and column between the skull and the shoulders
        for g in run:
            part[g.index] = q
    bm.free()
    return part


COLOURS = [(0.9, 0.1, 0.1), (0.1, 0.6, 0.1), (0.1, 0.2, 0.9), (0.95, 0.8, 0.1), (0.8, 0.1, 0.8),
           (0.1, 0.8, 0.8), (0.95, 0.5, 0.1), (0.5, 0.25, 0.05), (0.6, 0.9, 0.3), (0.3, 0.1, 0.5),
           (1.0, 0.6, 0.7), (0.4, 0.4, 0.4), (0.0, 0.35, 0.35), (0.7, 0.7, 1.0), (0.55, 0.0, 0.2),
           (0.9, 0.9, 0.9), (0.2, 0.2, 0.05), (0.0, 0.9, 0.4), (1.0, 0.3, 0.5), (0.35, 0.55, 0.9),
           (0.75, 0.75, 0.0), (0.05, 0.05, 0.05)]


def show_assignment(ob=None, part=None):
    """Colours the source mesh by part (viewport/workbench), for checking the cut."""
    import colorsys
    ob = ob or source_object()
    part = part or assign(ob)
    names = sorted(set(part))
    me = ob.data
    while len(me.materials):
        me.materials.pop()
    for k, n in enumerate(names):
        m = bpy.data.materials.get("show_" + n) or bpy.data.materials.new("show_" + n)
        m.diffuse_color = (*COLOURS[k % len(COLOURS)], 1)
        me.materials.append(m)
    idx = {n: k for k, n in enumerate(names)}
    for f, p in zip(me.polygons, part):
        f.material_index = idx[p]
    return {n: part.count(n) for n in names}


# ---- Laying the parts on the walker's skeleton ----

TORSO = ("pelvis", "abdomen", "chest", "battery")
# Meshy upright → walker level: its up (+Z) runs forward (+Y), its front (−Y) faces the ground,
# its +X goes to −x; then the back tilts up to the walker's shoulders.
R_LEVEL = Matrix(((-1, 0, 0), (0, 0, 1), (0, 1, 0)))
R_TURN = Matrix(((-1, 0, 0), (0, -1, 0), (0, 0, 1)))     # 180° about Z: face +Y, stay upright
LIMB_SCALE = 0.95       # the limbs' girth against the Meshy body's
HEAD_SCALE = 0.85
PELVIS_BEND = math.radians(-50)
PELVIS_BEND_TOP, PELVIS_BEND_FULL = 0.08, -0.06    # metres above the hip joints, Meshy body
HEAD_CENTRE = Vector((-0.025, 0.58, 1.12))
HEAD_MESHY_CENTRE = Vector((0.03, -0.04, 0.74))
HEAD_TURN = math.radians(-34)


def rotation_between(u, v):
    u, v = u.normalized(), v.normalized()
    return u.rotation_difference(v).to_matrix()


def stretch(axis, k):
    """Scale by k along a unit axis."""
    a = axis.normalized()
    return Matrix.Identity(3) + (k - 1) * Matrix((a * a.x, a * a.y, a * a.z)).transposed()


def torso_map(J):
    """Meshy point → stance point for the torso (one map, so pelvis, abdomen and chest meet)."""
    hip_m = (J["l_thigh"][0] + J["r_thigh"][0]) / 2
    sh_m = (J["l_upper_arm"][0] + J["r_upper_arm"][0]) / 2
    hip_t = Vector((0, HIP.y, HIP.z))
    sh_t = Vector((0, SHOULDER.y, SHOULDER.z))
    span_m = sh_m.z - hip_m.z
    span_t = (sh_t - hip_t).length
    tilt = math.atan2(sh_t.z - hip_t.z, sh_t.y - hip_t.y)
    R = Matrix.Rotation(tilt, 3, "X") @ R_LEVEL
    k = span_t / span_m
    hip_w = abs(J["l_thigh"][0].x - J["r_thigh"][0].x) / 2
    sh_w = abs(J["l_upper_arm"][0].x - J["r_upper_arm"][0].x) / 2
    # Width: the hips spread to the walker's hip joints, the shoulders drawn in to its shoulder
    # joints (the Meshy body is broad shouldered), tapering between.
    fx_hip = min(HIP.x / hip_w, 1.25)
    fx_sh = max(SHOULDER.x / sh_w, 0.7)

    def f(p):
        d = p - hip_m
        # Below the waist the pelvis is flexed forward about the hips, as an ape's is on all
        # fours: the rump turns from facing back (up, once level) to facing the tail end.
        w = max(0.0, min(1.0, (PELVIS_BEND_TOP - d.z) / (PELVIS_BEND_TOP - PELVIS_BEND_FULL)))
        w = w * w * (3 - 2 * w)
        if w > 0:
            d = Matrix.Rotation(PELVIS_BEND * w, 3, "X") @ d
        t = max(0.0, min(1.0, d.z / span_m))
        fx = fx_hip + (fx_sh - fx_hip) * t
        local = Vector((d.x * fx, d.y, d.z * k))
        return hip_t + R @ local
    return f


def limb_map(a, b, A, B, scale=LIMB_SCALE, keep_upright=False, kmin=0.75, kmax=1.35):
    """Meshy point → stance point for a part whose bone runs a→b on the Meshy body and A→B in
    the stance: turned to face forward, swung onto its bone, stretched a little along it."""
    u0 = R_TURN @ (b - a)
    if keep_upright:
        M = R_TURN * scale
    else:
        k = max(kmin, min(kmax, (B - A).length / (scale * (b - a).length)))
        M = rotation_between(u0, B - A) @ stretch(u0, k) @ (R_TURN * scale)
    return lambda p: A + M @ (p - a)


def maps(J=None):
    J = J or joints()
    T = target_joints()
    out = {}
    tm = torso_map(J)
    for n in TORSO:
        out[n] = tm
    for n in J:
        if n in TORSO:
            continue
        a, b, _ = J[n]
        A, B = T[n]
        out[n] = limb_map(a, b, A, B, scale=HEAD_SCALE if n == "head" else LIMB_SCALE, keep_upright=n == "head")
    # The head hangs forward of its joint like the old one's (its centre at HEAD_CENTRE),
    # not stacked above it as on the upright body.
    # The Meshy head looks off to its left (+X) by about a third of a right angle: turned
    # straight first.
    f = out["head"]
    shift = HEAD_CENTRE - f(HEAD_MESHY_CENTRE)
    turn = Matrix.Rotation(HEAD_TURN, 3, "Z")
    out["head"] = lambda p, f=f, shift=shift, turn=turn: f(HEAD_MESHY_CENTRE + turn @ (p - HEAD_MESHY_CENTRE)) + shift
    return out


def place(ob=None, part=None, coll_name="walker"):
    """One object per part, moved onto the skeleton, its origin at its joint, parented down
    the chain. Returns {part: object}."""
    ob = ob or source_object()
    part = part or assign(ob)
    J = joints()
    T = target_joints()
    # The battery: the plates high on the upper back (they ride on the chest).
    me = ob.data
    for f in me.polygons:
        c = f.center
        if part[f.index] == "chest" and c.y > 0.2 and c.z > 0.30 and abs(c.x) < 0.16:
            part[f.index] = "battery"
    M = maps(J)
    coll = bpy.data.collections.get(coll_name)
    if coll is None:
        coll = bpy.data.collections.new(coll_name)
        bpy.context.scene.collection.children.link(coll)
    for o in list(coll.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    src = bmesh.new()
    src.from_mesh(me)
    src.faces.ensure_lookup_table()
    uv = src.loops.layers.uv.active
    objs = {}
    for name in ORDER:
        faces = [f for f in src.faces if part[f.index] == name]
        bm = bmesh.new()
        uvl = bm.loops.layers.uv.new("UVMap")
        vmap = {}
        A = T[name][0]
        f_map = M[name]
        for f in faces:
            vs = []
            for v in f.verts:
                if v not in vmap:
                    vmap[v] = bm.verts.new(f_map(v.co) - A)
                vs.append(vmap[v])
            try:
                nf = bm.faces.new(vs)
            except ValueError:
                continue
            nf.material_index = f.material_index
            for l_new, l_old in zip(nf.loops, f.loops):
                l_new[uvl].uv = l_old[uv].uv
        bm.normal_update()
        pm = bpy.data.meshes.new(name)
        bm.to_mesh(pm)
        bm.free()
        for m in me.materials:
            pm.materials.append(m)
        pm.shade_smooth()
        o = bpy.data.objects.new(name, pm)
        o.location = A
        coll.objects.link(o)
        objs[name] = o
    src.free()
    # Hands and feet down onto the ground: their lowest point at z = 0 (each with its digits).
    for s in ("l_", "r_"):
        for pair in ((s + "hand", s + "fingers"), (s + "foot", s + "toes")):
            zs = [o.location.z + v.co.z for n in pair for o in [objs[n]] for v in o.data.vertices]
            if zs:
                lift = -min(zs)
                for n in pair:
                    for v in objs[n].data.vertices:
                        v.co.z += lift
    # The lowest plates of the shins and forearms reach past the ankles and wrists into the
    # ground: squeezed up into the band above it.
    for name in ("l_shank", "r_shank", "l_forearm", "r_forearm"):
        o = objs[name]
        z0 = o.location.z
        zmin = min((z0 + v.co.z for v in o.data.vertices), default=1.0)
        top, floor = 0.08, 0.01
        if zmin < floor:
            for v in o.data.vertices:
                z = z0 + v.co.z
                if z < top:
                    v.co.z = top - (top - z) * (top - floor) / (top - zmin) - z0
    bpy.context.view_layer.update()
    for name, o in objs.items():
        p = PARENT[name]
        if p:
            o.parent = objs[p]
            o.matrix_parent_inverse = objs[p].matrix_world.inverted()
    return objs


def report(objs):
    out = {}
    for n, o in objs.items():
        ws = [o.matrix_world @ v.co for v in o.data.vertices]
        out[n] = {"tris": sum(len(p.vertices) - 2 for p in o.data.polygons),
                  "zmin": round(min(v.z for v in ws), 3) if ws else None,
                  "zmax": round(max(v.z for v in ws), 3) if ws else None}
    return out


# ---- Joint balls, paint and markings ----

# Material slots, in models/robot_macaque.py's order so its stencil and hazard helpers work.
SLOTS = [("paint_yellow", (0.78, 0.50, 0.004), 0.55, 0.0), ("paint_gunmetal", (0.075, 0.08, 0.085), 0.45, 0.6),
         ("rubber", (0.025, 0.025, 0.025), 0.9, 0.0), ("galvanised", (0.62, 0.63, 0.64), 0.25, 1.0),
         ("paint_lens", (0.01, 0.012, 0.015), 0.05, 0.0), ("rubber_cable", (0.025, 0.025, 0.025), 0.85, 0.0),
         ("steel", (0.30, 0.16, 0.08), 0.75, 0.6), ("lamp_red", (1.0, 0.04, 0.02), 0.1, 0.0),
         ("paint_stencil", (0.035, 0.035, 0.035), 0.6, 0.0), ("paint_warning", (0.45, 0.025, 0.02), 0.55, 0.0),
         ("lamp_blue", (0.05, 0.25, 1.0), 0.1, 0.0)]
YELLOW, GUNMETAL, RUBBER, GALV, LENS, CABLE, STEEL = range(7)
STENCIL_SLOT, WARNING_SLOT = 8, 9


def materials(normal_map=None):
    """The engine's materials (docs/models.md). The Meshy normal map is kept on the yellow and
    gunmetal paint for the look renders in Blender (the engine draws its own surface detail)."""
    out = []
    for name, colour, rough, metal in SLOTS:
        m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = metal
        m.diffuse_color = (*colour, 1.0)
        if name.startswith("lamp"):
            bsdf.inputs["Emission Color"].default_value = (*colour, 1.0)
            bsdf.inputs["Emission Strength"].default_value = 8.0
        if normal_map is not None and name in ("paint_yellow", "paint_gunmetal", "steel") \
                and not any(n.type == "NORMAL_MAP" for n in nt.nodes):
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = normal_map
            tex.image.colorspace_settings.name = "Non-Color"
            tex.location = (-600, -300)
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.location = (-300, -300)
            nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
        out.append(m)
    return out


# Ball joints (gunmetal) on the parent part at each limb joint, so no gap opens as it bends:
# part → radius of the ball at its joint.
BALLS = {"upper_arm": 0.045, "forearm": 0.05, "hand": 0.04, "fingers": 0.026,
         "thigh": 0.05, "shank": 0.055, "foot": 0.042, "toes": 0.026}


def add_ball(bm, centre, r, mat):
    geom = bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=7, radius=r)
    bmesh.ops.translate(bm, verts=geom["verts"], vec=centre)
    for f in {f for v in geom["verts"] for f in v.link_faces}:
        f.material_index = mat
        f.smooth = True


def islands(bm):
    seen, out = set(), []
    for f in bm.faces:
        if f.index in seen:
            continue
        stack, run = [f], []
        seen.add(f.index)
        while stack:
            g = stack.pop()
            run.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if h.index not in seen:
                        seen.add(h.index)
                        stack.append(h)
        out.append(run)
    return out


def body_bvh(objs):
    verts, polys = [], []
    for o in objs.values():
        mw = o.matrix_world
        base = len(verts)
        verts += [mw @ v.co for v in o.data.vertices]
        polys += [[base + i for i in p.vertices] for p in o.data.polygons]
    return BVHTree.FromPolygons(verts, polys)


def paint(objs, min_area=0.0012, open_sky=0.55):
    """Sorts every plate into yellow armour or the gunmetal frame: a plate big enough and open
    to the outside (rays from it along its normal mostly escape the body) is yellow armour;
    small or sunken ones (cables, rams, the frame between plates) are gunmetal. Ball joints
    stay gunmetal; the eye sockets' deep plates are lens glass."""
    bpy.context.view_layer.update()
    tree = body_bvh(objs)
    mats = materials()
    import random
    rnd = random.Random(4)
    stats = {}
    for name, o in objs.items():
        me = o.data
        me.materials.clear()
        for m in mats:
            me.materials.append(m)
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        mw = o.matrix_world
        rot = mw.to_3x3()
        ny = 0
        for run in islands(bm):
            area = sum(f.calc_area() for f in run)
            # Rays from a few faces of the plate along their normals.
            sample = rnd.sample(run, min(6, len(run)))
            escaped = 0
            for f in sample:
                n = (rot @ f.normal).normalized()
                p = mw @ f.calc_center_median() + n * 0.004
                hit = tree.ray_cast(p, n, 0.25)
                if hit[0] is None:
                    escaped += 1
            frac = escaped / len(sample)
            mat = YELLOW if (area >= min_area and frac >= open_sky) else GUNMETAL
            ny += mat == YELLOW
            for f in run:
                f.material_index = mat
                # Rubber pads under the palms, fingers, soles and toes.
                if name.endswith(("hand", "fingers", "foot", "toes")) and (rot @ f.normal).z < -0.6 \
                        and (mw @ f.calc_center_median()).z < 0.06:
                    f.material_index = RUBBER
        bm.to_mesh(me)
        bm.free()
        stats[name] = ny
    return stats


def joint_balls(objs):
    """Gunmetal balls at the limb joints (on the parent) and a gunmetal neck column."""
    T = target_joints()
    for name, r in BALLS.items():
        for s in ("l_", "r_"):
            child = s + name
            parent = objs[PARENT[child]]
            A = T[child][0]
            bm = bmesh.new()
            bm.from_mesh(parent.data)
            add_ball(bm, A - parent.matrix_world.translation, r, GUNMETAL)
            bm.to_mesh(parent.data)
            bm.free()
    # Neck: a column of three gunmetal vertebrae from the chest into the skull.
    o = objs["neck"]
    bm = bmesh.new()
    bm.from_mesh(o.data)
    for t in (0.0, 0.45, 0.9):
        add_ball(bm, NECK_BASE.lerp(HEAD_JOINT, t) - o.matrix_world.translation, 0.05, GUNMETAL)
    bm.to_mesh(o.data)
    bm.free()


EYE_X, EYE_Z, EYE_R = 0.064, 1.127, 0.024     # the eye sockets on the straightened head


def _edit(o, draw):
    """Adds geometry to an object: draw(bm, origin) works in body-frame coordinates less origin."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    draw(bm, o.matrix_world.translation.copy())
    bm.normal_update()
    bm.to_mesh(o.data)
    bm.free()


def _hit(o, origin, direction):
    inv = o.matrix_world.inverted()
    ok, loc, normal, _ = o.ray_cast(inv @ Vector(origin), inv.to_3x3() @ Vector(direction))
    assert ok, f"no {o.name} surface from {origin}"
    return o.matrix_world @ loc, (o.matrix_world.to_3x3() @ normal).normalized()


def eyes(objs):
    """Camera-lens eyes in the Meshy head's sockets: a dark lens behind a stainless bezel in a
    gunmetal housing, the old head's tiny red and blue LEDs on the rim."""
    import robot_macaque as RM
    head = objs["head"]
    bpy.context.view_layer.update()
    for s in (1, -1):
        p, n = _hit(head, (s * EYE_X + HEAD_CENTRE.x, 2.0, EYE_Z), (0, -1, 0))
        n = Vector((0, 1, 0)).lerp(n, 0.3).normalized()      # look ahead, not along the socket's slope

        def draw(bm, o, p=p, n=n, s=s):
            e = p - o
            R = EYE_R
            RM.tube(bm, e - n * 0.02, e + n * 0.008, R, 0.78 * R, segments=20, mat=GUNMETAL)
            RM.cylinder(bm, e - n * 0.018, e - n * 0.002, 0.78 * R, segments=20, mat=STEEL)
            RM.tube(bm, e - n * 0.002, e + n * 0.002, 0.74 * R, 0.56 * R, segments=20, mat=GALV)
            RM.cylinder(bm, e - n * 0.003, e + n * 0.0005, 0.56 * R, segments=20, mat=LENS)
            side = n.cross(Vector((0, 0, 1))).normalized()
            up = side.cross(n).normalized()
            for ang, m in ((40, 7), (62, 7), (-35, 10)):
                a = math.radians(ang if s > 0 else 180 - ang)
                q = e + n * 0.0085 + (side * math.cos(a) + up * math.sin(a)) * 0.89 * R
                RM.sphere(bm, q, (0.0019, 0.0019, 0.0019), segments=6, rings=4, mat=m)
        _edit(head, draw)


def markings(objs):
    """The old walker's stencils, where they find a plate: UNIT 04 on both flanks of the
    chest, a hazard band across the rump, a red warning label on the left thigh."""
    import robot_macaque as RM
    bpy.context.view_layer.update()
    for s in (1, -1):
        p, n = _hit(objs["chest"], (0.6 * s, 0.12, 0.86), (-s, 0, 0))
        _edit(objs["chest"], lambda bm, o, p=p, n=n, s=s: RM.stencil(bm, "UNIT 04", p - o, (0, s, 0), n, 0.03,
                                                                    mat=STENCIL_SLOT))
    p, n = _hit(objs["pelvis"], (0, -1.0, 0.86), (0, 1, 0))
    _edit(objs["pelvis"], lambda bm, o: RM.hazard(bm, p - o, (1, 0, 0), n, 0.22, 0.045, pitch=0.04,
                                                   mat_plate=YELLOW, mat_stripe=STENCIL_SLOT))
    p, n = _hit(objs["l_thigh"], (0.7, -0.2, 0.66), (-1, 0, 0))
    _edit(objs["l_thigh"], lambda bm, o: RM.label(bm, p - o, (0, 1, 0), n, 0.05, 0.022, mat=WARNING_SLOT))


def triangles(objs):
    return {n: sum(len(p.vertices) - 2 for p in o.data.polygons) for n, o in objs.items()}


def build(source=SOURCE, normal_map=True):
    """The walker from the Meshy body, in the open scene (in the background: an empty one):
    the parts in a `walker` collection, the source hidden."""
    global SOURCE
    SOURCE = source
    src = source_object()
    src.hide_render = True
    src.hide_set(True)
    objs = place(src)
    paint(objs, min_area=0.003, open_sky=0.7)
    joint_balls(objs)
    eyes(objs)
    markings(objs)
    for o in objs.values():
        o.data.shade_smooth()
        o.data.set_sharp_from_angle(angle=math.radians(40))
    if normal_map:
        # The Meshy normal map, halved to 1024² and packed, for the look renders in Blender
        # (the engine reads no textures: it draws its own surface detail).
        img = next((i for i in bpy.data.images if i.size[0] >= 1024), None)
        if img is not None:
            if img.size[0] > 1024:
                img.scale(1024, 1024)
            img.name = "meshy_normal"
            img.pack()
            materials(normal_map=img)
    return objs


def export_engine(path, source=SOURCE):
    """A fresh build, only the parts, written as the engine's model (docs/models.md)."""
    import export as engine_export
    bpy.ops.wm.read_factory_settings(use_empty=True)
    objs = build(source, normal_map=False)
    src = bpy.data.objects["meshy_source"]
    bpy.data.objects.remove(src, do_unlink=True)
    engine_export.export(path)
    return triangles(objs)


if __name__ == "__main__" and bpy.app.background:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    source = os.path.expanduser(argv[0]) if argv else SOURCE
    if argv[1:2] == ["export"] and len(argv) == 3:
        tris = export_engine(argv[2], source)
        print("triangles", sum(tris.values()), tris)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        build(source)
        bpy.data.objects.remove(bpy.data.objects["meshy_source"], do_unlink=True)
        bpy.ops.outliner.orphans_purge(do_recursive=True)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "robot-macaque.blend"), compress=True)
