"""Cuts the walker's hands and feet into jointed fingers, thumbs and toes.

    blender -b --factory-startup --python models/walker_digits.py -- ARMS.blend LEGS.blend

ARMS and LEGS are models/meshy-arms.blend and models/meshy-legs.blend as they were with each
hand's four fingers, and each foot's toes, in one stiff piece (commit f07d296). Writes both
again beside this script, `meshy_l_fingers` and `meshy_l_toes` replaced by one mesh per
finger, thumb and toe bone, and `models/walker_digits.json`: where every bone's joint is.

Meshy modelled the hand cupped, its knuckles in an arc that climbs 5 cm from the little finger
to the index. Stood on, that left two fingers in the air. Here the palm is turned level about
the wrist's axis (`LEVEL`), and pitched (`PITCH`) as a macaque walks: on its fingers, the
palm sloping up to the wrist (digitigrade). Each finger is then hung from its own knuckle and
laid on the ground, and the thumb spread beside them. The foot stays as it was.

Each bone is modelled about its joint, and bends about the level axis across it, which the
engine works out from the joints (Walker's `Digits`). A dark
barrel across each cut joint fills the gap as it bends. The right side mirrors the left.
"""

import json
import math
import os
import sys

import bpy     # before bmesh, which it brings when run as a Python module
import bmesh
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))

# The stance's joints that matter here, relative to the wrist and the ankle (robot_macaque.py).
FINGERS = Vector((0.005, 0.125, -0.095))
TOES = Vector((0.005, 0.13, -0.10))
GROUND = -0.13          # under both the wrist and the ankle

SCALE = 1.1             # the hand, to stand on its fingers with the wrist where it was
LEVEL = math.radians(32)
PITCH = math.radians(-38)

# Each finger's mesh (which of the loose pieces it is: by its middle), its joints' distance
# along it from its middle, and the way it's laid (degrees from straight ahead, inwards).
# Middles and joints in metres as Meshy left them, relative to the wrist.
FINGER = {
    "index": dict(middle=(-0.013, 0.151, -0.028), yaw=11, root=-0.052, joint=-0.004),
    "middle": dict(middle=(0.030, 0.148, -0.036), yaw=2, root=-0.052, joint=-0.004),
    "ring": dict(middle=(0.065, 0.146, -0.059), yaw=-7, root=-0.054, joint=-0.002),
    "little": dict(middle=(0.092, 0.137, -0.095), yaw=-17, root=-0.052, joint=-0.004),
}
THUMB = dict(middle=(-0.078, 0.065, -0.061), yaw=50, joints=(-0.080, -0.022, 0.028))
# How far each of the thumb's bones points down (degrees).
THUMB_DOWN = (42, 32, 8)

# Each toe from its root to its tip, seen from above (relative to the ankle), and how far
# along that its middle joint is. The first is the big toe, on the inside.
TOE = {
    "toe1": ((-0.055, 0.007), (-0.132, 0.019), 0.034),
    "toe2": ((-0.045, 0.040), (-0.128, 0.068), 0.038),
    "toe3": ((-0.045, 0.078), (-0.122, 0.113), 0.036),
    "toe4": ((-0.022, 0.100), (-0.092, 0.152), 0.040),
    "toe5": ((0.010, 0.108), (-0.030, 0.185), 0.036),
}
TOE_ROOT = 0.004        # the cut across a toe's root, along it
TOE_AXIS = 0.005        # a toe's middle, to the left of that line
ROOT_Z, JOINT_Z = -0.093, -0.101


def bmesh_of(meshes, name, offset=Vector()):
    bm = bmesh.new()
    bm.from_mesh(meshes[f"meshy_{name}"])
    bmesh.ops.translate(bm, verts=bm.verts, vec=offset)
    return bm


def joined(a, b):
    """b's mesh added to a's."""
    me = bpy.data.meshes.new("joined")
    b.to_mesh(me)
    a.from_mesh(me)
    bpy.data.meshes.remove(me)
    return a


def pieces(bm):
    """The mesh's loose pieces, as sets of faces."""
    left, out = set(bm.faces), []
    while left:
        todo, piece = [left.pop()], set()
        while todo:
            f = todo.pop()
            piece.add(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g in left:
                        left.remove(g)
                        todo.append(g)
        out.append(piece)
    return out


def middle(faces):
    vs = {v for f in faces for v in f.verts}
    return sum((v.co for v in vs), Vector()) / len(vs)


def only(bm, faces):
    """A copy of bm with only these faces."""
    for f in bm.faces:
        f.tag = f in faces
    out = bm.copy()
    bmesh.ops.delete(out, geom=[f for f, g in zip(out.faces, bm.faces) if not g.tag], context="FACES")
    return out


def cap(bm, dark):
    """Fills the holes a cut left, in the dark frame's paint."""
    edges = [e for e in bm.edges if e.is_boundary]
    if edges:
        for f in bmesh.ops.holes_fill(bm, edges=edges, sides=0)["faces"]:
            f.material_index = dark
            f.smooth = False


def between(bm, at, along, lo, hi, dark):
    """The part of a closed piece from `lo` to `hi` along `along` from `at`, its cuts capped."""
    out = bm.copy()
    for d, sign in ((lo, -1), (hi, 1)):
        if d is not None:
            bmesh.ops.bisect_plane(out, geom=out.verts[:] + out.edges[:] + out.faces[:], dist=1e-6,
                                   plane_co=at + along * d, plane_no=along * sign, clear_outer=True)
    cap(out, dark)
    return out


def barrel(bm, centre, axis, radius, half, dark):
    """A hinge's barrel across a joint, in the dark frame's paint."""
    turn = Vector((0, 0, 1)).rotation_difference(axis).to_matrix().to_4x4()
    made = bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=radius, radius2=radius, depth=2 * half,
                                 matrix=Matrix.Translation(centre) @ turn)
    for f in {f for v in made["verts"] for f in v.link_faces}:
        f.material_index = dark
        f.smooth = len(f.verts) == 4


def frame(along, up):
    """The turn whose y axis is `along` and z nearly `up`."""
    y = along.normalized()
    x = y.cross(up).normalized()
    return Matrix((x, y, x.cross(y))).transposed()


def heading(yaw, down=0.0):
    """A level way ahead turned `yaw` degrees inwards (the left hand's inside is −x), then
    `down` degrees down."""
    a, d = math.radians(yaw), math.radians(down)
    return Vector((-math.sin(a) * math.cos(d), math.cos(a) * math.cos(d), -math.sin(d)))


def principal(faces):
    """A long piece's axis (forwards) and the way its back faces (upwards)."""
    import numpy as np
    vs = np.array([v.co for v in {v for f in faces for v in f.verts}])
    _, _, axes = np.linalg.svd(vs - vs.mean(0), full_matrices=False)
    along, back = Vector(axes[0]), Vector(axes[1])
    return along * (1 if along.y > 0 else -1), back * (1 if back.z > 0 else -1)


def place(bm, at, turn, to):
    """at ↦ to, turned and scaled."""
    bmesh.ops.transform(bm, verts=bm.verts, matrix=Matrix.Translation(to) @ turn.to_4x4() @ Matrix.Scale(SCALE, 4) @ Matrix.Translation(-at))


def lowest(bm):
    return min(v.co.z for v in bm.verts)


def hand(meshes, dark):
    """The left palm and its fingers' bones: {name: (mesh about its joint, joint)}, relative
    to the wrist."""
    whole = joined(bmesh_of(meshes, "l_hand"), bmesh_of(meshes, "l_fingers", FINGERS))
    loose = pieces(whole)

    def nearest(p):
        return min(loose, key=lambda f: (middle(f) - Vector(p)).length)

    seat = Matrix.Rotation(PITCH, 3, "X") @ Matrix.Rotation(-LEVEL, 3, "Y")
    out, used = {}, []
    for name, spec in FINGER.items():
        faces = nearest(spec["middle"])
        used.append(faces)
        at, (along, back) = middle(faces), principal(faces)
        bone = only(whole, faces)
        first = between(bone, at, along, None, spec["joint"], dark)
        second = between(bone, at, along, spec["joint"], None, dark)
        knuckle, joint = at + along * spec["root"], at + along * spec["joint"]
        barrel(second, joint, along.cross(back).normalized(), 0.0135, 0.0150, dark)
        root = seat @ (knuckle * SCALE)
        # The far bone flat on the ground, the near one sloping down to it from the knuckle.
        flat = frame(heading(spec["yaw"]), Vector((0, 0, 1))) @ frame(along, back).transposed()
        probe = second.copy()
        place(probe, joint, flat, Vector())
        joint_z = GROUND - lowest(probe)
        length = (joint - knuckle).length * SCALE
        slope = math.degrees(math.asin(max(-1, min(1, (root.z - joint_z) / length))))
        ahead = heading(spec["yaw"], slope)
        to = root + ahead * length
        place(first, knuckle, frame(ahead, Vector((0, 0, 1))) @ frame(along, back).transposed(), root)
        place(second, joint, flat, to)
        print(f"{name}: knuckle {root[:]}, slopes {slope:.0f} deg")
        out[f"{name}_1"], out[f"{name}_2"] = (first, root), (second, to)

    faces = nearest(THUMB["middle"])
    used.append(faces)
    at, (along, back) = middle(faces), principal(faces)
    bone, cuts = only(whole, faces), THUMB["joints"]
    to = seat @ ((at + along * cuts[0]) * SCALE)
    for k, start in enumerate(cuts):
        end = cuts[k + 1] if k < 2 else None
        part = between(bone, at, along, start if k else None, end, dark)
        if k:
            barrel(part, at + along * start, along.cross(back).normalized(), 0.014, 0.0150, dark)
        way = heading(THUMB["yaw"], THUMB_DOWN[k])
        place(part, at + along * start, frame(way, Vector((0, 0, 1))) @ frame(along, back).transposed(), to)
        print(f"thumb {k + 1}: joint {to[:]}, lowest {lowest(part) - GROUND:.3f} m off the ground")
        out[f"thumb_{k + 1}"] = (part, to.copy())
        if end is not None:
            to = to + way * ((end - start) * SCALE)

    palm = only(whole, {f for p in loose if p not in used for f in p})
    place(palm, Vector(), seat, Vector())
    out["hand"] = (palm, Vector())
    return out


def foot(meshes, dark):
    """The left foot and its toes' bones, relative to the ankle."""
    whole = joined(bmesh_of(meshes, "l_foot"), bmesh_of(meshes, "l_toes", TOES))
    bmesh.ops.remove_doubles(whole, verts=[v for v in whole.verts if v.is_boundary], dist=4e-4)
    out, toes = {}, set()
    for name, (root, tip, joint) in TOE.items():
        r, t = Vector((*root, 0)), Vector((*tip, 0))
        along = (t - r).normalized()
        left = Vector((-along.y, along.x, 0))
        origin = r + left * TOE_AXIS

        def near(p, back=0.0):
            q = p - origin
            return q.dot(along) > back and abs(q.dot(left)) < 0.022 and p.z < -0.066

        plane = origin + along * TOE_ROOT
        strip = [f for f in whole.faces if any(near(v.co, -0.02) for v in f.verts) and f.calc_center_median().z < -0.072]
        geom = strip + list({e for f in strip for e in f.edges}) + list({v for f in strip for v in f.verts})
        bmesh.ops.bisect_plane(whole, geom=geom, dist=1e-6, plane_co=plane, plane_no=along)
        on = {v for v in whole.verts if abs((v.co - plane).dot(along)) < 1e-5}
        start = max((f for f in whole.faces if abs((f.calc_center_median() - origin).dot(left)) < 0.02),
                    key=lambda f: (f.calc_center_median() - origin).dot(along))
        todo, faces = [start], {start}
        while todo:
            f = todo.pop()
            for e in f.edges:
                if e.verts[0] in on and e.verts[1] in on:
                    continue
                for g in e.link_faces:
                    if g not in faces:
                        faces.add(g)
                        todo.append(g)
        back = min((v.co - plane).dot(along) for f in faces for v in f.verts)
        print(f"{name}: {len(faces)} faces, from {back:.4f} m")
        assert back > -0.004 and len(faces) < 260, f"{name}'s cut leaks into the foot"
        bone = only(whole, faces)
        cap(bone, dark)
        a = Vector((plane.x, plane.y, ROOT_Z))
        b = origin + along * joint
        b.z = JOINT_Z
        first = between(bone, b, along, None, 0.0, dark)
        second = between(bone, b, along, 0.0, None, dark)
        barrel(first, a, left, 0.0145, 0.0128, dark)
        barrel(second, b, left, 0.0125, 0.0128, dark)
        out[f"{name}_1"], out[f"{name}_2"] = (first, a), (second, b)
        toes |= faces
        bmesh.ops.delete(whole, geom=list(faces), context="FACES")
    # (The ankle's own hole, above, stays open: the shank's ball sits in it.)
    edges = [e for e in whole.edges if e.is_boundary and e.verts[0].co.z < -0.06 and e.verts[1].co.z < -0.06]
    for f in bmesh.ops.holes_fill(whole, edges=edges, sides=0)["faces"]:
        f.material_index = dark
        f.smooth = False
    out["foot"] = (whole, Vector())
    return out


def rebuild(source, target, make, dropped, joints):
    bpy.ops.wm.open_mainfile(filepath=source)
    meshes = bpy.data.meshes
    old = meshes[f"meshy_l_{dropped[0]}"]
    dark = [m.name for m in old.materials].index("paint_gunmetal_dark")
    materials = list(old.materials)
    made = make(meshes, dark)
    for name in dropped:
        for side in "lr":
            meshes.remove(meshes[f"meshy_{side}_{name}"])
    for name, (bm, joint) in made.items():
        bmesh.ops.translate(bm, verts=bm.verts, vec=-joint)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        joints[name] = [round(c, 5) for c in joint]
        for side in "lr":
            if side == "r":
                bmesh.ops.transform(bm, matrix=Matrix.Scale(-1, 4, (1, 0, 0)), verts=bm.verts)
                bmesh.ops.reverse_faces(bm, faces=bm.faces)
            full = f"meshy_{side}_{name}"
            me = meshes.get(full) or meshes.new(full)
            me.materials.clear()
            for m in materials:
                me.materials.append(m)
            bm.to_mesh(me)
            me.use_fake_user = True
            me.set_sharp_from_angle(angle=math.radians(35))
        bm.free()
    bpy.ops.wm.save_as_mainfile(filepath=target, compress=True, relative_remap=False)


if __name__ == "__main__":
    arms, legs = sys.argv[sys.argv.index("--") + 1:]
    hand_joints, foot_joints = {}, {}
    rebuild(os.path.abspath(arms), os.path.join(HERE, "meshy-arms.blend"), hand, ("hand", "fingers"), hand_joints)
    rebuild(os.path.abspath(legs), os.path.join(HERE, "meshy-legs.blend"), foot, ("foot", "toes"), foot_joints)
    del hand_joints["hand"], foot_joints["foot"]
    with open(os.path.join(HERE, "walker_digits.json"), "w") as f:
        json.dump({"hand": hand_joints, "foot": foot_joints}, f, indent=1)
        f.write("\n")
