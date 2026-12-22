"""Builds the wheel chocks and tow bar left on the apron in front of the hangar, saves them as
models/chocks-towbar.blend and exports them for the engine.

    blender -b --factory-startup --python models/chocks_towbar.py

What's left on the concrete where a light aircraft last stood outside the hangar door:

  * a pair of wooden wheel chocks, painted yellow and linked by a sun-bleached rope, pulled
    from a nosewheel and dropped where they came out;
  * a third chock, black rubber, kicked over on its side a little way off;
  * a hand tow bar for a nosewheel (about 1.6 m), red paint faded, lying flat: a T-handle
    with rubber grips at one end, a rusted steel yoke with two pins that went into the
    nosewheel's axle at the other, and a galvanised spring collar behind the yoke.

All of it lies flat on the floor (z = 0), so it has no colliders: the walker steps over it.

Frame (docs/models.md): metres, +Z up, origin on the floor at the group's centre, +X along
the tow bar's general line, front (-Y) towards the runway.

Built step by step (each a function below) so it can also be run piece by piece in an open
Blender through the MCP server: `setup()`, `chocks()`, `rope()`, `loose_chock()`,
`tow_bar()`, then `finish()`.
"""

import math
import os
import sys

import bmesh
import bpy

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.expanduser(
    "~/JScottGraves/island-walker/models")
sys.path.insert(0, HERE)
import export  # noqa: E402
from avgas_tank import collection, material, obj_from_bmesh, reset  # noqa: E402

NAME = "chocks-towbar"

# ---- Sizes (m) ----
CHOCK_LEN = 0.30        # along the wheel's travel
CHOCK_W = 0.24          # across the tyre
CHOCK_H = 0.13
CHOCK_TOP = 0.08        # flat top, between two 45-degree-ish wheel faces
ROPE_R = 0.007
BAR_R = 0.016           # 32 mm tube
BAR_LEN = 1.50          # handle crossbar to yoke
HANDLE_W = 0.46
YOKE_W = 0.22           # between the pins' arms: a nosewheel's hub width

M = {}
C = {}


def mats():
    return {
        "yellow": material("paint_yellow", (0.80, 0.58, 0.08), 0.6),
        "red": material("paint_red", (0.55, 0.07, 0.05), 0.5),
        "rope": material("paint_rope", (0.58, 0.52, 0.40), 0.9),
        "steel": material("steel", (0.25, 0.12, 0.06), 0.8, 0.6),
        "galv": material("galvanised", (0.55, 0.56, 0.56), 0.4, 1.0),
        "rubber": material("rubber", (0.03, 0.03, 0.03), 0.9),
    }


def place(ob, loc=(0, 0, 0), rot_deg=(0, 0, 0)):
    ob.location = loc
    ob.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    return ob


def cyl(name, length, radius, mat, coll, segments=12):
    """A capped cylinder along local +X from x = 0 to `length`."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=radius,
                          radius2=radius, depth=length)
    from mathutils import Matrix
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.radians(90), 3, "Y"))
    bmesh.ops.translate(bm, verts=bm.verts, vec=(length / 2, 0, 0))
    return obj_from_bmesh(name, bm, [mat], coll, smooth_angle=40)


def block(name, x0, x1, y0, y1, z0, z1, mat, coll):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = x0 if v.co.x < 0 else x1
        v.co.y = y0 if v.co.y < 0 else y1
        v.co.z = z0 if v.co.z < 0 else z1
    return obj_from_bmesh(name, bm, [mat], coll)


def wedge(name, mat, coll, worn=0.0):
    """A chock: a trapezoid in XZ (wheel faces both ends) across Y, its edges a little
    chamfered, a rope eye on one side. Origin on its base's centre."""
    l, h, t = CHOCK_LEN / 2, CHOCK_H, CHOCK_TOP / 2
    c = 0.012 + worn    # chamfer, rounder when worn
    outline = [(-l, 0), (l, 0), (l, 0.02), (t + c, h - c), (t, h), (-t, h), (-t - c, h - c), (-l, 0.02)]
    bm = bmesh.new()
    w = CHOCK_W / 2
    a = [bm.verts.new((x, -w, z)) for x, z in outline]
    b = [bm.verts.new((x, w, z)) for x, z in outline]
    bm.faces.new(list(reversed(a)))
    bm.faces.new(b)
    n = len(outline)
    for k in range(n):
        k1 = (k + 1) % n
        bm.faces.new((a[k], a[k1], b[k1], b[k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return obj_from_bmesh(name, bm, [mat], coll)


def eye(name, mat, coll):
    """A small screw eye (a ring standing up), about 3 cm across."""
    bm = bmesh.new()
    seg, r, tube = 10, 0.014, 0.0035
    rings = []
    for i in range(seg):
        a = 2 * math.pi * i / seg
        cx, cz = r * math.cos(a), r * math.sin(a)
        ring = []
        for j in range(5):
            b = 2 * math.pi * j / 5
            d = tube * math.cos(b)
            ring.append(bm.verts.new((cx + d * math.cos(a), tube * math.sin(b), cz + d * math.sin(a))))
        rings.append(ring)
    for i in range(seg):
        p, q = rings[i], rings[(i + 1) % seg]
        for j in range(5):
            j1 = (j + 1) % 5
            bm.faces.new((p[j], q[j], q[j1], p[j1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return obj_from_bmesh(name, bm, [mat], coll, smooth_angle=60)


def rope_mesh(name, points, mat, coll):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = ROPE_R
    cu.bevel_resolution = 1
    cu.use_fill_caps = True
    cu.resolution_u = 4
    sp = cu.splines.new("NURBS")
    sp.points.add(len(points) - 1)
    for p, q in zip(sp.points, points):
        p.co = (*q, 1.0)
    sp.use_endpoint_u = True
    sp.order_u = 3
    ob = bpy.data.objects.new(name + "_curve", cu)
    coll.objects.link(ob)
    deps = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(deps))
    bpy.data.objects.remove(ob)
    me.materials.clear()
    me.materials.append(mat)
    me.shade_smooth()
    out = bpy.data.objects.new(name, me)
    coll.objects.link(out)
    return out


# ---- Steps ----

# Where the pair of chocks lie (x, y, turn about z in degrees).
CHOCK_A = (-0.15, 0.55, 12.0)
CHOCK_B = (0.62, 0.78, -28.0)


def setup():
    """An empty scene (in an open Blender, everything is removed but the window is kept)."""
    if bpy.app.background:
        reset()
    else:
        for ob in list(bpy.data.objects):
            bpy.data.objects.remove(ob)
        for coll in list(bpy.data.collections):
            bpy.data.collections.remove(coll)
        for block_ in (bpy.data.meshes, bpy.data.curves, bpy.data.materials):
            for d in list(block_):
                block_.remove(d)
        bpy.context.scene.unit_settings.system = "METRIC"
    from avgas_tank import MATERIALS
    MATERIALS.clear()
    M.clear()
    M.update(mats())
    C.clear()
    C["chocks"] = collection("chocks")
    C["towbar"] = collection("towbar")


def _eye_on(chock, name):
    """The eye screwed into the chock's -Y side, in world space."""
    x, y, turn = chock
    a = math.radians(turn)

    def world(ly):  # a point on the chock's local -Y axis, in the group's frame
        return x - ly * math.sin(a), y + ly * math.cos(a)

    ex, ey = world(-CHOCK_W / 2 - 0.004)
    e = place(eye(name, M["galv"], C["chocks"]), (ex, ey, 0.06), (0, 0, turn))
    rx, ry = world(-CHOCK_W / 2 - 0.012)
    return e, (rx, ry, 0.05)


def chocks():
    """The yellow pair, each with a screw eye for the rope."""
    a = wedge("chock_a", M["yellow"], C["chocks"])
    place(a, (CHOCK_A[0], CHOCK_A[1], 0), (0, 0, CHOCK_A[2]))
    b = wedge("chock_b", M["yellow"], C["chocks"], worn=0.006)
    place(b, (CHOCK_B[0], CHOCK_B[1], 0), (0, 0, CHOCK_B[2]))
    _eye_on(CHOCK_A, "eye_a")
    _eye_on(CHOCK_B, "eye_b")


def rope():
    """The rope between the pair: about 1.3 m, slack, lying in loose curves on the concrete."""
    _, pa = _eye_on(CHOCK_A, "eye_tmp_a")
    _, pb = _eye_on(CHOCK_B, "eye_tmp_b")
    for n in ("eye_tmp_a", "eye_tmp_b"):
        me = bpy.data.objects[n].data
        bpy.data.objects.remove(bpy.data.objects[n])
        bpy.data.meshes.remove(me)
    z = ROPE_R
    pts = [pa, (pa[0] + 0.02, pa[1] - 0.10, z + 0.01), (pa[0] + 0.12, pa[1] - 0.24, z),
           (0.18, 0.18, z), (0.42, 0.12, z), (0.66, 0.30, z), (0.60, 0.48, z),
           (pb[0] - 0.04, pb[1] - 0.12, z + 0.01), pb]
    rope_mesh("rope", pts, M["rope"], C["chocks"])


def loose_chock():
    """A black rubber chock kicked over on its side a little way off."""
    c = wedge("chock_rubber", M["rubber"], C["chocks"], worn=0.01)
    # On its side: its -Y face down (turned 90 degrees about X), then about Z.
    place(c, (1.15, -0.55, CHOCK_W / 2), (-90, 0, 63))


def tow_bar():
    """The tow bar lying flat: tube, T-handle with grips, collar, rusted yoke and pins."""
    coll, turn = C["towbar"], 8.0
    root = bpy.data.objects.new("towbar", None)
    coll.objects.link(root)
    place(root, (-0.85, -0.25, 0), (0, 0, turn))

    def part(ob, loc=(0, 0, 0), rot=(0, 0, 0)):
        place(ob, loc, rot)
        ob.parent = root
        return ob

    z = BAR_R
    part(cyl("bar_tube", BAR_LEN, BAR_R, M["red"], coll), (0, 0, z))
    # T-handle across the tube's end, grips on both ends of it.
    part(cyl("bar_handle", HANDLE_W, BAR_R * 0.9, M["red"], coll), (0, -HANDLE_W / 2, z), (0, 0, 90))
    for s in (-1, 1):
        y0 = s * HANDLE_W / 2 - (0.13 if s > 0 else 0)
        part(cyl(f"bar_grip{'+' if s > 0 else '-'}", 0.13, BAR_R * 1.35, M["rubber"], coll),
             (0, y0, BAR_R * 1.35), (0, 0, 90))
    # Spring collar and its locking pin, behind the yoke.
    part(cyl("bar_collar", 0.07, BAR_R * 1.35, M["galv"], coll, segments=14), (BAR_LEN - 0.16, 0, BAR_R * 1.35))
    part(cyl("bar_lockpin", 0.06, 0.004, M["galv"], coll, segments=6), (BAR_LEN - 0.125, -0.03, BAR_R * 1.35),
         (0, 0, 90))
    # Yoke: a flat crossbar and two arms forward, pins pointing in towards the wheel's hub.
    yk = 0.02
    part(block("bar_yoke", BAR_LEN - 0.01, BAR_LEN + 0.03, -YOKE_W / 2 - yk, YOKE_W / 2 + yk, 0, 0.035,
               M["steel"], coll))
    for s in (-1, 1):
        y_in, y_out = s * YOKE_W / 2, s * (YOKE_W / 2 + yk)
        part(block(f"bar_arm{'+' if s > 0 else '-'}", BAR_LEN + 0.03, BAR_LEN + 0.15,
                   min(y_in, y_out), max(y_in, y_out), 0, 0.035, M["steel"], coll))
        pin = cyl(f"bar_pin{'+' if s > 0 else '-'}", 0.04, 0.008, M["steel"], coll, segments=8)
        part(pin, (BAR_LEN + 0.12, y_in, 0.0175), (0, 0, -90 * s))


def finish(save=True):
    """Saves the .blend and exports the .glb next to the other models; the triangle count."""
    bpy.context.view_layer.update()
    tris = 0
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.name.startswith("COL_"):
            o.data.calc_loop_triangles()
            tris += len(o.data.loop_triangles)
    if save:
        blend = os.path.join(HERE, f"{NAME}.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
        out = os.path.normpath(os.path.join(HERE, "..", "Sources", "IslandCore", "Models", f"{NAME}.glb"))
        export.export(out)
    return tris


def build():
    setup()
    chocks()
    rope()
    loose_chock()
    tow_bar()


def main():
    build()
    print(f"triangles: {finish()}")


if __name__ == "__main__":
    main()
