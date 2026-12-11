"""Builds the airfield's first avgas tank in Blender, saves it as models/avgas-tank.blend and
exports it for the engine.

    blender -b --factory-startup --python models/avgas_tank.py

Superseded by models/avgas_station.py (Meshy's tank and dispenser, the model the game ships),
which uses this file's helpers (box, cylinder, pipe, mats). Running this one puts the
procedural tank back in place of it: the fallback, as the hangar built in code is.

A small above-ground fuel farm for a general-aviation strip: a horizontal steel tank of about
26,000 litres (7,000 US gal) of 100LL on two saddles, inside a concrete containment dike
that holds more than 110 % of it, with a step-over stile, a ladder up the end to a railed
platform on top, vents, a fill and the manway; the outlet piped over the dike wall to a
cabinet dispenser on its own plinth outside, guarded by bollards, a hose reel on its side.
White paint with a blue band (100LL's identification colour).

Frame (docs/models.md): metres, +Z up, origin on the floor at the dike's centre, +X along
the tank, the dispenser at the front (-Y), which faces the apron.
"""

import math
import os
import sys

import bmesh
import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import export  # noqa: E402

# ---- Sizes (m) ----
TANK_R = 1.2            # 2.4 m diameter
SHELL_HALF = 2.75       # 5.5 m of straight shell
HEAD_DEPTH = 0.4        # dished heads
TANK_ZC = 1.85          # axis height: the shell's bottom 0.65 m up, on the saddles
DIKE_X, DIKE_Y = 4.6, 2.6       # outer half extents (9.2 x 5.2)
DIKE_WALL = 0.2
DIKE_H = 0.85
FOOTING = -0.4
SADDLE_X = 1.8


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"


MATERIALS = {}


def material(name, colour=(0.8, 0.8, 0.8), roughness=0.6, metallic=0.0):
    if name in MATERIALS:
        return MATERIALS[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    m.diffuse_color = (*colour, 1.0)
    MATERIALS[name] = m
    return m


def mats():
    return {
        "concrete": material("concrete", (0.45, 0.44, 0.41), 0.9),
        "white": material("paint_white", (0.80, 0.80, 0.76), 0.5),
        "blue": material("paint_blue", (0.05, 0.20, 0.52), 0.5),
        "grey": material("paint_grey", (0.42, 0.44, 0.45), 0.5),
        "yellow": material("paint_yellow", (0.85, 0.62, 0.06), 0.5),
        "red": material("paint_red", (0.62, 0.05, 0.04), 0.5),
        "black": material("paint_black", (0.05, 0.05, 0.05), 0.6),
        "steel": material("steel", (0.25, 0.12, 0.06), 0.8, 0.6),
        "galv": material("galvanised", (0.55, 0.56, 0.56), 0.4, 1.0),
        "rubber": material("rubber", (0.03, 0.03, 0.03), 0.9),
    }


def collection(name):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    return c


def obj_from_bmesh(name, bm, mat_list, coll, smooth_angle=None):
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    for m in mat_list:
        me.materials.append(m)
    if smooth_angle is not None:
        me.shade_smooth()
        me.set_sharp_from_angle(angle=math.radians(smooth_angle))
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    return ob


def box(name, x0, x1, y0, y1, z0, z1, mat, coll):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = x0 if v.co.x < 0 else x1
        v.co.y = y0 if v.co.y < 0 else y1
        v.co.z = z0 if v.co.z < 0 else z1
    return obj_from_bmesh(name, bm, [mat], coll)


def cylinder(name, centre, axis, radius, length, mat, coll, segments=16, radius2=None):
    """A capped cylinder (or cone with radius2) from `centre` along +axis for `length`."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=radius,
                          radius2=radius if radius2 is None else radius2, depth=length)
    # create_cone is centred on the origin along z: move its base to z = 0.
    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, length / 2))
    if axis == "x":
        bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=_rot("Y", 90))
    elif axis == "y":
        bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=_rot("X", -90))
    elif axis == "-z":
        bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=_rot("X", 180))
    bmesh.ops.translate(bm, verts=bm.verts, vec=centre)
    return obj_from_bmesh(name, bm, [mat], coll, smooth_angle=40)


def _rot(axis, degrees):
    from mathutils import Matrix
    return Matrix.Rotation(math.radians(degrees), 3, axis)


def pipe(name, points, radius, mat, coll, resolution=2):
    """A round pipe along a polyline, with tight bends at its corners."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = resolution
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    sp.points.add(len(points) - 1)
    for p, q in zip(sp.points, points):
        p.co = (*q, 1.0)
    ob = bpy.data.objects.new(name + "_curve", cu)
    coll.objects.link(ob)
    # To a mesh so the material and normals are the exporter's plain mesh path.
    deps = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(deps))
    bpy.data.objects.remove(ob)
    me.materials.clear()
    me.materials.append(mat)
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(50))
    out = bpy.data.objects.new(name, me)
    coll.objects.link(out)
    return out


def lathe(name, profile, mat_of, materials, coll, segments=48):
    """A surface of revolution round the X axis at the tank's axis height. `profile` is a
    list of (x, r); `mat_of(x0, x1)` gives the material index of the band between two
    profile stations."""
    bm = bmesh.new()
    rings = []
    for x, r in profile:
        if r < 1e-6:
            rings.append([bm.verts.new((x, 0, TANK_ZC))])
            continue
        ring = []
        for k in range(segments):
            a = 2 * math.pi * k / segments
            ring.append(bm.verts.new((x, r * math.cos(a), TANK_ZC + r * math.sin(a))))
        rings.append(ring)
    for i in range(len(rings) - 1):
        a, b = rings[i], rings[i + 1]
        m = mat_of(profile[i][0], profile[i + 1][0])
        for k in range(segments):
            k1 = (k + 1) % segments
            if len(a) == 1:
                f = bm.faces.new((a[0], b[k1], b[k]))
            elif len(b) == 1:
                f = bm.faces.new((a[k], a[k1], b[0]))
            else:
                f = bm.faces.new((a[k], a[k1], b[k1], b[k]))
            f.material_index = m
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return obj_from_bmesh(name, bm, materials, coll, smooth_angle=30)


def prism(name, outline_yz, x0, x1, mat, coll):
    """A plate: a polygon in the YZ plane extruded from x0 to x1."""
    bm = bmesh.new()
    front = [bm.verts.new((x0, y, z)) for y, z in outline_yz]
    back = [bm.verts.new((x1, y, z)) for y, z in outline_yz]
    bm.faces.new(front)
    bm.faces.new(list(reversed(back)))
    n = len(outline_yz)
    for k in range(n):
        k1 = (k + 1) % n
        bm.faces.new((front[k], back[k], back[k1], front[k1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return obj_from_bmesh(name, bm, [mat], coll)


def build():
    reset()
    M = mats()
    dike_c = collection("dike")
    tank_c = collection("tank")
    disp_c = collection("dispenser")
    col_c = collection("colliders")

    # ---- Containment dike: a slab and four walls, footing below the apron. ----
    box("dike_floor", -DIKE_X + DIKE_WALL, DIKE_X - DIKE_WALL, -DIKE_Y + DIKE_WALL, DIKE_Y - DIKE_WALL,
        FOOTING, 0.04, M["concrete"], dike_c)
    box("dike_wall_front", -DIKE_X, DIKE_X, -DIKE_Y, -DIKE_Y + DIKE_WALL, FOOTING, DIKE_H, M["concrete"], dike_c)
    box("dike_wall_back", -DIKE_X, DIKE_X, DIKE_Y - DIKE_WALL, DIKE_Y, FOOTING, DIKE_H, M["concrete"], dike_c)
    box("dike_wall_left", -DIKE_X, -DIKE_X + DIKE_WALL, -DIKE_Y + DIKE_WALL, DIKE_Y - DIKE_WALL, FOOTING, DIKE_H,
        M["concrete"], dike_c)
    box("dike_wall_right", DIKE_X - DIKE_WALL, DIKE_X, -DIKE_Y + DIKE_WALL, DIKE_Y - DIKE_WALL, FOOTING, DIKE_H,
        M["concrete"], dike_c)
    # Rainwater drain valve through the front wall at the low corner.
    cylinder("dike_drain", (-DIKE_X + 0.6, -DIKE_Y - 0.25, 0.12), "y", 0.04, 0.5, M["galv"], dike_c, segments=10)
    cylinder("dike_drain_valve", (-DIKE_X + 0.6, -DIKE_Y - 0.2, 0.06), "z", 0.06, 0.14, M["red"], dike_c, segments=10)

    # Step-over stile on the front wall, near the dispenser end: steps each side, a landing
    # over the wall and a handrail.
    sx0, sx1 = 3.0, 3.8
    for k, (y0, y1, z) in enumerate([(-DIKE_Y - 0.9, -DIKE_Y - 0.6, 0.3), (-DIKE_Y - 0.6, -DIKE_Y - 0.3, 0.6),
                                     (-DIKE_Y - 0.3, -DIKE_Y + 0.5, 0.92),
                                     (-DIKE_Y + 0.5, -DIKE_Y + 0.8, 0.6), (-DIKE_Y + 0.8, -DIKE_Y + 1.1, 0.3)]):
        box(f"stile_tread{k}", sx0, sx1, y0, y1, z - 0.04, z, M["steel"], dike_c)
    # Sloped stringers either side of each flight, from the ground up to the landing.
    for x in (sx0 + 0.02, sx1 - 0.02):
        for name, ground, landing in (("out", -DIKE_Y - 1.0, -DIKE_Y - 0.25), ("in", -DIKE_Y + 1.2, -DIKE_Y + 0.45)):
            step = 0.12 if ground < landing else -0.12
            outline = [(ground, 0.0), (ground + step, 0.0), (landing, 0.88), (landing, 0.96)]
            if step < 0:
                outline.reverse()
            prism(f"stile_stringer_{name}{x:.1f}", outline, x - 0.015, x + 0.015, M["steel"], dike_c)
    pipe("stile_rail", [(sx1, -DIKE_Y - 0.9, 0.3), (sx1, -DIKE_Y - 0.9, 1.25), (sx1, -DIKE_Y - 0.3, 1.9),
                        (sx1, -DIKE_Y + 0.5, 1.9), (sx1, -DIKE_Y + 1.1, 1.25), (sx1, -DIKE_Y + 1.1, 0.3)],
         0.022, M["yellow"], dike_c)

    # ---- The tank: shell, dished heads, a blue band round its middle. ----
    profile = []
    head_steps = 10
    for k in range(head_steps + 1):   # -X head, from its tip to the shell
        t = (math.pi / 2) * k / head_steps
        profile.append((-SHELL_HALF - HEAD_DEPTH * math.cos(t), TANK_R * math.sin(t)))
    for x in (-1.2, -0.45, 0.45, 1.2):
        profile.append((x, TANK_R))
    for k in range(head_steps + 1):   # +X head, from the shell to its tip
        t = (math.pi / 2) * (1 - k / head_steps)
        profile.append((SHELL_HALF + HEAD_DEPTH * math.cos(t), TANK_R * math.sin(t)))

    def band(x0, x1):
        return 1 if -0.46 < x0 < 0.46 and -0.46 < x1 < 0.46 else 0

    lathe("tank_shell", profile, band, [M["white"], M["blue"]], tank_c)
    # Stiffening rings where the saddles bear.
    for x in (-SADDLE_X, SADDLE_X):
        lathe(f"tank_ring{x:+.0f}", [(x - 0.05, TANK_R), (x - 0.05, TANK_R + 0.025), (x + 0.05, TANK_R + 0.025),
                                    (x + 0.05, TANK_R)], lambda a, b: 0, [M["white"]], tank_c)

    # Saddles on concrete piers.
    rr = TANK_R + 0.02
    for x in (-SADDLE_X, SADDLE_X):
        box(f"pier{x:+.0f}", x - 0.3, x + 0.3, -1.05, 1.05, 0.0, 0.18, M["concrete"], dike_c)
        box(f"saddle_base{x:+.0f}", x - 0.16, x + 0.16, -1.0, 1.0, 0.18, 0.2, M["steel"], tank_c)
        outline = [(-0.95, 0.2), (0.95, 0.2)]
        for k in range(17):
            y = 0.95 - 1.9 * k / 16
            outline.append((y, TANK_ZC - math.sqrt(rr * rr - y * y)))
        prism(f"saddle_web{x:+.0f}", outline, x - 0.012, x + 0.012, M["steel"], tank_c)
        for dx in (-0.14, 0.14):   # gussets
            prism(f"saddle_gusset{x:+.0f}{dx:+.2f}", [(-0.5, 0.2), (0.5, 0.2), (0.5, 0.62), (-0.5, 0.62)],
                  x + dx - 0.008, x + dx + 0.008, M["steel"], tank_c)

    top = TANK_ZC + TANK_R
    # Manway with its bolted lid.
    cylinder("manway", (0.9, 0, top - 0.1), "z", 0.3, 0.28, M["white"], tank_c, segments=24)
    cylinder("manway_lid", (0.9, 0, top + 0.18), "z", 0.34, 0.04, M["white"], tank_c, segments=24)
    # Emergency vent.
    cylinder("emergency_vent", (-0.9, 0, top - 0.1), "z", 0.13, 0.42, M["galv"], tank_c, segments=16)
    cylinder("emergency_vent_cap", (-0.9, 0, top + 0.32), "z", 0.18, 0.08, M["galv"], tank_c, segments=16)
    # Normal vent: a pipe up past 3.7 m with a mushroom cap.
    vent_top = 4.1
    cylinder("vent_pipe", (-2.1, 0, top - 0.1), "z", 0.04, vent_top - top + 0.1, M["galv"], tank_c, segments=10)
    cylinder("vent_cap", (-2.1, 0, vent_top), "z", 0.13, 0.12, M["galv"], tank_c, segments=12, radius2=0.03)
    # Fill with its red cap, and the gauge on the +X head.
    cylinder("fill_pipe", (-1.6, 0.3, top - 0.12), "z", 0.06, 0.32, M["galv"], tank_c, segments=12)
    cylinder("fill_cap", (-1.6, 0.3, top + 0.2), "z", 0.08, 0.06, M["red"], tank_c, segments=12)
    cylinder("gauge", (SHELL_HALF + HEAD_DEPTH * 0.55, -0.55, TANK_ZC + 0.6), "x", 0.12, 0.12, M["black"], tank_c,
             segments=16)

    # Platform on top with a railing, reached by a ladder up the +X end.
    px0, px1, py = 1.7, 2.9, 0.42
    box("platform", px0, px1, -py, py, top + 0.02, top + 0.07, M["steel"], tank_c)
    for x in (px0 + 0.1, px1 - 0.1):
        for y in (-py + 0.05, py - 0.05):
            box(f"platform_leg{x:.1f}{y:+.1f}", x - 0.03, x + 0.03, y - 0.03, y + 0.03,
                TANK_ZC + math.sqrt(TANK_R ** 2 - y * y) - 0.02, top + 0.03, M["steel"], tank_c)
    rail_z = top + 1.07
    for y in (-py, py):
        pipe(f"platform_rail{y:+.1f}", [(px1 + 0.55, y, top + 0.4), (px1 + 0.55, y, rail_z), (px0, y, rail_z),
                                         (px0, y, top + 0.07)], 0.022, M["yellow"], tank_c)
    pipe("platform_rail_end", [(px0, -py, rail_z), (px0, py, rail_z)], 0.022, M["yellow"], tank_c)
    lx = SHELL_HALF + HEAD_DEPTH + 0.15
    for y in (-0.23, 0.23):
        box(f"ladder_rail{y:+.1f}", lx - 0.03, lx + 0.03, y - 0.025, y + 0.025, 0.04, top + 0.4, M["steel"], tank_c)
        box(f"ladder_stay{y:+.1f}", px1, lx, y - 0.02, y + 0.02, top + 0.02, top + 0.07, M["steel"], tank_c)
    z = 0.35
    while z < top + 0.1:
        cylinder(f"ladder_rung{z:.2f}", (lx, -0.23, z), "y", 0.014, 0.46, M["steel"], tank_c, segments=6)
        z += 0.3

    # ---- Outlet: down from under the +X end, over the front wall, to the dispenser. ----
    ox = 2.4
    disp_y = -DIKE_Y - 1.45
    out_path = [(ox, -0.5, TANK_ZC - TANK_R * math.cos(math.asin(0.5 / TANK_R)) + 0.02), (ox, -0.5, 0.45),
                (ox, -DIKE_Y + 0.35, 0.45), (ox, -DIKE_Y + 0.35, DIKE_H + 0.2), (ox, -DIKE_Y - 0.35, DIKE_H + 0.2),
                (ox, -DIKE_Y - 0.35, 0.3), (ox, disp_y + 0.45, 0.3)]
    pipe("outlet", out_path, 0.045, M["galv"], tank_c)
    box("outlet_valve", ox - 0.09, ox + 0.09, -1.35, -1.05, 0.33, 0.57, M["red"], tank_c)
    cylinder("outlet_valve_wheel", (ox, -1.2, 0.57), "z", 0.1, 0.03, M["red"], tank_c, segments=12)
    box("outlet_filter", ox - 0.12, ox + 0.12, -DIKE_Y - 0.47, -DIKE_Y - 0.23, 0.0, 0.62, M["grey"], tank_c)

    # ---- Dispenser on its plinth, bollards round it. ----
    dx0, dx1 = ox - 0.55, ox + 0.55
    box("dispenser_plinth", ox - 0.9, ox + 0.9, disp_y - 0.55, disp_y + 0.55, FOOTING, 0.15, M["concrete"], disp_c)
    box("dispenser_body", dx0, dx1, disp_y - 0.35, disp_y + 0.35, 0.15, 1.55, M["white"], disp_c)
    box("dispenser_top", dx0 - 0.03, dx1 + 0.03, disp_y - 0.38, disp_y + 0.38, 1.55, 1.75, M["blue"], disp_c)
    box("dispenser_meter", dx0 + 0.25, dx1 - 0.25, disp_y - 0.37, disp_y - 0.35, 1.0, 1.4, M["black"], disp_c)
    box("dispenser_holster", dx0 + 0.15, dx0 + 0.35, disp_y - 0.48, disp_y - 0.35, 0.95, 1.1, M["grey"], disp_c)
    box("nozzle", dx0 + 0.2, dx0 + 0.3, disp_y - 0.52, disp_y - 0.4, 0.75, 1.05, M["grey"], disp_c)
    box("dispenser_kick", dx0 + 0.02, dx1 - 0.02, disp_y - 0.36, disp_y + 0.36, 0.15, 0.3, M["grey"], disp_c)
    # Hose reel on the +X side: drum, flanges, hose wound round it, the hose down to the nozzle.
    reel_x, reel_z = dx1 + 0.05, 0.95
    cylinder("reel_axle", (dx1, disp_y, reel_z), "x", 0.05, 0.5, M["steel"], disp_c, segments=10)
    for x in (reel_x, reel_x + 0.4):
        cylinder(f"reel_flange{x:.2f}", (x, disp_y, reel_z), "x", 0.42, 0.02, M["red"], disp_c, segments=24)
    cylinder("reel_hose", (reel_x + 0.02, disp_y, reel_z), "x", 0.3, 0.36, M["rubber"], disp_c, segments=24)
    pipe("hose", [(reel_x + 0.2, disp_y - 0.3, reel_z - 0.1), (reel_x + 0.2, disp_y - 0.55, 0.45),
                  (dx0 + 0.25, disp_y - 0.62, 0.42), (dx0 + 0.25, disp_y - 0.48, 0.75)], 0.022, M["rubber"], disp_c)
    # Static grounding reel on the -X side, and a fire extinguisher on a post.
    cylinder("ground_reel", (dx0 - 0.12, disp_y + 0.1, 0.9), "x", 0.15, 0.1, M["red"], disp_c, segments=16)
    box("extinguisher_post", ox - 1.55, ox - 1.49, disp_y + 0.3, disp_y + 0.36, 0.0, 1.2, M["steel"], disp_c)
    cylinder("extinguisher", (ox - 1.52, disp_y + 0.21, 0.55), "z", 0.085, 0.5, M["red"], disp_c, segments=12)
    cylinder("extinguisher_head", (ox - 1.52, disp_y + 0.21, 1.05), "z", 0.03, 0.12, M["black"], disp_c, segments=8)
    for x, y in ((ox - 1.15, disp_y - 0.8), (ox + 1.15, disp_y - 0.8), (ox - 1.15, disp_y + 0.45),
                 (ox + 1.15, disp_y + 0.45)):
        cylinder(f"bollard{x:+.1f}{y:+.1f}", (x, y, FOOTING), "z", 0.1, 1.1 - FOOTING, M["yellow"], disp_c,
                 segments=12)
        cylinder(f"bollard_cap{x:+.1f}{y:+.1f}", (x, y, 1.1), "z", 0.1, 0.04, M["yellow"], disp_c, segments=12,
                 radius2=0.05)

    # ---- Colliders: the dike, and the dispenser with its bollards. ----
    box("COL_dike", -DIKE_X, DIKE_X, -DIKE_Y, DIKE_Y, 0.0, 1.0, M["concrete"], col_c)
    box("COL_dispenser", ox - 1.25, ox + 1.25, disp_y - 0.9, disp_y + 0.55, 0.0, 1.0, M["concrete"], col_c)
    for ob in col_c.objects:
        ob.display_type = "WIRE"
        ob.hide_render = True


def main():
    build()
    blend = os.path.join(HERE, "avgas-tank.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
    out = os.path.join(HERE, "..", "Sources", "IslandCore", "Models", "avgas-tank.glb")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    export.export(os.path.normpath(out))
    tris = sum(len(o.data.loop_triangles) for o in bpy.data.objects if o.type == "MESH" and
               not o.name.startswith("COL_") and (o.data.calc_loop_triangles() or True))
    print(f"triangles: {tris}")


if __name__ == "__main__":
    main()
