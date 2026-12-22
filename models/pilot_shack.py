"""Builds the airfield's pilot shack in Blender, saves it as models/pilot-shack.blend and
exports it for the engine.

    blender -b --factory-startup --python models/pilot_shack.py

The small hut beside the hangar where pilots filed their plans and the radio sat: a concrete
block hut about 4.2 by 3 m on a low slab, a lean-to roof of corrugated iron falling to the
back, a steel door at the front with a concrete step, a window shuttered with a rusting steel
plate, an electric meter on the side wall, and a radio mast bracketed off the side wall carrying a
VHF ground-plane antenna well clear of the roof, its coax running down into the wall.

Over the door is the safety light: a caged vapour-tight "jelly jar" bulkhead with a plain
incandescent bulb behind its glass, on a dusk-to-dawn switch. Its spot light (LAMP_door)
is what the engine lights the step and the apron in front of the door from
(docs/models.md §lamps).

Frame (docs/models.md): metres, +Z up, origin on the floor at the hut's centre, +X along it,
the door at the front (-Y), which is turned to face the runway.
"""

import math
import os
import sys

import bmesh
import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import export  # noqa: E402
from avgas_tank import box, collection, cylinder, material, obj_from_bmesh, pipe, prism, reset  # noqa: E402

# ---- Sizes (m) ----
HALF_L, HALF_D = 2.1, 1.5     # the walls' outside: 4.2 m along, 3.0 m deep
WALL = 0.19                   # 190 mm concrete block
FLOOR = 0.12                  # the slab's top above the apron
FOOTING = -0.4
FRONT_H, BACK_H = 2.8, 2.45   # wall heights at the front and back: the roof falls to the back
ROOF_OVER_FRONT, ROOF_OVER_BACK, ROOF_OVER_SIDE = 0.35, 0.25, 0.2
CORRUGATION_PITCH, CORRUGATION_DEPTH = 0.15, 0.018
DOOR_X, DOOR_W, DOOR_H = 0.9, 0.86, 2.05
WINDOW_X, WINDOW_W, WINDOW_Z0, WINDOW_Z1 = -0.95, 1.1, 1.0, 1.95
LAMP_Z = 2.5                  # the bulkhead's base, above the door's head
LAMP_TILT = 35.0              # its beam tipped this far out from straight down (degrees)
MAST_Y, MAST_TOP = 0.9, 7.2
ROOF_STRIPS = 4               # the roof's colliders, front to back


def mats():
    return {
        "concrete": material("concrete", (0.45, 0.44, 0.41), 0.9),
        "block": material("block", (0.62, 0.6, 0.55), 0.9),
        "roof": material("steel_roof", (0.35, 0.18, 0.08), 0.7, 0.6),
        "steel": material("steel", (0.25, 0.12, 0.06), 0.8, 0.6),
        "galv": material("galvanised", (0.55, 0.56, 0.56), 0.4, 1.0),
        "door": material("paint_teal", (0.16, 0.36, 0.36), 0.5),
        "trim": material("paint_cream", (0.78, 0.74, 0.62), 0.5),
        "meter": material("paint_grey", (0.55, 0.56, 0.53), 0.5),
        "fixture": material("paint_charcoal", (0.10, 0.105, 0.11), 0.5),
        "glass": material("lamp_glass", (1.0, 0.85, 0.6), 0.05),
        "rubber": material("rubber", (0.03, 0.03, 0.03), 0.9),
    }


def roof_z(y):
    """The roof's underside over a point `y` deep (front -HALF_D high, back +HALF_D low)."""
    t = (y + HALF_D) / (2 * HALF_D)
    return FRONT_H + (BACK_H - FRONT_H) * t


def corrugated_roof(M, coll):
    """Corrugated iron on the lean-to, ribs running down the slope (front to back).

    The sheet is a flat plate at the corrugations' mid height; only its front and back edges,
    where the waves show, carry the profile. Ribs modelled full length (a strip 3.6 m long and
    4 cm wide per triangle) made the lamps' shadow rays crossing the roof cost about 10 ms at
    1440p, while from the ground the waves are seen only at the edges."""
    x0, x1 = -HALF_L - ROOF_OVER_SIDE, HALF_L + ROOF_OVER_SIDE
    y0, y1 = -HALF_D - ROOF_OVER_FRONT, HALF_D + ROOF_OVER_BACK
    thick = 0.012
    lift = 0.06
    # The plate, between the two edge bands.
    edge = 0.05
    ya, yb = y0 + edge, y1 - edge
    prism("roof_sheet", [(ya, roof_z(ya) + lift - thick / 2), (yb, roof_z(yb) + lift - thick / 2),
                         (yb, roof_z(yb) + lift + thick / 2), (ya, roof_z(ya) + lift + thick / 2)],
          x0, x1, M["roof"], coll)
    waves = round((x1 - x0) / CORRUGATION_PITCH)
    steps = waves * 4
    for name, ys, ye in (("front", y0, ya), ("back", yb, y1)):
        bm = bmesh.new()
        top0, top1, bot0, bot1 = [], [], [], []
        for k in range(steps + 1):
            x = x0 + (x1 - x0) * k / steps
            dz = CORRUGATION_DEPTH * math.sin(2 * math.pi * k / 4)
            za, zb = roof_z(ys) + lift + dz - thick / 2, roof_z(ye) + lift + dz - thick / 2
            top0.append(bm.verts.new((x, ys, za + thick)))
            top1.append(bm.verts.new((x, ye, zb + thick)))
            bot0.append(bm.verts.new((x, ys, za)))
            bot1.append(bm.verts.new((x, ye, zb)))
        for k in range(steps):
            bm.faces.new((top0[k], top0[k + 1], top1[k + 1], top1[k]))
            bm.faces.new((bot0[k], bot1[k], bot1[k + 1], bot0[k + 1]))
            if name == "front":
                bm.faces.new((bot0[k], bot0[k + 1], top0[k + 1], top0[k]))
            else:
                bm.faces.new((bot1[k + 1], bot1[k], top1[k], top1[k + 1]))
        bm.faces.new((bot0[0], top0[0], top1[0], bot1[0]))
        bm.faces.new((bot0[-1], bot1[-1], top1[-1], top0[-1]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        obj_from_bmesh(f"roof_edge_{name}", bm, [M["roof"]], coll, smooth_angle=50)


def bulkhead(M, coll):
    """The caged jelly-jar bulkhead over the door, and its spot light."""
    y_wall = -HALF_D
    # The cast back box on a wall plate, the glass jar hanging under it in a wire cage.
    box("lamp_plate", DOOR_X - 0.08, DOOR_X + 0.08, y_wall - 0.015, y_wall, LAMP_Z - 0.04, LAMP_Z + 0.16,
        M["fixture"], coll)
    box("lamp_body", DOOR_X - 0.065, DOOR_X + 0.065, y_wall - 0.17, y_wall - 0.015, LAMP_Z, LAMP_Z + 0.1,
        M["fixture"], coll)
    jy = y_wall - 0.1
    cylinder("lamp_collar", (DOOR_X, jy, LAMP_Z - 0.025), "z", 0.068, 0.025, M["fixture"], coll, segments=12)
    cylinder("lamp_jar", (DOOR_X, jy, LAMP_Z - 0.165), "z", 0.055, 0.14, M["glass"], coll, segments=12)
    # The guard: four bars round the jar and a ring at its foot.
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        bx, by = DOOR_X + 0.072 * math.cos(a), jy + 0.072 * math.sin(a)
        box(f"cage_bar{k}", bx - 0.005, bx + 0.005, by - 0.005, by + 0.005, LAMP_Z - 0.19, LAMP_Z - 0.02,
            M["galv"], coll)
    ring = bmesh.new()
    bmesh.ops.create_cone(ring, cap_ends=False, segments=12, radius1=0.077, radius2=0.077, depth=0.012)
    bmesh.ops.translate(ring, verts=ring.verts, vec=(DOOR_X, jy, LAMP_Z - 0.19))
    obj_from_bmesh("cage_ring", ring, [M["galv"]], coll, smooth_angle=40)
    # The bulb's light, a few cm under the glass, tipped out from the wall over the step.
    light = bpy.data.lights.new("LAMP_door", "SPOT")
    light.spot_size = math.radians(150)
    light.spot_blend = 0.6
    light.color = (1.0, 0.78, 0.52)
    light.energy = 60
    ob = bpy.data.objects.new("LAMP_door", light)
    ob.location = (DOOR_X, jy - 0.03, LAMP_Z - 0.21)
    ob.rotation_euler = (math.radians(-LAMP_TILT), 0, 0)   # its -Z (the beam) down and out to the front (-Y)
    coll.objects.link(ob)


def mast(M, coll):
    """The radio mast on the side wall, clear of the roof's edge, and the VHF ground plane at its top."""
    x = -HALF_L - ROOF_OVER_SIDE - 0.1
    y = MAST_Y
    cylinder("mast", (x, y, 0.9), "z", 0.024, MAST_TOP - 0.9, M["galv"], coll, segments=10)
    cylinder("mast_cap", (x, y, MAST_TOP), "z", 0.03, 0.02, M["galv"], coll, segments=10)
    for z in (1.2, 2.2):
        box(f"mast_bracket{z:.1f}", x - 0.035, -HALF_L, y - 0.03, y + 0.03, z - 0.03, z + 0.03, M["galv"], coll)
    # The antenna: a hub, its quarter-wave whip and four drooping radials.
    hub = MAST_TOP + 0.02
    cylinder("antenna_hub", (x, y, hub), "z", 0.03, 0.06, M["galv"], coll, segments=10)
    cylinder("antenna_whip", (x, y, hub + 0.06), "z", 0.006, 0.56, M["galv"], coll, segments=6)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        r, drop = 0.5 * math.cos(math.radians(40)), 0.5 * math.sin(math.radians(40))
        pipe(f"antenna_radial{k}", [(x, y, hub + 0.02), (x + r * math.cos(a), y + r * math.sin(a), hub + 0.02 - drop)],
             0.005, M["galv"], coll, resolution=0)
    # The coax down the mast and in through the side wall below the bracket.
    pipe("coax", [(x, y + 0.04, hub - 0.05), (x, y + 0.04, 2.0), (-HALF_L - 0.03, y + 0.04, 1.9),
                  (-HALF_L + 0.05, y + 0.04, 1.9)], 0.009, M["rubber"], coll, resolution=1)


def colliders(M, coll):
    """COL_ boxes: the walls (up to the roof's low back edge), and the roof over them in
    ROOF_STRIPS strips front to back, eaves and all, each from under its low edge to the iron's
    top at its high edge: the walker walks in under the eaves to the wall, climbs the roof over
    them (grabbing the eaves, its feet on the wall) and walks on it a strip at a time, 0.1 m
    steps down its fall. (The engine raises a collider to the drawn parts in its footprint,
    but not to parts inside another collider: the walls' box stays under the roof's.)"""
    box("COL_walls", -HALF_L, HALF_L, -HALF_D, HALF_D, 0.0, BACK_H, M["concrete"], coll)
    x0, x1 = -HALF_L - ROOF_OVER_SIDE, HALF_L + ROOF_OVER_SIDE
    y0, y1 = -HALF_D - ROOF_OVER_FRONT, HALF_D + ROOF_OVER_BACK
    top = 0.06 + 0.006 + CORRUGATION_DEPTH    # the sheet's lift, half its thickness, its waves
    for k in range(ROOF_STRIPS):
        ya = y0 + (y1 - y0) * k / ROOF_STRIPS
        yb = y0 + (y1 - y0) * (k + 1) / ROOF_STRIPS
        box(f"COL_roof{k}", x0, x1, ya, yb, roof_z(yb) - 0.12, roof_z(ya) + top, M["concrete"], coll)


def build():
    reset()
    M = mats()
    base_c = collection("slab")
    walls_c = collection("walls")
    roof_c = collection("roof")
    front_c = collection("door and window")
    lamp_c = collection("door lamp")
    mast_c = collection("radio mast")
    col_c = collection("colliders")

    # ---- Slab and the door's step. ----
    box("slab", -HALF_L - 0.15, HALF_L + 0.15, -HALF_D - 0.15, HALF_D + 0.15, FOOTING, FLOOR, M["concrete"], base_c)
    box("step", DOOR_X - 0.6, DOOR_X + 0.6, -HALF_D - 0.55, -HALF_D - 0.15, FOOTING, FLOOR - 0.02, M["concrete"],
        base_c)

    # ---- Block walls: the side walls cut to the roof's fall. ----
    box("wall_front", -HALF_L, HALF_L, -HALF_D, -HALF_D + WALL, 0.0, FRONT_H, M["block"], walls_c)
    box("wall_back", -HALF_L, HALF_L, HALF_D - WALL, HALF_D, 0.0, BACK_H, M["block"], walls_c)
    side = [(-HALF_D + WALL, 0.0), (HALF_D - WALL, 0.0), (HALF_D - WALL, roof_z(HALF_D - WALL)),
            (-HALF_D + WALL, roof_z(-HALF_D + WALL))]
    prism("wall_left", side, -HALF_L, -HALF_L + WALL, M["block"], walls_c)
    prism("wall_right", side, HALF_L - WALL, HALF_L, M["block"], walls_c)
    # A timber fascia along the front under the roof's edge, in old cream paint.
    box("fascia", -HALF_L - ROOF_OVER_SIDE, HALF_L + ROOF_OVER_SIDE, -HALF_D - ROOF_OVER_FRONT,
        -HALF_D - ROOF_OVER_FRONT + 0.025, roof_z(-HALF_D - ROOF_OVER_FRONT) - 0.1,
        roof_z(-HALF_D - ROOF_OVER_FRONT) + 0.06, M["trim"], roof_c)
    corrugated_roof(M, roof_c)
    # Purlins showing under the overhang.
    for y in (-HALF_D - 0.2, 0.0, HALF_D + 0.12):
        z = roof_z(y)
        box(f"purlin{y:+.2f}", -HALF_L - ROOF_OVER_SIDE + 0.05, HALF_L + ROOF_OVER_SIDE - 0.05, y - 0.035, y + 0.035,
            z - 0.05, z + 0.06, M["steel"], roof_c)

    # ---- Door, its frame and the shuttered window on the front wall. ----
    yf = -HALF_D
    box("door_frame", DOOR_X - DOOR_W / 2 - 0.05, DOOR_X + DOOR_W / 2 + 0.05, yf - 0.02, yf, FLOOR - 0.02,
        FLOOR + DOOR_H + 0.05, M["steel"], front_c)
    box("door", DOOR_X - DOOR_W / 2, DOOR_X + DOOR_W / 2, yf - 0.045, yf - 0.02, FLOOR, FLOOR + DOOR_H,
        M["door"], front_c)
    box("door_handle", DOOR_X - DOOR_W / 2 + 0.06, DOOR_X - DOOR_W / 2 + 0.16, yf - 0.075, yf - 0.045, 1.0, 1.03,
        M["galv"], front_c)
    box("window_sill", WINDOW_X - WINDOW_W / 2 - 0.05, WINDOW_X + WINDOW_W / 2 + 0.05, yf - 0.06, yf, WINDOW_Z0 - 0.06,
        WINDOW_Z0, M["concrete"], front_c)
    box("window_shutter", WINDOW_X - WINDOW_W / 2, WINDOW_X + WINDOW_W / 2, yf - 0.03, yf, WINDOW_Z0, WINDOW_Z1,
        M["steel"], front_c)
    for z in (WINDOW_Z0 + 0.15, WINDOW_Z1 - 0.15):
        box(f"shutter_bar{z:.2f}", WINDOW_X - WINDOW_W / 2 - 0.04, WINDOW_X + WINDOW_W / 2 + 0.04, yf - 0.05,
            yf - 0.03, z - 0.025, z + 0.025, M["steel"], front_c)

    # ---- Meter box on the side wall, its conduit along under the eaves to the lamp. ----
    xr = HALF_L
    box("meter_box", xr, xr + 0.14, -0.9, -0.5, 1.4, 1.9, M["meter"], front_c)
    pipe("lamp_conduit", [(xr + 0.07, -0.7, 1.9), (xr + 0.07, -0.7, 2.62), (xr + 0.03, -HALF_D - 0.03, 2.62),
                          (DOOR_X + 0.06, -HALF_D - 0.03, 2.62), (DOOR_X + 0.06, -HALF_D - 0.03, LAMP_Z + 0.12)],
         0.012, M["galv"], front_c, resolution=1)

    bulkhead(M, lamp_c)
    mast(M, mast_c)

    colliders(M, col_c)
    for ob in col_c.objects:
        ob.display_type = "WIRE"
        ob.hide_render = True


def main():
    build()
    blend = os.path.join(HERE, "pilot-shack.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
    out = os.path.join(HERE, "..", "Sources", "IslandCore", "Models", "pilot-shack.glb")
    export.export(os.path.normpath(out))
    deps = bpy.context.evaluated_depsgraph_get()
    tris = 0
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.name.startswith("COL_"):
            m = o.evaluated_get(deps).data
            m.calc_loop_triangles()
            tris += len(m.loop_triangles)
    print(f"triangles: {tris}")


if __name__ == "__main__":
    main()
