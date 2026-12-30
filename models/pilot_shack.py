"""Builds the airfield's pilot shack in Blender, saves it as models/pilot-shack.blend and
exports it for the engine.

    blender -b --factory-startup --python models/pilot_shack.py

The small hut beside the hangar where pilots filed their plans and the radio sat: a concrete
block hut about 4.2 by 3 m on a low slab, a lean-to roof of corrugated iron falling to the
back, a steel door at the front with a concrete step (hung on its hinges: the walker pushes it
open and goes in), a window shuttered with a rusting steel plate, an electric meter on the side wall, and a radio mast bracketed off the side wall carrying a
VHF ground-plane antenna well clear of the roof, its coax running down into the wall.

Over the door is the safety light: a caged vapour-tight "jelly jar" bulkhead with a plain
incandescent bulb behind its glass, on a dusk-to-dawn switch. Its spot light (LAMP_door)
is what the engine lights the step and the apron in front of the door from
(docs/models.md §lamps).

Inside, one bare room under the iron: a steel desk against the back wall with the radio set on
it, a chair, a filing cabinet in the corner. The walls are thin blocks up to the roof sheet (no
gap under it for the light), with a doorway in the front one (kit.door_frame, kit.door); a FLOOR_
inside gives it its indoor light, a ROOM_ and a PORTAL_ in the doorway its culling. The walls'
colliders stay COL_ (not WALL_), so the walker still climbs the roof from outside over them.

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
import kit as K  # noqa: E402
from avgas_tank import box, collection, cylinder, material, obj_from_bmesh, pipe, prism, reset  # noqa: E402

# ---- Sizes (m) ----
HALF_L, HALF_D = 2.1, 1.5     # the walls' outside: 4.2 m along, 3.0 m deep
WALL = 0.19                   # 190 mm concrete block
FLOOR = 0.12                  # the slab's top above the apron
FOOTING = -0.4
FRONT_H, BACK_H = 2.8, 2.45   # wall heights at the front and back: the roof falls to the back
ROOF_OVER_FRONT, ROOF_OVER_BACK, ROOF_OVER_SIDE = 0.35, 0.25, 0.2
CORRUGATION_PITCH, CORRUGATION_DEPTH = 0.15, 0.018
DOOR_X, DOOR_W, DOOR_H = 0.9, K.DOOR_W, K.DOOR_H   # the doorway: the kit's, for the walker
DOOR_OPEN = -25.0             # the door left ajar into the room (degrees, counter-clockwise from above)
J = 0.06                      # the door frame's bars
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


def wall_top(y):
    """Where the walls stop under the roof at a point `y` deep: half way into the sheet."""
    return roof_z(y) + 0.06


def walls(M, coll):
    """The four block walls, each a prism along x or y cut to the roof's fall: the front and
    back full length, the sides between them; the front one as piers either side of the doorway
    and a lintel over it."""
    iy = HALF_D - WALL
    d0, d1 = DOOR_X - DOOR_W / 2, DOOR_X + DOOR_W / 2

    def along_x(name, y0, y1, x0, x1, z0=0.0):
        prism(name, [(y0, z0), (y1, z0), (y1, wall_top(y1)), (y0, wall_top(y0))], x0, x1, M["block"], coll)

    along_x("wall_front_left", -HALF_D, -iy, -HALF_L, d0)
    along_x("wall_front_right", -HALF_D, -iy, d1, HALF_L)
    along_x("wall_front_lintel", -HALF_D, -iy, d0, d1, FLOOR + DOOR_H)
    along_x("wall_back", iy, HALF_D, -HALF_L, HALF_L)
    side = [(-iy, 0.0), (iy, 0.0), (iy, wall_top(iy)), (-iy, wall_top(-iy))]
    prism("wall_left", side, -HALF_L, -HALF_L + WALL, M["block"], coll)
    prism("wall_right", side, HALF_L - WALL, HALF_L, M["block"], coll)


class _Parts:
    """What the kit's pieces want of a kit: its materials."""
    def __init__(self, M):
        self.M = {"steel": M["steel"], "door": M["door"]}
        self._count = {}

    def unique(self, prefix):
        n = self._count.get(prefix, 0)
        self._count[prefix] = n + 1
        return f"{prefix}{n}"


def door(M, coll):
    """The steel door on its hinges in the doorway (kit.door): hung on the jamb away from the
    window, swinging either way, left ajar into the room; a steel frame lining the opening."""
    parts = _Parts(M)
    at = -HALF_D + WALL / 2
    d0, d1 = DOOR_X - DOOR_W / 2, DOOR_X + DOOR_W / 2
    K.door_frame(parts, coll, "x", at, d0, d1, FLOOR - 0.02, FLOOR + DOOR_H, WALL)
    K.door(parts, coll, "front", "x", at, d1 - J - 0.03, d0 + J + 0.01, FLOOR, swing=(-90, 90), opened=DOOR_OPEN,
           mat=M["door"])


def furniture(M, coll, col_c):
    """What the pilots left: a steel desk against the back wall with the radio set on it, a
    chair pulled out from it, a filing cabinet in the back corner by the mast's side. Clear of
    the door's swing; COL_ boxes round the desk and the cabinet (the desk's grows to the radio)."""
    iy = HALF_D - WALL
    f = FLOOR
    # The desk: a top on four legs and a pedestal of drawers under its right end.
    x0, x1, y0, y1, top = 0.0, 1.3, iy - 0.66, iy - 0.02, f + 0.74
    box("desk_top", x0, x1, y0, y1, top - 0.03, top, M["meter"], coll)
    for lx in (x0 + 0.03, x1 - 0.07):
        for ly in (y0 + 0.03, y1 - 0.07):
            if lx > x1 - 0.5:
                continue
            box(f"desk_leg{lx:.2f}{ly:.2f}", lx, lx + 0.04, ly, ly + 0.04, f, top - 0.03, M["meter"], coll)
    box("desk_pedestal", x1 - 0.42, x1 - 0.02, y0 + 0.02, y1 - 0.02, f, top - 0.03, M["meter"], coll)
    for k in range(3):
        z = f + 0.06 + k * 0.21
        box(f"desk_drawer{k}", x1 - 0.4, x1 - 0.04, y0 + 0.01, y0 + 0.02, z, z + 0.18, M["meter"], coll)
    box("COL_desk", x0, x1, y0, y1, f, top, M["concrete"], col_c)
    # The radio set on it: a grey cabinet, its dial and a handset.
    rx0, rx1, ry0, ry1 = 0.15, 0.65, y1 - 0.36, y1 - 0.06
    box("radio_case", rx0, rx1, ry0, ry1, top, top + 0.26, M["meter"], coll)
    box("radio_panel", rx0 + 0.03, rx1 - 0.03, ry0 - 0.01, ry0, top + 0.03, top + 0.23, M["fixture"], coll)
    cylinder("radio_dial", (0.3, ry0 - 0.02, top + 0.15), "y", 0.035, 0.015, M["galv"], coll, segments=12)
    box("radio_handset", 0.75, 0.95, ry0 + 0.05, ry0 + 0.11, top, top + 0.05, M["rubber"], coll)
    # The chair, pulled out, turned a little.
    cx, cy, s = 0.12, iy - 0.98, 0.21
    box("chair_seat", cx - s, cx + s, cy - s, cy + s, f + 0.43, f + 0.46, M["trim"], coll)
    for dx in (-s + 0.02, s - 0.05):
        for dy in (-s + 0.02, s - 0.05):
            box(f"chair_leg{dx:.2f}{dy:.2f}", cx + dx, cx + dx + 0.03, cy + dy, cy + dy + 0.03, f, f + 0.43, M["trim"], coll)
    box("chair_back", cx - s, cx + s, cy + s - 0.03, cy + s, f + 0.46, f + 0.86, M["trim"], coll)
    box("COL_chair", cx - s, cx + s, cy - s, cy + s, f, f + 0.86, M["concrete"], col_c)
    # The filing cabinet in the back corner on the mast's side, its drawers a centimetre proud.
    fx0, fx1, fy0, fy1 = -(HALF_L - WALL) + 0.02, -(HALF_L - WALL) + 0.49, iy - 0.62, iy - 0.02
    box("cabinet", fx0, fx1, fy0, fy1, f, f + 1.32, M["meter"], coll)
    for k in range(4):
        z = f + 0.04 + k * 0.32
        box(f"cabinet_drawer{k}", fx0 + 0.02, fx1 - 0.02, fy0 - 0.01, fy0, z, z + 0.28, M["meter"], coll)
        box(f"cabinet_pull{k}", (fx0 + fx1) / 2 - 0.06, (fx0 + fx1) / 2 + 0.06, fy0 - 0.03, fy0 - 0.01, z + 0.2,
            z + 0.23, M["galv"], coll)
    box("COL_cabinet", fx0, fx1, fy0 - 0.03, fy1, f, f + 1.32, M["concrete"], col_c)


def rooms(M, coll):
    """The room (ROOM_shack: three boxes stepping down under the roof's fall, reaching 5 cm into
    the walls, floor and iron) and the doorway into it (PORTAL_door, through the front wall)."""
    ix, iy, into = HALF_L - WALL, HALF_D - WALL, 0.05
    strips = [-iy, -iy / 3, iy / 3, iy]
    for k, (ya, yb) in enumerate(zip(strips, strips[1:])):
        under = roof_z(yb) + 0.06 - 0.006           # the sheet's underside at the strip's low edge
        box("ROOM_shack" + (f".{k:03d}" if k else ""), -ix - into, ix + into, ya - (into if k == 0 else 0),
            yb + (into if k == 2 else 0), FLOOR - into, under + into, M["concrete"], coll)
    d0, d1 = DOOR_X - DOOR_W / 2, DOOR_X + DOOR_W / 2
    box("PORTAL_door", d0, d1, -HALF_D, -iy, FLOOR, FLOOR + DOOR_H, M["concrete"], coll)


def colliders(M, coll):
    """COL_ boxes: each wall (up to the roof's low back edge; the front one either side of the
    doorway), and the roof over them in ROOF_STRIPS strips front to back, eaves and all, each
    from under its low edge to the iron's top at its high edge: the walker walks in under the
    eaves to the wall, climbs the roof over them (grabbing the eaves, its feet on the wall) and
    walks on it a strip at a time, 0.1 m steps down its fall. (The engine raises a collider to
    the drawn parts in its footprint, but not to parts inside another collider: the walls'
    boxes stay under the roof's.) Inside, a FLOOR_ over the slab between the walls."""
    d0, d1 = DOOR_X - DOOR_W / 2, DOOR_X + DOOR_W / 2
    ix, iy = HALF_L - WALL, HALF_D - WALL
    for name, x0, x1, y0, y1 in (("front_left", -HALF_L, d0, -HALF_D, -iy), ("front_right", d1, HALF_L, -HALF_D, -iy),
                                 ("back", -HALF_L, HALF_L, iy, HALF_D), ("left", -HALF_L, -ix, -iy, iy),
                                 ("right", ix, HALF_L, -iy, iy)):
        box(f"COL_wall_{name}", x0, x1, y0, y1, 0.0, BACK_H, M["concrete"], coll)
    box("FLOOR_inside", -ix, ix, -iy, iy, FLOOR - 0.3, FLOOR, M["concrete"], coll)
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

    # ---- Block walls: cut to the roof's fall, their tops half way into the sheet (no gap under
    # it), the front one round the doorway. ----
    walls(M, walls_c)
    # A timber fascia along the front under the roof's edge, in old cream paint.
    # (A centimetre in from the roof's edges: flush with them, their faces flickered.)
    box("fascia", -HALF_L - ROOF_OVER_SIDE + 0.01, HALF_L + ROOF_OVER_SIDE - 0.01, -HALF_D - ROOF_OVER_FRONT + 0.01,
        -HALF_D - ROOF_OVER_FRONT + 0.035, roof_z(-HALF_D - ROOF_OVER_FRONT) - 0.1,
        roof_z(-HALF_D - ROOF_OVER_FRONT) + 0.06, M["trim"], roof_c)
    corrugated_roof(M, roof_c)
    # Purlins showing under the overhang.
    for y in (-HALF_D - 0.2, 0.0, HALF_D + 0.12):
        z = roof_z(y)
        box(f"purlin{y:+.2f}", -HALF_L - ROOF_OVER_SIDE + 0.05, HALF_L + ROOF_OVER_SIDE - 0.05, y - 0.035, y + 0.035,
            z - 0.05, z + 0.06, M["steel"], roof_c)

    # ---- Door, its frame and the shuttered window on the front wall. ----
    yf = -HALF_D
    door(M, front_c)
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
    furniture(M, collection("furniture"), col_c)
    rooms(M, collection("rooms"))

    colliders(M, col_c)
    for ob in [*col_c.objects, *bpy.data.collections["rooms"].objects]:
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
