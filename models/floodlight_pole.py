"""Builds the airfield's apron floodlight in Blender, saves it as models/floodlight-pole.blend
and exports it for the engine.

    blender -b --factory-startup --python models/floodlight_pole.py

A solar floodlight pole of the kind small airfields put up to light an apron: a tapered
galvanised pole about 9.6 m tall on a concrete footing, a battery and controller box strapped
to it low down, a crossarm near the top carrying two sodium floodlights on yokes, aimed down
at the apron and splayed apart, and a small solar panel on a post at the very top.

The panel sits under a SUN_ node, so the engine turns it to face the equator (south)
whichever way the pole stands; the floodlights' spot lights (LAMP_left and LAMP_right) are
what the engine lights the apron from (docs/models.md §lamps).

Frame (docs/models.md): metres, +Z up, origin on the floor at the pole's centre, the lamps
facing the front (-Y), which is turned to look across the apron.
"""

import math
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import export  # noqa: E402
from avgas_tank import box, collection, cylinder, material, pipe, reset  # noqa: E402

# ---- Sizes (m) ----
FOOT_HALF = 0.45          # 0.9 m square concrete footing
FOOT_TOP = 0.25           # standing that far proud of the apron
FOOTING = -0.6
POLE_BASE_R = 0.085
POLE_TOP_R = 0.055
POLE_TOP = 9.6
ARM_Z = 8.75
ARM_HALF = 0.8
HEAD_X = 0.6              # the floodlights either side of the pole
HEAD_DROP = 0.38          # their pivots this far below the arm
HEAD_YAW = 32.0           # each splayed this far out from the front (degrees)
HEAD_TILT = 20.0          # and tipped this far down (degrees)
HEAD_W, HEAD_D, HEAD_H = 0.5, 0.18, 0.42
PANEL_W, PANEL_L = 1.0, 0.68   # about a 100 W module
PANEL_TILT = 22.0         # about the island's latitude


def mats():
    return {
        "concrete": material("concrete", (0.45, 0.44, 0.41), 0.9),
        "galv": material("galvanised", (0.55, 0.56, 0.56), 0.4, 1.0),
        "steel": material("steel", (0.25, 0.12, 0.06), 0.8, 0.6),
        "housing": material("paint_charcoal", (0.10, 0.105, 0.11), 0.5),
        "box": material("paint_grey", (0.55, 0.56, 0.53), 0.5),
        "glass": material("lamp_glass", (0.9, 0.75, 0.5), 0.05),
        "solar": material("solar", (0.03, 0.05, 0.12), 0.1),
        "rubber": material("rubber", (0.03, 0.03, 0.03), 0.9),
    }


def empty(name, location, rotation_deg=(0, 0, 0), parent=None):
    e = bpy.data.objects.new(name, None)
    e.empty_display_type = "ARROWS"
    e.empty_display_size = 0.3
    e.location = location
    e.rotation_euler = tuple(math.radians(a) for a in rotation_deg)
    e.parent = parent
    bpy.context.scene.collection.objects.link(e)
    return e


def parented(ob, parent):
    ob.parent = parent
    return ob


def floodlight(side, M, coll):
    """One floodlight on its yoke under the arm: `side` -1 (left, -X) or +1 (right)."""
    name = "left" if side < 0 else "right"
    x = side * HEAD_X
    # The yoke turns about the vertical with the head's splay; the head tips in it.
    yoke = empty(f"YOKE_{name}", (x, 0, ARM_Z - HEAD_DROP), (0, 0, side * HEAD_YAW))
    half = HEAD_W / 2 + 0.04
    parented(box(f"yoke_stem_{name}", -0.02, 0.02, -0.02, 0.02, 0.0, HEAD_DROP, M["galv"], coll), yoke)
    parented(box(f"yoke_bar_{name}", -half, half, -0.02, 0.02, HEAD_H / 2 + 0.06, HEAD_H / 2 + 0.1, M["galv"], coll),
             yoke)
    for s in (-1, 1):
        parented(box(f"yoke_arm_{name}{s:+d}", s * half - 0.015, s * half + 0.015, -0.025, 0.025, -0.02,
                     HEAD_H / 2 + 0.1, M["galv"], coll), yoke)
        parented(cylinder(f"yoke_pin_{name}{s:+d}", (s * (HEAD_W / 2) - (0.0 if s > 0 else 0.04), 0, 0), "x", 0.03,
                          0.04, M["galv"], coll, segments=10), yoke)

    head = empty(f"HEAD_{name}", (0, 0, 0), (HEAD_TILT, 0, 0), parent=yoke)
    w, d, h = HEAD_W / 2, HEAD_D / 2, HEAD_H / 2
    # The cast housing, a visor over the glass, cooling fins down its back.
    parented(box(f"housing_{name}", -w, w, -d, d, -h, h, M["housing"], coll), head)
    parented(box(f"visor_{name}", -w, w, -d - 0.08, -d, h - 0.015, h + 0.01, M["housing"], coll), head)
    for k in range(5):
        fx = -w + 0.07 + k * (2 * w - 0.14) / 4
        parented(box(f"fin_{name}{k}", fx - 0.006, fx + 0.006, d, d + 0.05, -h + 0.04, h - 0.04, M["housing"], coll),
                 head)
    # Gear tray box behind, and the gland the cable goes in by.
    parented(box(f"gear_{name}", -0.12, 0.12, d + 0.05, d + 0.12, -0.1, 0.1, M["housing"], coll), head)
    # The glass, just proud of the bezel.
    parented(box(f"glass_{name}", -w + 0.03, w - 0.03, -d - 0.006, -d + 0.002, -h + 0.03, h - 0.03, M["glass"], coll),
             head)
    # The lamp's light, 4 cm in front of the glass so rays to it clear the housing.
    light = bpy.data.lights.new(f"LAMP_{name}", "SPOT")
    light.spot_size = math.radians(110)
    light.spot_blend = 0.5
    light.color = (1.0, 0.55, 0.15)
    light.energy = 400
    ob = bpy.data.objects.new(f"LAMP_{name}", light)
    ob.location = (0, -d - 0.04, 0)
    ob.rotation_euler = (math.radians(-90), 0, 0)   # its -Z (the beam) along the head's front, -Y
    ob.parent = head
    coll.objects.link(ob)


def solar_panel(M, coll):
    """The panel on a short post at the top, under SUN_panel (turned to face the equator)."""
    sun = empty("SUN_panel", (0, 0, POLE_TOP))
    parented(cylinder("panel_post", (0, 0, -0.05), "z", 0.035, 0.3, M["galv"], coll, segments=12), sun)
    parented(box("panel_clamp", -0.06, 0.06, -0.06, 0.06, 0.2, 0.3, M["galv"], coll), sun)
    tilt = empty("panel_tilt", (0, 0, 0.42), (PANEL_TILT, 0, 0), parent=sun)
    w, l = PANEL_W / 2, PANEL_L / 2
    # Rails under it, the aluminium frame, the cells under glass inside the frame.
    for x in (-0.3, 0.3):
        parented(box(f"panel_rail{x:+.1f}", x - 0.02, x + 0.02, -l + 0.05, l - 0.05, -0.08, -0.02, M["galv"], coll),
                 tilt)
    parented(box("panel_bracket", -0.32, 0.32, -0.03, 0.03, -0.12, -0.08, M["galv"], coll), tilt)
    parented(box("panel_back", -w + 0.02, w - 0.02, -l + 0.02, l - 0.02, -0.02, 0.0, M["box"], coll), tilt)
    t = 0.035
    for name, x0, x1, y0, y1 in (("front", -w, w, -l, -l + t), ("back", -w, w, l - t, l),
                                 ("left", -w, -w + t, -l + t, l - t), ("right", w - t, w, -l + t, l - t)):
        parented(box(f"panel_frame_{name}", x0, x1, y0, y1, -0.02, 0.02, M["galv"], coll), tilt)
    parented(box("panel_cells", -w + t, w - t, -l + t, l - t, 0.0, 0.012, M["solar"], coll), tilt)
    # Its lead, looping down to the pole top.
    parented(pipe("panel_lead", [(0.35, l - 0.1, -0.05), (0.35, l - 0.05, -0.25), (0.06, 0.06, -0.35)], 0.008,
                  M["rubber"], coll), tilt)


def build():
    reset()
    M = mats()
    base_c = collection("base")
    pole_c = collection("pole")
    lamps_c = collection("floodlights")
    panel_c = collection("solar panel")
    col_c = collection("colliders")

    # ---- Footing, base plate and anchor bolts. ----
    box("footing", -FOOT_HALF, FOOT_HALF, -FOOT_HALF, FOOT_HALF, FOOTING, FOOT_TOP, M["concrete"], base_c)
    box("base_plate", -0.21, 0.21, -0.21, 0.21, FOOT_TOP, FOOT_TOP + 0.025, M["galv"], base_c)
    for x in (-0.16, 0.16):
        for y in (-0.16, 0.16):
            cylinder(f"anchor{x:+.2f}{y:+.2f}", (x, y, FOOT_TOP + 0.025), "z", 0.026, 0.045, M["galv"], base_c,
                     segments=6)
            cylinder(f"anchor_stud{x:+.2f}{y:+.2f}", (x, y, FOOT_TOP + 0.07), "z", 0.012, 0.04, M["galv"], base_c,
                     segments=6)

    # ---- The pole, tapering, with a cap; a hand-hole cover low on its back. ----
    cylinder("pole", (0, 0, FOOT_TOP + 0.025), "z", POLE_BASE_R, POLE_TOP - FOOT_TOP - 0.025, M["galv"], pole_c,
             segments=16, radius2=POLE_TOP_R)
    cylinder("pole_cap", (0, 0, POLE_TOP - 0.02), "z", POLE_TOP_R + 0.01, 0.05, M["galv"], pole_c, segments=16)
    box("hand_hole", -0.05, 0.05, 0.075, 0.092, 0.65, 0.95, M["galv"], pole_c)

    # ---- Battery and controller box strapped to the back, its conduit up to the arm. ----
    by0 = 0.1
    box("battery_box", -0.21, 0.21, by0, by0 + 0.26, 2.5, 3.05, M["box"], pole_c)
    box("battery_lid", -0.225, 0.225, by0 - 0.01, by0 + 0.275, 3.05, 3.09, M["box"], pole_c)
    for z in (2.62, 2.93):
        box(f"strap{z:.2f}", -0.1, 0.1, 0.06, by0, z - 0.02, z + 0.02, M["galv"], pole_c)
    pipe("conduit", [(0.12, by0 + 0.1, 3.09), (0.12, by0 + 0.1, 3.3), (0.0, 0.085, 3.6), (0.0, 0.07, ARM_Z - 0.05)],
         0.014, M["galv"], pole_c)

    # ---- Crossarm and its clamp. ----
    cylinder("arm", (-ARM_HALF, -0.0, ARM_Z), "x", 0.035, 2 * ARM_HALF, M["galv"], pole_c, segments=12)
    box("arm_clamp", -0.09, 0.09, -0.09, 0.09, ARM_Z - 0.1, ARM_Z + 0.1, M["galv"], pole_c)
    for x in (-ARM_HALF, ARM_HALF):
        cylinder(f"arm_cap{x:+.1f}", (x - (0.01 if x > 0 else 0.0), 0, ARM_Z), "x", 0.04, 0.01, M["galv"], pole_c,
                 segments=12)

    floodlight(-1, M, lamps_c)
    floodlight(1, M, lamps_c)
    solar_panel(M, panel_c)

    # ---- Collider: the footing. ----
    box("COL_footing", -FOOT_HALF, FOOT_HALF, -FOOT_HALF, FOOT_HALF, 0.0, 1.0, M["concrete"], col_c)
    for ob in col_c.objects:
        ob.display_type = "WIRE"
        ob.hide_render = True


def main():
    build()
    blend = os.path.join(HERE, "floodlight-pole.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
    out = os.path.join(HERE, "..", "Sources", "IslandCore", "Models", "floodlight-pole.glb")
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
