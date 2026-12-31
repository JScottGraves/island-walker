"""Builds the airfield's pilot shack from the building kit (models/barracks_kit.py: parts
generated on the DGX Spark and fitted to a 3 m grid), saves it as models/pilot-shack.blend and
exports it for the engine.

    blender -b --factory-startup --python models/pilot_shack.py

The small hut beside the hangar where pilots filed their plans and the radio sat: one bay by
two of the kit (6.3 by 3.3 m over its piers), block walls between square piers under a
concrete ring beam, a corrugated iron gable roof at 25°, its gable end to the runway with the
steel door (hung on its hinges: the walker pushes it open and goes in) and a window, their
glass gone, a step up to the door, a window in each side and the back. An electric meter on
the side wall, and a radio mast bracketed off the other side wall carrying a VHF ground-plane
antenna well clear of the roof, its coax running down into the wall.

Over the door is the safety light: a caged vapour-tight "jelly jar" bulkhead with a plain
incandescent bulb behind its glass, on a dusk-to-dawn switch. Its spot light (LAMP_door)
is what the engine lights the step and the apron in front of the door from
(docs/models.md §lamps).

Inside, one bare room under the iron: the radio bench and a steel desk against the back wall,
a filing cabinet in the corner (the control tower's props, models/tower_props.py).

The shell is a kit plan (models/kit_building.py), built with its length along X and turned so
its west gable end is the front. Colliders: FLOOR_ (the slab, the step), WALL_ (the walls, a
gap at the doorway), COL_ (furniture). ROOM_shack stepped under the roof's slopes; a PORTAL_
in the doorway and each window.

Frame (docs/models.md): metres, +Z up, origin on the ground at the hut's centre, +X along its
front, the door at the front (-Y), which is turned to face the runway.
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
import kit_building as B  # noqa: E402
from avgas_tank import box, cylinder, obj_from_bmesh, pipe, reset  # noqa: E402
from barracks_kit import BAY, WALL_T  # noqa: E402

# ---- The plan, before it's turned (its west end becomes the front) ----
PLAN = B.Plan(
    bays=1,
    lines={"front": ["wallwin"],                  # the east side, once turned
           "back": ["wall"],                      # the west side (the mast's)
           "west": ["walldoor", "wallwin"],       # the front: the door east of the window
           "east": ["wall", "wallwin"]},          # the back: a window west of the desk
    rooms=["shack"],
    # Hung on the frame's jamb away from the window, left ajar into the room.
    doors={("west", 0): ("front", (-90, 90), -25.0, -1)},
    step_floors=False,                            # (the door lamp hangs over the step: outside)
)
TURN = 90.0
FLOOR = PLAN.floor

# ---- Once turned (m) ----
HALF_L, HALF_D = B.HY, PLAN.hx         # 3.0, 1.5: the walls' centre lines
IX, IY = HALF_L - WALL_T / 2, HALF_D - WALL_T / 2   # the walls' inner faces
DOOR_X = BAY / 2                      # the doorway's middle (the window's at -DOOR_X)
FACE = -HALF_D - 0.2                  # just out from the front wall's face, its lintel and the beam
LAMP_Z = 2.62                         # the bulkhead's base, over the door frame's head
LAMP_TILT = 35.0                      # its beam tipped this far out from straight down (degrees)
EAVES_OUT = 3.5                       # the roof's eaves past the side walls
MAST_X, MAST_Y, MAST_TOP = -EAVES_OUT - 0.2, 0.6, 7.2


def bulkhead(kit, coll):
    """The caged jelly-jar bulkhead over the door, and its spot light."""
    fixture = K.material("paint_charcoal", (0.10, 0.105, 0.11), 0.5)
    glass = K.material("lamp_glass", (1.0, 0.85, 0.6), 0.05)
    x, y_wall = DOOR_X, FACE
    # The cast back box on a wall plate, the glass jar hanging under it in a wire cage.
    box("lamp_plate", x - 0.08, x + 0.08, y_wall - 0.015, y_wall + 0.03, LAMP_Z - 0.04, LAMP_Z + 0.1, fixture, coll)
    box("lamp_body", x - 0.065, x + 0.065, y_wall - 0.17, y_wall - 0.015, LAMP_Z, LAMP_Z + 0.1, fixture, coll)
    jy = y_wall - 0.1
    cylinder("lamp_collar", (x, jy, LAMP_Z - 0.025), "z", 0.068, 0.025, fixture, coll, segments=12)
    cylinder("lamp_jar", (x, jy, LAMP_Z - 0.165), "z", 0.055, 0.14, glass, coll, segments=12)
    # The guard: four bars round the jar and a ring at its foot.
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        bx, by = x + 0.072 * math.cos(a), jy + 0.072 * math.sin(a)
        box(f"cage_bar{k}", bx - 0.005, bx + 0.005, by - 0.005, by + 0.005, LAMP_Z - 0.19, LAMP_Z - 0.02,
            kit.M["galv"], coll)
    ring = bmesh.new()
    bmesh.ops.create_cone(ring, cap_ends=False, segments=12, radius1=0.077, radius2=0.077, depth=0.012)
    bmesh.ops.translate(ring, verts=ring.verts, vec=(x, jy, LAMP_Z - 0.19))
    obj_from_bmesh("cage_ring", ring, [kit.M["galv"]], coll, smooth_angle=40)
    # The bulb's light, a few cm under the glass, tipped out from the wall over the step.
    light = bpy.data.lights.new("LAMP_door", "SPOT")
    light.spot_size = math.radians(150)
    light.spot_blend = 0.6
    light.color = (1.0, 0.78, 0.52)
    light.energy = 60
    ob = bpy.data.objects.new("LAMP_door", light)
    ob.location = (x, jy - 0.03, LAMP_Z - 0.21)
    ob.rotation_euler = (math.radians(-LAMP_TILT), 0, 0)   # its -Z (the beam) down and out to the front (-Y)
    coll.objects.link(ob)


def meter(kit, coll):
    """The meter box on the east side wall, its conduit up under the beam and along the front
    to the lamp."""
    xr = HALF_L + 0.08
    grey = kit.M["grey"]
    box("meter_box", xr, xr + 0.14, -1.25, -0.85, FLOOR + 1.1, FLOOR + 1.6, grey, coll)
    zc = LAMP_Z + 0.0
    pipe("lamp_conduit", [(xr + 0.07, -1.05, FLOOR + 1.6), (xr + 0.07, -1.05, zc), (xr + 0.07, FACE - 0.07, zc),
                          (DOOR_X + 0.03, FACE - 0.07, zc), (DOOR_X + 0.03, FACE - 0.07, LAMP_Z + 0.05)],
         0.012, kit.M["galv"], coll, resolution=1)


def mast(kit, coll):
    """The radio mast off the west side wall, clear of the eaves, and the VHF ground plane at
    its top."""
    galv, rubber = kit.M["galv"], kit.M["rubber"]
    x, y = MAST_X, MAST_Y
    cylinder("mast", (x, y, 0.9), "z", 0.024, MAST_TOP - 0.9, galv, coll, segments=10)
    cylinder("mast_cap", (x, y, MAST_TOP), "z", 0.03, 0.02, galv, coll, segments=10)
    for z in (1.2, 2.2):
        box(f"mast_bracket{z:.1f}", x - 0.035, -HALF_L - 0.08, y - 0.03, y + 0.03, z - 0.03, z + 0.03, galv, coll)
    # The antenna: a hub, its quarter-wave whip and four drooping radials.
    hub = MAST_TOP + 0.02
    cylinder("antenna_hub", (x, y, hub), "z", 0.03, 0.06, galv, coll, segments=10)
    cylinder("antenna_whip", (x, y, hub + 0.06), "z", 0.006, 0.56, galv, coll, segments=6)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        r, drop = 0.5 * math.cos(math.radians(40)), 0.5 * math.sin(math.radians(40))
        pipe(f"antenna_radial{k}", [(x, y, hub + 0.02), (x + r * math.cos(a), y + r * math.sin(a), hub + 0.02 - drop)],
             0.005, galv, coll, resolution=0)
    # The coax down the mast and in through the side wall below the lower bracket's height.
    pipe("coax", [(x, y + 0.04, hub - 0.05), (x, y + 0.04, 2.0), (-HALF_L - 0.12, y + 0.04, 1.9),
                  (-HALF_L + 0.02, y + 0.04, 1.9)], 0.009, rubber, coll, resolution=1)


def furniture(kit, coll, tower):
    """Against the back wall, 8 cm off its uneven inner face: the radio bench under the
    window, the steel desk, a filing cabinet in the corner (clear of the door's swing).
    COL_ boxes round each."""
    back = IY - 0.08

    def P(name, x, yaw=0.0):
        size = tower[name]["size"]
        K.place(kit, coll, tower, name, x, back - size[1] / 2, FLOOR, yaw=yaw)

    P("radio", -1.95)
    P("desk", 0.45)
    P("cabinet", IX - 0.05 - tower["cabinet"]["size"][0] / 2)


def build():
    reset()
    kit = K.Kit("pilot-shack")
    lib = B.kit_parts()
    PLAN.build(kit, lib)
    B.remove_libraries(lib)
    B.turn(TURN)
    tower = K.props(os.path.join(HERE, "tower-props.blend"))   # (after the turn: it would turn them too)
    bulkhead(kit, kit.coll("door lamp"))
    meter(kit, kit.coll("meter"))
    mast(kit, kit.coll("radio mast"))
    furniture(kit, kit.coll("furniture"), tower)
    B.remove_libraries(tower)
    kit.finish()


def main():
    build()
    blend = os.path.join(HERE, "pilot-shack.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
    out = os.path.join(HERE, "..", "Sources", "IslandCore", "Models", "pilot-shack.glb")
    export.export(os.path.normpath(out))
    deps = bpy.context.evaluated_depsgraph_get()
    tris = 0
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render:
            m = o.evaluated_get(deps).data
            m.calc_loop_triangles()
            tris += len(m.loop_triangles)
    print(f"triangles: {tris}")


if __name__ == "__main__":
    main()
