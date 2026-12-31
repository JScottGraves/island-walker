"""Builds the research hut from the building kit (models/barracks_kit.py: parts generated on the
DGX Spark and fitted to a 3 m grid), saves it as models/research-hut.blend and exports it for the
engine.

    blender -b --factory-startup --python models/research_hut.py

A field station's hut out in the wet forest (placed by Sources/IslandGen/Structures/
ResearchHut.swift: a levelled yard in a clearing, the door looking down the slope). 2 bays by
two of the kit (6 by 6 m between its walls' centre lines), a door in the front's west bay,
windows, one room ("lab"): the lab bench (a microscope and specimen jars on it) under the back
windows, a shelf of specimen jars and field books against the west wall, a camp cot along the
east wall with a footlocker at its foot, and one pendant bulb (LAMP_lab) over the middle. The
bench, shelf and cot were generated on the Spark (kit sheet "lab"); the footlocker is the
barracks', the lamp the control tower's.

Frame (docs/models.md): metres, +Z up, origin on the ground at its centre, +X along its front,
the front at -Y. Colliders: FLOOR_ (the slab, the step), WALL_ (the walls, a gap at the
doorway), COL_ (furniture). ROOM_lab stepped under the roof; a PORTAL_ in the doorway and
each window.
"""

import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import export  # noqa: E402
import kit as K  # noqa: E402
import kit_building as B  # noqa: E402
from avgas_tank import reset  # noqa: E402

PLAN = B.Plan(
    bays=2,
    lines={"front": ["walldoor", "wallwin"],
           "back": ["wallwin", "wallwin"],
           "west": ["wallwin", "wall"],
           "east": ["wallwin", "wall"]},
    rooms=["lab"],
    # The front door: hung on its frame's + jamb, left a little ajar into the room.
    doors={("front", 0): ("lab", (-90, 90), -20.0, 1)},
)
FLOOR = PLAN.floor


IN = B.HY - 0.1 - 0.08              # 8 cm off the walls' inner faces (2.82 from the middle)


def furniture(kit, coll, lib):
    """The bench against the back wall, its front (-Y) to the room; the shelf against the west
    wall's blank back bay, facing east; the cot along the east wall's blank bay, its head to the
    back, the footlocker at its foot (clear of the door's swing in the front's west bay)."""
    P = lambda *a, **k: K.place(kit, coll, lib, *a, **k)  # noqa: E731
    f = FLOOR - 0.003                  # (3 mm in: the slab's generated top is uneven)

    by = lib["labbench"]["size"][1]
    P("labbench", 1.2, IN - by / 2, f)
    sy = lib["specimenshelf"]["size"][1]
    P("specimenshelf", -IN + sy / 2, 1.45, f, yaw=90)
    # The cot: its long side along Y (turned 90 if it came out long in X), against the east wall.
    cx, cy = lib["cot"]["size"][:2]
    turn = 90 if cx > cy else 0
    length, width = max(cx, cy), min(cx, cy)
    head = IN
    P("cot", IN - width / 2, head - length / 2, f, yaw=turn)
    fx, fy = lib["footlocker"]["size"][:2]
    P("footlocker", IN - fy / 2, head - length - 0.1 - fx / 2, f, yaw=-90)


def build():
    reset()
    kit = K.Kit("research-hut")
    lib = B.kit_parts()
    PLAN.build(kit, lib)
    furniture(kit, kit.coll("furniture"), lib)
    tower = K.props(os.path.join(HERE, "tower-props.blend"))
    B.pendant(kit, kit.coll("lamp"), PLAN, tower, "lab", 0.0, 0.3)
    B.remove_libraries(lib, tower)
    kit.finish()


def main():
    build()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "research-hut.blend"), compress=True)
    out = os.path.join(HERE, "..", "Sources", "IslandCore", "Models", "research-hut.glb")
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
