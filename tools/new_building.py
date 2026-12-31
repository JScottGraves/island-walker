"""Starts a new building from the building kit: writes its Blender script, registers it
for the shared tests and snapshot views, and (with --build) builds and exports it.

    python3 tools/new_building.py NAME [--bays N] [--room ROOM] [--build]

NAME is the model's name (lower case, words joined by -, such as mess-hall): it writes
models/NAME.py (a kit Plan N bays long, 3 m each, two deep: a door in the front's middle bay,
windows round it, one room), adds NAME to Sources/IslandCore/KitBuildings.swift (so
KitBuildingTests, ZFightTests and RoomPlanTests check it and the app gives it NAME-front and
NAME-in snapshot views), and with --build runs Blender on it, writing models/NAME.blend and
Sources/IslandCore/Models/NAME.glb.

What's left to you: its walls, doors and rooms if they differ (the PLAN in models/NAME.py),
its furniture and props (`furniture` there), where it stands on the island (a placement in
Sources/IslandGen, like the barracks' in Airstrip.swift), and looking at it
(docs/models.md, "Making another kit building").
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTRY = os.path.join(ROOT, "Sources", "IslandCore", "KitBuildings.swift")
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
NAME = re.compile(r"^[a-z][a-z0-9]*(-[a-z0-9]+)*$")


def module_name(name):
    """The model name → its script's module name (mess-hall → mess_hall)."""
    if not NAME.match(name):
        sys.exit(f"expected a name like mess-hall (lower case, words joined by -), got {name!r}")
    return name.replace("-", "_")


def plan_lines(bays):
    """The wall lines: a door in the front's middle bay (the west of two middles), windows in
    the other front bays and all along the back, a window and a blank bay at each end."""
    door = (bays - 1) // 2
    return {"front": ["walldoor" if k == door else "wallwin" for k in range(bays)],
            "back": ["wallwin"] * bays,
            "west": ["wallwin", "wall"],
            "east": ["wallwin", "wall"]}


TEMPLATE = '''"""Builds the {title} from the building kit (models/barracks_kit.py: parts generated on the
DGX Spark and fitted to a 3 m grid), saves it as models/{name}.blend and exports it for the
engine.

    blender -b --factory-startup --python models/{module}.py

{bays} bays by two of the kit ({length:.0f} by 6 m between its walls' centre lines), a door in
the front, windows, one room ("{room}").

Frame (docs/models.md): metres, +Z up, origin on the ground at its centre, +X along its front,
the front at -Y. Colliders: FLOOR_ (the slab, the step), WALL_ (the walls, a gap at the
doorway), COL_ (furniture). ROOM_{room} stepped under the roof; a PORTAL_ in the doorway and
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
    bays={bays},
    lines={lines},
    rooms=["{room}"],
    # The front door: hung on its frame's + jamb, left a little ajar into the room.
    doors={{("front", {door}): ("{room}", (-90, 90), -20.0, 1)}},
)
FLOOR = PLAN.floor


def furniture(kit, coll, props):
    """Its furniture: K.place(kit, coll, props, NAME, x, y, FLOOR, yaw=...) for each piece (a
    COL_ box round each), 8 cm or more off the walls' inner faces (their centre lines less
    0.1 m). Generate new pieces on the Spark (tools/spark_gen.py) or reuse the kit's and the
    tower's (models/tower-props.blend)."""


def build():
    reset()
    kit = K.Kit("{name}")
    lib = B.kit_parts()
    PLAN.build(kit, lib)
    furniture(kit, kit.coll("furniture"), lib)
    B.remove_libraries(lib)
    kit.finish()


def main():
    build()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "{name}.blend"), compress=True)
    out = os.path.join(HERE, "..", "Sources", "IslandCore", "Models", "{name}.glb")
    export.export(os.path.normpath(out))
    deps = bpy.context.evaluated_depsgraph_get()
    tris = 0
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render:
            m = o.evaluated_get(deps).data
            m.calc_loop_triangles()
            tris += len(m.loop_triangles)
    print(f"triangles: {{tris}}")


if __name__ == "__main__":
    main()
'''


def script(name, bays, rooms):
    lines = plan_lines(bays)
    body = ",\n           ".join(f'"{k}": {v!r}'.replace("'", '"') for k, v in lines.items())
    return TEMPLATE.format(name=name, module=module_name(name), title=name.replace("-", " "), bays=bays,
                           length=3.0 * bays, room=rooms[0], lines="{" + body + "}", door=(bays - 1) // 2)


def add_to_registry(swift, name):
    """KitBuildings.swift's text with `name` added to its list (once)."""
    m = re.search(r"public static let names = \[(.*?)\]", swift)
    names = re.findall(r'"([^"]+)"', m.group(1))
    if name in names:
        return swift
    names.append(name)
    return swift[:m.start(1)] + ", ".join(f'"{n}"' for n in names) + swift[m.end(1):]


def main(argv):
    if not argv or argv[0].startswith("-"):
        sys.exit(__doc__)
    name, bays, room, build = argv[0], 2, None, "--build" in argv
    if "--bays" in argv:
        bays = int(argv[argv.index("--bays") + 1])
    if "--room" in argv:
        room = argv[argv.index("--room") + 1]
    module = module_name(name)
    path = os.path.join(ROOT, "models", f"{module}.py")
    if os.path.exists(path):
        sys.exit(f"{path} already exists")
    with open(path, "w") as f:
        f.write(script(name, bays, [room or module]))
    print(f"wrote {os.path.relpath(path, ROOT)}")
    with open(REGISTRY) as f:
        swift = f.read()
    with open(REGISTRY, "w") as f:
        f.write(add_to_registry(swift, name))
    print(f"added {name} to {os.path.relpath(REGISTRY, ROOT)}")
    if build:
        subprocess.run([BLENDER, "-b", "--factory-startup", "--python", path], check=True)
    print("next: its PLAN and furniture in the script, its place on the island (Sources/IslandGen),\n"
          "then scripts/test.sh and snapshots (docs/models.md, \"Making another kit building\")")


if __name__ == "__main__":
    main(sys.argv[1:])
