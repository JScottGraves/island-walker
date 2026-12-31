"""Builds the airfield's barracks from the barracks kit (models/barracks_kit.py: parts generated
on the DGX Spark and fitted to a 3 m grid), saves it as models/barracks.blend and exports it.

    blender -b --factory-startup --python models/barracks.py

A wartime block barracks beside the control tower, long abandoned: 12 by 6 m over its piers
(four bays by two), whitewashed block walls between square piers under a concrete ring beam,
a corrugated iron gable roof at 25° with block gables. Inside, under the open roof: the
dormitory (three bays: bunks, footlockers, lockers along the west wall, a stove) and through a
partition the NCO's room (one bay: a bunk, a desk under the window, a cabinet, a locker).
Doors: the front door in the second bay, a back door in the west end, and the NCO's door in
the partition, all hung on their hinges (the walker pushes them); windows in every other bay,
their glass gone. One bulb still works over the dormitory's aisle.

Every wall, pier, gable and roof bay is a kit part placed on the grid by its plan
(models/kit_building.py, which also builds the slab, the steps, the ring beam and the ridge cap
in the engine's surfaces, kit.py). Colliders:
FLOOR_ (the slab, the steps), WALL_ (each wall line, gaps at its doorways), COL_ (furniture).
Rooms: ROOM_dorm and ROOM_nco, stepped under the roof's slopes; a PORTAL_ in every doorway and
window.

Frame (docs/models.md): metres, +Z up, origin at the slab's centre on the ground, +X along the
building (west to east), the front (its door) towards -Y.
"""

import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import export  # noqa: E402
import kit as K  # noqa: E402
import kit_building as B  # noqa: E402
from avgas_tank import box, reset  # noqa: E402
from barracks_kit import WALL_T  # noqa: E402

# ---- The plan (m) ----
PLAN = B.Plan(
    bays=4,
    lines={"front": ["wallwin", "walldoor", "wallwin", "wallwin"],      # west to east
           "back": ["wallwin", "wallwin", "wallwin", "wallwin"],
           "west": ["walldoor", "wall"],                                  # front to back
           "east": ["wallwin", "wall"]},
    partitions=[(3, ["walldoor", "wall"])],                               # the NCO's room is the east bay
    rooms=["dorm", "nco"],
    # Hung on the frame's + jamb, the leaf reaching to it on the other side.
    doors={("front", 1): ("front", (-90, 90), -20.0, 1),
           ("west", 0): ("west", (-90, 90), 0.0, 1),
           ("partition0", 0): ("nco", (-90, 90), 35.0, 1)},
)
HX, HY = PLAN.hx, B.HY            # 6.0, 3.0: the walls' centre lines
FLOOR = PLAN.floor                # 0.3: the slab's top above the ground
EAVES = PLAN.eaves
PARTITION = PLAN.partition_xs()[0]


def furniture(kit, coll, lib, tower):
    """Bunks heads to the long walls with a footlocker at each foot (an aisle 1 m wide down the
    middle), lockers along the west wall, the stove; in the NCO's room a bunk, the tower's desk
    under the window, a cabinet and a locker. COL_ boxes round each."""
    f = FLOOR
    y_in = HY - WALL_T / 2
    P = lambda *a, **k: K.place(kit, coll, lib, *a, **k)  # noqa: E731
    bunk_l = max(lib["bunk"]["size"][:2])
    turn = 90 if lib["bunk"]["size"][0] > lib["bunk"]["size"][1] else 0
    for x, side in ((-4.6, 1), (-2.9, 1), (0.0, 1), (-3.0, -1), (0.0, -1), (4.75, 1)):
        y = side * (y_in - 0.03 - bunk_l / 2)
        P("bunk", x, y, f, yaw=turn + (0 if side > 0 else 180) + (3 if x < 0 else -2))
        if x < 3:
            P("footlocker", x, side * (y_in - 0.03 - bunk_l - 0.27), f, yaw=180 if side > 0 else 0)
    for k, y in enumerate((0.45, 1.1, 1.75)):
        P("locker", -HX + WALL_T / 2 + 0.3, y, f, yaw=-90)
    P("stove", 1.7, 1.4, f, yaw=200)
    P("locker", PARTITION + WALL_T / 2 + 0.3, 2.3, f, yaw=-90)
    # Against the end wall in the room's south-east corner, facing the door: 5 cm off the
    # wall's inner face and 8 cm off the front wall's (the blocks are uneven), clear of the
    # door's swing and the way in.
    K.place(kit, coll, tower, "desk", HX - WALL_T / 2 - 0.77, -y_in + 0.83, f, yaw=-90)
    K.place(kit, coll, tower, "cabinet", HX - WALL_T / 2 - 0.36, 0.3, f, yaw=90)


def lamp(kit, coll, tower):
    """One pendant still working (the tower's, models/tower_props.py), hung from the ridge over
    the dormitory's aisle on a long drop: its bulb and a point light under it."""
    import bmesh
    from avgas_tank import obj_from_bmesh
    x, y = -1.5, 0.0
    bottom = FLOOR + 2.6
    K.place(kit, coll, tower, "lamp", x, y, bottom, collide=False)
    top = tower["lamp"]["size"][2] + bottom
    ridge = PLAN.ridge
    box("lamp_rod", x - 0.006, x + 0.006, y - 0.006, y + 0.006, top - 0.01, ridge, kit.M["galv"], coll)
    glass = K.material("lamp_bulb", (1.0, 0.85, 0.6), 0.1)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=0.037)
    bmesh.ops.translate(bm, vec=(x, y, bottom + 0.03), verts=bm.verts)
    obj_from_bmesh("lamp_bulb", bm, [glass], coll, smooth_angle=80)
    light = bpy.data.lights.new("LAMP_dorm", "POINT")
    light.color = (1.0, 0.8, 0.55)
    light.energy = 40
    ob = bpy.data.objects.new("LAMP_dorm", light)
    ob.location = (x, y, bottom - 0.04)
    coll.objects.link(ob)


def build():
    reset()
    kit = K.Kit("barracks")
    lib = B.kit_parts()
    tower = K.props(os.path.join(HERE, "tower-props.blend"))
    PLAN.build(kit, lib)
    furniture(kit, kit.coll("furniture"), lib, tower)
    lamp(kit, kit.coll("lamp"), tower)
    B.remove_libraries(lib, tower)
    kit.finish()


def main():
    build()
    blend = os.path.join(HERE, "barracks.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
    out = os.path.join(HERE, "..", "Sources", "IslandCore", "Models", "barracks.glb")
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
