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

Every wall, pier, gable and roof bay is a kit part placed on the grid; the slab, the steps,
the ring beam and the ridge cap are built here in the engine's surfaces (kit.py). Colliders:
FLOOR_ (the slab, the steps), WALL_ (each wall line, gaps at its doorways), COL_ (furniture).
Rooms: ROOM_dorm and ROOM_nco, stepped under the roof's slopes; a PORTAL_ in every doorway and
window.

Frame (docs/models.md): metres, +Z up, origin at the slab's centre on the ground, +X along the
building (west to east), the front (its door) towards -Y.
"""

import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import export  # noqa: E402
import kit as K  # noqa: E402
from avgas_tank import box, prism, reset  # noqa: E402
from barracks_kit import BAY, DOORWAY, PIER, PITCH, RISE, SPAN, WALL_H, WALL_T, WINDOW  # noqa: E402

# ---- The plan (m) ----
BAYS_X, BAYS_Y = 4, 2
HX, HY = BAYS_X * BAY / 2, BAYS_Y * BAY / 2      # 6.0, 3.0: the walls' centre lines
FLOOR = 0.3                    # the slab's top above the ground
FOOTING = -0.4
SINK = 0.01                    # walls and piers stand this far down into the slab (no shared face)
BEAM_H = 0.3                   # the ring beam over the walls' tops
EAVES = FLOOR + WALL_H + 0.05  # the beam's top: the roof's underside at the walls' outer face
OUT = SPAN / 2                 # 3.15: the piers' outer face across the building
SLAB_OVER = 0.15               # the slab past the piers
PARTITION = HX - BAY           # 3.0: the NCO's room is the east bay

# Each wall line: (axis, at, start of its bays, [part per bay]) with the bays running towards
# + along the axis; a door's bay gets "walldoor".
FRONT = ["wallwin", "walldoor", "wallwin", "wallwin"]     # west to east
BACK = ["wallwin", "wallwin", "wallwin", "wallwin"]
WEST = ["walldoor", "wall"]                                # front to back
EAST = ["wallwin", "wall"]
SPLIT = ["walldoor", "wall"]                               # the partition


def kit_parts():
    lib = {}
    with bpy.data.libraries.load(os.path.join(HERE, "barracks-kit.blend")) as (src, dst):
        dst.objects = [n for n in src.objects if n.startswith("meshy_barracks-")]
    for ob in dst.objects:
        lib[ob.name.split("-", 1)[1]] = ob
    return lib


def put(kit, coll, lib_ob, m, name):
    """A copy of a kit part's mesh through the matrix `m` (the part's own frame kept)."""
    me = lib_ob.data.copy()
    me.transform(m)
    if m.determinant() < 0:
        me.flip_normals()
    ob = bpy.data.objects.new(kit.unique(f"{name}_"), me)
    ob["meshy"] = True
    coll.objects.link(ob)
    return ob


def wall_matrix(axis, at, centre, outward):
    """A panel's frame (x along it, front -Y) onto a wall line: along `axis` at `at`, its
    middle at `centre` along the line, its front looking `outward` (±1 across the line)."""
    if axis == "x":
        rot = Matrix.Identity(4) if outward < 0 else Matrix.Rotation(math.pi, 4, "Z")
        return Matrix.Translation((centre, at, FLOOR - SINK)) @ rot
    rot = Matrix.Rotation(math.pi / 2 if outward > 0 else -math.pi / 2, 4, "Z")
    return Matrix.Translation((at, centre, FLOOR - SINK)) @ rot


def walls(kit, coll, lib):
    """The panels on the four wall lines and the partition, a pier on every joint."""
    lines = [("x", -HY, -HX, FRONT, -1), ("x", HY, -HX, BACK, 1), ("y", -HX, -HY, WEST, -1),
             ("y", HX, -HY, EAST, 1), ("y", PARTITION, -HY, SPLIT, 1)]
    for axis, at, start, parts, outward in lines:
        for k, part in enumerate(parts):
            put(kit, coll, lib[part], wall_matrix(axis, at, start + (k + 0.5) * BAY, outward), f"{part}")
    for i in range(BAYS_X + 1):
        for j in range(BAYS_Y + 1):
            x, y = -HX + i * BAY, -HY + j * BAY
            if 0 < j < BAYS_Y and x != PARTITION and abs(x) != HX:
                continue                       # no pier out in a room
            # Each turned its own way, so the repeats don't line up.
            put(kit, coll, lib["pier"], Matrix.Translation((x, y, FLOOR - SINK)) @
                Matrix.Rotation(math.pi / 2 * ((i * 3 + j) % 4), 4, "Z"), "pier")


def gables(kit, coll, lib):
    """A gable on each end wall and over the partition, on the ring beam."""
    for x, outward in ((-HX, -1), (HX, 1), (PARTITION, 1)):
        m = Matrix.Translation((x, 0, EAVES)) @ Matrix.Rotation(math.pi / 2 if outward > 0 else -math.pi / 2, 4, "Z")
        put(kit, coll, lib["gable"], m, "gable")


def roof(kit, coll, lib):
    """A roof bay on each slope of each bay (the sheets' underside on the roof's plane, which
    runs from the piers' outer face at the eaves up to the ridge), the end bays stretched over
    the gables; a ridge cap over the joint."""
    p = math.radians(PITCH)
    L = lib["roof"]["size"][1]
    ridge = EAVES + RISE
    over = 0.3                                  # past the gables
    lap, rise = 0.04, 0.008                     # every other bay's sheets lapped over its neighbours'
    for side in (-1, 1):
        d = Vector((0, -side * math.cos(p), math.sin(p)))      # up the slope from this side's eaves
        n = Vector((0, -side * math.sin(p), math.cos(p)))
        for k in range(BAYS_X):
            x0, x1 = -HX + k * BAY, -HX + (k + 1) * BAY
            if k == 0:
                x0 -= over
            if k == BAYS_X - 1:
                x1 += over
            up = 0.0
            if k % 2:                           # (butted edge to edge, the seams let the sun through)
                x0, x1, up = x0 - lap, x1 + lap, rise
            xa = Vector((-side * 1.0, 0, 0))   # the part's x: keeps the frame right handed
            o = Vector(((x0 + x1) / 2, 0, ridge)) - d * (L / 2) + n * up
            m = Matrix((
                (xa.x * (x1 - x0) / BAY, d.x, n.x, o.x),
                (xa.y, d.y, n.y, o.y),
                (xa.z, d.z, n.z, o.z),
                (0, 0, 0, 1)))
            put(kit, coll, lib["roof"], m, "roof")
    # The ridge cap: a rusted sheet bent over the ridge, a centimetre over the corrugations'
    # tops, each half a plate down its slope (crossing the other at the top: no shared face).
    lift = lib["roof"]["top"] + 0.01 + rise
    w, t = 0.25, 0.012
    for side in (-1, 1):
        def at(a, b, side=side):
            return (side * (a * math.cos(p) + b * math.sin(p)), ridge - a * math.sin(p) + b * math.cos(p))
        prism(kit.unique("ridge_cap"), [at(-0.08, lift), at(w, lift), at(w, lift + t), at(-0.08, lift + t)],
              -HX - over - (0.01 if side > 0 else 0), HX + over + (0.01 if side > 0 else 0), kit.M["steel"], coll)
        # (one plate a centimetre longer: where they cross their ends aren't in one plane)


def slab_and_steps(kit, coll):
    """The concrete slab the walls stand on, its top FLOOR over the ground, and a step at each
    outside door."""
    x0, x1, y0, y1 = -HX - PIER / 2 - SLAB_OVER, HX + PIER / 2 + SLAB_OVER, -HY - PIER / 2 - SLAB_OVER, HY + PIER / 2 + SLAB_OVER
    box("slab", x0, x1, y0, y1, FOOTING, FLOOR, kit.M["concrete"], coll)
    kit.collider("FLOOR", x0, x1, y0, y1, FLOOR - 0.3, FLOOR)
    cx = -HX + 1.5 * BAY
    box("step_front", cx - 0.75, cx + 0.75, y0 - 0.4, y0 + 0.01, FOOTING, FLOOR / 2, kit.M["concrete"], coll)
    kit.collider("FLOOR", cx - 0.75, cx + 0.75, y0 - 0.4, y0, FOOTING, FLOOR / 2)
    cy = -HY + 0.5 * BAY
    box("step_west", x0 - 0.4, x0 + 0.01, cy - 0.75, cy + 0.75, FOOTING, FLOOR / 2, kit.M["concrete"], coll)
    kit.collider("FLOOR", x0 - 0.4, x0, cy - 0.75, cy + 0.75, FOOTING, FLOOR / 2)


def ring_beam(kit, coll):
    """The concrete ring beam over the walls and piers (it hides the panels' ragged tops),
    a little wider than the piers (their tops run up into it: no face shared): four sides, the
    long ones full length, and one over the partition."""
    z0, z1 = EAVES - BEAM_H, EAVES
    h = PIER / 2 + 0.012
    box(kit.unique("beam"), -HX - h, HX + h, -HY - h, -HY + h, z0, z1, kit.M["concrete"], coll)
    box(kit.unique("beam"), -HX - h, HX + h, HY - h, HY + h, z0, z1, kit.M["concrete"], coll)
    for x in (-HX, HX, PARTITION):
        # Between the long sides, a centimetre lower so no face is shared where they meet.
        box(kit.unique("beam"), x - h, x + h, -HY + h, HY - h, z0, z1 - 0.01, kit.M["concrete"], coll)


def colliders(kit):
    """WALL_ boxes along every wall line, as thick as the piers, from the floor to the beam's
    top, with a gap at each doorway (windows are walls: their sills are over the walker's hop)."""
    h = PIER / 2
    lines = [("x", -HY, -HX, FRONT), ("x", HY, -HX, BACK), ("y", -HX, -HY, WEST), ("y", HX, -HY, EAST),
             ("y", PARTITION, -HY, SPLIT)]
    for axis, at, start, parts in lines:
        a = start - h
        end = start + len(parts) * BAY + h
        for k, part in enumerate(parts):
            if part == "walldoor":
                c = start + (k + 0.5) * BAY
                # The kit's doorway, 3 cm past the frame's jambs: room for a leaf swung square.
                o0, o1 = c + DOORWAY[0], c + DOORWAY[1]
                K._wall_collider(kit, axis, at, h, a, o0, FLOOR, EAVES)
                a = o1
        K._wall_collider(kit, axis, at, h, a, end, FLOOR, EAVES)


def openings():
    """Every doorway and window: (axis, at, a0, a1, z0, z1, rooms either side)."""
    out = []
    lines = [("x", -HY, -HX, FRONT), ("x", HY, -HX, BACK), ("y", -HX, -HY, WEST), ("y", HX, -HY, EAST),
             ("y", PARTITION, -HY, SPLIT)]
    for axis, at, start, parts in lines:
        for k, part in enumerate(parts):
            if part == "wall":
                continue
            c = start + (k + 0.5) * BAY
            o = DOORWAY if part == "walldoor" else WINDOW
            out.append((axis, at, c + o[0], c + o[1], FLOOR + o[2], FLOOR + o[3], part))
    return out


def rooms(kit):
    """ROOM_dorm (the three west bays) and ROOM_nco (the east bay), each reaching into its
    walls; under the roof each is a stack of narrow strips along the slope, every strip's top
    at the sheets' underside over its inner (higher) edge, so the roof's whole underside and
    the gables' tops are in the room (the strips' outer edges poke a few centimetres into the
    sheets). A PORTAL_ through
    every opening."""
    inner = WALL_T / 2
    into = inner - 0.01           # deep into the walls: the kit's block faces are uneven
    p = math.tan(math.radians(PITCH))
    strips = 24
    for name, x0, x1 in (("dorm", -HX + inner, PARTITION - inner), ("nco", PARTITION + inner, HX - inner)):
        y_in = HY - inner
        # The walls' part up to the beam's underside first, as one box.
        kit.room(name, x0, x1, -y_in, y_in, FLOOR, EAVES - BEAM_H, into=into)
        for k in range(strips):
            ya, yb = -y_in + k * (2 * y_in) / strips, -y_in + (k + 1) * (2 * y_in) / strips
            inner_edge = min(abs(ya), abs(yb)) if ya * yb > 0 else 0.0
            under = EAVES + (OUT - inner_edge) * p
            kit._unseen(f"ROOM_{name}", x0 - into, x1 + into, ya, yb, EAVES - BEAM_H, under + 0.02)
    h = PIER / 2 - 0.03
    for axis, at, a0, a1, z0, z1, part in openings():
        if axis == "x":
            kit.portal(part, a0, a1, at - h, at + h, z0, z1)
        else:
            kit.portal(part, at - h, at + h, a0, a1, z0, z1)


# A steel frame lines each doorway: the generated wall's reveal is ragged and splays out to
# 1.3 m wide and 2.18 m high at its faces, so the frame reaches past that into the wall and the
# leaf fits inside it, half a centimetre clear.
FRAME_OUT, FRAME_HEAD_OUT, FRAME_BAR, FRAME_DEPTH = 0.66, 2.19, 0.09, 0.26
FRAME_IN, FRAME_HEAD_IN = FRAME_OUT - FRAME_BAR, FRAME_HEAD_OUT - FRAME_BAR    # 1.14 by 2.10 m inside
CLEAR = 0.005

# Doors on their hinges: (name, axis, wall line, the doorway's middle along it, swing, open).
# Hung on the frame's + jamb, the leaf reaching to it on the other side.
DOORS = [
    ("front", "x", -HY, -HX + 1.5 * BAY, (-90, 90), -20.0),
    ("west", "y", -HX, -HY + 0.5 * BAY, (-90, 90), 0.0),
    ("nco", "y", PARTITION, -HY + 0.5 * BAY, (-90, 90), 35.0),
]


def door_frame(kit, coll, axis, at, c):
    """The steel frame round a doorway centred at c: two jambs and a head between them (no
    faces shared), as deep as the wall and its ragged reveal."""
    h = FRAME_DEPTH / 2

    def bar(a0, a1, z0, z1):
        name = kit.unique("doorframe")
        if axis == "x":
            box(name, c + a0, c + a1, at - h, at + h, FLOOR + z0, FLOOR + z1, kit.M["steel"], coll)
        else:
            box(name, at - h, at + h, c + a0, c + a1, FLOOR + z0, FLOOR + z1, kit.M["steel"], coll)

    bar(-FRAME_OUT, -FRAME_IN, -0.02, FRAME_HEAD_OUT)
    bar(FRAME_IN, FRAME_OUT, -0.02, FRAME_HEAD_OUT)
    bar(-FRAME_IN + 0.002, FRAME_IN - 0.002, FRAME_HEAD_IN, FRAME_HEAD_OUT - 0.003)


def doors(kit, coll, lib):
    for name, axis, at, c, swing, opened in DOORS:
        door_frame(kit, coll, axis, at, c)
        K.door(kit, coll, name, axis, at, c + FRAME_IN - CLEAR, c - FRAME_IN + CLEAR, FLOOR, swing=swing,
               opened=opened, model=lib["door"], height=FRAME_HEAD_IN - CLEAR)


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
    K.place(kit, coll, tower, "desk", HX - WALL_T / 2 - 0.77, -y_in + 0.83, f, yaw=90)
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
    ridge = EAVES + RISE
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
    lib = kit_parts()
    tower = K.props(os.path.join(HERE, "tower-props.blend"))
    slab_and_steps(kit, kit.coll("slab"))
    walls(kit, kit.coll("walls"), lib)
    ring_beam(kit, kit.coll("beam"))
    gables(kit, kit.coll("gables"), lib)
    roof(kit, kit.coll("roof"), lib)
    doors(kit, kit.coll("doors"), lib)
    furniture(kit, kit.coll("furniture"), lib, tower)
    lamp(kit, kit.coll("lamp"), tower)
    colliders(kit)
    rooms(kit)
    names = {ob.name for ob in [*lib.values(), *tower.values()]}
    for name in names:                       # the libraries' own copies
        bpy.data.objects.remove(bpy.data.objects[name])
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
