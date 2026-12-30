"""Builds the airfield's derelict control tower from the building kit (models/kit.py), saves
it as models/control-tower.blend and exports it for the engine.

    blender -b --factory-startup --python models/control_tower.py

A wartime concrete-block tower by the apron, long abandoned: 8 m square, three storeys of
rooms under a glass cab with a catwalk round it, about 12 m to the roof. The glass is gone,
most doors are gone (a few hang on, stiff), plaster and concrete lie about the floors.

  * Ground floor (0.15 m above the apron): the door at the front, a front office and a back
    room through a partition.
  * First floor (3.15 m): one room, the radio room.
  * Second floor (6.15 m): two rooms either side of a partition.
  * The cab (9.15 m): windows all round over a 1.1 m sill, a console along the front, and a
    door on the west side out to the catwalk (1.2 m wide, railed) round the cab.

The stairs: a dog-leg of solid concrete flights in a stairwell along the east side, behind a
wall with a doorway onto each floor's landing. Each flight rises 3 m in 17 steps (176 mm by
280 mm, 32°) over 4.76 m, between landings 1.37 m deep at the front and back. Flights one and
three climb towards the back in the east strip, flight two towards the front in the strip
beside it; a wall between the two strips runs up through the stairwell to the cab floor,
railings close the stairwell's open ends.

Frame (docs/models.md): metres, +Z up, origin on the floor at the tower's centre, +X along
it, the front (its door) towards -Y. The walker's colliders come from the kit: FLOOR_ slabs,
WALL_ walls and railings, RAMP_ flights, COL_ furniture. Its ROOM_ boxes and the PORTAL_ in
every opening (`rooms`) let the engine draw only the rooms in sight.
"""

import math
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import export  # noqa: E402
import kit as K  # noqa: E402
from avgas_tank import box, reset  # noqa: E402

# ---- Sizes (m) ----
HALF = 4.0                     # outside of the walls
WALL = 0.25
IN = HALF - WALL               # 3.75: inside of the walls
SLAB = 0.25
TOPS = [0.15, 3.15, 6.15, 9.15]  # each floor's top: ground, first, second, the cab
ROOF = 12.0                    # the roof slab's top
FOOTING = -0.4
CATWALK = 5.2                  # the catwalk's outer edge (half extent)
CAB_SILL = K.RAIL_H            # the cab's windows' sill over its floor
CAB_HEAD = ROOF - SLAB - 0.3   # their head, under a band of block

# The stairwell, along the east side: its wall at x = 1.15, the middle strip, the spine wall
# between the flights, the east strip; the flights between y = ±2.38.
STAIR_WALL = (1.05, 1.25)
MID = (1.25, 2.40)
SPINE = (2.40, 2.50)
EAST = (2.50, IN)
FLIGHT = 2.38
RISERS = 17
DOOR = K.DOOR_W
FRONT_LANDING = (-IN + 0.1, -IN + 0.1 + DOOR)    # (-3.65, -2.45): doorways onto it
BACK_LANDING = (IN - 0.1 - DOOR, IN - 0.1)

# The way in: the front door, into the front office.
ENTRANCE = (-2.2, -1.0)


def storey_walls(kit, k, coll):
    """The outside walls of storey k (0..2), from its floor to the slab over it, with their
    windows; colliders over the slab edges too."""
    # Up past the slab over it: the blockwork runs on over the floors' edges, which stay
    # inside it (a concrete band there read as a smeared stripe across the front).
    # The cab's slab runs out over the walls to carry the catwalk, so the top storey stops under it.
    z0, z1 = TOPS[k], TOPS[k + 1] - (SLAB if k == 2 else 0.0)
    cz = (FOOTING if k == 0 else TOPS[k] - SLAB, TOPS[k + 1])
    sill, head = z0 + 1.0, z0 + 2.2
    rooms = [(-3.2, -1.7), (-0.8, 0.7)]
    well = [(2.75, 3.45)]
    if k == 0:
        front = [(ENTRANCE[0], ENTRANCE[1], z0, z0 + K.DOOR_H), (-0.3, 0.7, sill, head)] + \
            [(a, b, sill + 0.2, head) for a, b in well]
        back = [(a, b, sill, head) for a, b in rooms]
        west = [(-1.0, 0.4, sill, head)]
    else:
        front = [(a, b, sill, head) for a, b in rooms + well]
        back = [(a, b, sill, head) for a, b in rooms + well]
        west = [(-2.4, -0.9, sill, head), (0.9, 2.4, sill, head)]
    east = [(-0.35, 0.35, z0 + 1.3, z0 + 2.4)]
    y_f, y_b, x_w, x_e = -HALF + WALL / 2, HALF - WALL / 2, -HALF + WALL / 2, HALF - WALL / 2
    for axis, at, start, end, ops in (("x", y_f, -HALF, HALF, front), ("x", y_b, -HALF, HALF, back),
                                      ("y", x_w, -IN, IN, west), ("y", x_e, -IN, IN, east)):
        K.wall(kit, coll, axis, at, start, end, z0, z1, WALL, ops, collide_z=cz)
        # Plastered inside: a 15 mm skin sunk 3 mm into the blockwork's inner face (no face
        # shared with it), from 3 mm into the floor to just over the ceiling's underside.
        inward = 1.0 if at < 0 else -1.0
        face = at + inward * WALL / 2
        lining = face + inward * 0.0045
        top = TOPS[k + 1] - SLAB - 0.01
        K.wall(kit, coll, axis, lining, max(start, -IN), min(end, IN), TOPS[k] - 0.003, top, 0.015,
               # Each opening a millimetre wider all round than the blockwork's, so the
               # skin's reveals never lie in the plane of the wall's.
               [(a - 0.001, b + 0.001, max(bot - 0.001, TOPS[k] - 0.003), min(t + 0.001, top)) for (a, b, bot, t) in ops],
               mat=kit.M["plaster"], collide=False)
        for (a, b, bot, top) in ops:
            if bot > z0 + 0.3:
                K.window_frame(kit, coll, axis, at, a, b, bot, top, WALL, mullions=1 if b - a > 1.0 else 0)
            else:
                K.door_frame(kit, coll, axis, at, a, b, bot, top, WALL)


def stairwell(kit, coll):
    """The flights, the spine wall between them, the stairwell's wall with a doorway onto each
    landing, and railings across the stairwell's open ends."""
    t0, t1, t2, t3 = TOPS
    # Flight one: east strip, ground to first, climbing to the back.
    K.stair(kit, coll, EAST[0], EAST[1], -FLIGHT, FLIGHT, t0, t1, RISERS)
    # Flight two: middle strip, first to second, climbing to the front.
    K.stair(kit, coll, MID[0], MID[1], FLIGHT, -FLIGHT, t1, t2, RISERS, base=t1)
    # Flight three: east strip, second to the cab.
    K.stair(kit, coll, EAST[0], EAST[1], -FLIGHT, FLIGHT, t2, t3, RISERS, base=t2)
    # The spine wall between the strips, up to a parapet beside the cab's stair opening.
    box("stair_spine", SPINE[0], SPINE[1], -FLIGHT, FLIGHT, t0, t3 + K.RAIL_H, kit.M["plaster"], coll)
    kit.collider("WALL", SPINE[0], SPINE[1], -FLIGHT, FLIGHT, t0, t3 + K.RAIL_H)
    # The stairwell's wall, with a doorway onto the landing where each flight starts.
    at = (STAIR_WALL[0] + STAIR_WALL[1]) / 2
    thick = STAIR_WALL[1] - STAIR_WALL[0]
    for k, landing in enumerate([FRONT_LANDING, BACK_LANDING, FRONT_LANDING]):
        # Up through the slab over it, which stops halfway into it, and 5 mm proud of the
        # floor there (its top flush with the floor's would flicker), the storey over it
        # standing on it.
        z0, z1 = TOPS[k] + (0.005 if k else 0.0), TOPS[k + 1] + 0.005
        door = (landing[0], landing[1], z0, z0 + K.DOOR_H)
        K.wall(kit, coll, "y", at, -IN, IN, z0, z1, thick, [door], collide_z=(TOPS[k], TOPS[k + 1]),
               mat=kit.M["plaster"])
        K.door_frame(kit, coll, "y", at, landing[0], landing[1], z0, z0 + K.DOOR_H, thick)
    # Railings across the open ends of the holes the flights come up through.
    # On the floor just short of the edge, so no post hangs half over the hole.
    e = FLIGHT + 0.03
    K.railing(kit, coll, [(EAST[0], -e), (EAST[1], -e)], t1)   # first floor, over flight one's foot
    K.railing(kit, coll, [(MID[0], e), (MID[1], e)], t2)       # second floor, behind flight two
    K.railing(kit, coll, [(EAST[0], -e), (EAST[1], -e)], t3)   # the cab, over flight three's foot


def floors(kit, coll):
    # Every drawn edge of a slab or ceiling is buried in the wall it meets (halfway into the
    # blockwork, or the spine's middle), never on its face: a slab edge on a wall's face
    # fights it for the pixels (a flickering strip round every room). The walked floors
    # stay on the rooms.
    mid = (SPINE[0] + SPINE[1]) / 2
    hole_e = (mid, IN + WALL / 2, -FLIGHT, FLIGHT)
    hole_m = (STAIR_WALL[0] + (STAIR_WALL[1] - STAIR_WALL[0]) / 2, mid, -FLIGHT, FLIGHT)
    outer = (-HALF, HALF, -HALF, HALF)
    inner = (-IN, IN, -IN, IN)
    drawn = (-IN - WALL / 2, IN + WALL / 2, -IN - WALL / 2, IN + WALL / 2)
    # The ground floor: a slab on the apron, its top a step up.
    K.slab(kit, coll, outer, TOPS[0], TOPS[0] - FOOTING, floor=inner)
    K.slab(kit, coll, drawn, TOPS[1], SLAB, [hole_e], floor=inner)
    K.slab(kit, coll, drawn, TOPS[2], SLAB, [hole_m], floor=inner)
    # Plastered ceilings under the slabs (and the roof), the paint gone grey and flaking.
    for top, holes in ((TOPS[1], [hole_e]), (TOPS[2], [hole_m]), (TOPS[3], [hole_e]), (ROOF, [])):
        for r in K.rectangles_minus(drawn, holes):
            box(kit.unique("ceiling"), r[0], r[1], r[2], r[3], top - SLAB - 0.015, top - SLAB, kit.M["plaster"], coll)
    # The cab's floor reaches out as the catwalk round it.
    cat = (-CATWALK, CATWALK, -CATWALK, CATWALK)
    # Its hole stops at the walls' face: the top storey's walls stop under this slab.
    K.slab(kit, coll, cat, TOPS[3], SLAB, [(hole_e[0], IN, hole_e[2], hole_e[3])], floor=cat)
    # A concrete step at the front door.
    box("front_step", ENTRANCE[0] - 0.3, ENTRANCE[1] + 0.3, -HALF - 0.45, -HALF, FOOTING, TOPS[0] - 0.02,
        kit.M["concrete"], coll)


def partitions(kit, coll):
    # Ground floor: front office and back room.
    z0, z1 = TOPS[0], TOPS[1] - SLAB
    K.wall(kit, coll, "x", 0.5, -IN, STAIR_WALL[0], z0, z1, 0.15, [(-2.6, -1.4, z0, z0 + K.DOOR_H)],
           collide_z=(z0, TOPS[1]), mat=kit.M["plaster"])
    K.door_frame(kit, coll, "x", 0.5, -2.6, -1.4, z0, z0 + K.DOOR_H, 0.15)
    # Second floor: east and west rooms.
    z0, z1 = TOPS[2], TOPS[3] - SLAB
    K.wall(kit, coll, "y", -1.2, -IN, IN, z0, z1, 0.15, [(0.2, 1.4, z0, z0 + K.DOOR_H)], collide_z=(z0, TOPS[3]),
           mat=kit.M["plaster"])
    K.door_frame(kit, coll, "y", -1.2, 0.2, 1.4, z0, z0 + K.DOOR_H, 0.15)


def cab(kit, coll):
    """The glass cab: a block sill wall all round, steel mullions up to a block band under the
    roof, the glass gone; a doorway out to the catwalk on the west side; the catwalk's
    railing; the roof slab with a parapet and a beacon's stump."""
    z0 = TOPS[3]
    sill, head = z0 + CAB_SILL, CAB_HEAD
    door = (-0.6, 0.6)
    y_f, y_b, x_w, x_e = -HALF + WALL / 2, HALF - WALL / 2, -HALF + WALL / 2, HALF - WALL / 2
    cz = (z0 - SLAB, ROOF - SLAB)
    for axis, at, start, end, ops in (("x", y_f, -HALF, HALF, []), ("x", y_b, -HALF, HALF, []),
                                      ("y", x_w, -IN, IN, [(door[0], door[1], z0, z0 + K.DOOR_H)]),
                                      ("y", x_e, -IN, IN, [])):
        # Sill wall (drawn), and walls to the walker over the whole height but for the door.
        K.wall(kit, coll, axis, at, start, end, z0, sill, WALL, ops, collide=False)
        K.wall(kit, coll, axis, at, start, end, head, ROOF - SLAB, WALL, [], collide=False)
        a = start
        for (o0, o1, _, _) in ops + [(end, end, 0, 0)]:
            if o0 - a > 1e-4:
                K._wall_collider(kit, axis, at, WALL / 2, a, o0, *cz)
            a = o1
        # Mullions every ~1.3 m (and either side of the door), the sash bars between.
        n = 6
        for i in range(n + 1):
            m = start + (end - start) * i / n
            if ops and ops[0][0] - 0.05 < m < ops[0][1] + 0.05:
                continue
            name = kit.unique("cab_mullion")
            if axis == "x":
                box(name, m - 0.05, m + 0.05, at - 0.06, at + 0.06, sill, head, kit.M["steel"], coll)
            else:
                box(name, at - 0.06, at + 0.06, m - 0.05, m + 0.05, sill, head, kit.M["steel"], coll)
        for z in (sill, head - 0.04, sill + 0.55):
            # Broken at the doorway below its head (they ran across it).
            runs = [(start, end)]
            if ops and z < ops[0][3]:
                runs = [(start, ops[0][0] - 0.05), (ops[0][1] + 0.05, end)]
            for r0, r1 in runs:
                name = kit.unique("cab_sash")
                if axis == "x":
                    box(name, r0, r1, at - 0.04, at + 0.04, z, z + 0.04, kit.M["steel"], coll)
                else:
                    box(name, at - 0.04, at + 0.04, r0, r1, z, z + 0.04, kit.M["steel"], coll)
    # The doorway's posts and head, up to the sash.
    K.door_frame(kit, coll, "y", x_w, door[0], door[1], z0, z0 + K.DOOR_H, WALL)
    box("cab_door_head", x_w - 0.06, x_w + 0.06, door[0], door[1], z0 + K.DOOR_H, head, kit.M["steel"], coll)
    # The catwalk's railing round its outer edge.
    c = CATWALK - 0.05
    K.railing(kit, coll, [(-c, -c), (c, -c), (c, c), (-c, c), (-c, -c)], z0, mat=kit.M["galv"])
    # Brackets under the catwalk, a pair to each side.
    for s in (-1, 1):
        for t in (-2.5, 2.5):
            box(kit.unique("catwalk_bracket"), t - 0.08, t + 0.08, s * HALF if s > 0 else -CATWALK + 0.1,
                CATWALK - 0.1 if s > 0 else -HALF, z0 - SLAB - 0.5, z0 - SLAB, kit.M["steel"], coll)
            box(kit.unique("catwalk_bracket"), s * HALF if s > 0 else -CATWALK + 0.1,
                CATWALK - 0.1 if s > 0 else -HALF, t - 0.08, t + 0.08, z0 - SLAB - 0.5, z0 - SLAB, kit.M["steel"], coll)
    # The roof: a slab over the cab with a low parapet, and the stump of the beacon's mast.
    box("roof", -HALF - 0.4, HALF + 0.4, -HALF - 0.4, HALF + 0.4, ROOF - SLAB, ROOF, kit.M["concrete"], coll)
    # A collider for the roof too, so the chase camera stays under it.
    kit.collider("FLOOR", -HALF - 0.4, HALF + 0.4, -HALF - 0.4, HALF + 0.4, ROOF - SLAB, ROOF)
    p = HALF + 0.4
    q = p - 0.15                # the east and west runs between the north and south ones
    for (x0, x1, y0, y1) in ((-p, p, -p, -q), (-p, p, q, p), (-p, -q, -q, q), (q, p, -q, q)):
        box(kit.unique("roof_parapet"), x0, x1, y0, y1, ROOF, ROOF + 0.3, kit.M["concrete"], coll)
    box("beacon_mast", -0.08, 0.08, -0.08, 0.08, ROOF, ROOF + 1.6, kit.M["steel"], coll)
    box("beacon_base", -0.25, 0.25, -0.25, 0.25, ROOF, ROOF + 0.15, kit.M["steel"], coll)


def rooms(kit):
    """The rooms, by their inside faces, and the openings no `kit.wall` cut: the stairwell's top
    into the cab (the stairwell is one room, all its flights in sight of each other) and the
    cab's windows, a band on each side out to the walls' corners."""
    west, inner, s0, s1 = -IN, STAIR_WALL[0], STAIR_WALL[1], IN
    under = [t - SLAB for t in TOPS[1:]] + [ROOF - SLAB]
    half = 0.15 / 2                                        # the partitions' half thickness
    kit.room("office", west, inner, -IN, 0.5 - half, TOPS[0], under[0], into=0.04)
    kit.room("back", west, inner, 0.5 + half, IN, TOPS[0], under[0], into=0.04)
    kit.room("radio", west, inner, -IN, IN, TOPS[1], under[1])
    kit.room("west", west, -1.2 - half, -IN, IN, TOPS[2], under[2], into=0.04)
    kit.room("east", -1.2 + half, inner, -IN, IN, TOPS[2], under[2], into=0.04)
    kit.room("stairwell", s0, s1, -IN, IN, TOPS[0], under[2])
    kit.room("cab", -IN, IN, -IN, IN, TOPS[3], under[3])
    kit.portal("stairs", (SPINE[0] + SPINE[1]) / 2, IN, -FLIGHT, FLIGHT, under[2], TOPS[3])
    sill = TOPS[3] + CAB_SILL
    for s in (-1, 1):
        a, b = sorted((s * IN, s * HALF))
        kit.portal("cab", -HALF, HALF, a, b, sill, CAB_HEAD)
        kit.portal("cab", a, b, -HALF, HALF, sill, CAB_HEAD)
    kit.portal("cab", -HALF, -IN, -0.6, 0.6, TOPS[3], TOPS[3] + K.DOOR_H)


# Hung on the doorways' jambs (6 cm), 3 cm off the hinge jamb's face and 1 cm short of the
# other's, so they swing clear of both; (name, axis, wall's middle line, hinge, far edge,
# floor, swing, where it stands open), angles in degrees counter-clockwise seen from above.
J = 0.06
DOORS = [
    # The front door, hung on its west jamb, left half open into the office.
    ("front", "x", -HALF + WALL / 2, ENTRANCE[0] + J + 0.03, ENTRANCE[1] - J - 0.01, TOPS[0], (-90, 90), 70),
    # The ground floor's office into the back room.
    ("office", "x", 0.5, -2.6 + J + 0.03, -1.4 - J - 0.01, TOPS[0], (-90, 90), -35),
    # The landings' doors, hung on the jamb by the front or back wall, so they open back to it.
    ("landing0", "y", sum(STAIR_WALL) / 2, FRONT_LANDING[0] + J + 0.03, FRONT_LANDING[1] - J - 0.01, TOPS[0],
     (-90, 90), -50),
    ("landing1", "y", sum(STAIR_WALL) / 2, BACK_LANDING[1] - J - 0.03, BACK_LANDING[0] + J + 0.01, TOPS[1] + 0.005,
     (-90, 90), 20),
    ("landing2", "y", sum(STAIR_WALL) / 2, FRONT_LANDING[0] + J + 0.03, FRONT_LANDING[1] - J - 0.01, TOPS[2] + 0.005,
     (-90, 90), 85),
    # The second floor's rooms.
    ("rooms", "y", -1.2, 0.2 + J + 0.03, 1.4 - J - 0.01, TOPS[2], (-90, 90), 0),
    # Out to the catwalk, hung on its south jamb, blown open.
    ("catwalk", "y", -HALF + WALL / 2, -0.6 + J + 0.03, 0.6 - J - 0.01, TOPS[3], (-90, 90), -80),
]


def doors(kit, coll, lib):
    """The doors still on their hinges (kit.door, Meshy's leaf): stiff, left where the walker
    pushes them."""
    for name, axis, at, hinge, far, z0, swing, opened in DOORS:
        K.door(kit, coll, name, axis, at, hinge, far, z0, swing=swing, opened=opened, model=lib["door"])


def furniture(kit, coll, lib):
    """What's left (Meshy props, models/tower_props.py): a steel desk and chair in the front
    office, a workbench and a drum in the back room, the radio bench on the first floor,
    filing cabinets (one toppled), the cab's console along its front. Low enough to hop onto
    (COL_ boxes round them); heaps of rubble and scattered chunks."""
    t0, t1, t2, t3 = TOPS
    P = lambda *a, **k: K.place(kit, coll, lib, *a, **k)  # noqa: E731
    # Front office: the desk against the west wall, its chair towards the room.
    P("desk", -3.0, -1.9, t0, yaw=90)
    # Back room: the workbench along the back wall, a drum beside it, set askew.
    P("bench", -2.2, IN - 0.37, t0)
    P("drum", 0.6, 2.2, t0, yaw=35)
    # First floor: the radio bench under the back windows, a cabinet by the stairwell door.
    P("radio", -1.9, IN - 0.34, t1)
    P("cabinet", 0.7, 1.7, t1, yaw=-90)
    # Second floor: a cabinet against the west wall, another toppled on its back.
    P("cabinet", -IN + 0.36, -0.7, t2, yaw=90)
    P("cabinet", -1.95, 2.45, t2, yaw=80, tip=-90)
    # The east room: a desk against the back wall, a cabinet by the front wall.
    P("desk", -0.1, IN - 0.73, t2)
    P("cabinet", -0.75, -IN + 0.36, t2, yaw=180)
    # The cab: console sections along the front, facing the room, and one on the west side.
    for x in (-3.0, -1.5, 0.0, 1.5, 3.0):
        P("console", x, -IN + 0.35, t3, yaw=180, size=(1.5, 0.7, 0.95))
    P("console", -IN + 0.35, -2.2, t3, yaw=90, size=(1.4, 0.7, 0.95))
    # Rubble: a heap or two on each floor, each turned and sized its own way, and chunks.
    for k, (x, y, z, yaw, w, h) in enumerate([(-0.4, -2.9, t0, 20, 1.3, 0.2), (-0.8, 1.4, t0, 130, 1.0, 0.16),
                                              (-2.6, 0.4, t1, 250, 1.5, 0.24), (0.1, -2.4, t2, 75, 1.2, 0.2),
                                              (-2.8, -2.6, t2, 310, 0.9, 0.15), (1.8, 1.6, t3, 190, 1.1, 0.18)]):
        P("rubble", x, y, z, yaw=yaw, size=(w, w * 0.9, h), collide=False)
    for k, (x0, x1, y0, y1, z) in enumerate([(-3.6, 0.9, -3.6, 0.4, t0), (-3.6, 0.9, 0.6, 3.6, t0),
                                            (-3.6, 0.9, -3.6, 3.6, t1), (-3.6, 0.9, -3.6, 3.6, t2),
                                            (-3.0, 3.0, -2.5, 3.5, t3), (EAST[0], EAST[1], -3.6, -2.5, t0)]):
        K.debris(kit, coll, x0, x1, y0, y1, z, 6, seed=k)


# The bulbs still working (on the solar supply, like the apron's floodlight; switched by the
# same photocell): pendants under the ceilings, (x, y, the ceiling's underside). The back
# room's and the second floor's west room's are dead (no lamp).
PENDANTS = [
    ("office", -1.4, -1.6, TOPS[1] - SLAB),      # the front office
    ("radio", -1.4, 0.0, TOPS[2] - SLAB),        # the radio room
    ("east", -0.1, 0.0, TOPS[3] - SLAB),         # the second floor's east room
    ("cab", -1.2, 0.8, ROOF - SLAB),             # the cab
    ("stair0", 1.85, -3.1, TOPS[1] - SLAB),      # over the stairwell's landings
    ("stair1", 1.85, 3.1, TOPS[2] - SLAB),
    ("stair2", 1.85, -3.1, TOPS[3] - SLAB),
]


def lamps(kit, coll, lib):
    """Enamel pendants on drop rods (Meshy's, models/tower_props.py), each with its bulb
    glowing (a sphere just round Meshy's own bulb, 0–6 cm over the pendant's foot, 3.4 cm
    across) and its light: a point light (a bare bulb shines every way) 4 cm under the bulb,
    so the shade over it throws its shadow up on the ceiling and rays to it clear the glass."""
    import bmesh
    from avgas_tank import obj_from_bmesh
    glass = K.material("lamp_bulb", (1.0, 0.85, 0.6), 0.1)
    height = lib["lamp"]["size"][2]
    for name, x, y, ceiling in PENDANTS:
        bottom = ceiling - height
        K.place(kit, coll, lib, "lamp", x, y, bottom, yaw=17 * len(name), collide=False)
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=0.037)
        bmesh.ops.translate(bm, vec=(x, y, bottom + 0.03), verts=bm.verts)
        obj_from_bmesh(kit.unique("lamp_bulb"), bm, [glass], coll, smooth_angle=80)
        light = bpy.data.lights.new(f"LAMP_{name}", "POINT")
        light.color = (1.0, 0.8, 0.55)
        light.energy = 40
        ob = bpy.data.objects.new(f"LAMP_{name}", light)
        ob.location = (x, y, bottom - 0.04)
        coll.objects.link(ob)


def build():
    reset()
    kit = K.Kit("control tower")
    floors(kit, kit.coll("floors"))
    for k in range(3):
        storey_walls(kit, k, kit.coll(f"storey{k}"))
    stairwell(kit, kit.coll("stairwell"))
    partitions(kit, kit.coll("partitions"))
    cab(kit, kit.coll("cab"))
    lib = K.props(os.path.join(HERE, "tower-props.blend"))
    furniture(kit, kit.coll("furniture"), lib)
    lamps(kit, kit.coll("lamps"), lib)
    doors(kit, kit.coll("doors"), lib)
    rooms(kit)
    for ob in lib.values():      # the library's own copies: not part of the tower
        bpy.data.objects.remove(ob)
    kit.finish()


def main():
    build()
    blend = os.path.join(HERE, "control-tower.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
    out = os.path.join(HERE, "..", "Sources", "IslandCore", "Models", "control-tower.glb")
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
