"""Puts buildings together from the generated building kit (models/barracks_kit.py,
models/barracks-kit.blend), part by part on its 3 m grid: used by models/barracks.py and
models/pilot_shack.py.

A `Plan` is a block building two bays deep under a gable roof (the kit's gable spans 6.3 m),
`bays` bays long: its wall lines (a kit panel per bay, a pier at every joint), partitions across
it, a concrete ring beam over the walls, a gable on each end wall and partition, the roof bays
on each slope and a ridge cap, steel-framed hinged doors in every doorway with a step at each
outside one, WALL_ colliders, ROOM_ strips under the roof and PORTAL_s through the openings.

Frame: metres, +Z up, origin on the ground at the building's centre, its length along X, its
front (-Y) an eaves side; `turn` rotates the finished building about Z (90: the west gable end
becomes the front).
"""

import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kit as K  # noqa: E402
from avgas_tank import box, prism  # noqa: E402
from barracks_kit import BAY, DOORWAY, PIER, PITCH, RISE, SPAN, WALL_H, WALL_T, WINDOW  # noqa: E402

SINK = 0.01                    # walls and piers stand this far down into the slab (no shared face)
BEAM_H = 0.3                   # the ring beam over the walls' tops
FOOTING = -0.4
OUT = SPAN / 2                 # 3.15: the piers' outer face across the building
SLAB_OVER = 0.15               # the slab past the piers
HY = BAY                       # the long walls' centre lines: two bays deep

# A steel frame lines each doorway: the generated wall's reveal is ragged and splays out to
# 1.3 m wide and 2.18 m high at its faces, so the frame reaches past that into the wall and the
# leaf fits inside it, half a centimetre clear.
FRAME_OUT, FRAME_HEAD_OUT, FRAME_BAR, FRAME_DEPTH = 0.66, 2.19, 0.09, 0.26
FRAME_IN, FRAME_HEAD_IN = FRAME_OUT - FRAME_BAR, FRAME_HEAD_OUT - FRAME_BAR    # 1.14 by 2.10 m inside
CLEAR = 0.005


def kit_parts():
    """The kit's parts by name (meshy_barracks-NAME -> NAME), appended once."""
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


class Plan:
    """A kit building. `lines`: {"front", "back", "west", "east"} -> the part on each bay of
    that wall, west to east along the long walls and front to back along the ends ("wall",
    "wallwin", "walldoor"). `partitions`: [(bay index of the joint, parts front to back)].
    `rooms`: a name for each room between the end walls and partitions, west to east.
    `doors`: {(line, bay): (name, swing, opened, hinge)} for each doorway (a partition's line
    is "partition<k>"), hinge +1 or -1: on the doorway's + or - jamb along its line.
    `step_floors`: whether the steps get FLOOR_ colliders (a building's inside, for its bulbs,
    is over its floors' footprints: a lamp over a step would count as in it)."""

    def __init__(self, bays, lines, rooms, doors, partitions=(), floor=0.3, step_floors=True):
        self.bays = bays
        self.hx = bays * BAY / 2
        self.lines = lines
        self.partitions = list(partitions)
        self.room_names = rooms
        self.doors = doors
        self.floor = floor
        self.step_floors = step_floors          # a FLOOR_ on each step (off: the walker steps up the slab's edge)
        self.eaves = floor + WALL_H + 0.05        # the beam's top: the roof's underside at the walls' outer face
        self.ridge = self.eaves + RISE

    # ---- Layout ----

    def wall_lines(self):
        """(line name, axis, at, start of its bays, parts, outward)."""
        hx = self.hx
        out = [("front", "x", -HY, -hx, self.lines["front"], -1), ("back", "x", HY, -hx, self.lines["back"], 1),
               ("west", "y", -hx, -HY, self.lines["west"], -1), ("east", "y", hx, -HY, self.lines["east"], 1)]
        for k, (bay, parts) in enumerate(self.partitions):
            out.append((f"partition{k}", "y", -hx + bay * BAY, -HY, parts, 1))
        return out

    def partition_xs(self):
        return [-self.hx + bay * BAY for bay, _ in self.partitions]

    def outside(self, line):
        return not line.startswith("partition")

    def wall_matrix(self, axis, at, centre, outward):
        """A panel's frame (x along it, front -Y) onto a wall line: along `axis` at `at`, its
        middle at `centre` along the line, its front looking `outward` (±1 across the line)."""
        z = self.floor - SINK
        if axis == "x":
            rot = Matrix.Identity(4) if outward < 0 else Matrix.Rotation(math.pi, 4, "Z")
            return Matrix.Translation((centre, at, z)) @ rot
        rot = Matrix.Rotation(math.pi / 2 if outward > 0 else -math.pi / 2, 4, "Z")
        return Matrix.Translation((at, centre, z)) @ rot

    def openings(self):
        """Every doorway and window: (line, bay, axis, at, a0, a1, z0, z1, part)."""
        out = []
        for line, axis, at, start, parts, _ in self.wall_lines():
            for k, part in enumerate(parts):
                if part == "wall":
                    continue
                c = start + (k + 0.5) * BAY
                o = DOORWAY if part == "walldoor" else WINDOW
                out.append((line, k, axis, at, c + o[0], c + o[1], self.floor + o[2], self.floor + o[3], part))
        return out

    # ---- Building it ----

    def slab_and_steps(self, kit, coll):
        """The concrete slab the walls stand on, its top `floor` over the ground, and a step at
        each outside door."""
        hx, f = self.hx, self.floor
        x0, x1 = -hx - PIER / 2 - SLAB_OVER, hx + PIER / 2 + SLAB_OVER
        y0, y1 = -HY - PIER / 2 - SLAB_OVER, HY + PIER / 2 + SLAB_OVER
        box("slab", x0, x1, y0, y1, FOOTING, f, kit.M["concrete"], coll)
        kit.collider("FLOOR", x0, x1, y0, y1, f - 0.3, f)
        edge = {"front": y0, "back": y1, "west": x0, "east": x1}
        for line, k, axis, at, a0, a1, _, _, part in self.openings():
            if part != "walldoor" or not self.outside(line):
                continue
            c = (a0 + a1) / 2
            e = edge[line]
            out = -1 if line in ("front", "west") else 1
            s0, s1 = sorted((e - out * 0.01, e + out * 0.4))
            if axis == "x":
                box(kit.unique("step"), c - 0.75, c + 0.75, s0, s1, FOOTING, f / 2, kit.M["concrete"], coll)
                if self.step_floors:
                    kit.collider("FLOOR", c - 0.75, c + 0.75, *sorted((e, e + out * 0.4)), FOOTING, f / 2)
            else:
                box(kit.unique("step"), s0, s1, c - 0.75, c + 0.75, FOOTING, f / 2, kit.M["concrete"], coll)
                if self.step_floors:
                    kit.collider("FLOOR", *sorted((e, e + out * 0.4)), c - 0.75, c + 0.75, FOOTING, f / 2)

    def walls(self, kit, coll, lib):
        """The panels on the wall lines and partitions, a pier on every joint."""
        for _, axis, at, start, parts, outward in self.wall_lines():
            for k, part in enumerate(parts):
                put(kit, coll, lib[part], self.wall_matrix(axis, at, start + (k + 0.5) * BAY, outward), part)
        xs = self.partition_xs()
        for i in range(self.bays + 1):
            for j in range(3):
                x, y = -self.hx + i * BAY, -HY + j * BAY
                if j == 1 and x not in xs and abs(x) != self.hx:
                    continue                       # no pier out in a room
                # Each turned its own way, so the repeats don't line up.
                put(kit, coll, lib["pier"], Matrix.Translation((x, y, self.floor - SINK)) @
                    Matrix.Rotation(math.pi / 2 * ((i * 3 + j) % 4), 4, "Z"), "pier")

    def ring_beam(self, kit, coll):
        """The concrete ring beam over the walls and piers (it hides the panels' ragged tops),
        a little wider than the piers (their tops run up into it: no face shared): the long
        sides full length, the ends and partitions between them."""
        z0, z1 = self.eaves - BEAM_H, self.eaves
        h = PIER / 2 + 0.012
        hx = self.hx
        box(kit.unique("beam"), -hx - h, hx + h, -HY - h, -HY + h, z0, z1, kit.M["concrete"], coll)
        box(kit.unique("beam"), -hx - h, hx + h, HY - h, HY + h, z0, z1, kit.M["concrete"], coll)
        for x in (-hx, hx, *self.partition_xs()):
            # Between the long sides, a centimetre lower so no face is shared where they meet.
            box(kit.unique("beam"), x - h, x + h, -HY + h, HY - h, z0, z1 - 0.01, kit.M["concrete"], coll)

    def gables(self, kit, coll, lib):
        """A gable on each end wall and over each partition, on the ring beam (sunk into it a
        centimetre: its generated bottom edge is ragged)."""
        for x, outward in ((-self.hx, -1), (self.hx, 1), *((x, 1) for x in self.partition_xs())):
            m = Matrix.Translation((x, 0, self.eaves - SINK)) @ Matrix.Rotation(math.pi / 2 if outward > 0 else -math.pi / 2,
                                                                          4, "Z")
            put(kit, coll, lib["gable"], m, "gable")

    def roof(self, kit, coll, lib):
        """A roof bay on each slope of each bay (the sheets' underside on the roof's plane, which
        runs from the piers' outer face at the eaves up to the ridge), the end bays stretched
        over the gables; a ridge cap over the joint."""
        p = math.radians(PITCH)
        L = lib["roof"]["size"][1]
        ridge, hx = self.ridge, self.hx
        over = 0.3                                  # past the gables
        lap, rise = 0.04, 0.008                     # every other bay's sheets lapped over its neighbours'
        for side in (-1, 1):
            d = Vector((0, -side * math.cos(p), math.sin(p)))      # up the slope from this side's eaves
            n = Vector((0, -side * math.sin(p), math.cos(p)))
            for k in range(self.bays):
                x0, x1 = -hx + k * BAY, -hx + (k + 1) * BAY
                if k == 0:
                    x0 -= over
                if k == self.bays - 1:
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
        lift = lib["roof"]["top"] + 0.01 + (rise if self.bays > 1 else 0.0)
        w, t = 0.25, 0.012
        for side in (-1, 1):
            def at(a, b, side=side):
                return (side * (a * math.cos(p) + b * math.sin(p)), ridge - a * math.sin(p) + b * math.cos(p))
            prism(kit.unique("ridge_cap"), [at(-0.08, lift), at(w, lift), at(w, lift + t), at(-0.08, lift + t)],
                  -hx - over - (0.01 if side > 0 else 0), hx + over + (0.01 if side > 0 else 0), kit.M["steel"], coll)
            # (one plate a centimetre longer: where they cross their ends aren't in one plane)

    def door_frame(self, kit, coll, axis, at, c):
        """The steel frame round a doorway centred at c: two jambs and a head between them (no
        faces shared), as deep as the wall and its ragged reveal."""
        h = FRAME_DEPTH / 2
        f = self.floor

        def bar(a0, a1, z0, z1):
            name = kit.unique("doorframe")
            if axis == "x":
                box(name, c + a0, c + a1, at - h, at + h, f + z0, f + z1, kit.M["steel"], coll)
            else:
                box(name, at - h, at + h, c + a0, c + a1, f + z0, f + z1, kit.M["steel"], coll)

        bar(-FRAME_OUT, -FRAME_IN, -0.02, FRAME_HEAD_OUT)
        bar(FRAME_IN, FRAME_OUT, -0.02, FRAME_HEAD_OUT)
        bar(-FRAME_IN + 0.002, FRAME_IN - 0.002, FRAME_HEAD_IN, FRAME_HEAD_OUT - 0.003)

    def hang_doors(self, kit, coll, lib):
        """A frame and a hinged leaf (the kit's) in every doorway."""
        for line, k, axis, at, a0, a1, _, _, part in self.openings():
            if part != "walldoor":
                continue
            name, swing, opened, hinge = self.doors[(line, k)]
            c = (a0 + a1) / 2
            self.door_frame(kit, coll, axis, at, c)
            K.door(kit, coll, name, axis, at, c + hinge * (FRAME_IN - CLEAR), c - hinge * (FRAME_IN - CLEAR),
                   self.floor, swing=swing, opened=opened, model=lib["door"], height=FRAME_HEAD_IN - CLEAR)

    def colliders(self, kit):
        """WALL_ boxes along every wall line, as thick as the piers, from the floor to the
        beam's top, with a gap at each doorway (windows are walls: their sills are over the
        walker's hop)."""
        h = PIER / 2
        for _, axis, at, start, parts, _ in self.wall_lines():
            a = start - h
            end = start + len(parts) * BAY + h
            for k, part in enumerate(parts):
                if part == "walldoor":
                    c = start + (k + 0.5) * BAY
                    # The kit's doorway, 3 cm past the frame's jambs: room for a leaf swung square.
                    K._wall_collider(kit, axis, at, h, a, c + DOORWAY[0], self.floor, self.eaves)
                    a = c + DOORWAY[1]
            K._wall_collider(kit, axis, at, h, a, end, self.floor, self.eaves)

    def rooms(self, kit):
        """A ROOM_ between each pair of end walls and partitions, reaching into its walls;
        under the roof each is a stack of narrow strips (6 cm) along the slope, every strip's
        top at the sheets' underside over its middle, so the roof's underside and the gables'
        tops touch the room while hardly any of the sheets' top faces lie wholly in it (a
        triangle wholly in one room is drawn only with that room: from outside, that bit of the
        roof's top would be culled). A PORTAL_ through every opening."""
        inner = WALL_T / 2
        into = inner - 0.01           # deep into the walls: the kit's block faces are uneven
        p = math.tan(math.radians(PITCH))
        strips = 96
        xs = [-self.hx, *self.partition_xs(), self.hx]
        y_in = HY - inner
        for name, xa, xb in zip(self.room_names, xs, xs[1:]):
            x0, x1 = xa + inner, xb - inner
            # The walls' part up to the beam's underside first, as one box.
            kit.room(name, x0, x1, -y_in, y_in, self.floor, self.eaves - BEAM_H, into=into)
            for k in range(strips):
                ya, yb = -y_in + k * (2 * y_in) / strips, -y_in + (k + 1) * (2 * y_in) / strips
                # (The two by the ridge up to it and a little over: the sheets' edges meet there
                # under the ridge cap.)
                under = self.ridge + 0.02 if min(abs(ya), abs(yb)) < 1e-6 else self.eaves + (OUT - abs(ya + yb) / 2) * p
                # (The end strips into the long walls and the beam, as the box under them is.)
                ya, yb = ya - (into if k == 0 else 0), yb + (into if k == strips - 1 else 0)
                kit._unseen(f"ROOM_{name}", x0 - into, x1 + into, ya, yb, self.eaves - BEAM_H, under + 0.004)
        # Each a little bigger than the kit's opening: the generated reveals are ragged and
        # splay out towards the walls' faces, and a sliver seen past the portal's edge would be
        # culled.
        h, m = PIER / 2 - 0.03, 0.08
        for _, _, axis, at, a0, a1, z0, z1, part in self.openings():
            z0 = z0 if part == "walldoor" else z0 - m
            if axis == "x":
                kit.portal(part, a0 - m, a1 + m, at - h, at + h, z0, z1 + m)
            else:
                kit.portal(part, at - h, at + h, a0 - m, a1 + m, z0, z1 + m)

    def build(self, kit, lib):
        """The whole shell: slab and steps, walls, beam, gables, roof, doors, colliders, rooms."""
        self.slab_and_steps(kit, kit.coll("slab"))
        self.walls(kit, kit.coll("walls"), lib)
        self.ring_beam(kit, kit.coll("beam"))
        self.gables(kit, kit.coll("gables"), lib)
        self.roof(kit, kit.coll("roof"), lib)
        self.hang_doors(kit, kit.coll("doors"), lib)
        self.colliders(kit)
        self.rooms(kit)


def turn(degrees):
    """Turns everything built about Z (each mesh's points and each object's place; doors keep
    their origin on their hinge and lights their aim)."""
    r = Matrix.Rotation(math.radians(degrees), 4, "Z")
    done = set()
    for ob in bpy.data.objects:
        ob.location = r @ ob.location
        if ob.type == "MESH":
            if ob.data.name not in done:         # (a mesh two objects share turns once)
                done.add(ob.data.name)
                ob.data.transform(r)
                ob.data.update()
        elif ob.type == "LIGHT":
            ob.rotation_euler = (r.to_3x3() @ ob.rotation_euler.to_matrix()).to_euler()


def remove_libraries(*libs):
    """The libraries' own copies (by name: a part may be in a library under two names)."""
    names = {ob.name for lib in libs for ob in lib.values()}
    for name in names:
        bpy.data.objects.remove(bpy.data.objects[name])
