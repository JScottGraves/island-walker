"""A modular kit for buildings the walker goes into: walls with door and window openings,
floor slabs with stairwell holes, solid concrete stair flights, railings, door and window
frames. Each piece draws itself and makes the colliders the walker needs (docs/models.md):

  * FLOOR_...  slabs stood on, one box per rectangle (a slab with a hole is several);
  * WALL_...   fend the walker off at any height and are never climbed (walls, railings);
  * RAMP_...   a solid wedge rising along one axis: a stair flight's walking surface;
  * COL_...    plain boxes (furniture): as tall as what's drawn in them.

And what the renderer needs to draw only the rooms in sight: ROOM_... boxes (`Kit.room`) and a
PORTAL_... box in every opening (`Kit.portal`; `wall` makes its own openings').

Sizes are metres on a 5 cm grid; +Z up, the front of the building towards -Y. Used by
models/control_tower.py; meant for the procedural buildings that come after it.

A piece is a function that adds Blender objects to a collection: `wall`, `slab`, `stair`,
`railing`, `window_frame`, `door_frame`, `debris`. They share `Kit`, which holds the materials
and the collections for drawn parts and for colliders.
"""

import math
import random

import bmesh
import bpy

from avgas_tank import box, collection, material, obj_from_bmesh, prism  # noqa: F401

# A door the walker (1 m tall on all fours, 0.8 m wide) goes through with room to spare.
DOOR_W, DOOR_H = 1.2, 2.1
# Railings and the sills of openings it mustn't go out of: over its highest hop (1 m).
RAIL_H = 1.1


class Kit:
    """The kit's materials and the collections it builds into."""

    def __init__(self, name):
        self.M = {
            # Photo-scanned surfaces (the engine's KitSurfaces, laid in metres through hex
            # tiles): surface_<layer>; paint layers take the material's colour as their tint.
            "concrete": material("surface_concrete", (0.45, 0.44, 0.41), 0.9),
            "block": material("surface_outside", (0.62, 0.6, 0.55), 0.9),
            "steel": material("surface_rust", (0.25, 0.12, 0.06), 0.8, 0.6),
            "galv": material("galvanised", (0.55, 0.56, 0.56), 0.4, 1.0),
            "door": material("surface_paint_green", (0.18, 0.28, 0.2), 0.5),
            "trim": material("surface_paint_cream", (0.78, 0.74, 0.62), 0.5),
            "grey": material("surface_paint_grey", (0.42, 0.44, 0.45), 0.5),
            "plaster": material("surface_plaster", (0.66, 0.65, 0.6), 0.8),
            "rubber": material("rubber", (0.03, 0.03, 0.03), 0.9),
        }
        self.name = name
        self.colliders = collection("colliders")
        self.rooms = collection("rooms")
        self._count = {}

    def coll(self, name):
        c = bpy.data.collections.get(name)
        return c if c else collection(name)

    def unique(self, prefix):
        n = self._count.get(prefix, 0)
        self._count[prefix] = n + 1
        return f"{prefix}{n}"

    def collider(self, kind, x0, x1, y0, y1, z0, z1):
        """A FLOOR_, WALL_ or COL_ box (never drawn)."""
        ob = box(self.unique(f"{kind}_"), x0, x1, y0, y1, z0, z1, self.M["concrete"], self.colliders)
        ob.display_type = "WIRE"
        ob.hide_render = True
        return ob

    def _unseen(self, name, x0, x1, y0, y1, z0, z1):
        ob = box(name, x0, x1, y0, y1, z0, z1, self.M["concrete"], self.rooms)
        ob.display_type = "WIRE"
        ob.hide_render = True
        return ob

    def room(self, name, x0, x1, y0, y1, z0, z1, into=0.05):
        """A room (ROOM_name) by its walls', floor's and ceiling's inside faces, reaching `into`
        them (their skins are the room's; what lies deeper counts as outside). A room that
        isn't one box is several of the same name. Two rooms' boxes must not meet: walls between
        them thicker than twice `into`, or a smaller `into`."""
        return self._unseen(f"ROOM_{name}", x0 - into, x1 + into, y0 - into, y1 + into, z0 - into, z1 + into)

    def portal(self, name, x0, x1, y0, y1, z0, z1):
        """An opening (PORTAL_name) between two rooms or a room and the outside: the hole, through
        the whole thickness of its wall or slab (its thinnest side)."""
        return self._unseen(self.unique(f"PORTAL_{name}_"), x0, x1, y0, y1, z0, z1)

    # Pieces whose edges catch the light: frames, sills, doors, steps and furniture get a
    # 1 cm chamfer (walls don't: their pieces meet edge to edge, and chamfers there would
    # groove every joint between a pier and a sill).
    # (Not the cab's mullions and sashes: their chamfers doubled the triangles sun rays
    # cross looking out of the cab.)
    BEVELLED = ("frame", "sill", "DOOR_", "step", "desk", "cabinet", "workbench", "drum", "radio", "console",
                "bracket")

    def finish(self):
        for ob in [*self.colliders.objects, *self.rooms.objects]:
            ob.display_type = "WIRE"
            ob.hide_render = True
        for ob in bpy.data.objects:
            if ob.type != "MESH" or ob.hide_render or ob.name.startswith("prop_") or ob.get("meshy") \
                    or not any(k in ob.name for k in self.BEVELLED):
                continue
            mod = ob.modifiers.new("chamfer", "BEVEL")
            mod.width = 0.01
            mod.segments = 1
            mod.limit_method = "ANGLE"
            mod.use_clamp_overlap = True


# ---- Meshy props (models/tower_props.py) ----

def props(path):
    """The library's objects by prop name (meshy_tower-NAME -> NAME), appended once."""
    lib = {}
    with bpy.data.libraries.load(path) as (src, dst):
        dst.objects = [n for n in src.objects if n.startswith("meshy_")]
    for ob in dst.objects:
        lib[ob.name.split("-", 1)[1]] = ob
    return lib


def prop_mesh(lib_ob, size=None, yaw=0.0, tip=0.0):
    """A copy of a library prop's mesh: tipped `tip` degrees about X (on its back: -90), turned
    `yaw` degrees about Z (counter-clockwise: 90 puts its front, -Y, towards +X), scaled to
    `size` (its own, untipped and unturned, sides) and stood on z = 0 about its footprint's
    middle."""
    from mathutils import Matrix
    me = lib_ob.data.copy()
    own = lib_ob["size"]
    size = size or own
    m = (Matrix.Rotation(math.radians(yaw), 4, "Z") @ Matrix.Rotation(math.radians(tip), 4, "X")
         @ Matrix.Diagonal((size[0] / own[0], size[1] / own[1], size[2] / own[2], 1.0)))
    me.transform(m)
    lo = [min(v.co[i] for v in me.vertices) for i in range(3)]
    hi = [max(v.co[i] for v in me.vertices) for i in range(3)]
    me.transform(Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])))
    me.validate(clean_customdata=False)
    return me, [(hi[i] - lo[i]) for i in range(3)]


def place(kit, coll, lib, name, x, y, z, yaw=0.0, size=None, tip=0.0, collide=True):
    """A Meshy prop (prop_NAME...) on the floor at z, the middle of its footprint at (x, y);
    with a COL_ box round it, as tall as it is, unless `collide` is off."""
    me, ext = prop_mesh(lib[name], size, yaw, tip)
    ob = bpy.data.objects.new(kit.unique(f"prop_{name}_"), me)
    ob.location = (x, y, z)
    ob["meshy"] = True
    coll.objects.link(ob)
    if collide:
        kit.collider("COL", x - ext[0] / 2, x + ext[0] / 2, y - ext[1] / 2, y + ext[1] / 2, z, z + ext[2])
    return ob


# ---- Walls ----

def wall(kit, coll, axis, at, start, end, z0, z1, thickness, openings=(), mat=None, collide=True,
         collide_z=None):
    """A straight wall along `axis` ('x' or 'y') at `at` across it (its middle line), from `start`
    to `end` along it, z0 to z1, with openings cut through it.

    `openings`: (from, to, bottom, top) along the wall; a door's bottom is z0. The wall is
    built as piers between openings, sills under them and lintels over them. Its colliders
    are WALL_ boxes over its whole height (`collide_z`, default z0..z1), with gaps only where a
    door reaches the floor: windows are walls to the walker (it can't hop out of them).
    Each opening gets a PORTAL_ (with `collide`: a skin over a wall shares the wall's)."""
    mat = mat or kit.M["block"]
    h = thickness / 2

    def piece(a0, a1, b0, b1):
        if a1 - a0 < 1e-4 or b1 - b0 < 1e-4:
            return
        name = kit.unique(f"{coll.name}_")
        if axis == "x":
            box(name, a0, a1, at - h, at + h, b0, b1, mat, coll)
        else:
            box(name, at - h, at + h, a0, a1, b0, b1, mat, coll)

    ops = sorted(openings)
    a = start
    for (o0, o1, ob, ot) in ops:
        piece(a, o0, z0, z1)
        piece(o0, o1, z0, ob)        # sill (nothing for a door)
        piece(o0, o1, ot, z1)        # lintel and the wall over it
        a = o1
    piece(a, end, z0, z1)

    if not collide:
        return
    for (o0, o1, ob, ot) in ops:
        if axis == "x":
            kit.portal(coll.name, o0, o1, at - h, at + h, ob, ot)
        else:
            kit.portal(coll.name, at - h, at + h, o0, o1, ob, ot)
    c0, c1 = collide_z or (z0, z1)
    a = start
    for (o0, o1, ob, ot) in ops:
        if ob > z0 + 0.3:
            continue                  # a window: still a wall to the walker
        if o0 - a > 1e-4:
            _wall_collider(kit, axis, at, h, a, o0, c0, c1)
        a = o1
    if end - a > 1e-4:
        _wall_collider(kit, axis, at, h, a, end, c0, c1)


def _wall_collider(kit, axis, at, h, a0, a1, z0, z1):
    if axis == "x":
        kit.collider("WALL", a0, a1, at - h, at + h, z0, z1)
    else:
        kit.collider("WALL", at - h, at + h, a0, a1, z0, z1)


# ---- Floors ----

def rectangles_minus(outer, holes):
    """`outer` (x0, x1, y0, y1) less the `holes`, as rectangles: cut into bands along y at every
    hole edge, each band split along x round the holes crossing it."""
    x0, x1, y0, y1 = outer
    ys = sorted({y0, y1, *[max(min(v, y1), y0) for hx0, hx1, hy0, hy1 in holes for v in (hy0, hy1)]})
    out = []
    for ya, yb in zip(ys, ys[1:]):
        if yb - ya < 1e-4:
            continue
        mid = (ya + yb) / 2
        cuts = sorted((max(hx0, x0), min(hx1, x1)) for hx0, hx1, hy0, hy1 in holes if hy0 < mid < hy1)
        a = x0
        for c0, c1 in cuts:
            if c0 - a > 1e-4:
                out.append((a, c0, ya, yb))
            a = max(a, c1)
        if x1 - a > 1e-4:
            out.append((a, x1, ya, yb))
    # Merge bands with the same x extent that touch along y (fewer, bigger boxes).
    merged = []
    for r in sorted(out, key=lambda r: (r[0], r[1], r[2])):
        if merged and abs(merged[-1][0] - r[0]) < 1e-6 and abs(merged[-1][1] - r[1]) < 1e-6 \
                and abs(merged[-1][3] - r[2]) < 1e-6:
            merged[-1] = (r[0], r[1], merged[-1][2], r[3])
        else:
            merged.append(r)
    return merged


def slab(kit, coll, outer, top, thickness, holes=(), floor=None, mat=None):
    """A concrete floor slab over `outer` (x0, x1, y0, y1) with its top at `top`, less the
    `holes` (stairwells). Drawn over `outer`; stood on (FLOOR_) over `floor` (default the same:
    pass the walls' inside so the walker stands only within them)."""
    mat = mat or kit.M["concrete"]
    for r in rectangles_minus(outer, holes):
        box(kit.unique(f"{coll.name}_"), r[0], r[1], r[2], r[3], top - thickness, top, mat, coll)
    for r in rectangles_minus(floor or outer, holes):
        kit.collider("FLOOR", r[0], r[1], r[2], r[3], top - thickness, top)


# ---- Stairs ----

def stair(kit, coll, x0, x1, y_low, y_high, z0, z1, risers, mat=None, base=None):
    """A solid concrete flight across x0..x1 climbing from y_low (its foot, at z0) to y_high
    (its head, at z1) in `risers` equal steps; y_high may be less than y_low (it climbs
    towards -y). Filled underneath down to `base` (default z0): no space to walk under.

    The walker walks it as a RAMP_ through the middle of each tread (half a going nearer the
    foot than the nosings), and stands on the last half tread at the head on a FLOOR_ box."""
    mat = mat or kit.M["concrete"]
    base = z0 if base is None else base
    s = 1 if y_high > y_low else -1
    run = abs(y_high - y_low)
    going, rise = run / risers, (z1 - z0) / risers
    # The profile in (y, z): up each riser and along each tread, then down the head's face and
    # back along the base.
    pts = [(y_low, base)]
    for i in range(risers):
        y = y_low + s * i * going
        pts.append((y, z0 + i * rise))
        pts.append((y, z0 + (i + 1) * rise))
    pts.append((y_high, z1))
    pts.append((y_high, base))
    # Dedupe (the first riser starts at the base).
    clean = []
    for p in pts:
        if not clean or abs(clean[-1][0] - p[0]) > 1e-6 or abs(clean[-1][1] - p[1]) > 1e-6:
            clean.append(p)
    if s < 0:
        clean.reverse()
    prism(kit.unique(f"{coll.name}_flight"), clean, x0, x1, mat, coll)
    # Nosings: a steel angle on each step's edge, rusted.
    for i in range(1, risers):
        y = y_low + s * i * going
        box(kit.unique(f"{coll.name}_nosing"), x0 + 0.02, x1 - 0.02, min(y - s * 0.004, y + s * 0.03), max(y - s * 0.004, y + s * 0.03),
            z0 + i * rise - 0.01, z0 + i * rise + 0.004, kit.M["steel"], coll)

    # The walking surface: a wedge from (y_low - going/2, z0) to (y_high - going/2, z1).
    ya, yb = y_low - s * going / 2, y_high - s * going / 2
    bm = bmesh.new()
    lo = [bm.verts.new((x, ya, z0)) for x in (x0, x1)]
    hi = [bm.verts.new((x, yb, z0)) for x in (x0, x1)]
    up = [bm.verts.new((x, yb, z1)) for x in (x0, x1)]
    bm.faces.new((lo[0], lo[1], hi[1], hi[0]))
    bm.faces.new((hi[0], hi[1], up[1], up[0]))
    bm.faces.new((lo[0], up[0], up[1], lo[1]))
    bm.faces.new((lo[0], hi[0], up[0]))
    bm.faces.new((lo[1], up[1], hi[1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ramp = obj_from_bmesh(kit.unique("RAMP_"), bm, [kit.M["concrete"]], kit.colliders)
    ramp.display_type = "WIRE"
    ramp.hide_render = True
    # The last half tread, level with the floor it reaches.
    kit.collider("FLOOR", x0, x1, min(yb, y_high), max(yb, y_high), z1 - 0.25, z1)


# ---- Railings and frames ----

def railing(kit, coll, points, z, height=RAIL_H, mat=None, collide=True, post_every=1.2):
    """A steel pipe railing along the polyline `points` [(x, y)...] on a floor at z: posts, a
    top rail and a mid rail. A WALL_ box along each run fends the walker off (from the floor
    under it up through the rail)."""
    mat = mat or kit.M["steel"]
    r = 0.025
    rr = 0.018                  # the rails thinner than the posts: no faces shared with them
    posts = set()
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        length = math.hypot(bx - ax, by - ay)
        if length < 1e-4:
            continue
        along_x = abs(bx - ax) > abs(by - ay)
        n = max(1, round(length / post_every))
        for k in range(n + 1):
            t = k / n
            px, py = ax + (bx - ax) * t, ay + (by - ay) * t
            key = (round(px, 3), round(py, 3))
            if key in posts:        # a corner two runs share: one post
                continue
            posts.add(key)
            # Capped a centimetre over the top rail (and clear of a wall top at rail height).
            box(kit.unique(f"{coll.name}_post"), px - r, px + r, py - r, py + r, z, z + height + 0.01, mat, coll)
        for zr in (z + height - r, z + height * 0.5):
            if along_x:
                box(kit.unique(f"{coll.name}_rail"), min(ax, bx), max(ax, bx), ay - rr, ay + rr, zr - rr, zr + rr, mat, coll)
            else:
                box(kit.unique(f"{coll.name}_rail"), ax - rr, ax + rr, min(ay, by), max(ay, by), zr - rr, zr + rr, mat, coll)
        if collide:
            t = 0.05
            kit.collider("WALL", min(ax, bx) - t, max(ax, bx) + t, min(ay, by) - t, max(ay, by) + t,
                         z - 0.25, z + height)


def window_frame(kit, coll, axis, at, a0, a1, z0, z1, thickness, mullions=1, mat=None, glazing_bars=True):
    """A rusted steel window frame in an opening: the frame round it, `mullions` uprights and a
    transom, the glass long gone."""
    mat = mat or kit.M["steel"]
    f = 0.05
    d = 0.06
    h = thickness / 2

    def bar(b0, b1, c0, c1, depth=d):
        name = kit.unique(f"{coll.name}_frame")
        if axis == "x":
            box(name, b0, b1, at - depth / 2, at + depth / 2, c0, c1, mat, coll)
        else:
            box(name, at - depth / 2, at + depth / 2, b0, b1, c0, c1, mat, coll)

    # No two bars share a face (they'd flicker): the jambs full height, the head and foot
    # between them a little thinner, the mullions between those thinner again, the transom
    # thinnest, through the mullions.
    bar(a0, a0 + f, z0, z1)
    bar(a1 - f, a1, z0, z1)
    bar(a0 + f, a1 - f, z0, z0 + f, d - 0.006)
    bar(a0 + f, a1 - f, z1 - f, z1, d - 0.006)
    for k in range(1, mullions + 1):
        m = a0 + (a1 - a0) * k / (mullions + 1)
        bar(m - f / 2, m + f / 2, z0 + f, z1 - f, d - 0.012)
    if glazing_bars:
        zt = z0 + (z1 - z0) * 0.62
        bar(a0 + f, a1 - f, zt - f / 2 + 0.003, zt + f / 2 - 0.003, d - 0.018)
    # A concrete sill, a little proud of the wall outside, and a centimetre proud of it on top
    # and inside (flush, they'd flicker).
    name = kit.unique(f"{coll.name}_sill")
    if axis == "x":
        box(name, a0 - 0.04, a1 + 0.04, at - h - 0.05, at + h + 0.01, z0 - 0.06, z0 + 0.01, kit.M["concrete"], coll)
    else:
        box(name, at - h - 0.01, at + h + 0.05, a0 - 0.04, a1 + 0.04, z0 - 0.06, z0 + 0.01, kit.M["concrete"], coll)


def door_frame(kit, coll, axis, at, a0, a1, z0, z1, thickness, mat=None):
    """A steel door frame lining an opening (the door itself long gone)."""
    mat = mat or kit.M["steel"]
    f = 0.06
    h = thickness / 2 + 0.01

    def bar(b0, b1, c0, c1):
        name = kit.unique(f"{coll.name}_doorframe")
        if axis == "x":
            box(name, b0, b1, at - h, at + h, c0, c1, mat, coll)
        else:
            box(name, at - h, at + h, b0, b1, c0, c1, mat, coll)

    # The head between the jambs: no faces shared where they meet.
    bar(a0, a0 + f, z0, z1)
    bar(a1 - f, a1, z0, z1)
    bar(a0 + f, a1 - f, z1 - f, z1)


def debris(kit, coll, x0, x1, y0, y1, z, count, seed, mat=None, largest=0.25):
    """Broken concrete and fallen plaster on a floor: small tilted chunks too low to step over
    (no colliders)."""
    rng = random.Random(seed)
    mat = mat or kit.M["concrete"]
    for _ in range(count):
        s = rng.uniform(0.04, largest)
        cx, cy = rng.uniform(x0 + s, x1 - s), rng.uniform(y0 + s, y1 - s)
        hz = rng.uniform(0.02, min(0.08, s * 0.5))
        ob = box(kit.unique(f"{coll.name}_chunk"), cx - s / 2, cx + s / 2, cy - s * 0.35, cy + s * 0.35,
                 z - 0.01, z + hz, mat, coll)
        # Turned about its own middle, and tipped a little.
        a, tip = rng.uniform(0, math.pi), rng.uniform(-0.12, 0.12)
        ca, sa = math.cos(a), math.sin(a)
        for v in ob.data.vertices:
            dx, dy = v.co.x - cx, v.co.y - cy
            v.co.x, v.co.y = cx + dx * ca - dy * sa, cy + dx * sa + dy * ca
            v.co.z += tip * dx


def door(kit, coll, name, axis, at, hinge, far, z0, swing=(-90, 90), opened=0.0, mat=None, model=None,
         height=None):
    """A hinged steel door (DOOR_name): a leaf in the plane of the wall at `at` (along x for
    axis "x"), from `hinge` to `far` along the wall, standing on z0 + 1 cm under the frame's
    head (or reaching `height` above z0); its origin on the hinge line, so the engine turns it
    there (StructureModel.Door).
    Custom properties: how far it swings each way and where it stands open (degrees,
    counter-clockwise seen from above). One mesh: leaf, a kick plate, three hinge knuckles and
    a lever handle each side."""
    import bmesh
    from avgas_tank import obj_from_bmesh
    mat = mat or kit.M["door"]
    length = abs(far - hinge)
    s = 1.0 if far > hinge else -1.0
    half_t = 0.0225
    top = DOOR_H - 0.07 if height is None else height + 0.006   # the leaf's top: top - 0.006
    bm = bmesh.new()

    def piece(a0, a1, c0, c1, h0, h1):
        # a along the leaf from the hinge, c across the wall, h up from z0; to Blender axes
        # about the origin (the hinge at z0).
        r = bmesh.ops.create_cube(bm, size=1.0)
        for v in r["verts"]:
            a = a0 if v.co.x < 0 else a1
            c = c0 if v.co.y < 0 else c1
            h = h0 if v.co.z < 0 else h1
            if axis == "x":
                v.co.x, v.co.y = s * a, c
            else:
                v.co.x, v.co.y = c, s * a
            v.co.z = h

    piece(0.0, length, -half_t, half_t, 0.01, top)                       # the leaf
    # Kick plates on both faces, sunk a millimetre into the leaf (no faces shared with it).
    piece(0.05, length - 0.05, -half_t - 0.004, -half_t + 0.001, 0.04, 0.30)
    piece(0.05, length - 0.05, half_t - 0.001, half_t + 0.004, 0.04, 0.30)
    for h in (0.25, 1.05, top - 0.3):                                     # hinge knuckles
        piece(-0.012, 0.012, -0.012, 0.012, h, h + 0.12)
    for side in (-1, 1):                                                  # lever handles
        # A stem out of the leaf and a grip back towards the hinge, overlapping without a
        # shared face.
        c0, c1 = (half_t - 0.002, half_t + 0.06) if side > 0 else (-half_t - 0.06, -half_t + 0.002)
        piece(length - 0.09, length - 0.07, c0, c1, 1.0, 1.03)
        e0, e1 = (half_t + 0.045, half_t + 0.065) if side > 0 else (-half_t - 0.065, -half_t - 0.045)
        piece(length - 0.22, length - 0.075, e0, e1, 0.995, 1.035)
    if model is None:
        ob = obj_from_bmesh(f"DOOR_{name}", bm, [mat], coll)
    else:
        # The Meshy leaf (hinges on its +X edge) in place of the kit's: turned so they're at
        # its -X edge, from the hinge (x = 0) to the far jamb, as tall as the kit's leaf,
        # then turned (not mirrored, which would turn it inside out) along the wall.
        bm.free()
        me, _ = prop_mesh(model, (length, 0.045, top - 0.016), 180.0)
        from mathutils import Matrix
        lo_x = min(v.co.x for v in me.vertices)
        me.transform(Matrix.Translation((-lo_x, 0, 0.01)))
        turn = (0.0 if s > 0 else 180.0) if axis == "x" else (90.0 if s > 0 else -90.0)
        me.transform(Matrix.Rotation(math.radians(turn), 4, "Z"))
        me.name = f"DOOR_{name}"
        ob = bpy.data.objects.new(f"DOOR_{name}", me)
        ob["meshy"] = True
        coll.objects.link(ob)
    ob.location = (hinge, at, z0) if axis == "x" else (at, hinge, z0)
    ob["swing"] = [float(swing[0]), float(swing[1])]
    ob["open"] = float(opened)
    return ob
