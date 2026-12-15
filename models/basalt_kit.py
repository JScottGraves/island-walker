"""Builds the basalt rock kit: pieces a heightfield can't make (overhanging flow ledges, dike
fins, pinnacles, columns, jointed outcrops), scattered by the engine over bare rock on crests
and cliff tops (research/pali-rock.md, option F). Saves models/basalt-kit.blend and exports
Sources/IslandCore/Models/basalt-kit.glb.

    blender -b --factory-startup --python models/basalt_kit.py

Each piece is one mesh named after it (ledge-a, fin-a, ...) with a coarser copy for far off
(NAME-lod1), both in the `rock` material: the engine shades them as it does bare rock, with
the same textures, so they match the ground they stand in. Its colliders (COL_NAME.k, the
blocks' footprints, as tall as the rock over them) let the walker climb onto low ones and
keep it out of tall ones.

Frame (docs/models.md): metres, +Z up, origin at the piece's centre on the ground it stands
on; +X along the ridge or the face (the engine turns it to the ridge's line); the front (-Y)
looks down the fall line, so ledges overhang towards -Y. Everything below z = 0 is the base
the engine sinks into the ground (SINK, 3 m), so no piece floats on a slope.

Built step by step (each a function below) so it can also be run piece by piece in an open
Blender through the MCP server: `setup()`, then the pieces (`ledges()`, `fins()`,
`pinnacles()`, `columns()`, `outcrops()`), then `finish()`.
"""

import math
import os
import random
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.expanduser(
    "~/JScottGraves/island-walker-rock2/models")
sys.path.insert(0, HERE)

NAME = "basalt-kit"
SINK = 3.0              # metres of each piece below its ground line (it stands on slopes)
SPACING = 14.0          # between pieces along +X in the .blend (contact sheet)
TRIS = 1400             # target triangles of a piece up close
TRIS_LOD1 = 260         # and far off

PIECES = []             # (name, object) in build order
FOOTPRINTS = []         # the blocks' footprints (cx, cy, half x, half y) as a piece is built


def setup():
    """An empty scene (without resetting the open Blender: that would drop the MCP add-on)."""
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.textures):
        for d in list(coll):
            if d.users == 0:
                coll.remove(d)
    PIECES.clear()
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    rock_material()


def rock_material():
    m = bpy.data.materials.get("rock") or bpy.data.materials.new("rock")
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.05, 0.048, 0.045, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.9
    return m


# ---- Building blocks ----

def box(bm, centre, size, turn=0.0, tilt=(0.0, 0.0)):
    """A box into bmesh `bm`: centre, size (x, y, z), turned about z and tilted (x, y) in radians."""
    m = (Matrix.Translation(Vector(centre)) @ Matrix.Rotation(turn, 4, 'Z') @ Matrix.Rotation(tilt[0], 4, 'X')
         @ Matrix.Rotation(tilt[1], 4, 'Y') @ Matrix.Diagonal((*size, 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=m)
    c, s = abs(math.cos(turn)), abs(math.sin(turn))
    FOOTPRINTS.append((centre[0], centre[1], (c * size[0] + s * size[1]) / 2, (s * size[0] + c * size[1]) / 2))


def prism(bm, centre, radius, height, sides=6, turn=0.0, taper=1.0, tilt=(0.0, 0.0)):
    """A column of `sides` faces standing on centre's z, its top radius × taper."""
    m = (Matrix.Translation(Vector(centre)) @ Matrix.Rotation(tilt[0], 4, 'X') @ Matrix.Rotation(tilt[1], 4, 'Y')
         @ Matrix.Rotation(turn, 4, 'Z') @ Matrix.Translation((0, 0, height / 2)))
    bmesh.ops.create_cone(bm, cap_ends=True, segments=sides, radius1=radius, radius2=radius * taper,
                          depth=height, matrix=m)
    FOOTPRINTS.append((centre[0], centre[1], radius * 0.85, radius * 0.85))


def piece(name, build, seed, voxel=0.14, chips=0.10, cracks=0.22, whole=False):
    """A piece from blocks: `build(bm, rnd)` adds them, then they're fused (voxel remesh),
    weathered (cracks along cooling joints, chipped edges), cut down to TRIS, and given a
    coarse copy NAME-lod1. Laid out along +X for the contact sheet. Its colliders are the
    blocks' footprints (`whole`: one round them all)."""
    rnd = random.Random(seed)
    bm = bmesh.new()
    FOOTPRINTS.clear()
    build(bm, rnd)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.location.x = SPACING * len(PIECES)
    me.materials.append(rock_material())
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.view_layer.objects:
        o.select_set(o == ob)

    remesh = ob.modifiers.new("fuse", 'REMESH')
    remesh.mode = 'VOXEL'
    remesh.voxel_size = voxel
    # Weathering: the blocks' straight faces bulged and slumped over a couple of metres.
    slump = bpy.data.textures.new(f"{name}-slump", 'CLOUDS')
    slump.noise_scale = 2.2
    slump.noise_depth = 1
    d0 = ob.modifiers.new("slump", 'DISPLACE')
    d0.texture = slump
    d0.texture_coords = 'GLOBAL'
    d0.strength = 0.5
    # Cooling joints: Voronoi cells' edges pushed in.
    joints = bpy.data.textures.new(f"{name}-joints", 'VORONOI')
    joints.distance_metric = 'DISTANCE'
    joints.color_mode = 'INTENSITY'
    joints.noise_intensity = 1.0
    joints.weight_1, joints.weight_2 = -1.0, 1.0
    joints.noise_scale = 1.4 + rnd.random() * 0.6
    d1 = ob.modifiers.new("joints", 'DISPLACE')
    d1.texture = joints
    d1.texture_coords = 'GLOBAL'
    d1.strength = cracks
    d1.mid_level = 0.25
    # Chips: fine noise.
    chip = bpy.data.textures.new(f"{name}-chips", 'CLOUDS')
    chip.noise_scale = 0.35
    chip.noise_depth = 3
    chip.noise_basis = 'VORONOI_F2'
    d2 = ob.modifiers.new("chips", 'DISPLACE')
    d2.texture = chip
    d2.texture_coords = 'GLOBAL'
    d2.strength = chips
    for mod in list(ob.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    lod1 = ob.copy()
    lod1.data = ob.data.copy()
    lod1.name = lod1.data.name = f"{name}-lod1"
    bpy.context.scene.collection.objects.link(lod1)
    lod1.location.y = -SPACING
    for target, o in ((TRIS, ob), (TRIS_LOD1, lod1)):
        tris = sum(len(p.vertices) - 2 for p in o.data.polygons)
        dec = o.modifiers.new("cut", 'DECIMATE')
        dec.ratio = min(1.0, target / max(tris, 1))
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.modifier_apply(modifier="cut")
        o.data.shade_flat()
    colliders(name, ob.location.x, whole)
    PIECES.append((name, ob))
    return ob


def colliders(name, x0, whole):
    """COL_NAME.k: a box over each footprint (or one round them all), from below the ground
    line to just above it; the engine raises each to the top of the rock standing in it."""
    prints = FOOTPRINTS
    if whole:
        lo_x = min(c[0] - c[2] for c in prints); hi_x = max(c[0] + c[2] for c in prints)
        lo_y = min(c[1] - c[3] for c in prints); hi_y = max(c[1] + c[3] for c in prints)
        prints = [((lo_x + hi_x) / 2, (lo_y + hi_y) / 2, (hi_x - lo_x) / 2, (hi_y - lo_y) / 2)]
    for k, (cx, cy, hx, hy) in enumerate(prints):
        bm = bmesh.new()
        m = Matrix.Translation((x0 + cx, cy, -SINK / 2 + 0.05)) @ Matrix.Diagonal((2 * hx, 2 * hy, SINK + 0.1, 1.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=m)
        me = bpy.data.meshes.new(f"COL_{name}.{k}")
        bm.to_mesh(me)
        bm.free()
        col = bpy.data.objects.new(f"COL_{name}.{k}", me)
        col.display_type = 'WIRE'
        col.hide_render = False
        bpy.context.scene.collection.objects.link(col)


# ---- The pieces ----

def ledges():
    """Overhanging flow ledges: two or three flows stacked, each upper one reaching out over
    the one below towards -Y (the lower flow eroded back), the base sunk SINK."""
    def ledge_a(bm, rnd):
        box(bm, (0, 0.8, -SINK / 2 + 0.3), (6.0, 3.4, SINK + 0.6))
        box(bm, (0.2, 0.2, 1.05), (5.6, 3.2, 1.1), turn=0.03)
        box(bm, (-0.1, -0.7, 2.0), (6.2, 3.6, 0.85), turn=-0.04, tilt=(0.05, 0.0))
    piece("ledge-a", ledge_a, 1)

    def ledge_b(bm, rnd):
        box(bm, (0, 1.0, -SINK / 2 + 0.4), (9.0, 4.0, SINK + 0.8))
        box(bm, (-0.6, 0.3, 1.4), (8.0, 3.4, 1.3), turn=0.05)
        box(bm, (0.4, -0.9, 2.5), (8.6, 3.8, 0.9), turn=-0.02, tilt=(0.06, 0.02))
        box(bm, (1.5, -0.2, 3.3), (4.0, 2.4, 0.8), turn=0.12)
    piece("ledge-b", ledge_b, 2)

    def ledge_c(bm, rnd):
        # A single big slab shelf cantilevered off a sloping footing: the classic overhang.
        box(bm, (0, 1.2, -SINK / 2 + 0.6), (5.0, 3.0, SINK + 1.2))
        box(bm, (0, -0.4, 1.7), (5.4, 4.6, 0.7), tilt=(-0.04, 0.0))
    piece("ledge-c", ledge_c, 3)


def fins():
    """Dike fins: walls of harder rock a metre or so thick standing proud along the rift, with
    a broken, jagged crest."""
    def fin(bm, rnd, length, height, thick):
        x = -length / 2
        while x < length / 2:
            w = rnd.uniform(1.0, 2.2)
            h = height * rnd.uniform(0.6, 1.0)
            box(bm, (x + w / 2, rnd.uniform(-0.15, 0.15), (h - SINK) / 2), (w * 1.05, thick * rnd.uniform(0.85, 1.1), h + SINK),
                turn=rnd.uniform(-0.06, 0.06), tilt=(rnd.uniform(-0.05, 0.05), 0.0))
            x += w
    piece("fin-a", lambda bm, rnd: fin(bm, rnd, 8.0, 4.2, 1.3), 11, cracks=0.18, whole=True)
    piece("fin-b", lambda bm, rnd: fin(bm, rnd, 5.0, 2.8, 1.1), 12, cracks=0.18, whole=True)


def pinnacles():
    """Pinnacles: a tapering stack of jointed drums, the top broken off."""
    def pinnacle(bm, rnd, base, height):
        z, r = -SINK, base
        while z < height:
            h = rnd.uniform(1.0, 2.0)
            prism(bm, (rnd.uniform(-0.1, 0.1), rnd.uniform(-0.1, 0.1), z), r, h + 0.05, sides=rnd.choice((5, 6, 7)),
                  turn=rnd.uniform(0, 1), taper=0.92)
            z += h
            r *= rnd.uniform(0.82, 0.92)
    piece("pinnacle-a", lambda bm, rnd: pinnacle(bm, rnd, 1.6, 8.0), 21, voxel=0.12, whole=True)
    piece("pinnacle-b", lambda bm, rnd: pinnacle(bm, rnd, 1.1, 5.0), 22, voxel=0.11, whole=True)


def columns():
    """A cluster of columnar-jointed basalt: hexagonal columns of different heights."""
    def cluster(bm, rnd):
        r = 0.45
        for i in range(-2, 3):
            for j in range(-1, 2):
                x = (i + 0.5 * (j % 2)) * r * 1.73
                y = j * r * 1.5
                h = rnd.uniform(0.8, 3.2) * (1.0 - 0.15 * abs(i))
                prism(bm, (x, y, -SINK), r * 0.98, h + SINK, sides=6, turn=0.0, tilt=(0.0, 0.04))
    piece("columns-a", cluster, 31, voxel=0.08, chips=0.05, cracks=0.06)


def outcrops():
    """Jointed outcrops: a few blocks heaved against one another, and a lone boulder."""
    def blocks(bm, rnd, count, spread, size):
        for _ in range(count):
            s = [size * rnd.uniform(0.6, 1.2) for _ in range(3)]
            s[2] *= 0.7
            box(bm, (rnd.uniform(-spread, spread), rnd.uniform(-spread, spread) * 0.7, s[2] / 2 - 0.6), s,
                turn=rnd.uniform(0, math.pi), tilt=(rnd.uniform(-0.25, 0.25), rnd.uniform(-0.25, 0.25)))
        # The footing the blocks were heaved from, down to the base.
        footing = FOOTPRINTS[:]
        box(bm, (0, 0, -SINK / 2 - 0.3), (spread * 1.6, spread * 1.1, SINK))
        FOOTPRINTS[:] = footing
    piece("outcrop-a", lambda bm, rnd: blocks(bm, rnd, 5, 1.6, 2.6), 41)
    piece("outcrop-b", lambda bm, rnd: blocks(bm, rnd, 7, 2.6, 2.2), 42)

    def boulder(bm, rnd):
        m = Matrix.Translation((0, 0, 0.3)) @ Matrix.Diagonal((1.5, 1.2, 1.0, 1.0))
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.3, matrix=m)
        box(bm, (0, 0, -SINK / 2 - 0.2), (2.6, 2.0, SINK))
        FOOTPRINTS.clear()
        FOOTPRINTS.append((0.0, 0.0, 1.5 * 1.3 * 0.8, 1.2 * 1.3 * 0.8))
    piece("boulder-a", boulder, 51, chips=0.18, cracks=0.3, whole=True)


def build_all():
    setup()
    ledges()
    fins()
    pinnacles()
    columns()
    outcrops()


def finish():
    path = os.path.join(HERE, f"{NAME}.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    import export
    export.export(os.path.join(HERE, "..", "Sources", "IslandCore", "Models", f"{NAME}.glb"))


if __name__ == "__main__" and bpy.app.background:
    build_all()
    finish()


def contact_sheet(folder, lod=False):
    """Workbench renders of each piece (or its lod1) in three-quarter view from the front and a
    little above, into folder/NAME.png, for a contact sheet."""
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.shading.light = 'STUDIO'
    scene.display.shading.show_cavity = True
    scene.display.shading.cavity_type = 'BOTH'
    scene.display.shading.show_shadows = True
    scene.display.shading.color_type = 'SINGLE'
    scene.display.shading.single_color = (0.42, 0.40, 0.38)
    scene.render.resolution_x, scene.render.resolution_y = 640, 640
    scene.render.film_transparent = False
    cam = bpy.data.objects.get("sheet-camera")
    if cam is None:
        cam = bpy.data.objects.new("sheet-camera", bpy.data.cameras.new("sheet-camera"))
        scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.type = 'PERSP'
    cam.data.lens = 50
    meshes = [o for o in scene.objects if o.type == 'MESH']
    for name, ob in PIECES:
        target = bpy.data.objects[f"{name}-lod1"] if lod else ob
        for o in meshes:
            o.hide_render = o != target
        corners = [target.matrix_world @ Vector(c) for c in target.bound_box]
        lo = Vector((min(c.x for c in corners), min(c.y for c in corners), 0.0))
        hi = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
        centre = (lo + hi) / 2
        size = max((hi - lo).length, 3.0)
        d = Vector((-0.55, -1.0, 0.45)).normalized()
        cam.location = centre + d * size * 1.7
        cam.rotation_euler = (centre - cam.location).to_track_quat('-Z', 'Y').to_euler()
        scene.render.filepath = os.path.join(folder, f"{name}{'-lod1' if lod else ''}.png")
        bpy.ops.render.render(write_still=True)
    for o in meshes:
        o.hide_render = False
