"""Builds the airfield hangar from a Meshy model, saves it as models/hangar.blend and exports
it for the engine (Sources/IslandCore/Models/hangar.glb).

    blender -b --factory-startup --python models/hangar.py -- ~/JScottGraves/meshy/hangar-meshy.blend

The source is Meshy's textured export (about 3.96M triangles, three 2048² maps): whitewashed,
rust-streaked concrete-block walls with pilasters, a rusty corrugated-iron barrel roof, a front
gable clad in iron sheeting over a wide door with a rusty sliding leaf pushed aside at each
end. Meshy closed the door with a flat panel painted like a block wall behind it, and the
building is a closed shell with nothing inside. Import it once with `source(GLB, BLEND)` (or
`-- --source GLB BLEND`) to keep it as a .blend. Then:

  1. `high()`: Meshy's mesh, its UV-split vertices merged, fitted to the hangar's footprint
     (SPAN along X, DEPTH along Y) and squashed in height by SQUASH, its floor at z = 0 and
     centred; the floor faces deleted, the door panel cut out of the front wall (DOOR_HALF,
     DOOR_TOP) and the walls' bottom edge carried FOOTING below the floor.
  2. `low()`: a copy decimated to about TARGET triangles, in passes.
  3. `unwrap()`, `bake()`: new UVs (projected in metres, packed) and Meshy's maps baked onto them from
     the high mesh at SIZE² (base colour and metal-rough by an emission bake, the normal map
     by a tangent-space normal bake), JPEG in models/textures/hangar-*.jpg, read by the
     textured material `meshy_hangar`.
  4. `interior()`: the shell given a thickness (WALL) inwards: the inside of the walls and the
     underside of the roof are the outside's faces offset in, facing in, with the same UVs and
     maps; the cut edges (the door's jambs and head, the footing's bottom) are closed with
     `block` (the engine's concrete block), the inside skin `meshy_hangar_untraced` (drawn, not
     traced against); `split_long()` then splits the long slivers.
  5. `colliders()`: COL_ boxes for the side walls, the back wall and the two stubs either
     side of the door, each its own thin box (the walker can't cross a box's xy extent), in
     `colliders`.

Frame (docs/models.md): metres, +Z up, origin on the floor at the centre of the footprint,
the door towards -Y (the structure's +v; the engine turns the model round when the hangar's
door faces -v).
"""

import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.expanduser(
    "~/JScottGraves/island-walker-hangar/models")
sys.path.insert(0, HERE)
import export  # noqa: E402
from extinguisher_cart import high_maps, load_high, source, tris  # noqa: E402

NAME = "hangar"
SPAN = 28.0          # along X (the structure's u), over the roof's overhang and the cornices
DEPTH = 36.0         # along Y, door to back
SQUASH = 0.85        # height scale relative to the plan's (Meshy's walls stand tall)
TURN = 0.0           # degrees about +Z: Meshy's door already looks along -Y
# The door: Meshy's painted opening between the two rusty leaves, as fractions of the fitted
# span from the middle and of the fitted height from the floor (read off a front view).
DOOR_HALF = 0.368 / 1.458
DOOR_TOP = 0.383 / 0.759
SILL = (1.6, 0.6)    # the kerb across the door taken out: this deep in from the front, this high
FOOTING = 0.5        # walls carried below the floor (m)
WALL = 0.25          # the shell's thickness, inwards (m)
SMOOTH = 20.0        # degrees: sharper edges than this are shaded flat (walls, pilasters)
ROOF = 0.3           # the roof's thickness as a fraction of WALL: corrugated iron, not block
MAX_EDGE = 2.5       # metres: longer triangle edges are split (see split_long)
TARGET = 12000       # triangles of the outside, before the inside doubles them
SIZE = 2048
TEX = os.path.join(HERE, "textures")


def high(ob):
    """Merges the seam-split vertices, fits and stands the mesh, cuts the door and adds the
    footing. Returns the fitted sizes."""
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bm.transform(Matrix.Rotation(math.radians(TURN), 4, "Z") @ ob.matrix_world)
    lo = Vector([min(v.co[i] for v in bm.verts) for i in range(3)])
    hi = Vector([max(v.co[i] for v in bm.verts) for i in range(3)])
    size = hi - lo
    sx, sy = SPAN / size.x, DEPTH / size.y
    sz = SQUASH * (sx + sy) / 2
    centre = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    bm.transform(Matrix.Diagonal((sx, sy, sz, 1)) @ Matrix.Translation(-centre))
    height = size.z * sz
    print(f"high: Meshy's box {size.x:.3f} x {size.y:.3f} x {size.z:.3f} "
          f"(span:depth {size.x / size.y:.3f}, height:span {size.z / size.x:.3f}); "
          f"scales {sx:.3f} {sy:.3f} {sz:.3f}; fitted {SPAN} x {DEPTH} x {height:.2f} m")

    # The floor: faces looking down at the bottom, and the flat ones inside the walls near the
    # ground (the import's floor faces up, into the shell).
    def is_floor(f):
        c = f.calc_center_median()
        if f.normal.z < -0.9 and c.z < 0.05:
            return True
        # Inside the walls, everything low: the floor and a kerb Meshy ran round its edge.
        return c.z < 0.35 and abs(c.x) < SPAN / 2 - 0.8 and abs(c.y) < DEPTH / 2 - 0.8
    floor = [f for f in bm.faces if is_floor(f)]
    bmesh.ops.delete(bm, geom=floor, context="FACES")

    # The door: cut the front wall's faces along the opening's edges, then take the panel out.
    front_y = min(v.co.y for v in bm.verts if v.co.z < 1.0 and abs(v.co.x) < SPAN / 4)
    door_half, door_top = DOOR_HALF * SPAN, DOOR_TOP * height
    def front_faces():
        return [f for f in bm.faces if f.normal.y < -0.9 and all(v.co.y < front_y + 0.05 for v in f.verts)]
    def front_strip():
        return [f for f in bm.faces if f.calc_center_median().y < front_y + SILL[0]]
    for co, no in (((-door_half, 0, 0), (1, 0, 0)), ((door_half, 0, 0), (1, 0, 0)), ((0, 0, door_top), (0, 0, 1))):
        geom = front_strip() if no[0] else front_faces()
        edges = list({e for f in geom for e in f.edges})
        verts = list({v for f in geom for v in f.verts})
        bmesh.ops.bisect_plane(bm, geom=verts + edges + geom, plane_co=co, plane_no=no)
    panel = [f for f in front_faces()
             if abs(f.calc_center_median().x) < door_half and f.calc_center_median().z < door_top]
    bmesh.ops.delete(bm, geom=panel, context="FACES")
    # Meshy's plinth runs on across the opening as a kerb: gone, so the floor runs in level.
    kerb = [f for f in front_strip() if abs(f.calc_center_median().x) < door_half - 0.01
            and f.calc_center_median().z < SILL[1]]
    bmesh.ops.delete(bm, geom=kerb, context="FACES")
    panel += kerb
    print(f"high: door {2 * door_half:.2f} x {door_top:.2f} m cut ({len(panel)} faces), front wall at y {front_y:.2f}")

    # The footing: the open bottom edges of the walls carried straight down.
    # Not across the door's threshold: there the floor runs on in.
    # Taking the kerb out left the walls' inside open a little above the floor, along a
    # ragged edge: its vertices are brought down to the floor first.
    for v in bm.verts:
        if v.is_boundary and v.co.z < 0.6 and not (abs(v.co.x) < door_half - 0.01 and v.co.y < front_y + SILL[0]):
            v.co.z = 0.0
    bottom = [e for e in bm.edges if e.is_boundary and all(v.co.z < 0.02 for v in e.verts)
              and not all(abs(v.co.x) < door_half - 0.01 for v in e.verts)]
    ext = bmesh.ops.extrude_edge_only(bm, edges=bottom)
    new = [v for v in ext["geom"] if isinstance(v, bmesh.types.BMVert)]
    for v in new:
        v.co.z = -FOOTING
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    ob.matrix_world = Matrix.Identity(4)
    print(f"high: {len(me.polygons)} faces, {len(floor)} floor faces gone, footing under {len(bottom)} edges")
    return {"height": height, "door_half": door_half, "door_top": door_top, "front_y": front_y}


def low(hi_ob, target=TARGET, passes=(0.1, 0.25, 0.3)):
    """A decimated copy of the high mesh, about `target` triangles."""
    ob = hi_ob.copy()
    ob.data = hi_ob.data.copy()
    ob.name = "meshy_hangar"
    ob.data.name = "meshy_hangar"
    bpy.context.scene.collection.objects.link(ob)
    for ratio in list(passes) + [None]:
        n = tris(ob)
        r = ratio if ratio is not None else target / n
        if r >= 1:
            break
        mod = ob.modifiers.new("dec", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = r
        mod.use_collapse_triangulate = True
        with bpy.context.temp_override(object=ob, active_object=ob):
            bpy.ops.object.modifier_apply(modifier=mod.name)
        print(f"low: {n} -> {tris(ob)} triangles")
    return ob


def unwrap(ob, eaves):
    """UVs by projection, in metres, then packed: the barrel roof unrolled round its arch (one
    sheet), every other face projected on the plane its normal is closest to (walls, gables,
    pilasters' sides, the cornice's top and underside). Smart UV Project broke the decimated
    corrugations into thousands of slivers and left the walls a tenth of the atlas."""
    me = ob.data
    while me.uv_layers:
        me.uv_layers.remove(me.uv_layers[0])
    me.uv_layers.new(name="UVMap")
    bm = bmesh.new()
    bm.from_mesh(me)
    uv = bm.loops.layers.uv.active
    top = max(v.co.z for v in bm.verts)
    half = max(abs(v.co.x) for v in bm.verts if v.co.z > eaves + 0.3)
    ends = max(abs(v.co.y) for v in bm.verts)
    rise = top - eaves
    radius = (half * half + rise * rise) / (2 * rise)
    centre = top - radius
    # Faces of one class sharing an edge share their UVs (one island); classes are offset
    # far apart so their islands never touch before packing.
    for f in bm.faces:
        n = f.normal
        c = f.calc_center_median()
        # By place, not by normal: the corrugations tilt the roof's normals far along y.
        # The gables are the upright faces at either end.
        # (the front gable stands about 1 m in from the cornice's face)
        gable = abs(c.y) > ends - 2.5 and abs(n.y) > 0.8
        roof = c.z > eaves + 0.3 and n.z > -0.3 and not gable
        for loop in f.loops:
            p = loop.vert.co
            if roof:
                q = (math.atan2(p.x, p.z - centre) * radius, p.y)
                off = 0
            else:
                a = max(range(3), key=lambda i: abs(n[i]))
                side = 1 if n[a] > 0 else 0
                q = {0: (p.y, p.z), 1: (p.x, p.z), 2: (p.x, p.y)}[a]
                off = 1 + 2 * a + side
            loop[uv].uv = (q[0] + 200 * off, q[1])
    bm.to_mesh(me)
    bm.free()
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.scene.objects:
        o.select_set(o == ob)
    bpy.context.scene.tool_settings.use_uv_select_sync = True
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=True, scale=True, margin=0.002)
    bpy.ops.object.mode_set(mode="OBJECT")


def bake(hi_ob, lo_ob, cage=0.15):
    """Bakes base colour, metal-rough and normal from the high mesh onto the low one's UVs
    and writes them as JPEG; returns their paths."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = cage
    scene.render.bake.max_ray_distance = cage * 2
    scene.render.bake.margin = 6
    os.makedirs(TEX, exist_ok=True)
    paths = {k: os.path.join(TEX, f"{NAME}-{k}.jpg") for k in ("base", "mr", "normal")}

    srcs = high_maps(hi_ob)
    hnt = hi_ob.data.materials[0].node_tree
    hout = next(n for n in hnt.nodes if n.type == "OUTPUT_MATERIAL")
    bsdf_link = hout.inputs["Surface"].links[0].from_socket
    emit = hnt.nodes.new("ShaderNodeEmission")

    bake_mat = bpy.data.materials.new("bake_target")
    bake_mat.use_nodes = True
    bnt = bake_mat.node_tree
    target = bnt.nodes.new("ShaderNodeTexImage")
    lo_ob.data.materials.clear()
    lo_ob.data.materials.append(bake_mat)

    for o in scene.objects:
        o.select_set(o in (hi_ob, lo_ob))
    bpy.context.view_layer.objects.active = lo_ob

    out = {}
    for key in ("base", "mr", "normal"):
        im = bpy.data.images.new(f"{NAME}-{key}", SIZE, SIZE, alpha=False, float_buffer=(key != "base"))
        im.colorspace_settings.name = "sRGB" if key == "base" else "Non-Color"
        target.image = im
        bnt.nodes.active = target
        if key == "normal":
            hnt.links.new(bsdf_link, hout.inputs["Surface"])
            bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT")
        else:
            hnt.links.new(srcs[key].outputs["Color"], emit.inputs["Color"])
            hnt.links.new(emit.outputs[0], hout.inputs["Surface"])
            bpy.ops.object.bake(type="EMIT")
        px = np.empty(SIZE * SIZE * 4, np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape(SIZE, SIZE, 4)
        if key == "mr":
            px[:, :, 0] = 1.0    # red unused
        out[key] = px
        bpy.data.images.remove(im)
        print(f"bake: {key}")
    hnt.links.new(bsdf_link, hout.inputs["Surface"])
    hnt.nodes.remove(emit)
    for key, px in out.items():
        write(px, paths[key], "sRGB" if key == "base" else "Non-Color")
    lo_ob.data.materials.clear()
    bpy.data.materials.remove(bake_mat)
    return paths


def write(px, path, colorspace):
    im = bpy.data.images.new(os.path.basename(path), SIZE, SIZE, alpha=False)
    im.colorspace_settings.name = colorspace
    im.pixels.foreach_set(np.ascontiguousarray(px, np.float32).ravel())
    im.filepath_raw = path
    im.file_format = "JPEG"
    im.save(filepath=path, quality=88)
    bpy.data.images.remove(im)


def material(paths):
    """meshy_hangar: Principled BSDF fed by the three baked maps."""
    m = bpy.data.materials.get("meshy_hangar") or bpy.data.materials.new("meshy_hangar")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])

    def tex(key, colorspace, y):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.location = (-700, y)
        im = bpy.data.images.load(paths[key], check_existing=True)
        im.colorspace_settings.name = colorspace
        n.image = im
        return n

    base = tex("base", "sRGB", 300)
    nt.links.new(base.outputs["Color"], bsdf.inputs["Base Color"])
    mr = tex("mr", "Non-Color", 0)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-350, 0)
    nt.links.new(mr.outputs["Color"], sep.inputs[0])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    normal = tex("normal", "Non-Color", -300)
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.location = (-350, -300)
    nt.links.new(normal.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def interior(ob, eaves):
    """Thickens the shell inwards by WALL (the roof by ROOF of that): the inside faces carry
    the outside's UVs and maps, in `meshy_hangar_untraced` (drawn, but not traced against:
    the outside already stops the sun and the lamps, and leaving the inside out of the rays'
    triangles took about 3 ms off the lamps' rays inside at night); the rim, round the door
    and along the footing, is `block` (the roof's openings have no open edges: Meshy framed
    them shut)."""
    rim = bpy.data.materials.get("block_rim") or bpy.data.materials.new("block_rim")
    ob.data.materials.append(rim)
    inside = ob.data.materials[0].copy()
    inside.name = "meshy_hangar_untraced"
    ob.data.materials.append(inside)
    group = ob.vertex_groups.new(name="thickness")
    for v in ob.data.vertices:
        group.add([v.index], ROOF if v.co.z > eaves + 0.3 else 1.0, "REPLACE")
    mod = ob.modifiers.new("inside", "SOLIDIFY")
    mod.vertex_group = group.name
    mod.thickness_vertex_group = ROOF
    mod.thickness = WALL
    mod.offset = -1.0
    # Even offset throws spikes kilometres out at the decimated mesh's sliver corners.
    mod.use_even_offset = False
    mod.use_quality_normals = True
    mod.use_rim = True
    mod.use_rim_only = False
    mod.material_offset = 2
    mod.material_offset_rim = 1
    with bpy.context.temp_override(object=ob, active_object=ob):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    ob.vertex_groups.remove(ob.vertex_groups["thickness"])
    co = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    print(f"interior: extent {co.min(0)} .. {co.max(0)}")
    print(f"interior: {tris(ob)} triangles with the inside")


def split_long(ob, longest=MAX_EDGE):
    """Splits every triangle edge longer than `longest`. Collapse decimation leaves slivers
    running the length of a wall or round the arch; their bounding boxes span the building,
    so every ray traced inside it (sun shadows, lamps) tested hundreds of them: the sun's rays
    cost three times the procedural hangar's from inside until they were split."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    before = len(bm.faces)
    for _ in range(8):
        long = [e for e in bm.edges if e.calc_length() > longest]
        if not long:
            break
        bmesh.ops.subdivide_edges(bm, edges=long, cuts=1, use_grid_fill=False)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bm.to_mesh(ob.data)
    bm.free()
    print(f"split: {before} -> {tris(ob)} triangles, no edge over {longest} m")


def colliders(fit):
    """COL_ boxes: both side walls, the back wall and the stubs either side of the door, each
    its own thin box from the footing to the eaves."""
    coll = bpy.data.collections.get("colliders") or bpy.data.collections.new("colliders")
    if coll.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(coll)
    hs, hd, t = SPAN / 2, DEPTH / 2, 0.7
    front = fit["front_y"]
    top = fit["eaves"]
    boxes = {
        "COL_wall_left": ((-hs, -hd), (-hs + t, hd)),
        "COL_wall_right": ((hs - t, -hd), (hs, hd)),
        "COL_wall_back": ((-hs, hd - t), (hs, hd)),
        "COL_door_left": ((-hs, front), (-fit["door_half"], front + t)),
        "COL_door_right": ((fit["door_half"], front), (hs, front + t)),
    }
    for name, (lo, hi) in boxes.items():
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(hi[0] - lo[0], hi[1] - lo[1], top + FOOTING), verts=bm.verts)
        bmesh.ops.translate(bm, vec=((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (top - FOOTING) / 2), verts=bm.verts)
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(name, me)
        coll.objects.link(ob)
        ob.display_type = "WIRE"
        ob.hide_render = True
    print(f"colliders: {len(boxes)} boxes to {top:.2f} m")


def eaves(ob, hs=SPAN / 2):
    """The side walls' top: the highest vertex within 1 m of either side's outer face that is
    still below the roof's springing (the cornice's top)."""
    zs = [v.co.z for v in ob.data.vertices if abs(v.co.x) > hs - 1.0]
    return max(zs)


def build(meshy_blend, target=TARGET):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    hi_ob = load_high(meshy_blend)
    fit = high(hi_ob)
    fit["eaves"] = eaves(hi_ob)
    lo_ob = low(hi_ob, target)
    unwrap(lo_ob, fit["eaves"])
    # Shading first: the normal map is baked against the low mesh's own normals.
    bpy.context.view_layer.objects.active = lo_ob
    for o in bpy.context.scene.objects:
        o.select_set(o == lo_ob)
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(SMOOTH))
    # Walls, gables and cornices flat: the decimated walls' big triangles meet slivers at
    # shallow creases, and smooth normals across them shade whole triangles light or dark.
    for p in lo_ob.data.polygons:
        if p.center.z < fit["eaves"] + 0.3 or abs(p.normal.z) < 0.3 and abs(p.center.y) > DEPTH / 2 - 0.8:
            p.use_smooth = False
    paths = bake(hi_ob, lo_ob)
    lo_ob.data.materials.append(material(paths))
    hm = hi_ob.data
    bpy.data.objects.remove(hi_ob)
    bpy.data.meshes.remove(hm)
    bpy.data.orphans_purge(do_recursive=True)
    interior(lo_ob, fit["eaves"])
    split_long(lo_ob)
    colliders(fit)
    for im in bpy.data.images:
        im.filepath = bpy.path.relpath(im.filepath, start=HERE)
    top = max(v.co.z for v in lo_ob.data.vertices)
    print(f"fit: eaves {fit['eaves']:.2f} m, ridge {top:.2f} m (rise {top - fit['eaves']:.2f}), "
          f"door {2 * fit['door_half']:.2f} x {fit['door_top']:.2f} m")
    print(f"low: {tris(lo_ob)} triangles")
    return lo_ob


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if argv and argv[0] == "--source":
        source(os.path.expanduser(argv[1]), os.path.expanduser(argv[2]))
        raise SystemExit(0)
    meshy = os.path.expanduser(argv[0] if argv else "~/JScottGraves/meshy/hangar-meshy.blend")
    build(meshy)
    blend = os.path.join(HERE, f"{NAME}.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend, relative_remap=True)
    export.export(os.path.join(HERE, "..", "Sources", "IslandCore", "Models", f"{NAME}.glb"))
