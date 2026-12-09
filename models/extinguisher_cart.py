"""Builds the wheeled fire extinguisher cart beside the apron floodlight from a Meshy model,
saves it as models/extinguisher-cart.blend and exports it for the engine.

    blender -b --factory-startup --python models/extinguisher_cart.py -- ~/JScottGraves/meshy/extinguisher-cart-meshy.blend

The source is Meshy's textured export (about 894k triangles, 2048² maps): a sun-faded red
150 lb dry-chemical extinguisher strapped to a rusty two-wheeled hand truck with a coiled
hose. Import it once with `source(GLB, BLEND)` (or `-- --source GLB BLEND`) to keep it as a
.blend. Then:

  1. `high()`: Meshy's mesh, its UV-split vertices merged (the glTF import splits every UV
     seam, which leaves 722 loose pieces for the decimator to tear apart), turned so the
     cylinder and hose face -Y, scaled to HEIGHT and stood on the floor, centred on its
     footprint.
  2. `low()`: a copy decimated to about TARGET triangles. Collapsing in one go eats the thin
     parts (frame tubes, handle, hose): the copy is decimated in a few passes, the
     triangle-count target reached last.
  3. `unwrap()`, `bake()`: new UVs on the low mesh (Smart UV Project) and Meshy's maps baked
     onto them from the high mesh at SIZE²: base colour and the packed metal-rough map
     through an emission bake, the normal map as a tangent-space normal bake (the high
     mesh's shape plus its own normal map). JPEG files in models/textures/extcart-*.jpg,
     read by a textured material `meshy_extcart`.
  4. `collider()`: a COL_ box round the cart, in `colliders`; it's about 1.35 m tall.

Frame (docs/models.md): metres, +Z up, origin on the floor at the centre of the footprint,
front (cylinder, hose and label) towards -Y, the handle and wheels behind (+Y).
"""

import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.expanduser(
    "~/JScottGraves/island-walker-extcart/models")
sys.path.insert(0, HERE)
import export  # noqa: E402

NAME = "extinguisher-cart"
HEIGHT = 1.35        # floor to the top of the handle (a 150 lb wheeled unit)
TURN = 90.0          # degrees about +Z: Meshy's front looks along -X
TARGET = 5500        # triangles
SIZE = 1024
TEX = os.path.join(HERE, "textures")


def source(glb, blend):
    """Meshy's .glb as it came, saved as a .blend (images packed)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)
    for im in bpy.data.images:
        if not im.packed_file:
            im.pack()
    bpy.ops.wm.save_as_mainfile(filepath=blend)


def load_high(blend):
    """Appends Meshy's mesh and material from the source .blend."""
    with bpy.data.libraries.load(blend) as (src, dst):
        dst.objects = [n for n in src.objects]
    ob = next(o for o in dst.objects if o.type == "MESH")
    bpy.context.scene.collection.objects.link(ob)
    ob.name = "meshy_high"
    return ob


def high(ob):
    """Merges the seam-split vertices, turns, scales and stands the mesh on the floor."""
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    m = Matrix.Rotation(math.radians(TURN), 4, "Z") @ ob.matrix_world
    bm.transform(m)
    lo = Vector([min(v.co[i] for v in bm.verts) for i in range(3)])
    hi = Vector([max(v.co[i] for v in bm.verts) for i in range(3)])
    s = HEIGHT / (hi.z - lo.z)
    centre = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    bm.transform(Matrix.Scale(s, 4) @ Matrix.Translation(-centre))
    bm.to_mesh(me)
    bm.free()
    ob.matrix_world = Matrix.Identity(4)
    for p in me.polygons:
        p.use_smooth = True
    print(f"high: scale {s:.4f}, footprint {(hi.x - lo.x) * s:.3f} x {(hi.y - lo.y) * s:.3f} m, "
          f"{len(me.polygons)} faces")
    return s


def tris(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def low(hi_ob, target=TARGET, passes=(0.25, 0.25, 0.3)):
    """A decimated copy of the high mesh, about `target` triangles."""
    ob = hi_ob.copy()
    ob.data = hi_ob.data.copy()
    ob.name = "meshy_extcart"
    ob.data.name = "meshy_extcart"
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


def unwrap(ob):
    me = ob.data
    while me.uv_layers:
        me.uv_layers.remove(me.uv_layers[0])
    me.uv_layers.new(name="UVMap")
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.scene.objects:
        o.select_set(o == ob)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.004, area_weight=0.0,
                             scale_to_bounds=True)
    bpy.ops.object.mode_set(mode="OBJECT")


def high_maps(hi_ob):
    """Meshy's material's image nodes by role: base, mr (metal-rough), normal."""
    nt = hi_ob.data.materials[0].node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    def feeding(sock):
        n = sock.links[0].from_node
        while n.type != "TEX_IMAGE":
            n = n.inputs[0].links[0].from_node if n.type == "SEPARATE_COLOR" else n.inputs["Color"].links[0].from_node
        return n
    return {"base": feeding(bsdf.inputs["Base Color"]), "mr": feeding(bsdf.inputs["Roughness"]),
            "normal": feeding(bsdf.inputs["Normal"])}


def bake(hi_ob, lo_ob, cage=0.02):
    """Bakes base colour, metal-rough and normal from the high mesh onto the low one's UVs
    and writes them as JPEG; returns their paths."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = cage
    scene.render.bake.max_ray_distance = cage * 2
    scene.render.bake.margin = 8
    os.makedirs(TEX, exist_ok=True)
    paths = {k: os.path.join(TEX, f"extcart-{k}.jpg") for k in ("base", "mr", "normal")}

    srcs = high_maps(hi_ob)
    hm = hi_ob.data.materials[0]
    hnt = hm.node_tree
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
        cs = "sRGB" if key == "base" else "Non-Color"
        im = bpy.data.images.new(f"extcart-{key}", SIZE, SIZE, alpha=False, float_buffer=(key != "base"))
        im.colorspace_settings.name = cs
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
            px[:, :, 0] = 1.0    # red unused (glTF: occlusion only if referenced)
        out[key] = px
        bpy.data.images.remove(im)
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
    bpy.context.scene.render.image_settings.quality = 90
    im.save(filepath=path, quality=90)
    bpy.data.images.remove(im)


def material(paths):
    """meshy_extcart: Principled BSDF fed by the three baked maps (as in meshy_textures.py)."""
    m = bpy.data.materials.get("meshy_extcart") or bpy.data.materials.new("meshy_extcart")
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


def collider(lo_ob):
    """COL_cart: a box round the cart's footprint, as tall as it is."""
    coll = bpy.data.collections.get("colliders") or bpy.data.collections.new("colliders")
    if coll.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(coll)
    vs = [v.co for v in lo_ob.data.vertices]
    lo = Vector([min(v[i] for v in vs) for i in range(3)])
    hi = Vector([max(v[i] for v in vs) for i in range(3)])
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(hi.x - lo.x, hi.y - lo.y, hi.z), verts=bm.verts)
    bmesh.ops.translate(bm, vec=((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, hi.z / 2), verts=bm.verts)
    me = bpy.data.meshes.new("COL_cart")
    bm.to_mesh(me)
    ob = bpy.data.objects.new("COL_cart", me)
    coll.objects.link(ob)
    ob.display_type = "WIRE"
    ob.hide_render = True
    print(f"collider: {hi.x - lo.x:.2f} x {hi.y - lo.y:.2f} x {hi.z:.2f} m")
    return ob


def build(meshy_blend, target=TARGET):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    hi_ob = load_high(meshy_blend)
    high(hi_ob)
    lo_ob = low(hi_ob, target)
    unwrap(lo_ob)
    paths = bake(hi_ob, lo_ob)
    for p in lo_ob.data.polygons:
        p.use_smooth = True
    lo_ob.data.materials.append(material(paths))
    # The high mesh stays in Meshy's .blend; the repo's keeps the game model only.
    hm = hi_ob.data
    bpy.data.objects.remove(hi_ob)
    bpy.data.meshes.remove(hm)
    bpy.data.orphans_purge(do_recursive=True)
    collider(lo_ob)
    for im in bpy.data.images:
        im.filepath = bpy.path.relpath(im.filepath, start=HERE)
    print(f"low: {tris(lo_ob)} triangles")
    return lo_ob


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if argv and argv[0] == "--source":
        source(os.path.expanduser(argv[1]), os.path.expanduser(argv[2]))
        raise SystemExit(0)
    meshy = os.path.expanduser(argv[0] if argv else "~/JScottGraves/meshy/extinguisher-cart-meshy.blend")
    build(meshy)
    blend = os.path.join(HERE, f"{NAME}.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend, relative_remap=True)
    export.export(os.path.join(HERE, "..", "Sources", "IslandCore", "Models", f"{NAME}.glb"))
