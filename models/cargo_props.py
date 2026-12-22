"""Builds the cargo props on the apron that the walker climbs (a wooden crate, a 20 ft
shipping container, a stack of pallets) from Meshy models, saves each as models/NAME.blend
and exports it for the engine.

    blender -b --factory-startup --python models/cargo_props.py -- PROP ~/JScottGraves/meshy/PROP-meshy.blend
    blender -b --factory-startup --python models/cargo_props.py -- --source GLB BLEND

PROP is one of PROPS' keys. Each source is Meshy's textured export (image to 3D from a
Nano Banana Pro picture, Meshy 7.5); import it once with `--source GLB BLEND` to keep it as a
.blend. Then, as for the extinguisher cart (extinguisher_cart.py):

  1. `high()`: Meshy's mesh, its UV-split vertices merged, turned so its length runs along X
     (the structure's axis), and scaled on each axis to the prop's exact size: the walker
     climbs these by their colliders, so the drawn box and its collider must agree. Stood on
     the floor, centred on its footprint.
  2. `low()`: decimated in passes to about the prop's triangle budget.
  3. `unwrap()`, `bake()`: new UVs and Meshy's maps baked onto them at the prop's size:
     models/textures/NAME-{base,mr,normal}.jpg, a textured material `meshy_NAME`.
  4. `collider()`: one COL_ box, exactly the prop's size.

Frame (docs/models.md): metres, +Z up, origin on the floor at the centre of the footprint,
length along X.
"""

import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.expanduser(
    "~/JScottGraves/island-walker/models")
sys.path.insert(0, HERE)
import export  # noqa: E402

TEX = os.path.join(HERE, "textures")

# length (X), width (Y), height (Z) in metres; `turn`: degrees about +Z putting Meshy's longest
# side along X (None: whichever horizontal side is longer); triangles; texture size.
PROPS = {
    # A big export crate: planks, diagonal bracing, steel corner brackets.
    "cargo-crate": dict(size=(1.5, 1.2, 1.2), turn=None, tris=3000, tex=1024),
    # ISO 20 ft general-purpose container: 6.058 x 2.438 x 2.591 m.
    "shipping-container": dict(size=(6.058, 2.438, 2.591), turn=None, tris=6000, tex=2048),
    # Six 1.2 m pallets piled up.
    "pallet-stack": dict(size=(1.2, 1.0, 0.85), turn=None, tris=5000, tex=1024),
}


def source(glb, blend):
    """Meshy's .glb as it came, saved as a .blend (images packed)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)
    for im in bpy.data.images:
        if not im.packed_file:
            im.pack()
    bpy.ops.wm.save_as_mainfile(filepath=blend)


def load_high(blend):
    with bpy.data.libraries.load(blend) as (src, dst):
        dst.objects = [n for n in src.objects]
    meshes = [o for o in dst.objects if o and o.type == "MESH"]
    ob = meshes[0]
    bpy.context.scene.collection.objects.link(ob)
    ob.name = "meshy_high"
    return ob


def high(ob, size, turn):
    """Merges seam-split vertices, turns the long side onto X, scales to `size`, stands it
    on the floor centred on its footprint."""
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bm.transform(ob.matrix_world)

    def bounds():
        lo = Vector([min(v.co[i] for v in bm.verts) for i in range(3)])
        hi = Vector([max(v.co[i] for v in bm.verts) for i in range(3)])
        return lo, hi
    lo, hi = bounds()
    if turn is None:
        turn = 0.0 if (hi.x - lo.x) >= (hi.y - lo.y) else 90.0
    bm.transform(Matrix.Rotation(math.radians(turn), 4, "Z"))
    lo, hi = bounds()
    centre = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    scale = Vector([size[i] / (hi[i] - lo[i]) for i in range(3)])
    bm.transform(Matrix.Diagonal((*scale, 1.0)) @ Matrix.Translation(-centre))
    bm.to_mesh(me)
    bm.free()
    ob.matrix_world = Matrix.Identity(4)
    for p in me.polygons:
        p.use_smooth = True
    print(f"high: turned {turn:.0f}°, scale {scale.x:.3f} {scale.y:.3f} {scale.z:.3f}, {len(me.polygons)} faces")


def tris(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def low(hi_ob, name, target, passes=(0.25, 0.25, 0.3)):
    ob = hi_ob.copy()
    ob.data = hi_ob.data.copy()
    ob.name = f"meshy_{name}"
    ob.data.name = f"meshy_{name}"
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


def bake(hi_ob, lo_ob, name, size, cage=0.02):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = cage
    scene.render.bake.max_ray_distance = cage * 2
    scene.render.bake.margin = 8
    os.makedirs(TEX, exist_ok=True)
    paths = {k: os.path.join(TEX, f"{name}-{k}.jpg") for k in ("base", "mr", "normal")}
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
        cs = "sRGB" if key == "base" else "Non-Color"
        im = bpy.data.images.new(f"{name}-{key}", size, size, alpha=False, float_buffer=(key != "base"))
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
        px = np.empty(size * size * 4, np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape(size, size, 4)
        if key == "mr":
            px[:, :, 0] = 1.0
        out[key] = px
        bpy.data.images.remove(im)
    hnt.links.new(bsdf_link, hout.inputs["Surface"])
    hnt.nodes.remove(emit)
    for key, px in out.items():
        write(px, paths[key], size, "sRGB" if key == "base" else "Non-Color")
    lo_ob.data.materials.clear()
    bpy.data.materials.remove(bake_mat)
    return paths


def write(px, path, size, colorspace):
    im = bpy.data.images.new(os.path.basename(path), size, size, alpha=False)
    im.colorspace_settings.name = colorspace
    im.pixels.foreach_set(np.ascontiguousarray(px, np.float32).ravel())
    im.filepath_raw = path
    im.file_format = "JPEG"
    bpy.context.scene.render.image_settings.quality = 90
    im.save(filepath=path, quality=90)
    bpy.data.images.remove(im)


def material(name, paths):
    m = bpy.data.materials.get(f"meshy_{name}") or bpy.data.materials.new(f"meshy_{name}")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])

    def tex(key, colorspace):
        n = nt.nodes.new("ShaderNodeTexImage")
        im = bpy.data.images.load(paths[key], check_existing=True)
        im.colorspace_settings.name = colorspace
        n.image = im
        return n
    base = tex("base", "sRGB")
    nt.links.new(base.outputs["Color"], bsdf.inputs["Base Color"])
    mr = tex("mr", "Non-Color")
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(mr.outputs["Color"], sep.inputs[0])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    normal = tex("normal", "Non-Color")
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(normal.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def collider(name, size):
    """COL_NAME: one box exactly the prop's size (what the walker stands on and climbs)."""
    coll = bpy.data.collections.get("colliders") or bpy.data.collections.new("colliders")
    if coll.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(coll)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    bmesh.ops.translate(bm, vec=(0, 0, size[2] / 2), verts=bm.verts)
    me = bpy.data.meshes.new(f"COL_{name}")
    bm.to_mesh(me)
    ob = bpy.data.objects.new(f"COL_{name}", me)
    coll.objects.link(ob)
    ob.display_type = "WIRE"
    ob.hide_render = True
    return ob


def build(name, meshy_blend):
    p = PROPS[name]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    hi_ob = load_high(meshy_blend)
    high(hi_ob, p["size"], p["turn"])
    lo_ob = low(hi_ob, name, p["tris"])
    unwrap(lo_ob)
    paths = bake(hi_ob, lo_ob, name, p["tex"])
    for poly in lo_ob.data.polygons:
        poly.use_smooth = True
    lo_ob.data.materials.append(material(name, paths))
    hm = hi_ob.data
    bpy.data.objects.remove(hi_ob)
    bpy.data.meshes.remove(hm)
    bpy.data.orphans_purge(do_recursive=True)
    collider(name, p["size"])
    for im in bpy.data.images:
        im.filepath = bpy.path.relpath(im.filepath, start=HERE)
    print(f"{name}: {tris(lo_ob)} triangles")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if argv and argv[0] == "--source":
        source(os.path.expanduser(argv[1]), os.path.expanduser(argv[2]))
        raise SystemExit(0)
    name = argv[0]
    meshy = os.path.expanduser(argv[1] if len(argv) > 1 else f"~/JScottGraves/meshy/{name}-meshy.blend")
    build(name, meshy)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, f"{name}.blend"), relative_remap=True)
    export.export(os.path.join(HERE, "..", "Sources", "IslandCore", "Models", f"{name}.glb"))
