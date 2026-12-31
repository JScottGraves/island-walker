"""Builds the pilot shack's door lamp and meter box from Hunyuan3D models (picture by ComfyUI,
mesh and paint by Hunyuan3D 2.1, both on Scott's Spark) into one library,
models/shack-props.blend, which models/pilot_shack.py places (kit.place).

    blender -b --factory-startup --python models/shack_props.py [-- SOURCES]

SOURCES (default ~/JScottGraves/meshy/shack) holds NAME/textured.obj for each of PROPS, with
Hunyuan's textured.jpg (colour), textured_metallic.jpg and textured_roughness.jpg, and the
pictures it was made from in ref/. Hunyuan makes no normal map: the high model gets a flat
one, and the bake gives the low one the high one's shape. Then as tower_props: scaled to the
prop's size (front towards -Y), decimated, unwrapped and baked:
models/textures/shack-NAME-{base,mr,normal}.jpg, material meshy_shack-NAME, library object
meshy_shack-NAME, origin on the floor at the middle of its footprint.
"""

import os
import sys

import bpy
import numpy as np
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cargo_props as C  # noqa: E402
import tower_props as T  # noqa: E402

# size: (width X, depth Y out from the wall, height Z) in metres; None = in proportion.
PROPS = {
    # A caged bulkhead light on a bracket arm: the wall plate at +Y, the cage out at -Y.
    "lamp": dict(size=(None, 0.4, None), tris=1500, tex=512, boxy=False),
    # A steel meter box with a dial in its door (front -Y), squashed to a box's depth.
    "meter": dict(size=(0.34, 0.2, 0.5), tris=1200, tex=512, boxy=True),
}


def image(path, colorspace):
    im = bpy.data.images.load(path, check_existing=True)
    im.colorspace_settings.name = colorspace
    return im


def packed(name, size, pixels):
    im = bpy.data.images.new(name, size, size, alpha=False, float_buffer=False)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(pixels.ravel())
    return im


def high_material(src):
    """Hunyuan's maps as a Meshy-like material: base colour, metal-rough (G rough, B metal) and
    a flat normal map."""
    rough = image(os.path.join(src, "textured_roughness.jpg"), "Non-Color")
    metal = image(os.path.join(src, "textured_metallic.jpg"), "Non-Color")
    n = rough.size[0]
    r = np.array(rough.pixels[:], dtype=np.float32).reshape(-1, 4)
    m = np.array(metal.pixels[:], dtype=np.float32).reshape(-1, 4)
    mr = np.ones_like(r)
    mr[:, 0] = 0
    mr[:, 1] = r[:, 0]
    mr[:, 2] = m[:, 0]
    flat = np.tile(np.array([0.5, 0.5, 1.0, 1.0], dtype=np.float32), (16 * 16, 1))
    mat = bpy.data.materials.new("hunyuan_high")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    base = nt.nodes.new("ShaderNodeTexImage")
    base.image = image(os.path.join(src, "textured.jpg"), "sRGB")
    nt.links.new(base.outputs["Color"], bsdf.inputs["Base Color"])
    mrn = nt.nodes.new("ShaderNodeTexImage")
    mrn.image = packed("hunyuan_mr", n, mr)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(mrn.outputs["Color"], sep.inputs[0])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    nrm = nt.nodes.new("ShaderNodeTexImage")
    nrm.image = packed("hunyuan_normal", 16, flat)
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def plate_towards_back(ob):
    """The lamp's wall plate turned to +Y: the cage is the end with the larger cross-section
    (the plate is thin and the arm narrow), so that end goes to -Y."""
    co = np.array([v.co[:] for v in ob.data.vertices])
    lo, hi = co[:, 1].min(), co[:, 1].max()
    band = (hi - lo) * 0.08

    def spread(sel):
        p = co[sel]
        return (p[:, 0].max() - p[:, 0].min()) * (p[:, 2].max() - p[:, 2].min())
    if spread(co[:, 1] > hi - band) > spread(co[:, 1] < lo + band):
        ob.data.transform(Matrix.Diagonal((-1.0, -1.0, 1.0, 1.0)))
        print("lamp: turned round, plate to +Y")


def build_all(sources, only=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    for name, p in PROPS.items():
        if only and name not in only:
            continue
        src = os.path.join(sources, name)
        bpy.ops.wm.obj_import(filepath=os.path.join(src, "textured.obj"))
        hi_ob = next(o for o in bpy.context.selected_objects if o.type == "MESH")
        hi_ob.name = "hunyuan_high"
        hi_ob.data.transform(hi_ob.matrix_world)
        hi_ob.matrix_world = Matrix.Identity(4)
        hi_ob.data.materials.clear()
        hi_ob.data.materials.append(high_material(src))
        if name == "lamp":
            plate_towards_back(hi_ob)
        size = T.sizes(hi_ob, p["size"])
        C.high(hi_ob, size, 0.0)
        lo_ob = T.low(hi_ob, f"shack-{name}", p["tris"])
        C.unwrap(lo_ob)
        if p["boxy"]:
            T.shade_by_angle(lo_ob)
        paths = C.bake(hi_ob, lo_ob, f"shack-{name}", p["tex"])
        if not p["boxy"]:
            for poly in lo_ob.data.polygons:
                poly.use_smooth = True
        lo_ob.data.materials.clear()
        lo_ob.data.materials.append(C.material(f"shack-{name}", paths))
        hm = hi_ob.data
        for o in list(bpy.context.scene.objects):
            if o.type != "MESH" and o.name != lo_ob.name:
                bpy.data.objects.remove(o)
        bpy.data.objects.remove(hi_ob)
        bpy.data.meshes.remove(hm)
        bpy.data.orphans_purge(do_recursive=True)
        lo_ob["size"] = list(size)
        print(f"{name}: {C.tris(lo_ob)} triangles, {size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} m")
    for im in bpy.data.images:
        im.filepath = bpy.path.relpath(im.filepath, start=HERE)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    build_all(os.path.expanduser(argv[0] if argv else "~/JScottGraves/meshy/shack"))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "shack-props.blend"), relative_remap=True)
