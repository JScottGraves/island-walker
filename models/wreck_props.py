"""Builds the shipwreck's loose gear from Hunyuan3D models (image to 3D, Hunyuan3D 2.1 on the
DGX Spark, textured there) into one library, models/wreck-props.blend, which
models/shipwreck.py places (kit.place) where the wreck needs them, turned and sized there.

    blender -b --factory-startup --python models/wreck_props.py -- [SOURCES]

SOURCES holds NAME-textured.glb for each of PROPS (Hunyuan3D's textured export as it came: a
40,000-triangle mesh with a 2048² base colour and metal-rough map, no normal map; kept on
Scott's Mac in ~/JScottGraves/meshy/shipwreck/props/). Each goes through cargo_props' steps:
seam-split vertices merged, laid flat if it came tilted, scaled to its size (front towards
-Y), decimated to its triangle budget, unwrapped, shaded (boxy ones by angle, before the
bake), and its maps baked onto it, the normal map from the full mesh's own shape:
models/textures/wreck-NAME-{base,mr,normal}.jpg, material meshy_wreck-NAME. The library object
is meshy_wreck-NAME, origin on the floor at the middle of its footprint.
"""

import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cargo_props as C  # noqa: E402
import tower_props as T  # noqa: E402

# size: (width X, depth Y, height Z) in metres; None = kept in proportion with the given one.
# flat: the prop came tilted; its thinnest direction is turned upright first.
PROPS = {
    "crate": dict(size=(None, None, 0.55), tris=2500, tex=1024, boxy=True),   # open fish crate, two loose slats
    "lifering": dict(size=(0.76, None, None), tris=2000, tex=1024, flat=True),  # cork life ring with grab line
    "toolbox": dict(size=(0.55, None, None), tris=1500, tex=1024, boxy=True),  # rusted steel toolbox
    "winch": dict(size=(None, None, 0.95), tris=4000, tex=1024),               # deck winch / windlass
    "lantern": dict(size=(None, None, 0.38), tris=1200, tex=512),              # hurricane lantern
}


def high_maps(hi_ob):
    """Hunyuan3D's material: base colour and metal-rough images, no normal map (the normal is
    baked from the full mesh's shape)."""
    nt = hi_ob.data.materials[0].node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    def feeding(sock):
        n = sock.links[0].from_node
        while n.type != "TEX_IMAGE":
            n = n.inputs[0].links[0].from_node if n.type == "SEPARATE_COLOR" else n.inputs["Color"].links[0].from_node
        return n
    return {"base": feeding(bsdf.inputs["Base Color"]), "mr": feeding(bsdf.inputs["Roughness"])}


def lay_flat(ob):
    """Turns the mesh so its thinnest principal direction (by area-weighted face normals'
    spread) points up: a ring that came tilted lies flat."""
    me = ob.data
    pts = np.array([ob.matrix_world @ v.co for v in me.vertices])
    centred = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    up = Vector(vt[2])
    if up.z < 0:
        up = -up
    rot = up.rotation_difference(Vector((0, 0, 1))).to_matrix().to_4x4()
    me.transform(rot @ ob.matrix_world)
    ob.matrix_world = Matrix.Identity(4)
    print(f"lay_flat: turned {math.degrees(up.angle(Vector((0, 0, 1)))):.1f}°")


def build_all(sources, only=None):
    C.high_maps = high_maps     # cargo_props' bake reads the source maps through this
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    for name, p in PROPS.items():
        if only and name not in only:
            continue
        path = os.path.join(sources, f"{name}-textured.glb")
        if not os.path.exists(path):
            print(f"{name}: no {path}, skipped")
            continue
        bpy.ops.import_scene.gltf(filepath=path)
        hi_ob = next(o for o in bpy.context.selected_objects if o.type == "MESH")
        hi_ob.name = "meshy_high"
        if p.get("flat"):
            lay_flat(hi_ob)
        size = T.sizes(hi_ob, p["size"])
        C.high(hi_ob, size, 0.0)
        lo_ob = T.low(hi_ob, f"wreck-{name}", p["tris"])
        C.unwrap(lo_ob)
        if p.get("boxy"):
            T.shade_by_angle(lo_ob)
        paths = C.bake(hi_ob, lo_ob, f"wreck-{name}", p["tex"], cage=p.get("cage", 0.02))
        if not p.get("boxy"):
            for poly in lo_ob.data.polygons:
                poly.use_smooth = True
        lo_ob.data.materials.append(C.material(f"wreck-{name}", paths))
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
    src = os.path.expanduser(argv[0] if argv else "~/JScottGraves/meshy/shipwreck/props")
    only = argv[1].split(",") if len(argv) > 1 else None
    build_all(src, only)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "wreck-props.blend"), relative_remap=True)
