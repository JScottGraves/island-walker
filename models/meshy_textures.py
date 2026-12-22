"""Puts Meshy's own textures back on the walker's Meshy parts (models/meshy-*.blend).

    blender -b models/meshy-head.blend --python models/meshy_textures.py -- head ~/JScottGraves/meshy/parts/head-meshy.blend

The parts are Meshy's meshes cut at the joints, so they still carry Meshy's UVs. This reads
the textured original (TEXTURED: base colour, tangent-space normal, roughness, metallic),
writes the maps beside the models at SIZE² as JPEG (models/textures/meshy-GROUP-base.jpg,
-normal.jpg, and -mr.jpg with roughness in green and metalness in blue, glTF's packing), and
gives every face of the parts' paint a textured material `meshy_GROUP` reading them. Faces
whose UVs are degenerate (added after Meshy: the eyes' lenses and lamp rings, the chest's neck
cap) keep their engine materials, so the eyes still glow. Saves the .blend.
"""

import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = 1024
PAINT = ("paint_yellow", "paint_gunmetal", "paint_gunmetal_dark")


def source_images(path):
    """Meshy's maps from the textured original, by role."""
    names = {"texture_0.png": "base", "texture_0_normal.png": "normal",
             "texture_0_roughness.png": "rough", "texture_0_metallic.png": "metal"}
    with bpy.data.libraries.load(path) as (src, dst):
        dst.images = [n for n in src.images if n in names]
    return {names[im.name]: im for im in dst.images}


def pixels(image):
    """The image at SIZE², as floats (rows bottom up, as Blender keeps them)."""
    im = image.copy()
    im.scale(SIZE, SIZE)
    px = np.empty(SIZE * SIZE * 4, np.float32)
    im.pixels.foreach_get(px)
    bpy.data.images.remove(im)
    return px.reshape(SIZE, SIZE, 4)


def write(px, path, colorspace):
    im = bpy.data.images.new(os.path.basename(path), SIZE, SIZE, alpha=False)
    im.colorspace_settings.name = colorspace
    im.pixels.foreach_set(np.ascontiguousarray(px, np.float32).ravel())
    im.filepath_raw = path
    im.file_format = "JPEG"
    scene = bpy.context.scene
    scene.render.image_settings.quality = 90
    im.save(filepath=path, quality=90)
    bpy.data.images.remove(im)


def maps(group, source):
    """Writes the group's three JPEGs; returns their paths."""
    out = os.path.join(HERE, "textures")
    os.makedirs(out, exist_ok=True)
    src = source_images(source)
    paths = {k: os.path.join(out, f"meshy-{group}-{k}.jpg") for k in ("base", "normal", "mr")}
    write(pixels(src["base"]), paths["base"], "sRGB")
    write(pixels(src["normal"]), paths["normal"], "Non-Color")
    rough, metal = pixels(src["rough"]), pixels(src["metal"])
    mr = np.ones_like(rough)
    mr[:, :, 0] = 1.0
    mr[:, :, 1] = rough[:, :, 0]
    mr[:, :, 2] = metal[:, :, 0]
    write(mr, paths["mr"], "Non-Color")
    return paths


def material(group, paths):
    """meshy_GROUP: Principled BSDF fed by the three maps (relative paths, so the build script
    and the exporter find them beside the models)."""
    name = f"meshy_{group}"
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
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
        im.filepath = bpy.path.relpath(paths[key])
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


def retexture(ob, mat):
    """The paint faces with real UVs onto `mat`; returns (moved, kept) face counts."""
    me = ob.data
    if mat.name not in [m.name for m in me.materials if m]:
        me.materials.append(mat)
    slot = [m.name if m else None for m in me.materials].index(mat.name)
    uv = me.uv_layers.active.data
    moved = kept = 0
    for p in me.polygons:
        if me.materials[p.material_index].name.split(".")[0] not in PAINT:
            continue
        us = np.array([uv[i].uv[:] for i in p.loop_indices])
        area = abs(np.cross(us[1] - us[0], us[2] - us[0])) if len(us) >= 3 else 0.0
        if area < 1e-9:
            kept += 1
            continue
        p.material_index = slot
        moved += 1
    me.update()
    return moved, kept


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) != 2:
        raise SystemExit("usage: blender -b models/meshy-GROUP.blend --python models/meshy_textures.py -- GROUP TEXTURED.blend")
    group, source = argv[0], os.path.expanduser(argv[1])
    paths = maps(group, source)
    mat = material(group, paths)
    for ob in bpy.data.objects:
        if ob.type == "MESH" and ob.name.startswith("meshy_"):
            print(ob.name, "moved %d, kept %d" % retexture(ob, mat))
    bpy.ops.wm.save_mainfile()
