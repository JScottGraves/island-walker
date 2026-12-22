"""Builds the airfield's avgas station from two Meshy models, saves it as models/avgas-tank.blend
and exports it for the engine as `avgas-tank` (replacing the procedural one from
models/avgas_tank.py, whose script stays as the fallback and the source of its helpers).

    blender -b --factory-startup --python models/avgas_station.py -- --source tank ~/Downloads/TANK.glb
    blender -b --factory-startup --python models/avgas_station.py -- --source dispenser ~/Downloads/DISPENSER.glb
    blender -b --factory-startup --python models/avgas_station.py

The sources are Meshy's textured exports (4096² maps), kept whole outside the repo as
~/JScottGraves/meshy/avgas-{tank,dispenser}-meshy.blend (`--source` imports a .glb and
packs its images there):

  * the tank: a weathered white horizontal tank with a blue AVGAS 100LL band on two saddles,
    a ladder up its +X end to a railed platform, inside a low concrete dike (625k triangles);
  * the dispenser: a white cabinet with a blue band, meter and holstered nozzle, a hose reel
    on its +X side and a grounding reel on its −X side, on a plinth with two yellow bollards
    in front (1.13M triangles).

Each is fitted (`fit()`), decimated, unwrapped and baked like the extinguisher cart
(models/extinguisher_cart.py): the tank to TANK_TARGET triangles and a 2048² set
(models/textures/avgas-tank-*.jpg), the dispenser to DISP_TARGET and a 1024² set
(avgas-dispenser-*.jpg), each with its own textured material. Then, in engine materials,
the outlet: a galvanised pipe from under the tank along the dike floor, over the front wall
and on to the back of the dispenser, with a red valve inside the dike. Colliders COL_dike and
COL_dispenser fend the walker off and size the pad (Airstrip.fuelTank).

Frame (docs/models.md): metres, +Z up, origin on the floor at the dike's centre, +X along the
tank, the dispenser in front (-Y), which faces the apron. Bottom edges are carried down to
FOOTING so the model meets a floor on a slight grade.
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
import avgas_tank  # noqa: E402  (helpers: box, cylinder, pipe, engine materials)
import export  # noqa: E402
import extinguisher_cart as cart  # noqa: E402  (load_high, low, unwrap, high_maps, tris)

NAME = "avgas-tank"
MESHY = os.path.expanduser("~/JScottGraves/meshy")
TEX = os.path.join(HERE, "textures")

DIKE_X, DIKE_Y = 4.6, 2.6   # the dike's outer half extents (9.2 x 5.2 m), as the old tank's
FOOTING = -0.4
DISP_X, DISP_Y = 2.4, -4.05  # the dispenser's footprint centre, as the old one's
DISP_H = 1.85               # floor to the top of the cabinet (1.7 m above its plinth)

PARTS = {
    # key: (source .blend, triangles, map size, bake cage (m))
    "tank": ("avgas-tank-meshy.blend", 8000, 2048, 0.05),
    "dispenser": ("avgas-dispenser-meshy.blend", 4000, 1024, 0.02),
}


def merged(ob):
    """Merges the vertices the glTF import split along every UV seam, and bakes the object's
    transform into the mesh."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bm.transform(ob.matrix_world)
    ob.matrix_world = Matrix.Identity(4)
    return bm


def bounds(bm):
    lo = Vector([min(v.co[i] for v in bm.verts) for i in range(3)])
    hi = Vector([max(v.co[i] for v in bm.verts) for i in range(3)])
    return lo, hi


def fit(ob, key):
    """Scales and places Meshy's mesh in the station's frame (both came facing -Y already):
    the tank's dike to 9.2 x 5.2 m round the origin (its height by the mean of the two
    scales), the dispenser to DISP_H tall on its footprint at (DISP_X, DISP_Y). Their bottom
    edges are carried down to FOOTING."""
    bm = merged(ob)
    lo, hi = bounds(bm)
    if key == "tank":
        sx, sy = 2 * DIKE_X / (hi.x - lo.x), 2 * DIKE_Y / (hi.y - lo.y)
        s = Vector((sx, sy, (sx + sy) / 2))
        at = Vector((0, 0, 0))
    else:
        k = DISP_H / (hi.z - lo.z)
        s = Vector((k, k, k))
        at = Vector((DISP_X, DISP_Y, 0))
    centre = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    for v in bm.verts:
        v.co = at + (v.co - centre) * s
        if v.co.z < 0.01:
            v.co.z = FOOTING
    bm.to_mesh(ob.data)
    bm.free()
    for p in ob.data.polygons:
        p.use_smooth = True
    lo, hi = Vector(ob.bound_box[0]), Vector(ob.bound_box[6])
    print(f"fit {key}: scale {s.x:.3f} {s.y:.3f} {s.z:.3f}, {hi.x - lo.x:.2f} x {hi.y - lo.y:.2f} x "
          f"{hi.z:.2f} m, {len(ob.data.polygons)} faces")


def column(ob, x0, x1, y0, y1, z0=-1e9, z1=1e9):
    """The z of the mesh's vertices in a box, sorted."""
    co = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    m = (co[:, 0] > x0) & (co[:, 0] < x1) & (co[:, 1] > y0) & (co[:, 1] < y1) & (co[:, 2] > z0) & (co[:, 2] < z1)
    return np.sort(co[m, 2]), co[m]


def outlet_path(tank, disp):
    """The outlet's route from the fitted high meshes: down from the tank's belly above the
    cabinet's centre line, along the dike floor, over the front wall, down outside it and on
    to the back of the cabinet."""
    # The cabinet: its top's centre in x, its back face (the plinth stands out behind it).
    top, pts = column(disp, -1e9, 1e9, -1e9, 1e9, DISP_H - 0.03)
    ox = float((pts[:, 0].min() + pts[:, 0].max()) / 2)
    _, cab = column(disp, ox - 0.15, ox + 0.15, -1e9, 1e9, 0.8, 1.4)
    back = float(cab[:, 1].max())
    # The dike floor between the tank and the front wall, the wall's top, the tank's belly.
    z, _ = column(tank, ox - 0.3, ox + 0.3, -DIKE_Y + 0.4, -1.6, -0.1, 0.6)
    floor = float(np.median(z)) if len(z) else 0.15
    z, _ = column(tank, ox - 0.3, ox + 0.3, -1e9, -DIKE_Y + 0.15, 0.1)
    wall = float(z.max())
    z, _ = column(tank, ox - 0.08, ox + 0.08, -0.45, -0.35, floor + 0.3)
    belly = float(z.min()) if len(z) else 0.9
    print(f"outlet: x {ox:.2f}, floor {floor:.2f}, wall {wall:.2f}, belly {belly:.2f}, cabinet back {back:.2f}")
    run = floor + 0.3
    over = wall + 0.18
    out = -DIKE_Y - 0.3
    return ox, floor, [(ox, -0.4, belly + 0.03), (ox, -0.4, run), (ox, -DIKE_Y + 0.35, run),
                       (ox, -DIKE_Y + 0.35, over), (ox, out, over), (ox, out, 0.3), (ox, back - 0.06, 0.3)]


def bake(hi_ob, lo_ob, prefix, size, cage, base_override=None):
    """Meshy's maps baked from the high mesh onto the low one's UVs at size², as JPEG:
    base colour and metal-rough through an emission bake, the normal map as a tangent-space
    normal bake. `base_override` replaces the source's base colour image (an upscaled copy)."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = cage
    scene.render.bake.max_ray_distance = cage * 2
    scene.render.bake.margin = 8 if size <= 1024 else 12
    os.makedirs(TEX, exist_ok=True)
    paths = {k: os.path.join(TEX, f"{prefix}-{k}.jpg") for k in ("base", "mr", "normal")}

    srcs = cart.high_maps(hi_ob)
    if base_override:
        im = bpy.data.images.load(base_override)
        im.colorspace_settings.name = "sRGB"
        srcs["base"].image = im
        print(f"bake {prefix}: base colour from {base_override} {tuple(im.size)}")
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

    for key in ("base", "mr", "normal"):
        im = bpy.data.images.new(f"{prefix}-{key}", size, size, alpha=False, float_buffer=(key != "base"))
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
        px = np.empty(size * size * 4, np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape(size, size, 4)
        if key == "mr":
            px[:, :, 0] = 1.0    # red unused
        bpy.data.images.remove(im)
        write(px, paths[key], size, "sRGB" if key == "base" else "Non-Color")
        print(f"bake {prefix}: {key}")
    hnt.links.new(bsdf_link, hout.inputs["Surface"])
    hnt.nodes.remove(emit)
    lo_ob.data.materials.clear()
    bpy.data.materials.remove(bake_mat)
    return paths


def write(px, path, size, colorspace):
    im = bpy.data.images.new(os.path.basename(path), size, size, alpha=False)
    im.colorspace_settings.name = colorspace
    im.pixels.foreach_set(np.ascontiguousarray(px, np.float32).ravel())
    im.filepath_raw = path
    im.file_format = "JPEG"
    im.save(filepath=path, quality=90)
    bpy.data.images.remove(im)


def material(name, paths):
    """A textured material (Principled BSDF fed by the three baked maps), as the cart's."""
    m = bpy.data.materials.new(name)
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

    nt.links.new(tex("base", "sRGB", 300).outputs["Color"], bsdf.inputs["Base Color"])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex("mr", "Non-Color", 0).outputs["Color"], sep.inputs[0])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(tex("normal", "Non-Color", -300).outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def part(key, hi_ob, overrides):
    blend, target, size, cage = PARTS[key]
    lo_ob = cart.low(hi_ob, target)
    lo_ob.name = lo_ob.data.name = f"meshy_avgas_{key}"
    # Smooth, sharp by angle (the dike's and cabinet's corners), before the normal bake: it's
    # baked against the low mesh's own normals.
    lo_ob.data.shade_smooth()
    lo_ob.data.set_sharp_from_angle(angle=math.radians(45))
    cart.unwrap(lo_ob)
    paths = bake(hi_ob, lo_ob, f"avgas-{key}", size, cage, overrides.get(key))
    lo_ob.data.materials.append(material(f"meshy_avgas_{key}", paths))
    print(f"{key}: {cart.tris(lo_ob)} triangles")
    return lo_ob


def colliders(disp_lo):
    coll = bpy.data.collections.new("colliders")
    bpy.context.scene.collection.children.link(coll)
    M = avgas_tank.mats()
    avgas_tank.box("COL_dike", -DIKE_X, DIKE_X, -DIKE_Y, DIKE_Y, 0.0, 1.0, M["concrete"], coll)
    vs = [v.co for v in disp_lo.data.vertices]
    x0, x1 = min(v.x for v in vs) - 0.1, max(v.x for v in vs) + 0.1
    y0, y1 = min(v.y for v in vs) - 0.1, max(v.y for v in vs) + 0.1
    avgas_tank.box("COL_dispenser", x0, x1, y0, y1, 0.0, 1.0, M["concrete"], coll)
    for ob in coll.objects:
        ob.display_type = "WIRE"
        ob.hide_render = True
    print(f"COL_dispenser: x {x0:.2f}..{x1:.2f}, y {y0:.2f}..{y1:.2f}")


def build(overrides=None):
    overrides = overrides or {}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    highs = {}
    for key, (blend, *_rest) in PARTS.items():
        ob = cart.load_high(os.path.join(MESHY, blend))
        ob.name = f"high_{key}"
        fit(ob, key)
        highs[key] = ob
    ox, floor, path = outlet_path(highs["tank"], highs["dispenser"])
    lows = {key: part(key, highs[key], overrides) for key in PARTS}
    for ob in highs.values():
        me = ob.data
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
    bpy.data.orphans_purge(do_recursive=True)

    pipes = bpy.data.collections.new("outlet")
    bpy.context.scene.collection.children.link(pipes)
    M = avgas_tank.mats()
    avgas_tank.pipe("outlet", path, 0.045, M["galv"], pipes)
    vy = -1.2
    avgas_tank.box("outlet_valve", ox - 0.09, ox + 0.09, vy - 0.15, vy + 0.15, floor + 0.18, floor + 0.42,
                   M["red"], pipes)
    avgas_tank.cylinder("outlet_valve_wheel", (ox, vy, floor + 0.42), "z", 0.1, 0.03, M["red"], pipes, segments=12)
    colliders(lows["dispenser"])
    for im in bpy.data.images:
        im.filepath = bpy.path.relpath(im.filepath, start=HERE)
    total = sum(cart.tris(o) for o in bpy.context.scene.objects
                if o.type == "MESH" and not o.name.startswith("COL_"))
    print(f"triangles: {total}")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if argv and argv[0] == "--source":
        cart.source(os.path.expanduser(argv[2]), os.path.join(MESHY, PARTS[argv[1]][0]))
        raise SystemExit(0)
    # --base KEY IMAGE: bake KEY's base colour from IMAGE (an upscaled copy of Meshy's).
    overrides = {}
    while argv and argv[0] == "--base":
        overrides[argv[1]] = os.path.expanduser(argv[2])
        argv = argv[3:]
    build(overrides)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, f"{NAME}.blend"), relative_remap=True, compress=True)
    export.export(os.path.join(HERE, "..", "Sources", "IslandCore", "Models", f"{NAME}.glb"))
