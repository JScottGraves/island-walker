"""Builds the control tower's fixtures and furniture from Meshy models (text to 3D, Meshy 7.5,
textured with Meshy 7 at 4K) into one library, models/tower-props.blend, which
models/control_tower.py places (kit.place) at each spot it needs one, turned and sized there.

    /opt/bpyenv/bin/python models/tower_props.py [SOURCES]

or, to flatten the door leaf in the library as it stands (flatten_leaf, without the sources):

    blender -b --factory-startup --python models/tower_props.py -- --fix-door

and to reshade the boxy props by their faces' angles in the library (reshade, keeping their
maps' detail):

    blender -b --factory-startup --python models/tower_props.py -- --fix-shading

SOURCES holds NAME-source.glb for each of PROPS (Meshy's downloads as they came; kept on
Scott's Mac in ~/JScottGraves/meshy/tower/). Each goes through cargo_props' steps: seam-split
vertices merged, scaled to the prop's canonical size (front towards -Y, as Meshy makes
them), decimated to its triangle budget, unwrapped, and Meshy's maps baked onto it:
models/textures/tower-NAME-{base,mr,normal}.jpg, material meshy_tower-NAME. The library
object is meshy_tower-NAME, origin on the floor at the middle of its footprint.
"""

import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cargo_props as C  # noqa: E402

# size: (width X, depth Y, height Z) in metres; None = kept in proportion with the given one.
PROPS = {
    "lamp": dict(size=(0.38, None, None), tris=1000, tex=512),      # enamel pendant on a rod
    "door": dict(size=(0.86, 0.045, 2.03), tris=800, tex=1024),     # steel door leaf, hinges at +X
    "cabinet": dict(size=(None, None, 1.32), tris=1800, tex=1024),  # four-drawer filing cabinet
    "drum": dict(size=(None, None, 0.88), tris=1500, tex=1024),     # 55 gallon drum
    "desk": dict(size=(1.5, None, None), tris=4000, tex=1024),      # steel desk and chair
    "radio": dict(size=(1.8, None, None), tris=5000, tex=1024),     # radio bench with sets
    "console": dict(size=(1.5, 0.8, 1.15), tris=2500, tex=1024),    # a cab console section
    "rubble": dict(size=(1.2, 1.2, 0.22), tris=3000, tex=1024, cage=0.06),     # a heap of debris
    "bench": dict(size=(2.0, None, None), tris=3000, tex=1024),     # workbench with a vice
}


def sizes(ob, size):
    """The full (x, y, z) size: missing sides in proportion with the given ones."""
    lo = [min((ob.matrix_world @ v.co)[i] for v in ob.data.vertices) for i in range(3)]
    hi = [max((ob.matrix_world @ v.co)[i] for v in ob.data.vertices) for i in range(3)]
    ext = [hi[i] - lo[i] for i in range(3)]
    given = [i for i in range(3) if size[i] is not None]
    k = size[given[0]] / ext[given[0]]
    return tuple(size[i] if size[i] is not None else ext[i] * k for i in range(3))


def low(hi_ob, name, target):
    """Decimated in passes of at most 4:1 down to `target` triangles."""
    ob = hi_ob.copy()
    ob.data = hi_ob.data.copy()
    ob.name = ob.data.name = f"meshy_{name}"
    bpy.context.scene.collection.objects.link(ob)
    while C.tris(ob) > target * 1.05:
        n = C.tris(ob)
        mod = ob.modifiers.new("dec", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(0.25, target / n)
        mod.use_collapse_triangulate = True
        with bpy.context.temp_override(object=ob, active_object=ob):
            bpy.ops.object.modifier_apply(modifier=mod.name)
        print(f"low: {n} -> {C.tris(ob)} triangles")
        if C.tris(ob) > n * 0.95:
            break
    return ob


# The door leaf's faces (models/kit.py door): Meshy's leaf is a steel sheet each side with the
# handle and the hinge knuckles standing proud of the front, but decimated its sheets came out
# a few millimetres lumpy in long thin triangles, and smooth shaded they rippled the light
# across the whole door. Between these depths (y, front towards -Y) a vertex is on the front
# sheet, and past BACK on the back one: each sheet is flattened to one plane and shaded flat.
FRONT = (-0.0065, 0.0065)
BACK = 0.015


def flatten_leaf(ob):
    """Flattens the door leaf's front and back sheets each to one plane (their mean depth)."""
    vs = ob.data.vertices
    front = [v for v in vs if FRONT[0] < v.co.y < FRONT[1]]
    back = [v for v in vs if v.co.y > BACK]
    for sheet in (front, back):
        y = sum(v.co.y for v in sheet) / len(sheet)
        for v in sheet:
            v.co.y = y
    ob.data.update()


def shade_leaf_flat(ob):
    """The leaf's sheets' faces shaded flat: their own normals, not ones bent towards the
    handle's or the edges'."""
    for poly in flat_sheet_faces(ob):
        poly.use_smooth = False


def flat_sheet_faces(ob):
    """The leaf's sheets' faces: facing straight out of the door, every corner on a sheet."""
    vs = ob.data.vertices
    return [poly for poly in ob.data.polygons
            if abs(poly.normal.y) > 0.95 and (all(FRONT[0] < vs[i].co.y < FRONT[1] for i in poly.vertices)
                                              or all(vs[i].co.y > BACK for i in poly.vertices))]


def flatten_leaf_normals(ob):
    """The normal map flat (straight out) over the sheets: baked against the lumpy leaf, it
    held broad fans of tilt that undid each lump, and on the flattened leaf those would bring
    the ripples back. Writes the door's normal map image back to its file."""
    import numpy as np
    nt = ob.data.materials[0].node_tree
    nmap = next(n for n in nt.nodes if n.type == "NORMAL_MAP")
    im = nmap.inputs["Color"].links[0].from_node.image
    w, h = im.size
    px = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    mask = np.zeros((h, w), bool)
    uv = ob.data.uv_layers.active.data
    yy, xx = np.mgrid[0:h, 0:w]
    for poly in flat_sheet_faces(ob):
        pts = [np.array(uv[li].uv) * (w, h) for li in poly.loop_indices]
        for k in range(1, len(pts) - 1):
            a, b, c = pts[0], pts[k], pts[k + 1]
            x0, x1 = int(max(min(a[0], b[0], c[0]) - 2, 0)), int(min(max(a[0], b[0], c[0]) + 3, w))
            y0, y1 = int(max(min(a[1], b[1], c[1]) - 2, 0)), int(min(max(a[1], b[1], c[1]) + 3, h))
            if x0 >= x1 or y0 >= y1:
                continue
            X, Y = xx[y0:y1, x0:x1] + 0.5, yy[y0:y1, x0:x1] + 0.5
            d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(d) < 1e-9:
                continue
            l0 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / d
            l1 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / d
            # Within the triangle or a pixel and a half of it (the bake's seams).
            e = 1.5 / max(np.hypot(*(b - a)), np.hypot(*(c - b)), np.hypot(*(a - c)), 1.0)
            mask[y0:y1, x0:x1] |= (l0 > -e) & (l1 > -e) & (1 - l0 - l1 > -e)
    px[mask, 0] = 0.5
    px[mask, 1] = 0.5
    px[mask, 2] = 1.0
    path = bpy.path.abspath(im.filepath)
    C.write(px, path, w, "Non-Color")
    im.reload()
    print(f"door normal map: {mask.sum()} texels made flat, {path}")


def fix_door(path):
    """flatten_leaf and shade_leaf_flat on the library's door as it stands (its Meshy source
    not to hand): the maps are kept, the leaf's vertices only move across it, a few mm."""
    bpy.ops.wm.open_mainfile(filepath=path)
    ob = bpy.data.objects["meshy_tower-door"]
    flatten_leaf(ob)
    shade_leaf_flat(ob)
    flatten_leaf_normals(ob)
    bpy.ops.wm.save_as_mainfile(filepath=path, relative_remap=True)


# The boxy props (steel panels, drawers, a desk's top): decimated, their flat panels came out
# in a few big triangles whose corners all sit on edges, and smooth shaded all over each corner
# took the normal of the edge it sits on, ~45° off its face. The panels lit up or went dark in
# wedges (a triangle at a time), and lamp rays leaving a surface along its normal set off from
# inside a neighbouring panel, or out under a desk's lip, and leaked light there. Shaded by
# angle instead: smooth across an edge whose faces meet within ANGLE, sharp at the rest.
BOXY = ("console", "cabinet", "desk", "bench", "radio")
ANGLE = 30.0


def shade_by_angle(ob, angle=ANGLE):
    """Smooth across the edges whose faces meet within `angle` degrees, sharp at the others;
    no custom normals (decimated, the import's no longer fit the faces)."""
    import math
    me = ob.data
    if me.has_custom_normals:
        with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob]):
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(angle))
    me.update()


def reshade(ob, angle=ANGLE):
    """shade_by_angle with the prop's normal map carried over: its own maps' surface (the old
    normals bent by the map) baked from a copy of it as it was onto its new normals, so the
    detail stays where it was and only the faces' broad shading changes. Writes the normal
    map back to its file."""
    import numpy as np
    scene = bpy.context.scene
    src = ob.copy()
    src.data = ob.data.copy()
    scene.collection.objects.link(src)
    shade_by_angle(ob, angle)
    nt = ob.data.materials[0].node_tree
    nmap = next(n for n in nt.nodes if n.type == "NORMAL_MAP")
    im = nmap.inputs["Color"].links[0].from_node.image
    w, h = im.size
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    bake = scene.render.bake
    bake.use_selected_to_active = True
    bake.use_cage = False
    bake.cage_extrusion = 0.005
    bake.max_ray_distance = 0.01
    bake.margin = 8
    mat = ob.data.materials[0]
    target_mat = bpy.data.materials.new("reshade_target")
    target_mat.use_nodes = True
    target = target_mat.node_tree.nodes.new("ShaderNodeTexImage")
    out = bpy.data.images.new("reshade_normal", w, h, alpha=False, float_buffer=True)
    out.colorspace_settings.name = "Non-Color"
    target.image = out
    target_mat.node_tree.nodes.active = target
    ob.data.materials[0] = target_mat
    for o in scene.objects:
        o.select_set(o in (src, ob))
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT")
    px = np.empty(w * h * 4, np.float32)
    out.pixels.foreach_get(px)
    ob.data.materials[0] = mat
    sm = src.data
    bpy.data.objects.remove(src)
    bpy.data.meshes.remove(sm)
    bpy.data.materials.remove(target_mat)
    bpy.data.images.remove(out)
    path = bpy.path.abspath(im.filepath)
    C.write(px.reshape(h, w, 4), path, w, "Non-Color")
    im.reload()
    print(f"{ob.name}: shaded by angle, normal map rebaked to {path}")


def fix_shading(path, names=BOXY):
    """reshade on the library's boxy props as they stand (their Meshy sources not to hand)."""
    bpy.ops.wm.open_mainfile(filepath=path)
    for name in names:
        reshade(bpy.data.objects[f"meshy_tower-{name}"])
    bpy.ops.wm.save_as_mainfile(filepath=path, relative_remap=True)


def build_all(sources, only=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    for name, p in PROPS.items():
        if only and name not in only:
            continue
        bpy.ops.import_scene.gltf(filepath=os.path.join(sources, f"{name}-source.glb"))
        hi_ob = next(o for o in bpy.context.selected_objects if o.type == "MESH")
        hi_ob.name = "meshy_high"
        size = sizes(hi_ob, p["size"])
        C.high(hi_ob, size, 0.0)
        lo_ob = low(hi_ob, f"tower-{name}", p["tris"])
        C.unwrap(lo_ob)
        if name == "door":
            flatten_leaf(lo_ob)
        if name in BOXY:
            shade_by_angle(lo_ob)
        paths = C.bake(hi_ob, lo_ob, f"tower-{name}", p["tex"], cage=p.get("cage", 0.02))
        if name not in BOXY:
            for poly in lo_ob.data.polygons:
                poly.use_smooth = True
        if name == "door":
            shade_leaf_flat(lo_ob)
            flatten_leaf_normals(lo_ob)
        lo_ob.data.materials.append(C.material(f"tower-{name}", paths))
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
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    if argv[:1] == ["--fix-door"]:
        fix_door(os.path.join(HERE, "tower-props.blend"))
        sys.exit(0)
    if argv[:1] == ["--fix-shading"]:
        fix_shading(os.path.join(HERE, "tower-props.blend"))
        sys.exit(0)
    src = os.path.expanduser(argv[0] if argv else "~/JScottGraves/meshy/tower")
    build_all(src)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "tower-props.blend"), relative_remap=True)
