"""A contact sheet of the building kit's parts, to look at each fitted part before it goes
into a building (a part fitted the wrong way round or to the wrong size shows at once):
each part from the front quarter and from the side, in name order (printed with its size).

    blender -b models/barracks-kit.blend --python models/kit_sheet.py -- OUT.jpg [a,b,...]

OUT.jpg is a grid of 480 by 300 pictures, four to a row, two to a part; with a list, only
those parts.
"""
import math
import os
import sys

import bpy
from mathutils import Vector

PREFIX = "meshy_barracks-"
W, H = 480, 300
VIEWS = ((25, 25), (90, 5))            # (azimuth from the front, elevation), degrees


def bounds(ob):
    bb = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    return (Vector([min(v[i] for v in bb) for i in range(3)]), Vector([max(v[i] for v in bb) for i in range(3)]))


def render_part(sc, ob, out_dir):
    for o in sc.objects:
        o.hide_render = o is not ob and o.type == "MESH"
    lo, hi = bounds(ob)
    c, r = (lo + hi) / 2, (hi - lo).length
    paths = []
    for k, (az, el) in enumerate(VIEWS):
        a, e = math.radians(az), math.radians(el)
        d = Vector((math.cos(e) * math.sin(a), -math.cos(e) * math.cos(a), math.sin(e)))
        cam = sc.camera
        cam.location = c + d * r * 1.8          # (the whole part in frame, a 50 mm lens)
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = os.path.join(out_dir, f"{ob.name[len(PREFIX):]}_{k}.png")
        bpy.ops.render.render(write_still=True)
        paths.append(sc.render.filepath)
    return paths, hi - lo


def tile(rows, out):
    """Puts the pictures into one grid, two to a row, with Blender's image API."""
    cols = 4
    n = sum(len(p) for p, _ in rows)
    grid_h = math.ceil(n / cols)
    sheet = bpy.data.images.new("sheet", W * cols, H * grid_h, alpha=False)
    px = [0.25] * (W * cols * H * grid_h * 4)
    k = 0
    for paths, _ in rows:
        for p in paths:
            im = bpy.data.images.load(p)
            src = list(im.pixels)
            x0, y0 = (k % cols) * W, (grid_h - 1 - k // cols) * H
            for y in range(H):
                i = ((y0 + y) * W * cols + x0) * 4
                px[i:i + W * 4] = src[y * W * 4:(y + 1) * W * 4]
            bpy.data.images.remove(im)
            k += 1
    sheet.pixels = px
    sheet.filepath_raw = out
    sheet.file_format = "JPEG"
    sheet.save()


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    out = os.path.abspath(os.path.expanduser(argv[0]))
    only = argv[1].split(",") if len(argv) > 1 else None
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE"
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.image_settings.file_format = "PNG"
    world = bpy.data.worlds.new("sheet")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.5
    sc.world = world
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3
    sun.rotation_euler = (0.7, 0.2, 0.5)
    sc.collection.objects.link(sun)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    parts = sorted((o for o in sc.objects if o.type == "MESH" and o.name.startswith(PREFIX)
                    and (not only or o.name[len(PREFIX):] in only)), key=lambda o: o.name)
    tmp = os.path.join(os.path.dirname(out), "kit_sheet_parts")
    os.makedirs(tmp, exist_ok=True)
    rows = []
    for ob in parts:
        paths, size = render_part(sc, ob, tmp)
        print(f"{ob.name[len(PREFIX):]}: {size.x:.2f} x {size.y:.2f} x {size.z:.2f} m")
        rows.append((paths, size))
    tile(rows, out)
    for paths, _ in rows:
        for p in paths:
            os.remove(p)
    os.rmdir(tmp)
    print(f"wrote {out}: {', '.join(o.name[len(PREFIX):] for o in parts)} (front quarter, side)")


main()
