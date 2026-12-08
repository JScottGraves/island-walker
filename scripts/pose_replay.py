"""Renders the walker's poses, dumped by PoseDumpTests, on the robot macaque model in Blender.

    POSE_DUMP=DIR swift test -c release -Xswiftc -enable-testing --filter PoseDumpTests
    Blender -b models/robot-macaque.blend --python scripts/pose_replay.py -- DIR/hop-up.json OUTDIR [640x360]

Writes OUTDIR/NAME-0001.png… at 30 frames a second (every other one of the dump's 60), seen
from the body's left, following it. The ground is the dump's: flat, with a ledge `ledge`
metres up (or down) east of x = 0. The .blend isn't saved.

Each part's pose maps the modelled stance to the posed one in the body frame (x right,
y forward, z up; the model's Blender frame), which sits at the body's position, turned to
its heading; the engine's world is Blender's.
"""
import bpy
import json
import math
import sys
from mathutils import Matrix

args = sys.argv[sys.argv.index("--") + 1:]
path, out = args[0], args[1]
width, height = (int(v) for v in (args[2] if len(args) > 2 else "640x360").split("x"))
data = json.load(open(path))
name = data["name"]
scene = bpy.context.scene

# The parts, freed from their parents (their decorations stay on them), at rest.
parts = {n: bpy.data.objects[n] for n in data["names"] if n in bpy.data.objects}
rest = {n: o.matrix_world.copy() for n, o in parts.items()}
for n, o in parts.items():
    o.parent = None
    o.matrix_world = rest[n]

# The ground: flat to x = 0, then `ledge` up or down.
for o in list(bpy.data.objects):
    if o.name.startswith("stage_ground"):
        bpy.data.objects.remove(o)
ledge = data["ledge"]
mat = bpy.data.materials.new("replay_ground")
mat.diffuse_color = (0.35, 0.33, 0.3, 1)
mat.use_nodes = True
mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.35, 0.33, 0.3, 1)
edge = mat.node_tree.nodes.new("ShaderNodeTexChecker")
edge.inputs["Scale"].default_value = 40
edge.inputs["Color1"].default_value = (0.36, 0.34, 0.31, 1)
edge.inputs["Color2"].default_value = (0.3, 0.28, 0.26, 1)
mat.node_tree.links.new(edge.outputs["Color"], mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
for (x0, x1, top) in [(-30.0, 0.0, 0.0), (0.0, 30.0, ledge)]:
    bottom = min(0.0, ledge) - 1
    bpy.ops.mesh.primitive_cube_add(size=1, location=((x0 + x1) / 2, 0, (top + bottom) / 2))
    box = bpy.context.active_object
    box.scale = (x1 - x0, 30, top - bottom)
    box.data.materials.append(mat)


def place(frame):
    p, h = frame["position"], frame["heading"]
    turn = Matrix(((math.cos(h), math.sin(h), 0, p[0]),
                   (-math.sin(h), math.cos(h), 0, p[1]),
                   (0, 0, 1, p[2]),
                   (0, 0, 0, 1)))
    for i, n in enumerate(data["names"]):
        if n not in parts:
            continue
        m = frame["parts"][i]
        pose = Matrix([[m[c * 4 + r] for c in range(4)] for r in range(4)])
        parts[n].matrix_world = turn @ pose @ rest[n]


cam_data = bpy.data.cameras.new("replay_cam")
cam_data.lens = 35
cam = bpy.data.objects.new("replay_cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
scene.render.resolution_x, scene.render.resolution_y = width, height
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
try:
    scene.render.engine = "BLENDER_EEVEE_NEXT"
except TypeError:
    scene.render.engine = "BLENDER_EEVEE"

frames = data["frames"][::2]
only = [int(v) for v in (args[3].split(":") if len(args) > 3 else [])]
xs = [f["position"][0] for f in frames]
follow = name != "fall"
for k, frame in enumerate(frames):
    if only and not (only[0] <= k < only[1]):
        continue
    place(frame)
    p = frame["position"]
    # From ahead of the body on its right, following it along x.
    x = sum(xs[max(0, k - 8):k + 1]) / len(xs[max(0, k - 8):k + 1]) if follow else xs[0]
    cam.location = (x + 1.2, -5.5, max(ledge, 0) + 1.3)
    cam.rotation_euler = (math.radians(82), 0, math.radians(12))
    scene.frame_set(1)
    scene.render.filepath = f"{out}/{name}-{k + 1:04d}.png"
    bpy.ops.render.render(write_still=True)
