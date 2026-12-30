"""Export the open .blend as an engine model (.glb), checking it follows the conventions.

    blender -b models/NAME.blend --python models/export.py -- Sources/IslandCore/Models/NAME.glb

Conventions (docs/models.md):
  * Metres, +Z up. The origin is on the floor at the structure's centre; +X runs along the
    structure's axis (its heading) and the model's front looks towards -Y.
  * Each material's name starts with an engine material: concrete, block, steel (rusted),
    galvanised, rubber or paint. Paint takes its colour from the Principled BSDF's Base
    Color, so paint_white, paint_blue ... are all paint in different colours.
  * Or the material is textured: image textures on its Principled BSDF (base colour,
    normal map, roughness and metallic, emission), or a name starting pbr_ (factors only).
    The engine draws these from the maps (glTF PBR), so texture coordinates and the images
    are exported with the model.
  * Mesh objects named COL_... are colliders: the walker can't enter their footprint (a box
    round their xy extent). They are exported but never drawn. So are a building's FLOOR_...
    (stood on), WALL_... (walls at any height) and RAMP_... (stairs) colliders.
  * Boxes named ROOM_... and PORTAL_... are a building's rooms and the openings between them:
    exported, never drawn; the engine draws only the rooms a view can see into.
  * Everything below z = 0 is footing, hidden under a floor on a slight grade.
  * `solar` is a solar panel's cells, `lamp` a lamp's glass (it glows when the lamps are on).
  * Spot lights are lamps: the engine lights the ground from them at night. Objects under an
    empty named SUN_... turn to face the equator whichever way the structure stands.

Also importable from a build script (models/avgas_tank.py) as `export(path)`.
"""

import sys

import bpy

# Collider objects' name prefixes: never drawn (COL_ props' boxes; a building's floors, walls
# and ramps for the walker).
COLLIDERS = ("COL_", "FLOOR_", "WALL_", "RAMP_")
# A building's rooms and the openings between them (boxes, never drawn): what is seen from where.
ROOMS = ("ROOM_", "PORTAL_")
ENGINE_MATERIALS = ("concrete", "block", "steel", "galvanised", "rubber", "paint", "solar", "lamp", "surface")


def engine_material(name):
    base = name.split(".")[0].split("_")[0].lower()
    return base if base in ENGINE_MATERIALS else None


def textured(material):
    """A material the engine draws from its own glTF maps: one with image textures, or
    named pbr_..."""
    if material.name.lower().startswith("pbr"):
        return True
    tree = material.node_tree if material.use_nodes else None
    return bool(tree) and any(n.type == "TEX_IMAGE" and n.image for n in tree.nodes)


def any_textured():
    return any(slot.material and textured(slot.material) and engine_material(slot.material.name) is None
               for obj in bpy.context.scene.objects if obj.type == "MESH" and not obj.hide_render
               for slot in obj.material_slots)


def check():
    """Problems that would make the engine draw the model wrong, as text (empty when none)."""
    problems = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        if obj.name.startswith(COLLIDERS + ROOMS):
            continue
        if not obj.data.materials:
            problems.append(f"{obj.name}: no material")
        for slot in obj.material_slots:
            if slot.material is None or (engine_material(slot.material.name) is None
                                         and not textured(slot.material)):
                problems.append(f"{obj.name}: material {slot.material.name if slot.material else None!r} "
                                f"doesn't start with one of {', '.join(ENGINE_MATERIALS)} "
                                f"and has no image textures")
    return problems


def export(path):
    problems = check()
    if problems:
        raise SystemExit("model doesn't follow the conventions:\n  " + "\n  ".join(problems))
    bpy.ops.export_scene.gltf(
        filepath=path,
        export_format="GLB",
        export_apply=True,          # modifiers baked in
        export_yup=True,            # glTF's frame; the engine turns it back
        # The engine lays its own materials' patterns in metres; textured ones need their UVs.
        export_texcoords=any_textured(),
        export_image_format="AUTO",  # JPEG stays JPEG, the rest PNG
        export_normals=True,
        export_materials="EXPORT",
        export_extras=True,         # custom properties: a material's reliefDepth (parallax)
        export_cameras=False,
        export_lights=True,         # spot lights are the engine's lamps (Floodlights)
        export_animations=False,
        use_visible=False,
    )
    print(f"exported {path}")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) != 1:
        raise SystemExit("usage: blender -b MODEL.blend --python models/export.py -- OUT.glb")
    export(argv[0])
