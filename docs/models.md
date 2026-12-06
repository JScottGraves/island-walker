# Models from Blender

Props and small buildings can be modelled in Blender and placed on the island as structures.
The first one is the airstrip's avgas tank beside the hangar.

```
models/NAME.blend ──(models/export.py)──▶ Sources/IslandCore/Models/NAME.glb
                                                │  StructureModel (IslandCore)
structures.json: { kind, x, y, heading,         ▼
  elevation, properties: { model: NAME } } ──▶ BuildingRenderer: drawn, lit and shadowed
                                                like the hangar; colliders → walker walls
```

## Adding a model

1. Model it in Blender (5.3), in metres, following the conventions below. Either sculpt it
   by hand in `models/NAME.blend`, or write a build script like `models/avgas_tank.py` that
   makes the scene from code (reproducible, easy to tweak a size), saves the .blend and
   exports it.
2. Export it:

   ```bash
   /Applications/Blender.app/Contents/MacOS/Blender -b models/NAME.blend --python models/export.py -- Sources/IslandCore/Models/NAME.glb
   ```

   The exporter refuses a model whose materials don't follow the naming rule.
3. Place it: a structure kind in `Sources/IslandGen/Structures/` emits a `Structure` with
   `properties["model"] = "NAME"` and a zone under it (the pad: its surface, what may grow
   there, graded or not). `Airstrip.fuelTank` is the example: it reads the model's colliders
   to size the pad and keep it on the apron. The bundle needs baking again for new
   placements (the launcher does that by itself when IslandGen or IslandCore change).
4. Add a snapshot view (`Snapshots.structureViews`) and check it:

   ```bash
   .build/release/IslandApp BUNDLE --snapshot OUT --camera fuel-tank --time 10
   ```

## Conventions

| | |
|---|---|
| Units and axes | Metres, +Z up. +X runs along the structure's axis (its `heading`); the model's front looks towards −Y (Blender's front view), which is the structure's +v. |
| Origin | On the floor at the structure's centre. The model stands at the structure's `elevation`, level (no slope): carry walls and plinths a little below z = 0 as footings, so they meet a floor on a slight grade. |
| Materials | The first word of a material's name (before `_` or `.`) is the engine material: `concrete`, `block`, `steel` (rusted sections), `galvanised` (pipes, vents), `rubber`, `paint`. Any other name is paint. Paint takes the Principled BSDF's Base Color, so `paint_white`, `paint_blue`… are all the engine's weathered paint in their own colours. Nothing else from Blender's materials is used: the engine draws the surface (rust, chalking, grime) itself. |
| UVs, textures | Not needed: patterns are laid in metres by box projection per triangle. |
| Normals | Exported as Blender has them: shade smooth, with sharp edges by angle, for round things. |
| Colliders | Mesh objects named `COL_…`: never drawn; the walker can't cross the edges of a box round each one's xy extent. Keep them in a `colliders` collection, displayed as wire. |
| Budget | A prop seen from the apron: a few thousand triangles. The avgas tank is 5,568. |

## In the engine

- `StructureModel` (IslandCore) reads the .glb (one JSON and one binary chunk; node
  transforms; float positions and normals; 8, 16 or 32-bit indices) into a `BuildingMesh`
  in the structure's frame (u = glTF x, v = glTF z, up = glTF y), one vertex per triangle
  corner, with its engine material and paint colour. Models are read once and cached.
- `BuildingRenderer.mesh` turns every structure that names a model into world space with
  the hangar, so it's drawn in the depth prepass and shaded with equal depth, and its
  triangles go into the buildings' acceleration structure: it casts and receives
  ray-traced sun shadows, and shades itself. The paint colour rides in the vertex normal's
  w (8 bits a channel).
- `BuildingShaders` shades `paint` (chalked, splashed with grime near the ground, rust
  weeping down walls and chipped through), `galvanised` and `rubber` next to the hangar's
  materials.
- The app turns each model's colliders into `BuildingWall`s for the walker.
