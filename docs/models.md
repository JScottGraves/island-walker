# Models from Blender

Props and small buildings can be modelled in Blender and placed on the island as structures.
The first one was the airstrip's avgas tank beside the hangar; the apron floodlight (a solar
pole with two sodium floodlights, `models/floodlight_pole.py`) is the first with lamps, and
the pilot shack beside the hangar (`models/pilot_shack.py`: a block hut with a radio mast and
a caged incandescent safety light over its door) the second.
The wheel chocks and tow bar (`models/chocks_towbar.py`) are the first loose props: left on the
concrete in front of the hangar's door, flat on the floor, with no colliders.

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
| Materials | The first word of a material's name (before `_` or `.`) is the engine material: `concrete`, `block` (400 × 200 mm concrete block in running bond, whitewashed and weathered; close up its joints are recessed, with parallax, and its faces coarse-textured), `steel` (rusted sections), `galvanised` (pipes, vents), `rubber`, `paint`, `solar` (a solar panel's cells: dark blue under glass, a silver grid, dust), `lamp` (a lamp's glass: glows when the lamps are on). Any other name is paint. Paint takes the Principled BSDF's Base Color, so `paint_white`, `paint_blue`… are all the engine's weathered paint in their own colours. Nothing else from Blender's materials is used: the engine draws the surface (rust, chalking, grime) itself. |
| UVs, textures | Not needed: patterns are laid in metres by box projection per triangle. |
| Normals | Exported as Blender has them: shade smooth, with sharp edges by angle, for round things. |
| Lamps | Spot lights (exported as KHR_lights_punctual) are lamps: the engine lights the ground from them at night (below). Put each a few centimetres in front of its glass. Their colour and power in Blender are for the preview only. |
| Turning to the sun | Everything under an empty named `SUN_…` turns about that empty's origin so its front (−Y) faces the equator (south) whichever way the structure stands: solar panels. |
| Colliders | Mesh objects named `COL_…`: never drawn; the walker can't cross the edges of a box round each one's xy extent. Keep them in a `colliders` collection, displayed as wire. Props lower than a step (chocks, a tow bar) have none: the walker steps over them. |
| Budget | A prop seen from the apron: a few thousand triangles. The avgas tank is 5,568; the chocks and tow bar 1,004. |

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

## Lamps

Structures whose model has spot lights light up at night (`Floodlights` in the engine):

- **Switching.** A photocell (`Photocell`, IslandCore) turns them on when the sun sinks 2°
  below the horizon and off when it rises past that, from the moving time of day.
- **Lamp types.** The structure's `lamp` property picks the lamp (`LampType`): `hps` (high-pressure sodium,
  golden orange near 2,100 K, full in about 4½ minutes after a dim bluish-white start) or
  `lps` (low-pressure sodium, the single 589 nm line: everything a shade of orange, starting as
  a dim neon-red glow and full after about 10 minutes). `SodiumLamp` holds their colours and
  warm-up; or `incandescent`, a plain bulb near 2,700 K that is full the moment it is switched
  on (the pilot shack's door light). `--lamps off|hps|lps` overrides the sodium lamps in the
  app (the bulb stays a bulb).
- **Brightness and reach.** The structure's `lampIntensity` property sets its lamps' intensity
  (renderer irradiance at 1 m on the axis; `Floodlights.intensity`, 40, when it has none). A
  lamp's light is faded out past its reach, 220 m for a floodlight and shorter by the square
  root of the intensity for dimmer lamps (`Floodlights.range`): the door light at 2 reaches
  about 49 m, so it costs shadow rays only round the shack. Each lamp lights in its own colour;
  how monochrome the summed light is follows the strongest sodium lamp.
- **Light.** After the sun rays, the `lampLight` pass traces a shadow ray from every pixel's
  prepass surface to each lamp that reaches it against the buildings (hangar, tank, the pole
  itself), so the hangar and the tank cast shadows across the apron, and keeps which lamps
  each pixel sees, one channel per lamp. The rays stop 0.8 m short of the lamp: going into the
  floodlight's own small, dense parts was most of their cost. The shading passes then light
  their surfaces from the lamps they see themselves (`lampsSeen`, `lampsOn`: spot cone with a
  little spill past it, inverse square faded out by 220 m) with their final normals, so
  parallax relief (ground textures and rock, the asphalt's cracks, bark, block joints and
  faces) and normal-mapped detail (the hangar's corrugated doors) show under the lamps as they
  do in the sun. The relief's self-shadow marches towards the strongest lamp at each pixel as
  well as the sun; light from the others isn't self-shadowed.
- **Glass and halo.** `lamp` glass glows in its nearest lamp's colour, and a camera-facing halo
  is added round each lit lamp, strongest looking into its beam, smaller for a dimmer lamp.
- **Cost.** Nothing by day (the pass isn't run). At night, about 1 ms at 2560×1440 on an M3
  with the pole in view, over three runs each with `--lamps off` / on: `floodlight-apron`
  18.3–19.7 → 19.9–20.1 ms, `fuel-farm` 17.5–19.1 → 18.9–19.1 ms; less when it's far off.
  With the pilot shack's door light as well (three runs each, lamps on / `--lamps off`):
  `pilot-shack` 20.4–20.6 / 17.2–19.6, `pilot-shack-apron` 20.9–21.1 / 19.2–19.6, and the worst,
  `pilot-shack-door` (the shack filling the frame), 24.9–25.5 / 15.6–16.3 ms: there every pixel
  traces rays to both the door light and the floodlight, the latter grazing along the
  hangar's front. Without ray tracing (`--shadows horizon`)
  only the glass and the halo light up.
- **Brightness.** `Floodlights.intensity` is far above a real floodlight's: the renderer's
  eye adapts to the night only 8× (SunPath's exposure cap), so this is what reads as a lit apron.

Loose props such as the chocks need no zone of their own: they lie on the apron's concrete
(`Airstrip.chocks`, a structure with `zones: []`, level with the apron's grade line). They cost
about 0.1 ms at 2560×1440 with them filling the view (`chocks`, `chocks-door`, day and night).

Views: `floodlight` (across the apron at the pole, the hangar's door and the tank),
`floodlight-apron` (beside the pole along its beam), `floodlight-pole` (up at the heads and
the panel); `pilot-shack` (on the apron in front of it, the mast and the hangar beside it),
`pilot-shack-door` (at the door and its lamp), `pilot-shack-apron` (back across the apron at
the shack, the hangar and the floodlight).

## Articulated models: the robot macaque

`models/robot_macaque.py` builds the walker's body (`Models/robot-macaque.glb`) as one glTF
node per rigid part (pelvis, abdomen, chest, neck, head, a battery pack when `BATTERY` is on, and per limb thigh/shank/
foot/toes or upper arm/forearm/hand/fingers), each with its origin at its joint and parented
down the chain. Export it with:

    blender -b --factory-startup --python models/robot_macaque.py -- export Sources/IslandCore/Models/robot-macaque.glb

`StructureModel.parts` lists every drawn node with its vertices, pivot and parent. The
Walker module's `Skeleton` reads them in the body frame (x right, y forward, z up: the
structure frame's (u, −v, up)), and `Gait` poses them. `WalkerBodyRenderer` draws the parts
in one draw, each vertex naming its part. Material names map as usual, with the walker's own
codes: paint → kWalker (yellow, gunmetal, black stencils, red labels; lightly worn through
to stainless), a near-black paint (darker than 0.03) → the eyes' lenses, galvanised →
brushed stainless, lamp → the eyes' tiny indicator LEDs in their own colour (`lamp_red`,
`lamp_blue`, and the Meshy head's orange lens rings, `lamp_orange`), always lit.

The head is generated in Meshy rather than built in the script: `models/meshy-head.blend` holds
it already fitted (facing +Y, scaled to the walker, its origin at the head joint) and split from
its texture into flat colours per face (`paint_yellow`, `paint_gunmetal`, `paint_gunmetal_dark`,
`paint_lens`, `lamp_orange`), since the engine reads no textures. `meshy_head()` loads it in place
of the procedural head; set `MESHY_HEAD = False` for the old one. The torso is the same:
`models/meshy-torso.blend` holds one Meshy torso fitted so its shoulder and hip sockets sit on
the old joints, cut across the body at gaps between its rings into `meshy_pelvis`,
`meshy_abdomen` and `meshy_chest`, each about its old joint (`MESHY_TORSO`). The shadow boxes
leave out the outer 2% of each part's vertices along each axis, so a loose flange doesn't
stretch a box past the part.
The arms are one Meshy arm (`models/meshy-arms.blend`), generated hanging straight, cut at its
elbow and wrist centres and across the knuckles; each piece is turned onto its old bone (elbow
hinge along x, palm down, fingers forward on the ground) about its old joint, and the whole arm
mirrored for the right (`MESHY_ARMS`).
The legs are one Meshy hind leg (`models/meshy-legs.blend`), standing straight, cut at its
knee and ankle centres and across the toes' roots: thigh and shank on their old bones (kneecap
forward), the foot and toes scaled 0.85 so the ankle keeps its height with the sole flat on the
ground, the big toe inside, mirrored for the other side (`MESHY_LEGS`). The toes are cut at the walker's
toe joint, so they bend where they join the foot. The chest's open neck socket is capped with a
low gunmetal dome.
Shadows come from a rounded box fitted round each part (fingers and toes left out).
Rename or remove a part and the skeleton's lookups (`Skeleton(model:)`) will name what's
missing.

Its standing clips (rise, stand, shuffle, lower: Q in the app) are keyed on the saved
model's parts by `models/robot_macaque_clips.py` and exported, as every part's body-frame
transform per frame at 30 fps, to a JSON sidecar beside the model (the glTF reader takes
meshes and node transforms, not animation channels):

    blender -b models/robot-macaque.blend --python models/robot_macaque_clips.py -- export Sources/IslandCore/Models/robot-macaque-clips.json

In an open Blender, run the file and call `build()` to key them on the timeline (markers name
each clip) and look them over. The Walker module's `Clips` reads the export and `Standing`
plays it over the gait.
