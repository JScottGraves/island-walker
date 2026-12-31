# Models from Blender

Props and small buildings can be modelled in Blender and placed on the island as structures.
The first one was the airstrip's avgas tank beside the hangar (since rebuilt from Meshy, below); the apron floodlight (a solar
pole with two sodium floodlights, `models/floodlight_pole.py`) is the first with lamps, and
the pilot shack beside the hangar (`models/pilot_shack.py`: a block hut with a radio mast and
a caged incandescent safety light over its door, since rebuilt from the generated building kit,
below) the second.
The wheel chocks and tow bar (`models/chocks_towbar.py`) are the first loose props: left on the
concrete in front of the hangar's door, flat on the floor, with no colliders.
The wheeled fire extinguisher cart by the floodlight pole (`models/extinguisher_cart.py`) is
the first prop generated in Meshy and baked down to a prop's budget (below). The hangar itself
(`models/hangar.py`) is the first building from Meshy: it replaces the hangar built in code,
which stays as the fallback. The avgas station (`models/avgas_station.py`) is two Meshy models,
the tank in its dike and the dispenser, put together into the one `avgas-tank` model.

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
| Materials | The first word of a material's name (before `_` or `.`) is the engine material: `concrete`, `block` (400 × 200 mm concrete block in running bond, whitewashed and weathered; close up its joints are recessed, with parallax, and its faces coarse-textured), `steel` (rusted sections), `galvanised` (pipes, vents), `rubber`, `paint`, `solar` (a solar panel's cells: dark blue under glass, a silver grid, dust), `lamp` (a lamp's glass: glows when the lamps are on). Paint takes the Principled BSDF's Base Color, so `paint_white`, `paint_blue`… are all the engine's weathered paint in their own colours. For these nothing else from Blender's materials is used: the engine draws the surface (rust, chalking, grime) itself. A material whose name starts with none of these words is **textured** when it has image textures (or is named `pbr_…`): drawn from its own glTF PBR maps (below). Otherwise it is paint in its base colour. |
| UVs, textures | The engine materials need none: their patterns are laid in metres by box projection per triangle. Textured materials use the model's UVs and images (see Textures). |
| Normals | Exported as Blender has them: shade smooth, with sharp edges by angle, for round things. |
| Lamps | Spot lights (exported as KHR_lights_punctual) are lamps: the engine lights the ground from them at night (below). Put each a few centimetres in front of its glass. Their colour and power in Blender are for the preview only. |
| Turning to the sun | Everything under an empty named `SUN_…` turns about that empty's origin so its front (−Y) faces the equator (south) whichever way the structure stands: solar panels. |
| Colliders | Mesh objects named `COL_…`: never drawn; the walker can't cross the edges of a box round each one's xy extent. Keep them in a `colliders` collection, displayed as wire. Props lower than a step (chocks, a tow bar) have none: the walker steps over them. Each box is raised to the tallest drawn part inside its footprint, except parts inside another collider: a roof can have its own boxes, clear of the ground, over a walls' box (the pilot shack's eaves, climbed by the walker). |
| Buildings to walk through | A building's colliders are named by what they are, and keep the box they are modelled as (they don't grow to what's drawn in them): `FLOOR_…` slabs stood on, so an upper floor is out of reach from the one under it and each storey stands on its own; `WALL_…` boxes fend the walker off at any height and are never stood on, hopped onto or climbed (walls, railings: keep a window's wall solid so it can't hop out); `RAMP_…` solid wedges whose top rises along one axis, walked like the ground (a flight of stairs through the middle of its treads). `models/kit.py` makes them with the drawn parts (below). |
| Rooms | A building's rooms and openings, so only what is in sight of it is drawn: `ROOM_…` boxes, `PORTAL_…` boxes in every opening between them or to the outside. Never drawn (see Rooms, below). |
| Budget | A prop seen from the apron: a few thousand triangles. The Meshy avgas station is 12,164 (the procedural tank was 5,568); the chocks and tow bar 1,004; the extinguisher cart 5,500 (from Meshy's 894k). A building seen close and from inside: the hangar is 45,000 (24k decimated outside, doubled by its inside, long edges split), in six 2048² sheets. |

## Buildings from the kit: the control tower

`models/kit.py` is a kit of building pieces on a 5 cm grid, each drawing itself and adding the
colliders the walker needs: `wall` (with door and window openings; doors are gaps in its
WALL_ boxes, windows aren't), `slab` (a floor with stairwell holes, cut into FLOOR_
rectangles), `stair` (a solid concrete flight and its RAMP_, plus a FLOOR_ for the half tread
at its head), `railing` (pipe posts and rails over a WALL_), `window_frame`, `door_frame` and
`debris`. Doors are 1.2 m wide and railings and sills 1.1 m high: over the walker's 1 m hop.

`models/control_tower.py` builds the airfield's derelict control tower from it (7,200
triangles, engine materials only): 8 m square, ground, first and second floors 3 m apart, a
cab at 9.15 m with a catwalk round it, a dog-leg of three 17-step flights (32°) in a stairwell
along its east side. `Airstrip.controlTower` stands it in the apron's back corner at the end
away from the hangar, its door facing the runway. Views `control-tower`, `-door`, `-office`,
`-stairs`, `-radio`, `-cab`, `-catwalk`; third person `tp-tower`, `tp-tower-stairs`,
`tp-tower-cab`, `tp-tower-catwalk` (the last two start the body on the cab floor).
`ControlTowerTests` walks the real model's colliders from the front door to the catwalk.

The build script runs in Blender 5.3, or headless from Python with the `bpy` module from PyPI
(`pip install bpy==5.3.0`, Python 3.13), which is how it can be rebuilt without a Mac.

**Indoor light.** A model with any FLOOR_ collider gets its indoor light baked when the island
loads (IndoorLight: probes every ~0.35 m in and around it, how much sky and bounce light the
windows and doors let in). Rooms are lit by what their openings let in, so give a room a window
or a doorway if it should not be dark; walls should be closed solids (a probe inside one is
found by seeing the backs of its faces). Each probe also knows how far it sees along the axes,
so one behind a partition, however thin, lends no light to this side of it. With ray tracing the
GPU works it out (IndoorRelight, ~50 ms a building at load), and again whenever a door swings or a
bulb moves: a round takes about 15 frames at about 1 ms each, tracing only the rays that pass the
door, then the light fades over; nothing moving costs nothing. Without ray tracing the CPU bakes it
once, the doorways open. `ISLAND_INDOOR=off` lights them as outdoors, to compare.
Such a building's spot lights (LAMP_) inside it (over its floors, up to 3 m above the top one:
`StructureModel.bulbs`) don't join the island's few floodlights: their bounced
light goes into the same probes (any number of them), their own is traced like the floodlights',
switched by the photocell. A bare bulb (incandescent, intensity 0.25) unless
the structure's "lamp" and "lampIntensity" properties say otherwise. A lamp outside it, like the
one over the pilot shack's door, stays a floodlight, with the reach its intensity gives it.

**Kit surfaces.** A material named surface_<layer> (outside, plaster, peeling, concrete, rust,
paint) draws from a photo-scanned CC0 set (Poly Haven) in `Sources/IslandCore/Models/surfaces/`,
packed by `tools/kit_surfaces.py`: a 1024² colour JPEG and a detail JPEG (normal x, y; height).
The engine lays it in metres on the box projection's planes (no UVs needed) through hex tiles,
each tile corner shifted and, for layers without a direction, turned, so no repeat shows; over
that come colour patches metres across, rain streaks and splashed dirt on outside walls,
plaster flaked off in patches, and paint layers tinted with the material's base colour. Kit
models (`models/kit.py`) use these for everything but galvanised steel and lamp glass.

**Meshy fixtures.** `models/tower_props.py` turns Meshy text-to-3D models (sources kept on
the Mac in `~/JScottGraves/meshy/tower/`) into a library, `models/tower-props.blend`: each
prop scaled to its canonical size (front towards -Y), decimated, unwrapped and baked to
`models/textures/tower-NAME-*.jpg`. Kit builds place them with `kit.place` (turned, tipped,
sized per spot, with a COL_ box) and hang Meshy's leaf on `kit.door(..., model=)`. Rebuild the
library before the tower when a prop changes.

**Hinged doors.** An object named DOOR_... is a door: one mesh (leaf, handle, hinges), its
origin on the hinge line (vertical), modelled shut (`kit.door` makes one). Custom properties
(exported as glTF extras): "swing" [from, to] in degrees, counter-clockwise seen from above
(±90 if missing), and "open", where it stands when the island loads. The walker pushes a door
by walking into it (Walker's Doors), and it stays where it was left; at its stop it is a wall.
The renderer turns its vertices on the GPU and refits the sun rays' structure when it moves.
The indoor light follows too: a shut door keeps the next room's bounced light and daylight out (its
few-centimetre gaps are sealed for the bounced light, which has too few rays for them; the lamps'
own traced light still shows through). `ISLAND_SWING_DOOR=k` swings the k-th door, to look at it. Keep the swing clear of walls and
furniture, the hinge 9 cm in from the jamb's edge so the handles clear the wall (`DoorsTests`
checks the tower's, `PilotShackTests` and `ShipwreckTests` theirs). Hung so far: the tower's
seven (Meshy's leaf), the pilot shack's front door (`models/pilot_shack.py`, the generated
kit's leaf in a steel frame; one room with the tower's radio bench, desk and cabinet) and the wreck's wheelhouse door (`models/shipwreck.py --add-door`, rusted, hung on the
saved model so the hull's maps aren't baked again).

**Rooms.** `ROOM_name` boxes (`ROOM_name.001`, … join them into one room) and `PORTAL_…` boxes,
each filling an opening through a wall (doorway, window, stairwell, tear), tell the renderer
what can be seen from where (`RoomPlan`). `kit.room` and `kit.portal` make them, and `kit.wall`
a portal for each of its openings. The rules:

- A portal runs through the whole thickness of its wall or slab, its thinnest side, and joins what
  lies just past its two faces: two rooms, or a room and the outside. The same on both sides is a
  mistake: the building is then drawn whole, and a line printed at load.
- Every way light gets from one room to the next needs a portal, a crack included: what is behind
  a missing one vanishes. A door leaf doesn't count: its doorway is open whichever way it stands.
- A triangle belongs to every room its bounds touch, and to the outside unless one room's box
  holds it whole. So a room's box reaches a little way into its walls, floor and ceiling
  (`into`, 5 cm; more where they are dished): their inside faces are then the room's own. Two
  rooms' boxes must not meet.

`RoomPlanTests` shoots rays from random eyes in and round the tower and the wreck and fails if
one hits a triangle that would have been left out (`ISLAND_ROOM_SAMPLES=12` for more eyes); add a
new building with rooms to it.

**No z-fighting.** Two drawn surfaces in the same plane that overlap flicker (buildings are
drawn from both sides, so faces either way round count), unless the overlap is buried in a
solid. Kit pieces never share a face: a sill stands 1 cm proud of the wall, frame bars step in
depth, rails are thinner than posts, slab and ceiling edges run halfway into the walls. Check a
model with `models/zfight_check.py FILE.blend` (needs `shapely`; names the objects, exits 1 if
any) and `ZFightTests` keeps the kit's buildings clean in the test suite.

## The generated building kit: the barracks

`models/barracks_kit.py` builds `models/barracks-kit.blend`, a kit of building parts on a 3 m
module, from 3D models generated on the DGX Spark: reference pictures from ComfyUI (Krea,
`~/genimage.py`), then TRELLIS.2 (its highest-detail model, `~/toggle3d.sh trellis
1536_cascade`) for each picture. The full models (about a million triangles each) are kept on
the Mac in `~/JScottGraves/meshy/barracks/NAME.glb`, their pictures in `ref/` beside them.
The parts: `wall`, `wallwin` (a window, its glass gone), `walldoor` (a doorway) panels 3 m
long, 2.7 m high, 0.2 m thick; `gable` (the 6.3 m triangle on a 25° roof); `pier` (0.3 m
square); `roof` (a 3 m bay of corrugated iron on two purlins, down one slope); `door` (the
leaf); and furniture (`bunk`, `footlocker`, `locker`, `stove`). For each the builder:

- **fits** the model to the module: scaled to its outline (1% quantiles, so stray bits don't
  count), its thickness from the two peaks of the area-weighted heights of its faces square to
  the wall (TRELLIS's normals can't be trusted), its opening found by rays and moved onto the
  kit's (`DOORWAY`, `WINDOW`), and cropped at the module's planes. The roof's outline is measured
  across the middle of the sheets (the purlins stick out past them), its underside at the
  commonest height of the faces looking down.
- makes a **relief** game copy: TRELLIS's surfaces are thin closed shells (two skins
  millimetres apart), which turn to slivers and holes when decimated. Instead rays on a 2.5 cm
  lattice measure the part's front and back, the two reliefs are joined round their outline
  and openings into one closed solid exactly on the module's lines, then decimated to the
  part's budget (400 to 2,200 triangles; the whole barracks is about 99,000: its worst view at
  1440p is 24.4 ms). The roof's holes are filled (rain and sun came
  through them), and small pinholes in the walls too. A part TRELLIS made at an angle is
  **squared up** first (the doubled-angle mean of its faces' horizontal normals); a window or
  doorway is found as runs that bridge its bars and frame; a wall whose back came out a blank
  smudge is **mirrored** from its front. Furniture, which isn't slab-like, is thickened 16 mm
  (a shell thinner than the voxels breaks into holes), remeshed on 12 mm voxels and decimated.
- the concrete and the ridge (`beam`, a 3 m ring beam segment; `slab`, a 3 m square floor tile
  0.7 m deep; `step`; `ridge`, a cap 3 m long) are **blocks** and a **ridge**: scaled to their
  box by robust extents, the slab's and step's walked-on top (and the beam's, the walls' tops are
  just under it) pressed to within 4 mm of its height. They aren't cut: a cut's cap has no map
  and bakes black, and the full part's surface past the box is what the bake gives the game
  copy's ends. The beam's game copy is a relief; the slab and step are remeshed (a relief's sides
  are curtains off its outline, streaked in the bake), keeping only the outer surface (TRELLIS's
  double skin remeshes hollow). The ridge cap was generated as a corrugated sheet: levelled (a fit
  of z to 1, x, y, x²), then each side sheared down to the roof's pitch.
- **bakes** every part into one of three shared 2048² sheets, `models/textures/barracks-shell-*`,
  `barracks-fit-*` and `barracks-base-*` (the concrete and ridge) (colour, metal-rough and a
  normal map from the full model): the engine keeps every texture layer at 2048², so parts
  sharing a sheet cost one layer, not one each.

    blender -b --factory-startup --python models/barracks_kit.py -- [SOURCES] [--only a,b]

TRELLIS's 1536_cascade takes 4 to 10 minutes a model, past the NIM's 300 s default request
timeout (502s, and the timed-out job still holds the queue): start it with
`NIM_TRITON_REQUEST_TIMEOUT=1500000000` (its compose file passes it through).

`models/kit_building.py` puts a building together from it, part by part on the grid: a `Plan`
is a block building two bays deep (the gable spans 6.3 m) and any number of bays long, its
wall lines (a panel per bay, a pier at every joint; the long walls 1 cm down into the slab, the
end walls and partitions 5 mm deeper and the piers 1 cm deeper, so no bottoms or tops share a
plane), partitions, the slab (a kit tile under each bay's half, every other one 25 cm over its
neighbours' chipped edges and 2 mm higher) with a kit step at each outside door, the ring beam
(kit segments, every other one 2 cm over its neighbours' ends, 1.5 mm proud and 2 mm lower), the
gables on it (sunk a centimetre: their bottom edges are ragged), the roof bays on each slope
(every other bay lapped 8 mm over its neighbours: butted edge to edge, the seams let the sun
through) and the kit's ridge cap on each bay (every other one 12 mm higher, lapped over its
neighbours). The steel door frames are still boxes (thin profiles the generators can't make); hinged doors
(the kit's leaf) in steel frames that line the generated walls' ragged reveals, each leaf half a
centimetre clear of its frame; WALL_ colliders with a gap at each doorway. Rooms reach 9 cm into
their 20 cm walls (the generated block faces are uneven) and under the roof are 96 strips 6 cm
wide, each up to the sheets' underside over its middle: the roof's underside and the gables'
tops touch the room but hardly any of the sheets' top faces lie wholly in it (a triangle wholly
in one room is drawn only with it, and from outside that bit of the roof would be culled).
PORTAL_s are 8 cm bigger than the kit's openings all round (the reveals splay out). `turn`
rotates the finished building (its doors' origins stay on their hinges).

**Making another kit building** (what the barracks and the pilot shack taught):

1. Settle its footprint (bays), where it stands, its doors and windows, and what has to be
   generated before starting: a size change half way rebuilds everything after it.
2. New parts: pictures first, all in one go, then the meshes in one run (the Spark's
   generators share its GPU, and each switch costs minutes):

       python3 tools/spark_gen.py pictures ~/JScottGraves/meshy/barracks NAME="prompt" ...
       python3 tools/spark_gen.py meshes ~/JScottGraves/meshy/barracks NAME=ref/new/NAME-1.png ...

   Add each to `PARTS` in `models/barracks_kit.py` and rebuild just its sheet with
   `--only NAME` (about a minute; the whole kit takes five).
3. Look at every fitted part before it goes into a building (a part fitted backwards or to
   the wrong size shows at once):

       blender -b models/barracks-kit.blend --python models/kit_sheet.py -- kit.jpg [a,b]

4. The building: start it with

       python3 tools/new_building.py NAME --bays N [--room ROOM] [--build]

   It writes `models/NAME.py` (a `Plan` N bays long with a front door, windows and one room),
   adds NAME to `Sources/IslandCore/KitBuildings.swift` (the shared tests and the `NAME-front`
   and `NAME-in` snapshot views go by that list) and with `--build` builds and exports it. Then
   change its `PLAN` if it needs other walls, doors or rooms, add its furniture and props, and
   place it on the island (a rule in `Sources/IslandGen`, like the barracks' in `Airstrip.swift`). Generated parts aren't cut square (the cut face has no map and bakes black), and
   anything that meets flush is staggered or lapped (walls, piers, slab tiles, beam, roof bays):
   `models/zfight_check.py` must pass.
5. Tests: being in `KitBuildings.names` puts it through `KitBuildingTests` (walks through every
   door and back, the walls keep the walker in, furniture inside the walls, doors swing clear,
   rooms with no problems), `ZFightTests` and `RoomPlanTests`; add a model test for its size,
   lamps and floors like `testPilotShackModel`.
6. Snapshots from its own coordinates, by day and night, and its frame time at 2560×1440:

       IslandApp BUNDLE --snapshot DIR --time 16 --views door --camera door=barracks:0,-6,0,0,4,1.6

   (`STRUCTURE:FROMX,FROMY,ATX,ATY,PITCH[,EYE]`: Blender's x and y in its model.)

`models/barracks.py`: the barracks, four bays by two (12 by 6 m). A dormitory (three bays:
bunks, footlockers, lockers, a stove, one bulb, LAMP_dorm) and the NCO's room through a
partition (a bunk, the tower's desk and cabinet, a locker); three doors: the front, the west
end and the partition's. `Airstrip.barracks` stands it beside the control tower on its −u side,
4 m clear of the catwalk, its back in line with the tower's, its front (Blender's −Y) facing the
runway. Views `barracks`, `barracks-tower`, `barracks-door`, `barracks-dorm`, `barracks-roof`,
`barracks-nco`. `BarracksTests` walks in through each door.

`models/pilot_shack.py`: the pilot shack, one bay by two, turned so its gable end, with the
door and a window, faces the runway (6.3 by 3.3 m over its piers); a window in each side but
the mast's and in the back. The caged bulkhead over the door and the meter box on the side
wall are generated (`models/shack_props.py` → `models/shack-props.blend`: pictures from ComfyUI,
meshes and paint from Hunyuan3D 2.1 on the Spark, sources in `~/JScottGraves/meshy/shack/`;
Hunyuan makes no normal map, so the high model gets a flat one and the bake gives the low one
its shape). The lamp's glass globe is a small lamp-material ellipsoid inside the cage, so it
glows at night; LAMP_door is an outdoor light (its step has no FLOOR_, so the lamp isn't over
the building's floors, `StructureModel.inside`). The conduit and the radio mast (thin rods the
generators can't make) are still Blender's. The roof is no longer climbed (WALL_ colliders, as the barracks'). Inside, the tower's
radio bench, desk and cabinet against the back wall. `PilotShackTests` walks in.

`models/research_hut.py`: a field station's research hut out in the wet forest, the first
building made with `tools/new_building.py` (two bays by two, 6.3 m square over its piers, the
door in the front's west bay). Inside: a lab bench with a microscope and specimen jars under
the back windows, a shelf of specimen jars and field books on the west wall, a camp cot on the
east wall with the barracks' footlocker at its foot, and one pendant bulb (`LAMP_lab`,
`kit_building.pendant`). The bench, shelf and cot are kit parts on their own sheet, `lab`
(sources `~/JScottGraves/meshy/barracks/{labbench,specimenshelf,cot}.glb`), so adding them
didn't re-bake the barracks' furniture. `ResearchHut` (`Sources/IslandGen/Structures/`) places
it: the densest wet forest where a yard 3 m round the hut levels with the least earth moved
(at most 1.5 m anywhere, ground round it no steeper than 0.3, 60 m or more above the sea), bare
earth in the yard and grass for 5 m round it, the door looking down the slope. Views
`research-hut-front`, `research-hut-in`; the landmark menu (L) lands on `NAME-front` for any
kit building without a view of its own.

## Textures

Any glTF model can be drawn with its own look: a material that names no engine material and
has textures is drawn from its glTF metallic-roughness maps, the way a Meshy export, a
Sketchfab download or Blender's own glTF export of a textured mesh is meant to look.

- **Read** (`StructureModel`): images embedded in the .glb (buffer views), in `data:` URIs, or
  in files beside a .glb or .gltf; the base colour (and factor), normal map (and scale),
  metal-rough map (roughness in green, metalness in blue) with their factors, occlusion (red,
  and strength), emissive map and factor (times `KHR_materials_emissive_strength`), MASK's
  alpha cutoff and `doubleSided`. `TEXCOORD_n` as float or normalized 8/16-bit, the set and
  `KHR_texture_transform` of the base colour (or the first map) standing for all the maps:
  the transform is applied to the UVs as they are read.
- **Drawn** (`ModelTextures`, `BuildingShaders` `kTextured`): every map of a kind goes in one
  texture array (base colour and emissive sRGB, the rest as data), resampled to the largest of
  its images up to 2048², with mips, trilinear and anisotropic, repeating. The normal map is
  read on a frame from the screen derivatives of the position and UVs (a model's `TANGENT`s
  aren't needed). The diffuse (base colour less metal) is lit like everything else (sun, sky,
  bounce, traced shadows, lamps at night), the sun's glint is GGX with Schlick Fresnel, and
  the sky is reflected along the reflected ray, blurred towards its irradiance as the surface
  roughens; occlusion darkens the sky light; emission is added (1 = as bright as the walker's
  LEDs). MASK materials are cut out in the depth prepass (their shadows stay solid).
- **Not read**: BLEND (drawn opaque), samplers' wrap and filter modes (always repeat and
  trilinear), per-map texture coordinate sets and transforms that differ from the base
  colour's, KTX2/Basis images, the other KHR_materials extensions, skins and animation.
- **Cost**: the maps are sampled only on textured pixels. Memory: about 5.6 MB a 1024² layer
  with mips.

### Bringing in a Meshy model

1. Download it from Meshy as .glb (or open their .blend) and fit it in Blender as any model
   (metres, +Z up, origin, colliders). Keep Meshy's material: its name (`Material`,
   `Material_0`…) names no engine material and it has image textures, so it stays textured.
   Name it `meshy_…` or anything else that isn't an engine word.
2. Make its textures small enough: 1024² JPEG is plenty for a prop (`models/meshy_textures.py`
   does it for the walker: base colour, normal, and roughness + metallic packed into one map).
3. Export with `models/export.py` as usual: it exports texture coordinates and the images
   whenever a material is textured (JPEG stays JPEG).
4. Parts you add yourself (an eye's lamp glass, a cap over a hole) can keep engine materials
   beside the textured ones.

### A Meshy prop baked down: the extinguisher cart

Meshy's props come far too dense for the apron (the cart: 894k triangles, three 2048² maps,
38 MB). `models/extinguisher_cart.py` makes the game model from Meshy's .glb, kept whole as
`~/JScottGraves/meshy/extinguisher-cart-meshy.blend` (not in the repo):

    blender -b --factory-startup --python models/extinguisher_cart.py -- --source ~/Downloads/MESHY.glb ~/JScottGraves/meshy/extinguisher-cart-meshy.blend
    blender -b --factory-startup --python models/extinguisher_cart.py -- ~/JScottGraves/meshy/extinguisher-cart-meshy.blend

The second line merges the seam-split vertices, turns the cart to face −Y, scales it to 1.35 m
to the top of its handle with its origin on the floor at the footprint's centre, decimates a
copy to 5,500 triangles, gives it new UVs (Smart UV Project), bakes Meshy's maps onto them from
the full mesh at 1024² (base colour and metal-rough by an emission bake, the normal map as a
tangent-space normal bake of the full mesh's shape and its own normal map; the whole script runs in about 10 s on the CPU),
adds a `COL_cart` box, saves `models/extinguisher-cart.blend` and exports the .glb (0.95 MB,
0.7 MB of it the three JPEGs in `models/textures/extcart-*.jpg`). Placed by
`Airstrip.extinguisherCart`: 2.6 m out in front of the floodlight pole and 0.9 m to its side
(2.75 m from it, under its lamps), turned 24° off the pole's heading, level on the apron's
grade line with no zone of its own (`zones: []`, like the chocks). Views: `extinguisher-cart`
(3 m in front of it, down at its label and hose, the pole behind) and `extinguisher-cart-wide`
(16 m out on the apron, the cart at the pole's foot). Cost: none to measure. Medians of three
runs at 2560×1440, with the cart and with its `model` property dropped from structures.json:
`extinguisher-cart` 21.2 / 21.9 ms by day, 21.0 / 21.0 at night; `-wide` 16.6 / 18.0 and
17.8 / 17.6; `floodlight` 14.6 / 14.6 and 16.1 / 15.9; `floodlight-apron` 22.1 / 21.9 and
18.5 / 18.0 (the differences are within run-to-run noise, at most 0.5 ms).

Notes for the next Meshy prop (friction worth fixing in the pipeline):

- **The glTF import splits every UV seam.** Meshy's mesh comes in as 722 loose pieces with
  115k open edges; decimated as it is, it tears open along the seams. Merging by distance
  (1e-5) first makes it one closed mesh. Do it before anything else.
- **Thin parts survive collapse decimation if the mesh is closed.** Once merged, the frame
  tubes, handle and coiled hose held up at 5,500 triangles, in one pass or in steps (the
  script steps 0.25, 0.25, 0.3, then to the target: no visible difference, kept as the safer).
  Wheels go a little faceted; the baked normal map rounds them off in shading.
- **Decimated UVs are useless.** Keeping Meshy's UVs on a mesh decimated 160× stretches
  every seam, so the maps are baked onto new UVs. Smart UV Project leaves a band of tiny
  islands along one edge of the atlas: harmless, but packing could be better (a proper
  unwrap would want seams marked on the frame tubes).
- **Bake through emission.** A diffuse colour bake turns metallic texels black; wiring each
  map into an Emission shader on the high mesh and baking `EMIT` copies it exactly. The
  metal-rough map is baked whole and its red channel set to 1 (unused).
- **Scale.** Meshy has no units (the cart came 1.9 m tall) and its proportions are its own:
  at 1.35 m overall its cylinder is about 0.25 m across and its wheels 0.29 m, smaller than a
  real 150 lb unit's 0.3 m and 0.4 m. Fit the height that matters for the scene and accept
  the rest, or ask Meshy again with the sizes in the prompt.
- **Facing.** The import's front was −X (Blender's glTF import gives +Z up already): look at
  it from the four sides before fitting.
- **Live Blender.** The modelling ran in background Blender, not live through the MCP server,
  because the open Blender held unsaved work (walker parts); a second Blender instance can't
  take the MCP server's port.

### A Meshy building: the hangar

The airfield's hangar is Meshy's too (`models/hangar.py`, Meshy's .glb kept whole as
`~/JScottGraves/meshy/hangar-8k-meshy.blend`): whitewashed, rust-streaked block walls with
pilasters, a rusty corrugated barrel roof on a frame with whole panels of sheets gone (real
openings: sun and floodlight come in through them), a gable clad in iron sheeting over a wide
door with a rusty sliding leaf pushed aside at each end. 3.96M triangles; 174 MB as
downloaded, re-textured in Meshy at 8K (an 8192² base colour, 4096² normal and metal-rough:
about 1 cm a texel on the building). The first texturing, three 2048² maps
(`hangar-meshy.blend`, same mesh), was 4 cm a texel before any bake, and looked soft up close.

    blender -b --factory-startup --python models/hangar.py -- --source ~/Downloads/MESHY.glb ~/JScottGraves/meshy/hangar-8k-meshy.blend
    blender -b --factory-startup --python models/hangar.py -- ~/JScottGraves/meshy/hangar-8k-meshy.blend

`--out DIR` writes the .blend, .glb and maps there instead (to compare variants);
`--maps base=PATH,normal=PATH,mr=PATH` bakes from other copies of Meshy's maps (an upscale).

The second line (about a minute on the CPU) merges the seam-split vertices, fits the box to the
hangar's 28 × 36 m footprint (Meshy's own box is 1.458 × 1.903 × 0.759: span to depth 0.766
against the footprint's 0.778, so the plan scales by 19.2 and 18.9) and its height by 0.85 of
that (`SQUASH`, the most a building takes before its block courses look squashed): Meshy's
walls stand tall, so the hangar is 7.34 m to the eaves and 12.3 m to the ridge, where the one
built in code was 4.8 and 10.8 (fitting that ridge would have squashed it by a quarter). Then:

- **Door.** Meshy closed the opening with a flat panel painted as the block wall behind it.
  The front wall's faces are bisected along the painted opening (`DOOR_HALF`, `DOOR_TOP`, read
  off an orthographic front view) and the panel taken out, with the kerb Meshy ran across it:
  14.13 × 6.21 m between the two leaves (the code's door was 25.6 × 5, its leaves inside the
  opening). Taking out the leaves too would give the full width.
- **Floor and footing.** The import's floor faces up into the shell: everything below 0.35 m
  inside the walls goes (the floor and a kerb round its edge), the open bottom edge is brought
  down to the floor and carried 0.5 m below it. The floor is the hangar's concrete zone.
- **UVs.** Smart UV Project broke the decimated corrugations into thousands of slivers (the
  walls got a tenth of the atlas). `unwrap()` projects instead, in metres: the roof unrolled
  round its arch, everything else onto the plane its normal is nearest (walls, gables,
  pilasters, the cornice), each projection cut into 6 m islands, then packs them. Classify the
  roof by place, not by normal: the corrugations tilt its normals far along the depth.
- **Sheets.** The engine's maps are at most 2048² (`ModelTextures.maxSize`), and one sheet over
  the whole building (some 4,200 m² of faces, Meshy's own inside of the walls and roof
  included) was about 4.4 cm a texel. So the faces are split by place into six sheets
  (`SHEETS`: the roof's front and back halves with its underside, the left and right walls,
  the front and back gables), each its own material `meshy_hangar_<sheet>` with its own three
  2048² maps (`models/textures/hangar-<sheet>-{base,mr,normal}.jpg`), packed and baked
  separately (one bake fills them all). 1.3–2.0 cm a texel (gables finest, roof coarsest;
  `density()` prints each). A face's sheet rides in a `sheet` attribute: Blender clamps
  material indices whenever the slots change.
- **Shading.** The walls are flat shaded: the decimated walls' big triangles meet slivers at
  shallow creases, and smooth normals shaded whole triangles light or dark. Set it before the
  normal bake (it's baked against the low mesh's own normals). The roof stays smooth.
- **Inside.** A Solidify inwards (0.25 m; a vertex group thins the roof to 7.5 cm): the inside
  faces carry the outside's UVs and maps (the block walls' whitewash, the roof's rust, the
  sheeting and the leaves seen from behind) in each sheet's untraced copy,
  `meshy_hangar_<sheet>_untraced` (same images); the cut edges round the door and along the
  footing are `block`. Even offset threw spikes
  kilometres out at sliver corners: it's off.
- **Untraced.** A material whose name ends in `_untraced` is drawn but its triangles are left
  out of the ones the sun and lamp rays are traced against (`BuildingMesh.Vertex.traced`,
  `BuildingRenderer.Mesh.tracedIndices`): the outside already stops the light, and tracing the
  inside skin too was most of what the floodlight's rays cost inside at night.
- **Long edges.** Collapse decimation leaves slivers running the length of a wall or round the
  arch. Their bounding boxes span the building, so every ray traced inside it tested hundreds:
  `split_long()` splits every edge over 2.5 m (24k → 44.5k triangles), which took the sun's
  rays inside from 12 ms to 9 ms. Splitting to 1.2 m (123k) bought little more: the rest is
  sunlight and lamplight really reaching more of the floor through the open roof and the door.
- **Colliders.** `COL_wall_left/right/back` and `COL_door_left/right`, each its own 0.7 m box
  from the footing to the eaves: the walker walks in between the door boxes.

In the engine the structure keeps its kind, `hangar`, and its properties, now with
`model: hangar` (`Airstrip.Params.hangarModel`; nil builds the old one) and the model's shape
(`Hangar.modelShape`: eaves 7.34, rise 5.03, door 14.13 × 6.21), so the shelter under the
roof, the shack, tank, floodlight and chocks placed round it, and the views all fit what's
drawn. `Hangar.model(s)` turns the model half round when the door faces −v (the model's front
is +v). BuildingRenderer draws it and traces it like any model; the walker's walls are its
collider boxes (`tp-hangar-door` looks for the gap between them).

The .glb is 18.6 MB: 16 MB of JPEG (six sheets of three 2048² maps), the rest 45k
triangles. On the GPU the six sheets are 18 layers of the model arrays, about 22 MB each
with mips: some 400 MB (one sheet was 67 MB). Cost, medians of three runs at 2560×1440, the
one-sheet hangar / six sheets (same build, only the .glb swapped): `hangar` 15.5 / 15.6 ms
by day, 17.4 / 17.4 at night; `hangar-inside` 18.1 / 18.3 and 22.9 / 22.8; `floodlight-apron`
17.6 / 17.8 and 18.5 / 18.5; `tp-hangar-door` 20.2 / 20.4 and 20.5 / 20.8. The sheets cost
memory, not time. Against the procedural hangar the Meshy one was 0.1–3.6 ms dearer (most
inside at night, where the floodlight comes in through the door and the open roof; leaving
the inside skin untraced took that from 26.0 to 22.0 ms). Every view is under 25 ms. Close-up
views for checking the maps: `hangar-wall`, `hangar-leaf`, `hangar-gable`, `hangar-roof`.

**AI upscaling (Real-ESRGAN x4plus).** Tried on the 8K source before the bake: the base colour
taken to 4096² and back up to 8192² through the model, and the 4096² normal to 8192² (16 min
and 6 min on the GPU; a full 8K→32K doesn't fit in 16 GB). Baked into the same six sheets, it
looked the same as the plain 8K bake: the sheets (1.3–2 cm a texel) are coarser than either
source (1 cm), so the bake averages the added detail away. Upscaling pays only when the source
is coarser than the bake, as the first 2048² texturing was (4 cm); a higher-resolution
texture from Meshy did the job here. Not used. Past this, sharper still needs more sheets
(memory), compressed textures (BC7/ASTC, an engine change) or tiling detail maps.

**Relief (parallax).** Each sheet's metal-rough map carries the relief's height in its red
channel (glTF leaves it unused, so it costs no memory), and its material's glTF extras say
how deep it goes (`reliefDepth`, metres; `export.py` writes custom properties as extras).
`StructureModel` reads it into `TextureSet.reliefDepth`, and only sets with it get parallax:
the walker, the cart and the avgas station are unchanged. The height doesn't come from Meshy's
full mesh: baked against the game mesh (high-poly position minus low-poly position along the
normal), its 4M triangles turned out to stand within a centimetre or two of the game mesh
nearly everywhere, the corrugations being mostly in its normal map. So `relief()` integrates
the baked tangent-space normal map instead (slopes −x/z, −y/z, Frankot–Chellappa by FFT),
high-passed past 20 cm (broader, a big triangle's slight tilt integrates into a ramp), and
spans the 2nd–98th percentile, at most 5 cm. The map is a PNG: JPEG's half-resolution chroma
would blur the height and bleed the roughness into it; roughness and metal go in 32 steps to
halve its size, and the bake's margin is 16 texels, as parallax reads past an island's edge.
The .glb went from 18.6 to 33.5 MB.

In the building shader (`modelRelief`), a pixel smaller than 5 mm follows the view ray into
the height (up to 16 steps, interleaved-gradient jitter, its run held to 2.5× the depth),
samples every map where it meets, and marches from there toward the sun and the strongest lamp
for the relief's own shadow; troughs see less sky. It fades out continuously by 15 mm a pixel,
with the ground's parallax settings: P and `--parallax off` switch it off too. Honestly, the
gain is small: Meshy's normal map is soft and its fine diagonal grain is in the base colour,
not the height, so the panel frames and seams shift and shade a little up close (the door
leaves most) and the corrugations deepen a little; past 15 m nothing changes.

### A Meshy hull with a way in: the shipwreck

The beached coaster (`models/shipwreck.py`; Meshy text to 3D at its highest settings: meshy-7.5
Ultra geometry at 4k with no remesh, 1.37M triangles, and meshy-7's 8K PBR texture, kept as
`~/JScottGraves/meshy/shipwreck/hull-ultra.blend`; the earlier 30k hull is `hull-meshy.blend`) is
placed by `Shipwreck` in islandgen's site planner: high on a sandy beach, its bow up the slope,
its hold's sand graded flat and bare (`Sources/IslandGen/Structures/Shipwreck.swift`).

    blender -b --factory-startup --python models/shipwreck.py -- ~/JScottGraves/meshy/shipwreck/hull-ultra.blend [--out DIR]

The hull is turned bow to +X, scaled to 34 m long and sunk 2.4 m into the sand (`KEEL`). The
game's copy is decimated (`decimate`: Meshy's flat plating merged under half a degree, then
collapsed to `TRIS`, 150k), both copies shaded by angle and their flat panels shaded flat
(`flat_walls`, below); the copy is unwrapped by projection in metres into five 2048² sheets
(the two sides, the hold, the decks, the superstructure; 1.1 to 1.3 cm a texel, the most the
engine's 2048² layers hold) and the full model's maps baked onto it with hangar.py's bake (the
relief's height in the metal-rough map's red), so the detail of all 1.37M triangles is in its
normal map. A build takes about 7 minutes, most of it the bake. Then the way in, all of it
measured off the fitted hull by ray casts (the constants at the top of the script):

- **Breach.** A torn outline (`jagged`) boolean-cut through the starboard side over the hold
  floor, its cut faces the kit's rusted steel, and the plate it came from lying out from the
  sill onto the sand: a RAMP_ up into the hold.
- **Stair.** One long steel flight up the hold's starboard side, climbing aft, to a landing over
  the aft bulkhead level with the boat deck's open front. The boat deck tapers aft
  (`BOAT_EDGE`, measured); its railing walls stand at Meshy's rails, as the passage beside the
  wheelhouse is barely wider than the walker.
- **Wheelhouse.** Meshy's doorway in the aft wall, between the wheelhouse and the funnel, is
  0.7 m: it's cut to 1.15 m through both skins, and the inside (smeared in Meshy's texture) is
  repainted with the kit's paint and rust. The wheel and the telegraph are built here (`helm`).
- **Flat walls.** Meshy's plating is lumpy (triangles leaning up to 50° off a wall), and
  shaded smooth over the lumps the wheelhouse and deckhouse lit up in triangular wedges.
  `flat_walls` gives every flat panel aft of the hold (faces within 45° of ±x, ±y or up,
  joined, over 0.3 m²) its plane's normal, and blends the rest there (rounded corners, the
  funnel) over 35 cm. It's set on Meshy's copy too before the bake, or the normal map would
  carry the lumps back in, and again after the doorway's cut. `ShipwreckTests` checks the
  wheelhouse walls. (Meshy's remesh of the old 30k hull to 155k was turned down: it melted the
  railings and window frames. Detail has to come from Meshy's own generation, then be reduced.)
- **Colliders.** Floors run on under the walls round them (a floor's edge at a wall's face reads
  to the walker as a ledge to drop off before the wall is met); WALL_ boxes round the hull with
  a gap at the breach, the hold's bulkheads, the boat deck's railings and the wheelhouse.

The loose gear comes from `models/wreck_props.py` (Hunyuan3D 2.1 image-to-3D on the DGX Spark,
each from a reference picture; sources in `~/JScottGraves/meshy/shipwreck/props/`): a crate,
a life ring, a toolbox, a windlass and a lantern, decimated and baked like the tower's props
(the crate and toolbox shaded by angle before their bake); with the tower's drums.
Hunyuan's textured export carries no normal map, so the normal is baked from its 40k mesh's
shape. Its ship's wheel and binnacle came out unusable, which is why the wheel is built.

### Two Meshy models as one: the avgas station

The fuel tank beside the hangar is Meshy's tank in its dike (625k triangles) and Meshy's
dispenser (1.13M), each downloaded with 4096² maps and kept whole as
`~/JScottGraves/meshy/avgas-{tank,dispenser}-meshy.blend`:

    blender -b --factory-startup --python models/avgas_station.py -- --source tank ~/Downloads/TANK.glb
    blender -b --factory-startup --python models/avgas_station.py -- --source dispenser ~/Downloads/DISPENSER.glb
    blender -b --factory-startup --python models/avgas_station.py

The last line (about a minute on the CPU) uses the cart's steps (`extinguisher_cart.py`: merge,
decimate in passes, Smart UV Project, emission and normal bakes) on each, and the procedural
tank's helpers (`avgas_tank.py`) for the parts added in engine materials:

- **Fit.** Both came facing −Y. The dike is scaled to the old tank's 9.2 × 5.2 m (4.83 and
  4.86 across, their mean in height: 4.38 m to the platform's rail); the dispenser to 1.85 m
  to its cabinet top (1.48 × 1.06 m on its plinth, two yellow bollards in front), its
  footprint centred where the old dispenser stood, 1.45 m in front of the dike. Every vertex
  on the floor is carried down to the 0.4 m footing.
- **Budget.** The tank 8,000 triangles and a 2048² set (`models/textures/avgas-tank-*.jpg`),
  the dispenser 4,000 and 1024² (`avgas-dispenser-*.jpg`), each in its own textured material
  (`meshy_avgas_tank`, `meshy_avgas_dispenser`): about 6 mm a texel over the tank and dike,
  3 mm over the dispenser. Baking from Meshy's 4096² maps rather than 2048² ones is what makes
  them sharp: the bake has at least as many source texels as it writes everywhere.
- **Outlet.** A galvanised pipe from under the tank, above the cabinet's centre line, along
  the dike floor (a red valve on it), over the front wall and down to the back of the cabinet,
  measured off the fitted meshes (`outlet_path`).
- **Colliders.** `COL_dike` (the dike's box) and `COL_dispenser` (the dispenser's footprint
  and 0.1 m), so `Airstrip.fuelTank` sizes the pad and places it as before. The old
  extinguisher post is gone: the Meshy extinguisher cart stands by the floodlight.
- **AI upscaling.** Real-ESRGAN x4plus on Meshy's 4096² base colour before the bake (8192²,
  `--base dispenser IMAGE`, 9 minutes on the M3's GPU) made no visible difference to the
  1024² bake (`fuel-dispenser` side by side, and their mean Laplacian within 1%): the bake is
  already sampled from more source texels than it writes. It's left out; the option stays for
  a bake that is starved of source texels, as the hangar's 2048² over 2,500 m² was.

The .glb is 3.6 MB, 3.1 MB of it the six JPEGs. Cost, medians of three runs at 2560×1440, the
procedural tank / Meshy's (the same bundle and binary, only the .glb swapped), by day and at
night with the floodlight on: `fuel-tank` 16.0 / 16.2 ms and 17.8 / 17.9; `fuel-tank-close`
16.6 / 17.1 and 19.8 / 19.6; `fuel-farm` 19.4 / 19.0 and 19.7 / 19.9; `fuel-dispenser` 15.3 /
17.0 and 19.4 / 19.9 (the textured dispenser filling the frame is the one real cost, 1.7 ms by
day). Every view is under 25 ms.
Views: `fuel-tank`, `fuel-tank-close`, `fuel-farm`, and `fuel-dispenser` (2.2 m in front of
the dispenser's face, down at its meter and label: for judging the textures up close).

To try a model from elsewhere without placing it, point `ISLAND_SAMPLE_MODELS` at a folder of
.glb files and run the tests: `ModelTexturesTests.testSampleModels` loads each and decodes
its maps.

## In the engine

- `StructureModel` (IslandCore) reads the .glb (one JSON and one binary chunk; node
  transforms; float positions and normals; 8, 16 or 32-bit indices; texture coordinates and
  images for textured materials) into a `BuildingMesh` in the structure's frame (u = glTF x,
  v = glTF z, up = glTF y), one vertex per triangle corner, with its engine material and
  paint colour, or its texture set and UVs. Models are read once and cached.
- `BuildingRenderer.mesh` turns every structure that names a model into world space with
  the hangar, so it's drawn in the depth prepass and shaded with equal depth, and its
  triangles go into the buildings' acceleration structure: it casts and receives
  ray-traced sun shadows, and shades itself. The paint colour rides in the vertex normal's
  w (8 bits a channel).
- `BuildingCulling` picks the triangles each frame draws: buildings in the picture and at least
  1.5 pixels across, and of one with rooms only those seen through its portals, each narrowing
  the part of the picture the next is looked for in. With the eye in a room, terrain, trees,
  ground cover and sea are culled to the part of the picture the outdoors shows in, too. Sun
  rays, shadows and indoor light still see everything. `--snapshot … --rooms off` draws it all,
  to compare.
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
  on (the pilot shack's door light); `led` is a neutral white LED near 4,000 K, full at once (the
  walker's headlamps). `--lamps off|hps|lps` overrides the sodium lamps in the
  app (the bulb stays a bulb).
- **Brightness and reach.** The structure's `lampIntensity` property sets its lamps' intensity
  (renderer irradiance at 1 m on the axis; `Floodlights.intensity`, 40, when it has none). A
  lamp's light is faded out past its reach, 220 m for a floodlight and shorter by the square
  root of the intensity for dimmer lamps (`Floodlights.range`): the door light at 2 reaches
  about 49 m, so it costs shadow rays only round the shack. Each lamp lights in its own colour;
  how monochrome the summed light is follows the strongest sodium lamp.
- **Light.** After the sun rays, `lampTiles` lists the lamps reaching each 16 px tile of the
  picture (up to 15), and `lampSample` traces shadow rays from one pixel of each 2×2 block, a
  different one each frame, against the buildings, the props and the walker's body (the terrain
  and the plants are looked up in shadow maps, for the floodlight and the headlamps only, below): one to the strongest lamp there (four in the soft edge of a bulb's
  shadow) and at most one more, to a lamp picked from the rest in proportion to its light. The
  walker's two headlamps share a ray. That gives the share of the lamps' light that gets
  through, which `lampDenoise` smooths over neighbours and frames, across tiles that list the
  same lamps. A floodlight's rays stop 0.8 m short of it: going into its own small, dense parts
  was most of their cost. The shading passes then light their surfaces with every lamp of their
  tile times that share (`lampsSeen`, `lampsOn`: spot cone with a
  little spill past it, inverse square faded out by 220 m) with their final normals, so
  parallax relief (ground textures and rock, the asphalt's cracks, bark, block joints and
  faces) and normal-mapped detail (the hangar's corrugated doors) show under the lamps as they
  do in the sun. The relief's self-shadow marches towards the strongest lamp at each pixel as
  well as the sun; light from the others isn't self-shadowed.
- **Shadows of plants and ground.** The floodlight (its heads within 3 m of each other; the
  nearest in view, no dimmer than intensity 10, so no door lights) has five 2048² shadow maps
  round it (`FloodlightShadows`: four sides and down) with the trees, the shrubs within 110 m and a
  sheet of the ground 0.4 m and more under the real one, so banks lower than that cast nothing. They
  are kept between frames, drawn again one a frame when the terrain tiles under them change (0.8 ms
  each), and hold the trees at rest, without sway. A sixth, drawn each frame, holds the grass within
  14 m of a point ahead of the camera; its shadows fade out 50–70 m from the pole. `lampSample` looks
  them up (`floodLight`) before tracing. Together about 0.5–1 ms at 2560×1440 on an M3 near the airfield;
  `--floodlight-shadows off` leaves them out, to compare.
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

**The walker's headlamps.** From dusk to dawn (the same photocell) each of the robot macaque's
camera lenses is a spot lamp (`Headlamps`, Engine): a white LED near 4,000 K (`LampType.led`),
found from the lens glass on the head part and aimed along its axis tipped 5° down, moving
with the head every frame. Each is intensity 3 with a 10°/30° cone, fades out by 35 m and dims
what is within 2 m of it (as adaptive headlamps do), throws no light behind the head, and
draws no halo; the lens glass glows instead. They go through the same light grid, shadow
rays (the buildings, and the walker's own arms and legs) and shading as the structures'
lamps, so they light terrain, plants, building outsides and insides alike. H switches them
off and on; `--headlamps off` starts with them off, and `--lamps off` darkens them as well.
Trees, shrubs, grass and the ground cast shadows in their light through a shadow map
(`HeadlampShadows`, 1024², redrawn every frame from between the two eyes, swaying with the wind):
`beamLight` in `lampSample` looks it up before tracing, the edge as soft as two eyes 10 cm apart
make it. It adds 0.2 to 0.8 ms at 2560×1440 on an M3 (`tp-tower-cab`, `tp-lawn`, `tp-forest`,
`tp-slope` at 21:00); `--headlamp-shadows off` leaves it out, to compare. In first person the eyes
are at the lamps, so most of these shadows hide behind what casts them.
To pay for their rays, the sun's shadow pass is skipped at night once the sun gives no light
(one frame darkens its texture, later frames leave it).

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
foot or upper arm/forearm/hand, then three thumb bones and two for each finger and toe), each with its origin at its joint and parented
down the chain. Export it with:

    blender -b --factory-startup --python models/robot_macaque.py -- export Sources/IslandCore/Models/robot-macaque.glb

`StructureModel.parts` lists every drawn node with its vertices, pivot and parent, and
`StructureModel.joints` the ones with nothing drawn: `l_fingers`, `l_toes` and their right-hand
twins, where the weight rolls over a hand or foot, which the gait and the clips pose. The
Walker module's `Skeleton` reads them in the body frame (x right, y forward, z up: the
structure frame's (u, −v, up)), and `Gait` poses them. `WalkerBodyRenderer` draws the parts
in one draw, each vertex naming its part. Material names map as usual, with the walker's own
codes: paint → kWalker (yellow, gunmetal, black stencils, red labels; lightly worn through
to stainless), a near-black paint (darker than 0.03) → the eyes' lenses, galvanised →
brushed stainless, lamp → the eyes' tiny indicator LEDs in their own colour (`lamp_red`,
`lamp_blue`, and the Meshy head's orange lens rings, `lamp_orange`), always lit.

The head is generated in Meshy rather than built in the script: `models/meshy-head.blend` holds
it already fitted (facing +Y, scaled to the walker, its origin at the head joint) and drawn from
Meshy's own textures (material `meshy_head`), its eyes rebuilt as discs in engine materials
(`paint_lens`, and `lamp_orange` lens rings that glow like the LEDs). `meshy_head()` loads it in place
of the procedural head; set `MESHY_HEAD = False` for the old one. The torso is the same:
`models/meshy-torso.blend` holds one Meshy torso fitted so its shoulder and hip sockets sit on
the old joints, cut across the body at gaps between its rings into `meshy_pelvis`,
`meshy_abdomen` and `meshy_chest`, each about its old joint (`MESHY_TORSO`). The shadow boxes
leave out the outer 2% of each part's vertices along each axis, so a loose flange doesn't
stretch a box past the part.
The arms are one Meshy arm (`models/meshy-arms.blend`), generated hanging straight, cut at its
elbow and wrist centres; each piece is turned onto its old bone (elbow
hinge along x, palm down, fingers forward on the ground) about its old joint, and the whole arm
mirrored for the right (`MESHY_ARMS`). The shoulder joint is the chest socket's centre
(`SOCKET`, 5 cm behind and 2.6 cm above the procedural `SHOULDER`): the whole arm is moved
back 5 cm with it (the hands land 5 cm further back, the arm keeps its slant and reach) and
the upper arm's shaft lengthened 1.4 cm, so the ball on top is centred in the socket and
turns about its own centre (`ShoulderSocketTests` checks ball, socket and joint coincide).
The legs are one Meshy hind leg (`models/meshy-legs.blend`), standing straight, cut at its
knee and ankle centres: thigh and shank on their old bones (kneecap
forward), the foot scaled 0.85 so the ankle keeps its height with the sole flat on the
ground, the big toe inside, mirrored for the other side (`MESHY_LEGS`). The chest's open neck socket is capped with a
low gunmetal dome.
`models/walker_digits.py` then cuts the hands and feet into bones: `l_thumb_1…3`, `l_index_1/2`,
`l_middle_…`, `l_ring_…`, `l_little_…`, and `l_toe1_1/2` (the big toe) to `l_toe5_…`, with a plain
dark barrel in each joint. It also levels the hand (Meshy modelled it cupped, so two fingers
hovered 5 to 8 cm up), scales it 1.1 and stands it on its fingers with the palm raised, as
macaques walk. It has been run: it works on the arms and legs as they were at commit f07d296
(check those two files out first to run it again), writing both blends and the joints' places,
`models/walker_digits.json`, which `robot_macaque.py` reads.
Every Meshy part keeps Meshy's own UVs, so its textures fit it as generated:
`models/meshy_textures.py` (run once per group, below) writes each group's maps at 1024² as
JPEG to `models/textures/meshy-GROUP-{base,normal,mr}.jpg` (`mr`: roughness in green,
metalness in blue) and moves every face with real UVs onto a textured material `meshy_GROUP`
(head, torso, arm, leg; the mirrored limbs share theirs). Faces added after Meshy (the eye
discs, the chest's neck cap, a few with collapsed UVs) keep their flat engine colours.

    blender -b models/meshy-head.blend --python models/meshy_textures.py -- head ~/JScottGraves/meshy/parts/head-meshy.blend

(`torso`, `arm` and `leg` likewise, with `meshy-torso/arms/legs.blend` and the textured
originals `torso-meshy.blend`, `arm-meshy.blend`, `leg-meshy.blend`.) The exported model is
about 5.9 MB, 3.6 MB of it the twelve maps.
The Walker module's `Digits` bends the fingers, thumbs and toes, last, over the gait or the
clips: each bone closes from wide open till it touches a `Solid`, a function saying whether a
point is inside something. `WalkerWorld.solid` is the ground and the boxes on it, their tops as
drawn: a prop's top can lie well under its flat `COL_` box (the container's ribbed roof by 3 to
5 cm), so `SurfaceRelief` reads the drawn height over each box from the model at load. The body
still stands on the box; palms and soles rest on the relief (`WalkerWorld.footing`), and fingers
and toes close onto it. Nothing to do for a new prop: up to 12 cm under the box is found. **For holding
things**, the same closing is the grip: give the hand `Digits.Hold.grip` and a `Solid` that also
covers the object, and the fingers and thumb wrap it (`DigitsTests.testAHandClosesRoundABar`).
Still to be built for that: reaching the hand to the object, and carrying it with the hand.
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
