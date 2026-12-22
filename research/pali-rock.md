# Rugged bare rock on pali tops and faces: feasibility (research, 2026-12-12)

Scott's question: how feasible and how hard is it to give pali ridge tops and faces rugged, bare lava rock, using real geometry and/or parallax textures?

Short answer: **feasible, and most of it is cheap.** The engine already has the right hooks (a 31 cm detail clipmap the walker stands on, steep-rock triplanar parallax, a hardness map with dikes). What is missing is (1) a rock mask that knows about crests, (2) rock relief shaped like basalt instead of generic noise, (3) shadows from anything smaller than the 78 m shadow mesh, and (4) geometry a heightfield can't make (overhangs, fins). Items 1–2 cost ~0 ms per frame; 3 is the one real frame cost; 4 is the big job and should come last.

All ms figures below are estimates for the M3 at 1440p, scaled from what similar passes cost us. Nothing here is measured yet.

---

## 1. What real pali crests look like

- **Koʻolau summit crest (windward, wet).** Mostly vegetated, even very narrow: uluhe fern mats, dwarf ʻōhiʻa, lapalapa, loulu, mosses, with mud on the trail. Bare rock shows where the crest is narrowest (knife-edges a metre or two wide), on **dikes** (near-vertical sheets of dense rock, ~0.5–3 m thick, crossing the ridge as small walls, steps and fins), on fresh landslide scars (red-brown saprolite, not black rock), and on the very steepest wall faces (dark wet basalt). The Koʻolau dike complex is densest around the old rift zones and the Kailua–Kāneʻohe caldera area (Olomana is a good example of dike-hard rock standing up as peaks).
- **Leeward Koʻolau spurs and the Waiʻanae range (drier).** Much more exposed rock: jagged crests, stacked lava flows showing as **ledges and benches** (flows are ~1–10 m thick, ʻaʻā clinker layers rubbly between dense pāhoehoe/ʻaʻā cores), vertical joint blocks, pinnacles and notches (Puʻu Kawiwi, Kamaileʻunu ridge). Thin soil, grass and dry shrubs in the cracks.
- **What makes it read as "rugged" in photos**: horizontal-ish benches from stacked flows, vertical breaks (joints, dikes), a notched skyline, sharp light/shadow at the metre scale, and colour variety (black-grey dense basalt, rusty clinker, red soil, lichen pale-grey).

So the rule for the generator is: **bare rock where the crest is narrow, where the rock is hard (dikes), and more of it where it is dry**; the wet windward Koʻolau crest stays mostly green with rock breaking through. The photos Scott found of very rocky crests are most likely the narrow sections or drier ridges; both fit this rule.

## 2. What the engine does today (main at 53a2402)

| Piece | Where | What it does for rock |
|---|---|---|
| 10 m refine | `islandgen --refine` (PRs 29, 31) | V-gully flutes on steep slopes. Crests are smooth (Catmull-Rom/bilinear), so knife-edges come out rounded. |
| Detail clipmap | `Engine/DetailShaders.swift`, `TerrainDetail.swift` | 5 levels, 4.9 m → 31 cm, 768² each (finest covers ±117 m, coarsest ±1.9 km). `detailHeight` adds `rockRelief` (isotropic ridged noise, 12 m down, amplitude 0.8 m × rock mask), soil hummocks, rills, procedural boulders 0.3–1.1 m. Its rock mask already uses slope, crest curvature, hardness and dryness. The walker stands on it. Filled by compute only when the camera moves, so extra work here is almost free per frame. |
| Ground textures + parallax | `TerrainShaders.swift` `groundTexture` | Bare-rock layer only where slope > 0.4, scaled by the `exposure()` sine blobs; no crest or hardness term. Rock POM depth 0.06 m on 2 m / 5.3 m tiles, ≤25 m, with sun self-shadow; steep ground on fixed vertical planes (PR 56). Rock texture is a generic ambientCG rock. |
| Far albedo | `Look.terrainAlbedo`, `paliWall` | Slope + sine blobs. Pali walls drawn as a green uluhe mat to the crest, rock only on the steepest concave faces (tuned to Scott's Koʻolau photo, PR 38). |
| Vegetation | Flora, ground cover, pali mat | Trees ≤40°, shrubs ≤55°, mat covers walls; nothing clears plants on narrow crests. |
| Sun shadows | `sunShadow` kernel | Ray-traced against the **78 m overview shadow mesh** plus buildings, trees, walker. **No terrain detail below ~78 m casts a sun shadow** (10 m flutes and clipmap rock only shade by their normals). |

The last row is the main reason any rock geometry we add would look flatter than it is.

## 3. Options

### A. Baked rock mask + vegetation clearing on narrow crests
New bundle channel `rock` (0–1 at 10 m) baked in islandgen from: crest narrowness (negative curvature with steep ground on both sides), slope, hardness (dikes near rifts already in `VolcanicBase`), dryness (rain map), and wall steepness. Every consumer reads the same mask: ground textures (rock layer), far albedo / `paliWall`, detail clipmap amplitude, flora and ground-cover scatter (thin out to bare on the narrowest crest, scattered shrubs in cracks), pali mat cover.
- **Look gain:** high for readability; crests and dikes become visibly rocky from near and far, and it fixes "green to the knife-edge" everywhere.
- **Cost:** ~0 ms; probably slightly negative where trees and mat are removed.
- **Effort:** 1–2 days (bake + 5 consumers + tuning on Oahu and s42).
- **Risks:** overdoing it on the wet Koʻolau (should stay mostly green); keeping the 5 consumers consistent so plants don't float over rock; a re-bake of the islands.

### B. Crest sharpening and a notched skyline in the 10 m refine
In `islandgen --refine`, narrow crests where both flanks are steep (sharpen the ridge cross-section toward a V), and add notches, saddles and pinnacles along crest lines at 10–40 m, scaled by hardness. Calibrate on real Oahu: downsample to 78 m, refine back, compare crest width and roughness with the real 10 m DEM (the method used for flutes in PRs 29/31).
- **Look gain:** high from a distance: the skyline from the Pali lookout and the walls' tops are what people notice first.
- **Cost:** 0 ms (it's data).
- **Effort:** 1–2 days.
- **Risks:** walker on a 1 m-wide crest (it already scrambles to 55° and slides back, so it should just be hard to walk, which is realistic); bundle size barely changes.

### C. Basalt-shaped relief in the detail clipmap
Replace the isotropic ridged `rockRelief` on rock (by mask A) with shapes basalt actually makes:
- **Flow benches**: a soft terrace function on height (layers 1–6 m thick, varied by noise, dipping gently away from the summit), giving ledges and risers on faces and steps along crests.
- **Joint blocks**: Voronoi cells a few metres across, sharp cracks between, blocks tilted slightly.
- **Dike fins**: thin raised lines crossing ridges, oriented with the rift zone, 0.5–3 m wide and up to a few metres proud, only where hardness says dikes.
- Raise rock amplitude from 0.8 m to ~2–4 m on the mask.
- **Look gain:** high near the walker (within ~1–2 km; finest detail within ~120 m).
- **Cost:** ~0 ms per frame (same vertex count; extra noise only in the clipmap update compute when rows scroll in, est. <0.1 ms while moving).
- **Effort:** 2–3 days.
- **Risks:** a heightfield has no overhangs and risers become stretched triangles (triplanar texturing from PR 56 hides most of it); larger amplitude makes the CDLOD morph between clipmap levels more visible (swimming ledges at ~120/240/470 m); walker snagging on fins. **Without option D the ledges won't cast shadows,** so at midday they read weaker than in photos.

### D. Near-field terrain sun shadows from the detail clipmap
In the existing sun-ray pass, for terrain pixels within ~150–300 m, march toward the sun through the clipmap (16–24 steps, ~30–60 m reach, coarser level further out) before the existing ray. Gives flutes, ledges, boulders and dikes real cast shadows.
- **Look gain:** high at morning/evening sun, and not only for rock: every 10 m flute, gully and boulder starts casting shadows. This is different from the contact shadows rejected in PR 66 (sky occlusion, subtle); these are directional sun shadows.
- **Cost:** est. **+0.4–1.0 ms** on close-up terrain views. The only real frame cost in this list.
- **Effort:** 1–2 days.
- **Risks:** worst views (s42 summit 07:00 ~25 ms) have no margin; would need a budget gate (≤1 ms) like the dispersive-SWE plan; temporal noise at grazing sun needs the TAA jitter.

### E. Better rock textures and deeper rock parallax
New basalt texture set: dense grey-black basalt, vesicular basalt, rusty ʻaʻā clinker, lichen-spotted rock (CC0 photo sets, or generated tileable on the Spark's ComfyUI); rock depth 0.06 → ~0.12–0.15 m; mix by mask and noise. Optionally a wider rock scale so the texture adds 2–5 m breakup.
- **Look gain:** medium; makes the surface read as lava rock up close, but parallax can't make ledges (depth is centimetres, fades out by 25 m, no silhouettes).
- **Cost:** +0.1–0.5 ms on rock-heavy close views (parallax on rock already runs; deeper relief needs a few more steps).
- **Effort:** 0.5–1 day.
- **Risks:** swimming on walls at grazing angles; mismatch with the far albedo colour (tune together with A).

### F. Outcrop, dike and pinnacle meshes
A kit of ~8–12 pieces (blocky outcrops, flow-ledge slabs, dike fin segments, pinnacles), GPU hash-scattered by the mask along crests and wall tops, aligned to the ridge direction, shaded triplanar with the same rock textures so they blend, base sunk and colour-blended into the terrain. Sources: procedural in Blender (displaced, fractured blocks: best for consistent basalt shapes, live via the Blender MCP), or Hunyuan3D on the Spark / Meshy for one-off hero rocks (rocks are an easy case for image→3D).
- **Look gain:** highest up close: true overhangs, vertical faces, fins and silhouettes a heightfield can't do; with RT they cast real shadows.
- **Cost:** est. **+0.8–2 ms** in crest close-ups (draws in prepass + shading, plus sun rays against the rocks). Clearing trees on those crests (A) offsets some of it.
- **Effort:** 4–7 days. New infrastructure: an **instanced** ray-tracing structure (today the buildings are one primitive structure), LOD and fade without pop (plant pop-in lessons apply), colliders (stamp each outcrop's top into the detail clipmap so the walker stands on it, like structures' grade lines), and the terrain seam.
- **Risks:** seams at the base, pop-in, budget, and a kit look (repeated rocks) if the kit is small.

## 4. Comparison

| | Look gain | ms (est.) | Effort | Main risk |
|---|---|---|---|---|
| A. Rock mask + clearing | High (readability) | ~0 | 1–2 d | Overdoing the wet Koʻolau |
| B. Sharp crests, notched skyline (bake) | High (far views) | 0 | 1–2 d | Walkability on knife-edges |
| C. Basalt relief in clipmap | High (near) | ~0 | 2–3 d | LOD swim; flat without D |
| D. Near-field terrain sun shadows | High (all terrain, low sun) | +0.4–1.0 | 1–2 d | Budget in worst views |
| E. Basalt textures + deeper parallax | Medium | +0.1–0.5 | 0.5–1 d | Grazing swim |
| F. Outcrop/dike meshes | Highest (close) | +0.8–2 | 4–7 d | New RT instancing, seams, budget |

## 5. Recommendation

1. **A + B first** (one PR or two, ~3 days, ~0 ms): the mask, vegetation clearing on narrow crests, sharper notched crests in the bake. This gets rock where real pali have it, seen from both near and far.
2. **C + E next** (~3 days, ≤0.5 ms): basalt benches, joints and dike fins in the clipmap, plus the basalt texture set.
3. **D with a ≤1 ms gate**: measure on the 40 test views; if it fits, it lifts every slope, not just rock. If the worst views can't take it, limit it to pixels under the rock mask.
4. **F only after seeing 1–3**, and then small: a handful of hero pieces (dike fins, pinnacles, overhanging ledges) on the narrowest crests, where a heightfield can't do it. Blender procedural for the kit, Hunyuan3D/Meshy only for one-off hero rocks.

Test spots: Oahu Pali lookout (`--camera 58352,28596,20,-4`), Oahu ridge views, s42 summit 07:00 (worst-case timing; use medians of 3).

## Sources

- Repo `main` 53a2402: `Sources/Engine/DetailShaders.swift`, `TerrainDetail.swift`, `TerrainShaders.swift` (`groundTexture`, `paliWall`, `sunShadow`), `TerrainRenderer.swift` (shadow mesh), `IslandCore/Look.swift`, `IslandGen/VolcanicBase.swift`.
- Project research: `research/hawaiian-geology.md` (§2 dike complexes, flows; §4 weathering), `research/parallax-ground.md`, `research/vegetation.md`, `research/gta6-rendering.md` (PR 66 contact shadows).
- [Koʻolau Mountain Range (SummitPost)](https://www.summitpost.org/parent/591081/ko-olau-mountain-range.html); [A hiker's journey over Oahu's Koʻolau Mountain trails (Hawaii Magazine)](https://www.hawaiimagazine.com/a-hikers-journey-over-oahus-koolau-mountain-trails/); [Geology of Oʻahu field notes (SOEST)](https://www.soest.hawaii.edu/earthsciences_archive/resources/docs/Seoahu4.pdf); [Waiʻanae Volcano (SOEST HCV)](https://www.soest.hawaii.edu/GG/HCV/waianae.html); [Waiʻanae Field Guide 2018 (SOEST)](https://www.soest.hawaii.edu/earthsciences/resources/docs/Waianae_Field_Guide_2018.pdf); [Kawiwi to Kamaileʻunu ridge (hike report)](https://www.thehikinghi.com/Kawiwi-to-Kamaileunu-Ridge-to-Knifes-Edge). Crest vegetation and dike sizes are general knowledge consistent with these, not pinned to one source.
