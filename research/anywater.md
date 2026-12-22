# anywater and Ultra Water: what our ocean can borrow

Assessed 2026-12-16 for Scott ("the water is the weakest part of our app").
Sources: github.com/apekshik/anywater (v0.2.0) and github.com/Humpalumps/Ultra-Water, which anywater's live ocean is ported from.

## What the repos are

**anywater** is mostly a film project. It renders one orca shot in Blender, Unreal and Three.js and checks that the three match. Most of the repo is offline tooling: Blender bakes, recorded displacement fields, a 91-probe camera hull, compositing and sound. Its live ocean (`web/vendor/sea.js`) is a trimmed copy of Ultra Water's open-sea part. The author says that copy leaves out shore breakers, refraction, caustics, the underwater view, floating objects and planar reflection.

**Ultra Water** is the more useful repo for us. It is a complete real-time three.js ocean with an island, about 5 ms a frame at 1440p pixel count on an RTX 3060. It has shore breakers on an eikonal field, caustics, reflections of land, an underwater view, floating objects and spray.

**Licences.** anywater has no licence file, so its code is all rights reserved: we can take ideas but not copy code. Ultra Water is MIT, so its shaders could be ported to Metal with its notice kept.

## Where we already match or beat it

| Area | Ours (main, 2123eb7) | Ultra Water |
|---|---|---|
| Open-sea waves | 4 FFT cascades, JONSWAP trades + north swell, used-cascade skipping | Same method (4 × 256², 600/85/12/2.1 m) |
| Roughness far out | Slope-moment mips + Cox–Munk glint | Same idea (LEAN + Cox–Munk remainder) |
| Surf | Eikonal refraction bake, sets, shoaling, break by H/h, Thürey lips and spray, swash, lace that ages | Eikonal + ray-tube shoaling, plunging lean, peeling, swash |
| Sheltered water | SeaShelter: fetch, lee, reefs, swell shadows | None |
| Whitecaps | Foam maps fixed in the world that linger and fade | Jacobian foam with recovery |
| Sea floor through water | Shaded along the refracted view, Beer–Lambert | Same, plus caustics |

The wave simulation itself is not our weak point. The gaps are in how light behaves in and on the water, and in how the water reacts to the walker and to rocks.

## What we lack, ranked by visible gain per millisecond

1. **Caustics on the sea floor** (Ultra Water `Caustics.js`). We have none. In the shallows the floor's light is most of what you see, and without moving sun lines it reads as tinted sand under glass. Method: refract a grid over the 12 m cascade through its slopes onto planes at 1.5, 4 and 10 m. Each landed triangle adds its area ratio, so the mean stays 1 and the result simply multiplies the floor's direct sun. Use B-spline slope taps, because bilinear taps make beads. It tiles every 12 m, so it is one small texture. It slots into `oceanFloor()`, which already has the refracted entry point. It could also light the walker's legs under water. Their cost: 0.22 ms (0.37 ms under a low sun). Expected cost for us: about 0.2–0.4 ms, only in views with shallow water near the camera.

2. **Land in the water's reflection.** We reflect only the sky, so calm water in Kāneʻohe Bay, the lagoon and the glassy last half metre at the beach never shows the pali, trees or hangar. This is research/ocean.md step O5, still open. Ultra Water re-renders the island into a half-res planar reflection. That would cost us about 9 ms, because our terrain is vertex-bound, so it is not an option. Our version: on smooth water pixels, trace a ray against the terrain acceleration structure we already build for sun shadows, plus the buildings. Shade the hit cheaply (biome albedo and sun), blur by roughness, and fall back to the sky. Expected cost about 0.5–1.5 ms, depending on how much smooth water is on screen. Medium effort.

3. **Water reacting to the walker.** Ultra Water starts Cauchy–Poisson ripple rings and a splash crown where things hit the water. Our walker wades in third person, but the water ignores it. Rings and a bow wave around the legs, plus a splash on hops and falls into water, are cheap (about 0.05 ms) and very visible.

4. **Sparkle and horizon** (one shader pass, about 0.05 ms in total):
   - Poisson glints: each pixel-sized cell draws a random number of sun-mirroring facets that twinkle, instead of a smooth glint lobe.
   - Roughness-aware Fresnel (Lagarde F90), so rough far water doesn't go white at the horizon.
   - Slicks: drifting calm and rough streaks that break up the even speckle seen from lookouts. anywater adds these on top of Ultra Water.
   - Geometric specular antialiasing: normal change across the pixel counts as roughness.

5. **Rocks in the surf.** Ultra Water bakes each surf rock into the travel-time field as a dome, so fronts wrap round it, break on its face, throw spray up it and leave a calm lee with churned lace. This also covers "rock splash", which is on our open list. It also fades waves where fronts from two coasts meet, instead of letting them fold into sheets, and it has peeling crests that break early in some sections and late in others. Medium effort. Our refraction field is 39 m, so rocks would need a finer layer near the camera.

6. **Foam material.** Ultra Water's foam texture carries a "cauliflower" billow height, which bumps the normal and shades the creases. Thin foam takes the colour of the water under it, foam glows when lit from behind, and bubble tops get a little sheen. This makes our flat white lace read as a volume. About 0.1 ms.

## Skip

- The underwater view, Snell's window and light shafts: the walker only wades.
- Floating objects and boat buoyancy.
- anywater's film pipeline: Blender/Unreal bakes, recorded fields, orcas, compositing.
- The FFT core: ours is equivalent.

## Suggested order

Start with caustics plus the sparkle and horizon pass. Both are cheap, low risk and visible at the beach. Next comes walker ripples. Last, land reflections, which is the biggest change and the biggest gain on calm water. Before building, look at current renders from Lanikai, Kāneʻohe and the Pali lookout, so we fix what Scott sees as weakest rather than guess.
