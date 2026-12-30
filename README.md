# Island Walker

A native macOS walking simulator for procedurally generated volcanic islands about the
size of Oahu (~1,500 km²). Swift + Metal, custom engine, terrain realism first.

The architecture and Milestone 1 plan live in the project's plan document
(`plan/terrain-architecture-and-milestone-1.md` in the project files).
How the system works today, with diagrams, is in [`docs/architecture/index.html`](docs/architecture/index.html)
(open it in a browser).

## Layout

| Module | What it does |
|---|---|
| `IslandCore` | Grids, deterministic RNG and noise shared by everything |
| `IslandGen` | Generation: shield volcanoes, rainfall, priority-flood, stream power erosion, previews |
| `IslandGenCLI` | The `islandgen` command-line bake tool |
| `Engine` | Metal renderer (currently one whole-island mesh; streaming LOD comes next) |
| `Walker` | First-person controller on the heightfield |
| `IslandApp` | macOS app window |
| `models/` | Blender sources and build scripts for props placed as structures (exported to `IslandCore/Models/*.glb`; see [`docs/models.md`](docs/models.md)) |

## Try it

Requires an Apple Silicon Mac with macOS 14+ and Xcode 16.

```sh
swift build -c release
# Bake an island and write hillshade.png, flow.png, rain.png, hardness.png, height.r32
.build/release/islandgen --seed 42 --size 1024 --steps 400 --out out
# Walk it in third person (WASD, Shift to run, Shift twice and hold to sprint, mouse orbits the camera, hold the left button to look round without steering, hold Q to stand up, scroll zooms, V first person,
# Esc frees the mouse, G body state, F to fly, Space/C up/down while flying, R to the airstrip, L to pick a landmark to teleport to)
swift run -c release IslandApp out/height.r32
# Or render the app's view from the summit, a ridge and the coast to out/app-*.png and exit
swift run -c release IslandApp out/height.r32 --snapshot out
```

`islandgen` also writes `view-summit.png`, `view-ridge.png` and `view-coast.png`: CPU-rendered
pictures from a walker's eye height, so terrain can be judged on foot without a GPU.

`--size 512` is quick for iterating on look; `--size 2048` is the review resolution.

## Testing

```sh
scripts/test.sh                 # the whole suite, about half a minute; run it before every PR
scripts/test.sh WalkerTests     # one target (or test class) while iterating
```

The script runs `swift test -Xswiftc -O --parallel`: optimised, but in the debug
configuration, so a rebuild after an edit recompiles only what changed. Don't run plain
`swift test`: unoptimised, the suite takes over ten minutes.

