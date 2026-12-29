"""Fetches the kit buildings' surface materials from Poly Haven (CC0) and packs each into two
1024² JPEGs the engine reads (Sources/IslandCore/Models/surfaces/):

  NAME.jpg         colour (sRGB)
  NAME-detail.jpg  the normal map's x and y (OpenGL, green up) in red and green, height in blue

    python3 tools/kit_surfaces.py [--out DIR]

A "paint" set is made neutral (divided by its mean colour), so the engine tints it with each
surface's paint colour and keeps only its wear: rust spots, runs and scratches.
"""
import io
import json
import os
import sys
import urllib.request

from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "Sources", "IslandCore", "Models", "surfaces")
SIZE = 1024

# (engine name, Poly Haven id, neutral): order = the engine's layer order (KitSurfaces.layers).
SETS = [
    ("outside", "worn_mossy_plasterwall", False),   # whitewashed block outside, stained
    ("plaster", "plastered_wall_04", False),        # inside walls and ceilings
    ("peeling", "white_rough_plaster", False),      # plaster flaked off in patches (mixed in)
    ("concrete", "concrete_floor_worn_001", False), # floors, slabs, steps
    ("rust", "rust_coarse_01", False),              # bare rusty steel: frames, mullions
    ("paint", "green_metal_rust", True),            # painted steel and wood, tinted
]


def get(url, timeout=120):
    # Poly Haven refuses Python's default user agent.
    req = urllib.request.Request(url, headers={"User-Agent": "kit-surfaces/1.0"})
    return urllib.request.urlopen(req, timeout=timeout)


def fetch(url):
    with get(url) as r:
        return Image.open(io.BytesIO(r.read()))


def enrich(out):
    """Plaster and concrete scans are nearly flat in colour: mix in the rough plaster's light
    and dark and its relief (tiled 3×3, so it still tiles seamlessly), so the engine needn't
    sample a second layer for them. Run once, on freshly fetched images."""
    import numpy as np
    def load(name):
        return np.asarray(Image.open(os.path.join(out, name)).convert("RGB")).astype(np.float32) / 255.0
    def tiled(a):
        t = np.tile(a, (3, 3, 1))
        return np.asarray(Image.fromarray((t * 255).astype(np.uint8)).resize((SIZE, SIZE), Image.LANCZOS)) / 255.0
    peel = tiled(load("peeling.jpg"))
    peel_d = tiled(load("peeling-detail.jpg"))
    lum = (peel ** 2.2) @ np.array([0.3, 0.59, 0.11])
    lum = lum / lum.mean()
    for name, amount in (("plaster", 0.45), ("concrete", 0.35)):
        c = load(f"{name}.jpg") ** 2.2
        c = c * (1 + amount * (np.clip(lum, 0.5, 1.6) - 1))[..., None]
        Image.fromarray((np.clip(c, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)).save(
            os.path.join(out, f"{name}.jpg"), quality=90)
        d = load(f"{name}-detail.jpg")
        n = (d[..., :2] * 2 - 1) + 0.35 * (peel_d[..., :2] * 2 - 1)
        d[..., :2] = np.clip(n * 0.5 + 0.5, 0, 1)
        d[..., 2] = np.clip(d[..., 2] * 0.7 + peel_d[..., 2] * 0.3, 0, 1)
        Image.fromarray((d * 255 + 0.5).astype(np.uint8)).save(os.path.join(out, f"{name}-detail.jpg"), quality=92)


def main():
    out = OUT
    if "--out" in sys.argv:
        out = sys.argv[sys.argv.index("--out") + 1]
    os.makedirs(out, exist_ok=True)
    credits = []
    for name, asset, neutral in SETS:
        with get(f"https://api.polyhaven.com/files/{asset}", timeout=60) as r:
            files = json.load(r)
        def url(key):
            return files[key]["2k"]["jpg"]["url"]
        colour = fetch(url("Diffuse")).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
        if neutral:
            px = colour.load()
            stat = colour.resize((1, 1), Image.BOX).getpixel((0, 0))
            mean = [max(c, 1) for c in stat]
            # Scaled to a mid grey (0.5 in sRGB), so the tint keeps its own brightness.
            colour = Image.eval(colour, lambda v: v)  # copy
            r, g, b = colour.split()
            r = r.point(lambda v: min(255, int(v * 128 / mean[0])))
            g = g.point(lambda v: min(255, int(v * 128 / mean[1])))
            b = b.point(lambda v: min(255, int(v * 128 / mean[2])))
            colour = Image.merge("RGB", (r, g, b))
        normal = fetch(url("nor_gl")).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
        height = fetch(url("Displacement")).convert("L").resize((SIZE, SIZE), Image.LANCZOS)
        height = ImageOps.autocontrast(height, cutoff=0.5)
        nr, ng, _ = normal.split()
        detail = Image.merge("RGB", (nr, ng, height))
        colour.save(os.path.join(out, f"{name}.jpg"), quality=90)
        detail.save(os.path.join(out, f"{name}-detail.jpg"), quality=92)
        credits.append(f"- {name}: [{asset}](https://polyhaven.com/a/{asset}), Poly Haven, CC0")
        print(name, asset)
    enrich(out)
    with open(os.path.join(out, "CREDITS.md"), "w") as f:
        f.write("# Kit surface materials\n\nFrom Poly Haven (CC0), packed by tools/kit_surfaces.py.\n\n")
        f.write("\n".join(credits) + "\n")


if __name__ == "__main__":
    main()
