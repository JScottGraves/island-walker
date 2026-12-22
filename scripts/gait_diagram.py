#!/usr/bin/env python3
"""Footfall (Hildebrand) diagram of the robot macaque's gait against the macaque data.

    GAIT_CSV=/tmp/gait.csv swift test -c release -Xswiftc -enable-testing \
        --filter WalkerTests.GaitTests/testFootfallsFollowTheData
    python3 scripts/gait_diagram.py /tmp/gait.csv out.png

For the walk (1.6 m/s) and the run (4.5 m/s): each limb's time on the ground over two strides
as the simulation stepped it (solid), and above it the published pattern it is timed from
(research/macaque-gait.md): the macaques' diagonal-sequence walk at Fr 0.31 (duty factor
0.575 hind, 0.59 fore, limb phase 0.66) and the lemurs' transverse gallop (touchdowns 0, 0.10,
0.42, 0.52; duty 0.30 hind, 0.34 fore). Needs Pillow.
"""
import csv
import sys

from PIL import Image, ImageDraw, ImageFont

LIMBS = [("LH", "lh"), ("RH", "rh"), ("LF", "lf"), ("RF", "rf")]
PUBLISHED = {
    1.6: ("Macaque DS walk, Fr 0.31", [0, 0.5, 0.659, 0.159], [0.575, 0.575, 0.593, 0.593]),
    4.5: ("Transverse gallop (lemurs)", [0, 0.10, 0.42, 0.52], [0.30, 0.30, 0.34, 0.34]),
}
G, L = 9.81, 0.75


def font(size):
    for name in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main(src, out):
    rows = {}
    with open(src) as f:
        for r in csv.DictReader(f):
            rows.setdefault(float(r["speed"]), []).append(r)
    W, left, right = 1400, 170, 40
    lane, gap, head = 34, 10, 70
    block = head + len(LIMBS) * (2 * lane + gap) + 40
    img = Image.new("RGB", (W, 40 + block * len(rows) + 50), "white")
    d = ImageDraw.Draw(img)
    big, small = font(26), font(18)
    span = W - left - right
    y0 = 30
    for speed in sorted(rows):
        data = rows[speed]
        fr = speed * speed / (G * L)
        title, touch, duty = PUBLISHED.get(speed, ("", [], []))
        d.text((left, y0), f"{speed} m/s (Fr {fr:.2f}): robot, stepped by the gait model (solid), vs. {title} (outline)",
               fill="black", font=big)
        # Two strides from a left-hind touchdown.
        start = next(i for i, r in enumerate(data) if float(r["phase"]) < 0.02)
        t0 = float(data[start]["time"])
        period = None
        for i in range(start + 5, len(data)):
            if float(data[i]["phase"]) < float(data[i - 1]["phase"]):
                period = float(data[i]["time"]) - t0
                break
        period = period or 1.0
        for k, (name, key) in enumerate(LIMBS):
            y = y0 + head + k * (2 * lane + gap)
            d.text((20, y + lane // 2), name, fill="black", font=big)
            # Published: outline bars from its touchdown for its duty factor, two strides.
            for s in range(-1, 3):
                a = (s + touch[k]) / 2
                b = a + duty[k] / 2
                a, b = max(a, 0), min(b, 1)
                if b > a:
                    d.rectangle([left + a * span, y + 4, left + b * span, y + lane - 4], outline=(200, 90, 20), width=3)
            # Simulated: solid where in contact.
            yy = y + lane
            run = None
            for r in data[start:]:
                x = (float(r["time"]) - t0) / (2 * period)
                if x > 1:
                    break
                on = r[key] == "1"
                if on and run is None:
                    run = x
                if not on and run is not None:
                    d.rectangle([left + run * span, yy + 2, left + x * span, yy + lane - 4], fill=(40, 40, 50))
                    run = None
            if run is not None:
                d.rectangle([left + run * span, yy + 2, left + span, yy + lane - 4], fill=(40, 40, 50))
        # Stride marks.
        for s in range(3):
            x = left + s / 2 * span
            d.line([x, y0 + head - 8, x, y0 + head + len(LIMBS) * (2 * lane + gap)], fill=(150, 150, 150), width=1)
            d.text((x + 4, y0 + head - 30), f"stride {s}" if s < 2 else "", fill=(120, 120, 120), font=small)
        y0 += block
    d.text((left, y0), "Each row: a limb's time on the ground. Outline: the published pattern the timing comes from; "
                       "solid: the simulated robot.", fill=(90, 90, 90), font=small)
    img.save(out, quality=90)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
