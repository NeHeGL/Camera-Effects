#!/usr/bin/env python3
"""Generate icon.png and icon.ico for Camera Effects (camera with a prismatic lens)."""

from __future__ import annotations

import colorsys
import math
from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 1024
BG = (30, 34, 44, 255)
BODY = (64, 70, 86, 255)
BODY_HI = (92, 100, 120, 255)
RING = (18, 20, 26, 255)
SPARK = (255, 255, 255, 255)


def draw_icon(size: int = SIZE) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size / 1024
    pad = int(size * 0.06)
    d.rounded_rectangle([pad, pad, size - pad, size - pad], radius=int(size * 0.19), fill=BG)

    # Camera body + viewfinder bump
    d.rounded_rectangle([int(330 * s), int(250 * s), int(560 * s), int(360 * s)], radius=int(30 * s), fill=BODY_HI)
    d.rounded_rectangle([int(150 * s), int(320 * s), int(874 * s), int(800 * s)], radius=int(80 * s), fill=BODY)
    d.ellipse([int(720 * s), int(370 * s), int(790 * s), int(440 * s)], fill=(240, 90, 90, 255))

    # Lens: rainbow ring (the "effects")
    cx, cy = int(512 * s), int(565 * s)
    ro = int(215 * s)
    d.ellipse([cx - ro, cy - ro, cx + ro, cy + ro], fill=RING)
    rr = int(185 * s)
    steps = 360
    for i in range(steps):
        r, g, b = colorsys.hsv_to_rgb(i / steps, 0.75, 1.0)
        d.pieslice([cx - rr, cy - rr, cx + rr, cy + rr], i - 90, i - 89 + 1.5, fill=(int(r * 255), int(g * 255), int(b * 255), 255))
    ri = int(120 * s)
    d.ellipse([cx - ri, cy - ri, cx + ri, cy + ri], fill=RING)
    rg = int(85 * s)
    d.ellipse([cx - rg, cy - rg, cx + rg, cy + rg], fill=(40, 60, 110, 255))
    # glint
    d.ellipse([cx - int(55 * s), cy - int(60 * s), cx - int(15 * s), cy - int(20 * s)], fill=(200, 220, 255, 230))

    # sparkles
    def star(x: float, y: float, r: float) -> None:
        pts = []
        for k in range(8):
            a = math.radians(k * 45)
            rad = r if k % 2 == 0 else r * 0.28
            pts.append((x + math.cos(a) * rad, y + math.sin(a) * rad))
        d.polygon(pts, fill=SPARK)

    star(810 * s, 220 * s, 70 * s)
    star(880 * s, 330 * s, 34 * s)
    return img


def main() -> None:
    here = Path(__file__).resolve().parent
    big = draw_icon()
    big.resize((256, 256), Image.LANCZOS).save(here / "icon.png")
    big.save(here / "icon.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    print("wrote icon.png, icon.ico")


if __name__ == "__main__":
    main()
