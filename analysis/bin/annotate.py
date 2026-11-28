#!/usr/bin/env python3
"""Render an annotated schematic of the one-press sheet (8x8 cells)."""
from pathlib import Path
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")

from PIL import Image, ImageDraw  # noqa: E402

CELL, N = 96, 8
SIZE = CELL * N
SEALED, SHALLOW, PRESSED, DROPLET = (28, 28, 28), (188, 188, 188), (96, 60, 60), (60, 84, 110)
SHALLOW_CELLS = [(1, 1), (1, 2), (1, 3), (1, 4), (2, 4), (2, 5), (2, 6), (3, 4),
                 (4, 4), (4, 5), (4, 6), (4, 7), (5, 4), (6, 2)]
PRESS = [(1, 1), (1, 2), (1, 3), (1, 4), (2, 4), (3, 4), (4, 4), (4, 5), (4, 6), (4, 7)]
ISLAND = (6, 2)
LABELS = {(1, 1): "E", (4, 7): "X", (4, 4): "A", (2, 6): "B", ISLAND: "drop"}

img = Image.new("RGB", (SIZE, SIZE), SEALED)
draw = ImageDraw.Draw(img)
for r, c in SHALLOW_CELLS:
    x0, y0 = c * CELL, r * CELL
    colour = PRESSED if (r, c) in PRESS else (DROPLET if (r, c) == ISLAND else SHALLOW)
    draw.rectangle([x0 + 3, y0 + 3, x0 + CELL - 3, y0 + CELL - 3], fill=colour,
                   outline=(235, 235, 235), width=2)
    if (r, c) in LABELS:
        draw.text((x0 + CELL // 2 - 8, y0 + CELL // 2 - 8), LABELS[(r, c)], fill=(255, 255, 255))
    draw.text((x0 + 6, y0 + 6), f"{r},{c}", fill=(20, 20, 20))

out = Path("/workspace/analysis/rail_press/annotated.png")
img.save(out)
print("wrote", out)
