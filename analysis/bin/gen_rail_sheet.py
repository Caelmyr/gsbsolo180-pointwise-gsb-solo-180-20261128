#!/usr/bin/env python3
"""Generate the one-press rail stamp-sheet pair (original + repeat impression).

Untrusted image data only: this script writes PNGs into a separate empty
bundle directory. It never imports from the data directory.

Grid convention
---------------
8 x 8 cells, 24 native pixels each (192 x 192 detector raster).
  # sealed original-dark cell  (cannot be pressed)
  . original-shallow cell      (pressable, bright above the stored floor)

Ports: E entry, X exit, A oil port to re-check (reachable), B oil port to
re-check (dead-end branch, cannot share one non-repeating E->X stroke).

Shallow graph (three leaves E, X, B; one degree-3 mouth at (2,4)):

       c0 c1 c2 c3 c4 c5 c6 c7
r0:    #  #  #  #  #  #  #  #
r1:    #  E  .  .  .  #  #  #
r2:    #  #  #  #  M  b1 B  #
r3:    #  #  #  #  .  #  #  #
r4:    #  #  #  #  A  .  .  X
r5:    #  #  #  #  .  #  #  #
r6:    #  #  P  #  #  #  #  #     P = isolated shallow island (droplet)
r7:    #  #  #  #  #  #  #  #
"""
from pathlib import Path
import sys

# Dependencies live in a PYTHONPATH-mounted site-packages; -I strips that, so
# add the trusted interpreter package directory explicitly. This script lives
# outside the untrusted bundle, which contains only PNG data.
sys.path.insert(0, "/opt/pointwise-env/site-packages")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, "/workspace")
from slidefolio.colour import rgb_luma  # noqa: E402

CELL = 24
ROWS = COLS = 8
SIZE = CELL * ROWS

# sRGB display levels.
SEALED = (28, 28, 28)      # original deep cell, sealed off
SHALLOW = (188, 188, 188)  # original shallow cell, pressable
PRESSED = (36, 36, 36)     # new dark mark left by the press head
DROPLET = (40, 40, 40)     # isolated standalone colouration drop

FLOOR = 0.48  # rail_light_floor already stored on the sheet, reused as-is

SHALLOW_CELLS = [
    (1, 1), (1, 2), (1, 3), (1, 4),
    (2, 4), (2, 5), (2, 6),
    (3, 4),
    (4, 4), (4, 5), (4, 6), (4, 7),
    (5, 4),
    (6, 2),
]
ENTRY = (1, 1)
EXIT = (4, 7)
OIL_A = (4, 4)          # re-check oil port taken by the stroke
OIL_B = (2, 6)          # re-check oil port abandoned (dead end)
ISLAND = (6, 2)

# The single self-avoiding, shared-edge-only E -> X stroke; includes A, not B.
PRESS_SEQUENCE = [
    (1, 1), (1, 2), (1, 3), (1, 4),
    (2, 4), (3, 4),
    (4, 4), (4, 5), (4, 6), (4, 7),
]


def luma(rgb):
    return float(rgb_luma(np.array([[rgb]], dtype=np.uint8))[0, 0])


def paint(level_overrides):
    image = np.full((SIZE, SIZE, 3), SEALED, dtype=np.uint8)
    for r, c in SHALLOW_CELLS:
        image[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = SHALLOW
    for (r, c), rgb in level_overrides.items():
        image[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = rgb
    return image


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit("bundle directory must be empty")

    lumas = {name: luma(rgb) for name, rgb in (
        ("sealed", SEALED), ("shallow", SHALLOW),
        ("pressed", PRESSED), ("droplet", DROPLET))}
    assert lumas["shallow"] >= FLOOR, lumas
    assert max(lumas["sealed"], lumas["pressed"], lumas["droplet"]) < FLOOR, lumas
    assert lumas["shallow"] - lumas["pressed"] >= 0.09, lumas

    before = paint({})
    after = paint({cell: PRESSED for cell in PRESS_SEQUENCE} | {ISLAND: DROPLET})

    Image.fromarray(before).save(out / "rail-sheet-before.png")
    Image.fromarray(after).save(out / "rail-sheet-after.png")
    mask = np.full((SIZE, SIZE), 255, dtype=np.uint8)  # full original support mask
    Image.fromarray(mask).save(out / "rail-sheet-mask.png")

    print("cell linear luma:", {k: round(v, 4) for k, v in lumas.items()})
    print("shallow cells:", len(SHALLOW_CELLS), "pressed cells:", len(PRESS_SEQUENCE))
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main(sys.argv[1])
