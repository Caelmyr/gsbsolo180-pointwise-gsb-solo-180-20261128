#!/usr/bin/env python3
"""Negative controls: prove the audit rejects (a) a missed press and (b) cross-talk."""
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from slidefolio.colour import luminance_from_frame  # noqa: E402
from slidefolio.frame import Frame, Scene  # noqa: E402
from slidefolio.store import WorkspaceStore  # noqa: E402

CELL, FLOOR, MIN_CHANGE, ROWS, COLS = 24, 0.48, 0.09, 8, 8
ENTRY, EXIT, OIL_A, OIL_B, ISLAND = (1, 1), (4, 7), (4, 4), (2, 6), (6, 2)
PRESS_SEQUENCE = [(1, 1), (1, 2), (1, 3), (1, 4), (2, 4), (3, 4),
                  (4, 4), (4, 5), (4, 6), (4, 7)]
SEALED, SHALLOW, PRESSED, DROPLET = (28, 28, 28), (188, 188, 188), (36, 36, 36), (40, 40, 40)
SHALLOW_CELLS = PRESS_SEQUENCE + [(2, 5), OIL_B, (5, 4), ISLAND]
BASE = Path("/workspace/analysis/rail_press")


def neighbours(r, c):
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        j, i = r + dr, c + dc
        if 0 <= j < ROWS and 0 <= i < COLS:
            yield (j, i)


def components(cells):
    cells, out = set(cells), []
    while cells:
        seed = cells.pop()
        stack, comp = [seed], {seed}
        while stack:
            for nb in neighbours(*stack.pop()):
                if nb in cells:
                    cells.discard(nb)
                    comp.add(nb)
                    stack.append(nb)
        out.append(comp)
    return out


def make_frame(overrides, name, hour):
    img = np.full((192, 192, 3), SEALED, np.uint8)
    for r, c in SHALLOW_CELLS:
        img[r*CELL:(r+1)*CELL, c*CELL:(c+1)*CELL] = SHALLOW
    for (r, c), rgb in overrides.items():
        img[r*CELL:(r+1)*CELL, c*CELL:(c+1)*CELL] = rgb
    scene = Scene.read({"name": name,
        "captured_at": datetime(2026, 11, 28, hour, 0, tzinfo=timezone.utc).isoformat(),
        "instrument": "L-5 bench camera", "orientation": "upright", "light_mode": "reflected",
        "specimen_kind": "rail-reference", "specimen_part": "rail-finish",
        "mm_per_pixel": 0.025, "notes": "negative control"}, synthetic=True)
    return Frame(img, np.ones((192, 192), bool), scene)


def cell_median(light, valid, r, c):
    block = light[r*CELL:(r+1)*CELL, c*CELL:(c+1)*CELL]
    return float(np.median(block[valid[r*CELL:(r+1)*CELL, c*CELL:(c+1)*CELL]]))


def audit(before, after, label):
    light_b, vb = luminance_from_frame(before)
    light_a, va = luminance_from_frame(after)
    shallow = {(r, c) for r in range(ROWS) for c in range(ROWS)
               if cell_median(light_b, vb, r, c) >= FLOOR}
    new_dark = {cell for cell in shallow
                if cell_median(light_a, va, *cell) <= cell_median(light_b, vb, *cell) - MIN_CHANGE}
    pressed = set(PRESS_SEQUENCE)
    missed = sorted(pressed - new_dark)
    stroke_comp = next((comp for comp in components(new_dark) if ENTRY in comp), set())
    cross_talk = OIL_B in stroke_comp
    decision = "nonconforming" if (missed or cross_talk) else "verify"
    print(f"[{label}] missed={missed} cross_talk_into_B={cross_talk} "
          f"components={len(components(new_dark))} -> {decision}")
    return decision


def run(label, overrides, expect):
    data_root = BASE / f"neg-{label}"
    import shutil
    shutil.rmtree(data_root, ignore_errors=True)
    store = WorkspaceStore(str(data_root))
    ws = store.create_workspace(f"neg-{label}", "")["id"]
    before = make_frame({}, "before", 9)
    after = make_frame(overrides, "after", 10)
    store.add_capture(ws, before)
    store.add_capture(ws, after)
    got = audit(before, after, label)
    assert got == expect, f"{label}: expected {expect}, got {got}"
    print(f"  OK: {label} correctly yields {expect}\n")


# (a) missed press: stroke cell (3,4) left shallow (not darkened).
overrides_miss = {c: PRESSED for c in PRESS_SEQUENCE if c != (3, 4)} | {ISLAND: DROPLET}
run("missed-press", overrides_miss, "nonconforming")

# (b) cross-talk: branch (2,5)->B(2,6) also turns dark, 4-connected to the mark.
overrides_cross = {c: PRESSED for c in PRESS_SEQUENCE} | {(2, 5): PRESSED, OIL_B: PRESSED,
                                                          ISLAND: DROPLET}
run("cross-talk", overrides_cross, "nonconforming")
print("Both negative controls rejected as required.")
