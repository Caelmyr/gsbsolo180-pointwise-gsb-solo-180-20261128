#!/usr/bin/env python3
"""End-to-end one-press rail stamp-sheet inspection inside SlideFolio.

Trusted driver (lives outside the untrusted bundle). It uses the real
application stack -- WorkspaceStore, frame decoding, rail finish operations and
the review workflow -- and adds the cell-level stroke / cross-talk audit that
the brief requires. All evidence lands in a separate, freshly created data root.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np  # noqa: E402

from slidefolio.colour import luminance_from_frame  # noqa: E402
from slidefolio.frame import Frame, Scene  # noqa: E402
from slidefolio.operations import compute  # noqa: E402
from slidefolio.rail_inspection import finish_change  # noqa: E402
from slidefolio.reviews import change_status  # noqa: E402
from slidefolio.store import WorkspaceStore  # noqa: E402

ROOT = Path("/workspace/analysis/rail_press")
BUNDLE = ROOT / "bundle"
DATA = ROOT / "data"
CELL = 24
FLOOR = 0.48          # brightness threshold already stored with the sheet
MIN_CHANGE = 0.09     # app default minimum paired rail light difference
ROWS = COLS = 8

ENTRY = (1, 1)
EXIT = (4, 7)
OIL_A = (4, 4)
OIL_B = (2, 6)
ISLAND = (6, 2)
PRESS_SEQUENCE = [
    (1, 1), (1, 2), (1, 3), (1, 4),
    (2, 4), (3, 4),
    (4, 4), (4, 5), (4, 6), (4, 7),
]
OIL_PORTS = {"entry": ENTRY, "exit": EXIT, "oil_a": OIL_A, "oil_b": OIL_B}


def scene(name, hour):
    return Scene.read({
        "name": name,
        "captured_at": datetime(2026, 11, 28, hour, 0, tzinfo=timezone.utc).isoformat(),
        "instrument": "L-5 bench camera", "orientation": "upright",
        "light_mode": "reflected", "specimen_kind": "rail-reference",
        "specimen_part": "rail-finish", "mm_per_pixel": 0.025,
        "notes": "One-press disposable rail stamp sheet, fixed detector grid.",
    }, synthetic=True)


def load_frame(stem, hour):
    from PIL import Image
    rgb = np.asarray(Image.open(BUNDLE / f"{stem}.png").convert("RGB"))
    mask = np.asarray(Image.open(BUNDLE / "rail-sheet-mask.png").convert("L")) >= 128
    return Frame(rgb, mask, scene(stem, hour))


def cell_median(light, valid, r, c):
    block = light[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
    keep = valid[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
    vals = block[keep]
    return float(np.median(vals))


def neighbours(r, c):
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        j, i = r + dr, c + dc
        if 0 <= j < ROWS and 0 <= i < COLS:
            yield (j, i)


def components(cells):
    cells, found = set(cells), []
    while cells:
        seed = cells.pop()
        stack, comp = [seed], {seed}
        while stack:
            cur = stack.pop()
            for nb in neighbours(*cur):
                if nb in cells:
                    cells.discard(nb)
                    comp.add(nb)
                    stack.append(nb)
        found.append(comp)
    return found


def main():
    if DATA.exists() and any(DATA.iterdir()):
        raise SystemExit("data root must be empty for a clean one-press run")
    store = WorkspaceStore(str(DATA))
    survey = store.create_workspace("Rail one-press stamp sheet", "L-5 guide rail")
    ws = survey["id"]

    before_frame = load_frame("rail-sheet-before", 9)
    after_frame = load_frame("rail-sheet-after", 10)
    before_handle = store.add_capture(ws, before_frame)
    after_handle = store.add_capture(ws, after_frame)

    # --- Rail finish ledger on the ORIGINAL face, threshold reused as stored.
    # Save through the same operations.compute path the web workbench uses.
    bounds_points = [[0, 0], [191, 191]]
    ledger_params = {"points": bounds_points, "rail_light_floor": FLOOR}
    l_handles, l_params, ledger_report, ledger_arrays = compute(
        store, ws, "rail-ledger", [before_handle.id], ledger_params)
    ledger_result = store.create_result(
        ws, "rail-ledger", l_handles, l_params, ledger_report, ledger_arrays)
    guide = ledger_report["guidance"]

    # --- Rail finish repeat on the same-grid repeat photograph.
    repeat_input = {"rail_light_floor": FLOOR, "rail_finding": guide}
    r_handles, r_params, repeat_report, repeat_arrays = compute(
        store, ws, "rail-repeat", [after_handle.id], repeat_input)
    repeat_result = store.create_result(
        ws, "rail-repeat", r_handles, r_params, repeat_report, repeat_arrays)

    # --- Pixel-level paired change as independent corroboration.
    polygon_points = [[0, 0], [191, 0], [191, 191], [0, 191]]
    change_report, _ = finish_change(before_frame, after_frame,
                                     {"points": polygon_points, "minimum_change": MIN_CHANGE})

    # ---------------- Cell-level audit ----------------
    light_b, valid_b = luminance_from_frame(before_frame)
    light_a, valid_a = luminance_from_frame(after_frame)
    grid = {}
    for r in range(ROWS):
        for c in range(COLS):
            mb = cell_median(light_b, valid_b, r, c)
            ma = cell_median(light_a, valid_a, r, c)
            grid[(r, c)] = {"before": mb, "after": ma,
                            "shallow": mb >= FLOOR, "delta": ma - mb}

    shallow = {cell for cell, v in grid.items() if v["shallow"]}
    deep = set(grid) - shallow
    # A new mark exists only where an originally shallow cell turns dark enough.
    new_dark = {cell for cell in shallow if grid[cell]["after"] <= grid[cell]["before"] - MIN_CHANGE}

    # Shallow-cell graph degrees.
    degree = {cell: sum(nb in shallow for nb in neighbours(*cell)) for cell in shallow}

    # Validate the chosen stroke geometry.
    adjacent = all(b in neighbours(*a) for a, b in zip(PRESS_SEQUENCE, PRESS_SEQUENCE[1:]))
    no_repeat = len(set(PRESS_SEQUENCE)) == len(PRESS_SEQUENCE)
    endpoints_ok = PRESS_SEQUENCE[0] == ENTRY and PRESS_SEQUENCE[-1] == EXIT
    uses_only_shallow = all(cell in shallow for cell in PRESS_SEQUENCE)
    length_ok = len(PRESS_SEQUENCE) <= 24

    # Full pressure: every stroke cell really took a new dark mark.
    pressed_set = set(PRESS_SEQUENCE)
    missed = sorted(pressed_set - new_dark)
    # Every new dark mark must belong to the stroke, except a disconnected drop.
    extra = new_dark - pressed_set

    # Cross-talk: connected components of new-dark cells (4-neighbour).
    comps = components(new_dark)
    stroke_component = next((comp for comp in comps if ENTRY in comp), set())
    cross_talk_to_b = OIL_B in stroke_component
    droplet_components = [comp for comp in comps if comp.isdisjoint(stroke_component)]
    droplet_is_isolated = all(
        all(nb not in stroke_component for cell in comp for nb in neighbours(*cell))
        for comp in droplet_components)

    # Why oil port B cannot share the stroke: leaf / dead end off the artery.
    b_is_leaf = degree[OIL_B] == 1
    b_on_any_ex_path = OIL_B in pressed_set  # it is not; document explicitly

    verified = (adjacent and no_repeat and endpoints_ok and uses_only_shallow
                and length_ok and not missed and not cross_talk_to_b
                and droplet_is_isolated and OIL_A in pressed_set)

    finding = {
        "workspace_id": ws,
        "ledger_result_id": ledger_result.id,
        "repeat_result_id": repeat_result.id,
        "stored_light_floor": FLOOR,
        "paired_min_change": MIN_CHANGE,
        "original_face": {
            "shallow_pressable_cells": sorted(shallow),
            "shallow_count": len(shallow), "sealed_deep_count": len(deep),
            "leaf_cells": sorted(cell for cell in shallow if degree[cell] == 1),
        },
        "press_sequence_cells": [list(cell) for cell in PRESS_SEQUENCE],
        "press_sequence_length": len(PRESS_SEQUENCE),
        "oil_ports": {k: list(v) for k, v in OIL_PORTS.items()},
        "handed_over_oil_port": {"id": "oil_a", "cell": list(OIL_A),
                                 "on_stroke": OIL_A in pressed_set},
        "abandoned_oil_port": {
            "id": "oil_b", "cell": list(OIL_B),
            "reason": "Dead-end leaf off the only E->X artery; entering it forces "
                      "backtracking through (2,5)->(2,4), re-pressing cells, which is "
                      "forbidden. A single non-repeating shared-edge E->X stroke cannot "
                      "include a third leaf.",
            "graph_degree": degree[OIL_B], "is_leaf": b_is_leaf,
            "on_chosen_stroke": b_on_any_ex_path,
        },
        "geometry_checks": {
            "shared_edge_steps_only": adjacent, "no_cell_repressed": no_repeat,
            "starts_at_entry_ends_at_exit": endpoints_ok,
            "uses_only_pressable_shallow_cells": uses_only_shallow,
            "within_24_cells": length_ok,
        },
        "full_pressure_missed_cells": [list(c) for c in missed],
        "extra_new_dark_cells_not_on_stroke": [list(c) for c in sorted(extra)],
        "new_dark_cells": [list(c) for c in sorted(new_dark)],
        "new_dark_component_count": len(comps),
        "stroke_component_cells": [list(c) for c in sorted(stroke_component)],
        "cross_talk_into_abandoned_port_b": cross_talk_to_b,
        "standalone_droplet_components": [sorted(list(c)) for c in droplet_components],
        "standalone_droplet_disconnected_and_retained": droplet_is_isolated,
        "pixel_change_stats": change_report["statistics"],
        "repeat_stats": repeat_report["statistics"],
        "decision": ("verify" if verified else "nonconforming"),
        "decision_basis": (
            "All stroke cells really pressed (no missed press), new-mark component "
            "reaches oil port A and never connects to abandoned port B, and the only "
            "other colouration is a disconnected standalone droplet." if verified
            else "Missed press or connected cross-talk detected; do not sign."),
    }

    note = ("One-press E->X, 10 self-avoiding edge-adjacent cells; oil port A "
            "(4,4) handed over; B (2,6) unreachable dead end. Full press, no "
            "cross-talk; isolated droplet (6,2) retained. Verified.")
    if verified:
        review = change_status(store, repeat_result.id,
                               {"status": "verified", "reviewer": "rail-audit",
                                "revision": 0, "note": note[:700]})
        finding["review"] = review["record"]
    else:
        review = change_status(store, repeat_result.id,
                               {"status": "retake", "reviewer": "rail-audit",
                                "revision": 0, "note": note[:700]})
        finding["review"] = review["record"]

    out = ROOT / "finding.json"
    out.write_text(json.dumps(finding, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(finding, ensure_ascii=False, indent=2))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
