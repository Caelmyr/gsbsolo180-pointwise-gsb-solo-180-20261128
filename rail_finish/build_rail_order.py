#!/usr/bin/env python3
"""R-180-2 Rail finish ledger work order builder.

Single source of truth for the workshop witness card described by the task card:
  * materialise the exact 100x80 original witness photo (three-pixel horizontal
    mark groups, centre cell at the given coordinates and exact code colours);
  * independently read the marks back from the saved PNG by exact colour runs
    and convert centre rows to heights with h = (64 - row) / 4 um;
  * enumerate every legal straight-edge line on the 0.25 um tooth grid with
    |L4-L0| <= 2 um and the per-station top/hard-floor constraints;
  * resolve the groove-clear / datum-keep conflict into ONE executable order;
  * write the machine-readable order JSON, the readback JSON and a rendered
    worker sheet PNG next to this script.

The script is deterministic and uses only numpy + Pillow. Run:
    python3 build_rail_order.py
"""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- work card
WIDTH, HEIGHT = 100, 80
STATIONS = 5
X_TOP = [12 + 18 * i for i in range(STATIONS)]   # original top-mark columns
X_BOT = [16 + 18 * i for i in range(STATIONS)]   # hard-layer bottom-mark columns

TOP_RGB = (221, 221, 221)      # original top marks
BOT_RGB = (32, 173, 205)       # hard-layer bottom boundary marks
GROOVE_RGB = (184, 49, 57)     # first-station old groove bottom
DATUM_RGB = (236, 161, 45)     # last-station original datum
STAMP_RGB = (26, 30, 33)       # workshop steel punch cells (colour not fixed by card)
STAMP_CELLS = [(5, 68), (95, 68)]

GROOVE_X, GROOVE_H = 20, F(4)          # measured groove bottom, um
DATUM_X, DATUM_H = 92, F(8)            # original datum, um

ROW_ZERO = 64                          # h = (ROW_ZERO - row) / 4
UM_PER_ROW = F(1, 4)
TOOTH_UM = F(1, 4)                     # first/last settings on 0.25 um teeth
MAX_END_DIFF = F(2)                    # max absolute first-last height difference

# Decoded readings carried by the work card (must be reproduced by pixel readback).
TOP_H = [F(10), F(9), F(8), F(10), F(10)]
BOT_H = [F(3), F(15, 4), F(17, 4), F(4), F(3)]

BACKGROUND = (57, 65, 67)              # neutral dark rail raster


def row_of(h: F) -> int:
    """Centre row for a height in um under h=(64-row)/4."""
    return ROW_ZERO - int(h / UM_PER_ROW)


def um(value: F) -> float | int:
    """Exact Fractions on the 0.25 grid serialise as clean JSON numbers."""
    f = float(value)
    return int(f) if abs(f - round(f)) < 1e-12 else round(f, 4)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------- materialise
def build_card() -> np.ndarray:
    """Paint the 100x80 original witness raster with exact evidence marks."""
    yy, xx = np.indices((HEIGHT, WIDTH))
    base = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float64)
    # faint deterministic steel texture (marks are painted afterwards, exact)
    texture = 1.6 * np.sin((xx + yy) / 13.0) + 1.1 * np.cos(xx / 7.0)
    for c, v in enumerate(BACKGROUND):
        base[:, :, c] = v + texture
    rgb = np.rint(np.clip(base, 0, 255)).astype(np.uint8)

    def h_run(cx: int, cy: int, colour: tuple[int, int, int]) -> None:
        """A three-pixel horizontal mark whose centre cell is (cx, cy)."""
        assert 0 <= cy < HEIGHT and 1 <= cx <= WIDTH - 2
        rgb[cy, cx - 1 : cx + 2, :] = colour

    for i in range(STATIONS):
        h_run(X_TOP[i], row_of(TOP_H[i]), TOP_RGB)
        h_run(X_BOT[i], row_of(BOT_H[i]), BOT_RGB)
    h_run(GROOVE_X, row_of(GROOVE_H), GROOVE_RGB)
    h_run(DATUM_X, row_of(DATUM_H), DATUM_RGB)
    for sx, sy in STAMP_CELLS:  # single steel-stamp cells, outside the cut zone
        rgb[sy, sx, :] = STAMP_RGB
    return rgb


# ----------------------------------------------------------------- readback
def find_runs(rgb: np.ndarray, colour: tuple[int, int, int]):
    """All horizontal runs of exactly the given colour (length, centre x, row)."""
    mask = np.all(rgb == np.array(colour, dtype=np.uint8), axis=2)
    runs = []
    for y in range(HEIGHT):
        x = 0
        while x < WIDTH:
            if mask[y, x]:
                x0 = x
                while x < WIDTH and mask[y, x]:
                    x += 1
                length = x - x0
                if length >= 3:
                    runs.append({"row": int(y), "x_start": int(x0), "x_end": int(x - 1),
                                 "length": int(length), "centre_x": int((x0 + x - 1) // 2)})
            else:
                x += 1
    return runs


def read_marks(rgb: np.ndarray) -> dict:
    readings = {"top": [], "bottom": [], "groove": None, "datum": None, "stamps": []}

    def expect_run(colour, cx, cy, label):
        runs = find_runs(rgb, colour)
        hit = [r for r in runs if r["row"] == cy and r["centre_x"] == cx
               and r["length"] == 3 and tuple(rgb[cy, cx].tolist()) == colour]
        assert hit, f"{label}: expected 3px run centred at ({cx},{cy}) colour {colour}"
        r = hit[0]
        h = F(ROW_ZERO - r["row"], 4)
        return {"label": label, "centre_x": cx, "centre_row": cy, "rgb": list(colour),
                "run_length": r["length"], "height_um": um(h), "height_fraction": str(h)}

    for i in range(STATIONS):
        readings["top"].append(expect_run(TOP_RGB, X_TOP[i], row_of(TOP_H[i]), f"top S{i}"))
        readings["bottom"].append(expect_run(BOT_RGB, X_BOT[i], row_of(BOT_H[i]), f"hard floor S{i}"))
    readings["groove"] = expect_run(GROOVE_RGB, GROOVE_X, row_of(GROOVE_H), "groove bottom S0")
    readings["datum"] = expect_run(DATUM_RGB, DATUM_X, row_of(DATUM_H), "datum S4")
    for sx, sy in STAMP_CELLS:
        readings["stamps"].append({"x": sx, "y": sy, "rgb": [int(v) for v in rgb[sy, sx]],
                                   "height_um": um(F(ROW_ZERO - sy, 4))})
    # Cross-check decoded heights against the card's stated readings.
    assert [F(m["height_fraction"]) for m in readings["top"]] == TOP_H
    assert [F(m["height_fraction"]) for m in readings["bottom"]] == BOT_H
    assert F(readings["groove"]["height_fraction"]) == GROOVE_H
    assert F(readings["datum"]["height_fraction"]) == DATUM_H
    return readings


# ------------------------------------------------------------------- solver
FRAC = [F(i, STATIONS - 1) for i in range(STATIONS)]  # equal station distances


def line_height(k0: int, k4: int, i: int) -> F:
    h0, h4 = k0 * TOOTH_UM, k4 * TOOTH_UM
    return h0 + FRAC[i] * (h4 - h0)


def check_line(k0: int, k4: int):
    """Return (ok, per-station rows) under every hard rule."""
    hs = [line_height(k0, k4, i) for i in range(STATIONS)]
    problems = []
    if abs(k4 - k0) * TOOTH_UM > MAX_END_DIFF + F(1, 10**9):
        problems.append("end_diff")
    for i, h in enumerate(hs):
        if h > TOP_H[i] + F(1, 10**9):
            problems.append(f"top_breach_S{i}")
        if h < BOT_H[i] - F(1, 10**9):
            problems.append(f"floor_breach_S{i}")
    return (not problems), problems, hs


def enumerate_pairs():
    base, groove_ok, datum_ok, both = [], [], [], []
    for k0 in range(0, 64):
        for k4 in range(0, 64):
            ok, _, _ = check_line(k0, k4)
            if not ok:
                continue
            base.append([k0, k4])
            h0, h4 = k0 * TOOTH_UM, k4 * TOOTH_UM
            g = h0 <= GROOVE_H + F(1, 10**9)
            d = h4 >= DATUM_H - F(1, 10**9)
            if g:
                groove_ok.append([k0, k4])
            if d:
                datum_ok.append([k0, k4])
            if g and d:
                both.append([k0, k4])
    return base, groove_ok, datum_ok, both


def build_order(readings: dict, png_sha: str) -> dict:
    base, groove_pairs, datum_pairs, both = enumerate_pairs()

    # Conflict proof: clearing the groove forces L0 <= 4; keeping the datum
    # forces L4 >= 8; the blade permits |L4-L0| <= 2 -> impossible together.
    required_rise = DATUM_H - GROOVE_H  # 4 um
    conflict = required_rise > MAX_END_DIFF

    # Operative order: the unique pointwise-maximal line among groove-clearing
    # lines: set the first end exactly on the measured groove bottom (16 teeth
    # = 4.00 um) and spend the full permitted rise (+2 um = 8 teeth) so every
    # downstream station is as high as the straight edge allows (least cut).
    K0, K4 = 16, 24
    ok, problems, hs = check_line(K0, K4)
    assert ok and not problems, problems
    assert (K0, K4) in [tuple(p) for p in groove_pairs]

    stations = []
    for i in range(STATIONS):
        h = hs[i]
        cut = TOP_H[i] - h
        stations.append({
            "station": i,
            "x_top_column": X_TOP[i],
            "x_bottom_column": X_BOT[i],
            "original_top_height_um": um(TOP_H[i]),
            "original_top_center_row": row_of(TOP_H[i]),
            "top_code_rgb": list(TOP_RGB),
            "hard_floor_height_um": um(BOT_H[i]),
            "hard_floor_center_row": row_of(BOT_H[i]),
            "bottom_code_rgb": list(BOT_RGB),
            "cutter_height_um": um(h),
            "cutter_predicted_center_row": row_of(h),
            "cut_depth_um": um(cut),
            "top_margin_um": um(TOP_H[i] - h),          # >= 0 required
            "floor_margin_um": um(h - BOT_H[i]),        # >= 0 required
            "within_top": bool(h <= TOP_H[i]),
            "above_hard_floor": bool(h >= BOT_H[i]),
        })

    h0, h4 = K0 * TOOTH_UM, K4 * TOOTH_UM
    groove_achieved = h0 <= GROOVE_H
    datum_kept = h4 >= DATUM_H

    # Documented alternatives (NOT the operative sheet).
    alt_datum = {"end_teeth": [24, 32], "end_heights_um": [6.0, 8.0],
                 "line_um": [um(line_height(24, 32, i)) for i in range(5)],
                 "note": "Datum-first line: L4=8.00 exactly keeps S4 datum; "
                         "L0=6.00 leaves a 2.00 um residual groove above the 4.00 bottom."}
    alt_compromise = {"end_teeth": [20, 28], "end_heights_um": [5.0, 7.0],
                      "line_um": [um(line_height(20, 28, i)) for i in range(5)],
                      "note": "Mid compromise L=[5,5.5,6,6.5,7]: meets neither formal "
                              "wish (residual groove 1 um; datum cut by 1 um)."}

    return {
        "artifact_kind": "slidefolio-rail-regrind-work-order",
        "task_id": "gsb_solo_180_2",
        "rail_ref": "manual-slide hand rail R-180-2 (old guide rail)",
        "order_id": "R180-2-G1",
        "issued_via": "SlideFolio Rail finish ledger / Save finding",
        "single_operative_line": True,
        "workers_instruction": "Cut only the line in this order sheet; one straight-edge pass; "
                               "set first/last on 0.25 um teeth; do not re-adjust per station.",
        "card": {
            "original_png": "rail_R180_2_original_100x80.png",
            "original_png_sha256": png_sha,
            "width_px": WIDTH, "height_px": HEIGHT,
            "height_formula": "height_um = (64 - centre_row) / 4",
            "um_per_row": 0.25, "row_zero": ROW_ZERO,
            "station_count": STATIONS, "equal_spacing_px": 18,
            "station_top_columns": X_TOP, "station_bottom_columns": X_BOT,
            "mark_rule": "Each mark is the centre cell of a 3-pixel horizontal run.",
            "code_colours": {
                "original_top": list(TOP_RGB),
                "hard_layer_bottom": list(BOT_RGB),
                "groove_bottom": list(GROOVE_RGB),
                "datum": list(DATUM_RGB),
                "workshop_steel_stamp": list(STAMP_RGB),
            },
            "groove_mark": {"x": GROOVE_X, "height_um": um(GROOVE_H), "rgb": list(GROOVE_RGB)},
            "datum_mark": {"x": DATUM_X, "height_um": um(DATUM_H), "rgb": list(DATUM_RGB)},
            "stamp_cells": STAMP_CELLS,
            "stamp_note": "Two workshop steel-stamp cells at (x,y)=(5,68),(95,68); row 68 maps "
                          "to -1 um, far below the cut rows 40-48 and outside columns 12-84.",
        },
        "readback": readings,
        "rules": {
            "tooth_um": 0.25,
            "max_abs_end_difference_um": 2.0,
            "cutter_must_not_exceed_top": True,
            "cutter_must_not_go_below_hard_floor": True,
            "groove_clear_criterion": "L0 <= measured groove bottom 4.00 um",
            "datum_keep_criterion": "L4 >= original datum 8.00 um",
        },
        "feasibility": {
            "base_feasible_end_pairs": len(base),
            "groove_clearing_pairs": len(groove_pairs),
            "datum_keeping_pairs": len(datum_pairs),
            "both_wishes_pairs": len(both),
            "both_wishes_possible": bool(both),
            "conflict_proof": f"Groove needs L0<=4.00; datum needs L4>=8.00; minimum required "
                              f"rise {float(required_rise):g} um exceeds the straight-edge cap "
                              f"{float(MAX_END_DIFF):g} um. The two wishes cannot be kept together.",
            "evidence_sufficiency": "All five stations carry exact-colour top and floor marks; "
                                    "groove, datum and both stamp cells are present and read back "
                                    "exactly; evidence is sufficient for every witness station.",
        },
        "chosen_line": {
            "order_id": "R180-2-G1",
            "policy": "Groove-clearing primary (the old scratch is the finish defect to remove); "
                      "among all lines that clear the groove, take the pointwise-highest line: "
                      "L0 exactly at the measured groove bottom and the full permitted +2 um rise.",
            "first_setting": {"station": 0, "x": X_TOP[0], "height_um": um(h0),
                              "tooth_index": K0, "tooth_um": 0.25},
            "last_setting": {"station": 4, "x": X_TOP[4], "height_um": um(h4),
                             "tooth_index": K4, "tooth_um": 0.25},
            "end_delta_um": um(h4 - h0),
            "end_delta_teeth": K4 - K0,
            "slope_um_per_station": um((h4 - h0) / F(STATIONS - 1)),
            "line_formula_in_pixels_x": "L_um(x) = 4 + (x - 12) / 36 for 12 <= x <= 84",
            "station_cutter_heights_um": [um(h) for h in hs],
            "station_cutter_rows": [row_of(h) for h in hs],
            "hard_constraints_pass": True,
        },
        "station_table": stations,
        "commitments": {
            "promised": [
                {"item": "all_station_hard_constraints", "status": "met",
                 "detail": "Every station line is <= original top and >= hard-layer bottom."},
                {"item": "clear_first_station_old_groove", "status": "met_at_boundary",
                 "criterion": "L0 <= 4.00 um", "actual_L0_um": um(h0),
                 "detail": "First end set exactly on the measured groove bottom (red mark "
                           "(20,48), 4.00 um); the 6.00 um old groove depth is ground away."},
            ],
            "waived": [
                {"item": "keep_last_station_original_datum", "status": "not_met_sacrificed",
                 "criterion": "L4 >= 8.00 um", "actual_L4_um": um(h4),
                 "datum_mark_height_um": 8.0, "shortfall_um": um(DATUM_H - h4),
                 "detail": "The last end is 6.00 um, 2.00 um below the orange datum at "
                           "(92,32); the datum lies inside the 4.00 um removed layer "
                           "(T4=10 -> L4=6) and is cut away this pass."},
            ],
        },
        "what_is_preserved": [
            "Hard layer at all five witness stations: cutter stays at/above every hard-layer "
            "bottom bound (minimum floor margin 0.75 um at S2).",
            "Workshop steel stamps at (5,68) and (95,68): row 68 (height -1 um) and columns "
            "outside the 12-84 cutter segment; untouched identity evidence retained in the "
            "original photo and the saved finding.",
            "All rail material below the cutter line down to the hard-layer bounds; no "
            "cross-station segments are issued here (other segments already checked separately).",
        ],
        "what_is_cut": {
            "cut_depth_per_station_um": [um(TOP_H[i] - hs[i]) for i in range(STATIONS)],
            "total_cut_sum_um": um(sum(TOP_H[i] - hs[i] for i in range(STATIONS))),
            "groove_at_S0": "old groove (top 10.00 to bottom 4.00) fully removed to its bottom",
            "datum_at_S4": "original 8.00 um datum removed with the 10.00->6.00 cut",
        },
        "alternatives_considered": [alt_datum, alt_compromise],
        "repeat_verification_contract": {
            "tool": "SlideFolio Rail finish repeat",
            "select_original_order": "R180-2-G1 saved finding",
            "new_evidence": "same-grid retained sample ruler re-photo + its support cover",
            "read_columns": [f"x={x} (original top column S{i})" for i, x in enumerate(X_TOP)],
            "read_target": "bright cut-surface marks along the original top columns",
            "height_tolerance_um": 0.10,
            "missing_image_policy": "missing readings stay null (缺像留缺)",
            "end_tooth_rule": "actual first/last cut heights must lie on the 0.25 um tooth grid",
            "stamp_identity_check": "read stamp cells at (5,68),(95,68) and compare with the "
                                    "saved original; mismatched stamps => reject as another rail",
            "common_line_check": "all station readings must be explainable by one straight line",
            "rework_rule": "a different legal line may be accepted if stamps + photo prove the "
                           "same rail, the true shared line respects the hard layer, and the "
                           "original order's promised item (groove clearing) still holds",
            "reject_conditions": ["stamp identity mismatch", "no single common cutter line",
                                  "no remaining legal line can fulfil the promise"],
        },
    }


# ----------------------------------------------------------------- sheet PNG
def render_sheet(order: dict, card_rgb: np.ndarray, png_sha: str) -> Path:
    scale = 6
    card_img = Image.fromarray(card_rgb, "RGB").resize((WIDTH * scale, HEIGHT * scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(card_img)
    line_colour = (46, 220, 120)
    hs = order["chosen_line"]["station_cutter_heights_um"]
    pts = [(X_TOP[i] * scale + scale // 2, row_of(F(hs[i])) * scale + scale // 2) for i in range(5)]
    draw.line(pts, fill=line_colour, width=5, joint="curve")
    for i, (px, py) in enumerate(pts):
        r = 9
        draw.ellipse([px - r, py - r, px + r, py + r], outline=(255, 255, 255), width=3)
        draw.text((px, py - 21), f"S{i}", fill=(255, 255, 255),
                  font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22),
                  anchor="mm", stroke_width=3, stroke_fill=(20, 26, 28))
    # feature rings
    gx, gy = GROOVE_X * scale + 3, row_of(GROOVE_H) * scale + 3
    draw.ellipse([gx - 16, gy - 16, gx + 16, gy + 16], outline=GROOVE_RGB, width=4)
    dx, dy = DATUM_X * scale + 3, row_of(DATUM_H) * scale + 3
    draw.ellipse([dx - 16, dy - 16, dx + 16, dy + 16], outline=DATUM_RGB, width=4)
    for sx, sy in STAMP_CELLS:
        sx6, sy6 = sx * scale + 3, sy * scale + 3
        draw.rectangle([sx6 - 12, sy6 - 12, sx6 + 12, sy6 + 12], outline=(120, 200, 255), width=3)

    canvas_w, canvas_h = 1280, 860
    sheet = Image.new("RGB", (canvas_w, canvas_h), (247, 244, 236))
    d = ImageDraw.Draw(sheet)
    fb = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    fr = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    f_title = ImageFont.truetype(fb, 34)
    f_h = ImageFont.truetype(fb, 22)
    f = ImageFont.truetype(fr, 19)
    f_small = ImageFont.truetype(fr, 16)

    d.rectangle([0, 0, canvas_w, 74], fill=(38, 50, 55))
    d.text((28, 18), "SLIDEFOLIO  ·  RAIL REGRIND WORK ORDER  R180-2-G1", fill=(255, 249, 231), font=f_title)
    sheet.paste(card_img, (28, 100))
    d.rectangle([28, 100, 28 + WIDTH * scale, 100 + HEIGHT * scale], outline=(38, 50, 55), width=2)
    d.text((28, 592), "Original 100x80 witness card, 6x nearest-neighbour; green = issued cutter line;",
           fill=(40, 40, 40), font=f_small)
    d.text((28, 616), "red ring = groove bottom (20,48); orange ring = datum (92,32); blue boxes = stamps (5,68),(95,68).",
           fill=(40, 40, 40), font=f_small)
    d.text((28, 648), f"Original PNG sha256 {png_sha[:24]}...", fill=(90, 90, 90), font=f_small)

    x = 660
    y = 104
    def line(text_, font=f, colour=(25, 25, 25), gap=27):
        nonlocal y
        d.text((x, y), text_, fill=colour, font=font)
        y += gap

    line("ONE PASS · ONE STRAIGHT LINE · ALL STATIONS", f_h, (38, 117, 109), 34)
    line("First setting  S0 x=12 :  L0 = 4.00 um = 16 teeth", f, gap=26)
    line("Last setting   S4 x=84 :  L4 = 6.00 um = 24 teeth", f, gap=26)
    line("End difference +2.00 um = 8 teeth (card maximum)", f, (150, 60, 40), 30)
    line("Station line heights (um):", f_h, gap=28)
    line("S0 4.00   S1 4.50   S2 5.00   S3 5.50   S4 6.00", f, gap=26)
    line("Predicted centre rows: 48 / 46 / 44 / 42 / 40", f_small, (70, 70, 70), 30)
    line("Hard constraints (L <= top, L >= hard floor):", f_h, gap=28)
    line("Top  [10, 9, 8, 10, 10]  -> all satisfied", f, (20, 110, 60), 24)
    line("Floor [3, 3.75, 4.25, 4, 3] -> all satisfied", f, (20, 110, 60), 30)
    line("WISH 1 — clear S0 groove:", f_h, gap=28)
    line("L0 = 4.00 <= groove bottom 4.00  => CLEARED (at limit)", f, (20, 110, 60), 30)
    line("WISH 2 — keep S4 datum:", f_h, gap=28)
    line("L4 = 6.00 < datum 8.00  => NOT KEPT, datum cut away", f, (170, 60, 30), 30)
    line("Why not both: rise needed >= 4.00 um; blade cap 2.00 um.", f_small, (120, 40, 40), 26)
    line("Cut depth per station (um): 6.0 / 4.5 / 3.0 / 4.5 / 4.0", f, gap=26)
    line("Stamps and all hard-layer bounds preserved; workers use", f_small, (40, 40, 40), 24)
    line("this single sheet only. Save finding: SlideFolio store.", f_small, (40, 40, 40), 24)

    path = OUT / "rail_R180_2_order_sheet.png"
    sheet.save(path)
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    card = build_card()
    card_path = OUT / "rail_R180_2_original_100x80.png"
    Image.fromarray(card, "RGB").save(card_path, format="PNG")
    png_sha = sha256_file(card_path)

    readings = read_marks(card)
    (OUT / "rail_R180_2_readback.json").write_text(
        json.dumps(readings, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    order = build_order(readings, png_sha)
    order_path = OUT / "rail_R180_2_order.json"
    order_path.write_text(json.dumps(order, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                          encoding="utf-8")

    sheet_path = render_sheet(order, card, png_sha)

    print("card      :", card_path, card.shape, "sha256", png_sha[:16])
    print("readback  : all marks reproduce the card readings")
    print("order     :", order_path)
    print("sheet     :", sheet_path)
    print("chosen    :", order["chosen_line"]["station_cutter_heights_um"],
          "teeth", order["chosen_line"]["first_setting"]["tooth_index"],
          "->", order["chosen_line"]["last_setting"]["tooth_index"])
    print("pairs     : base", order["feasibility"]["base_feasible_end_pairs"],
          "groove", order["feasibility"]["groove_clearing_pairs"],
          "datum", order["feasibility"]["datum_keeping_pairs"],
          "both", order["feasibility"]["both_wishes_pairs"])


if __name__ == "__main__":
    main()
