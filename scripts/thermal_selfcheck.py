#!/usr/bin/env python3
"""Direct backend self-check for the GSB-180-19 thermal compensation workflow.

Runs with the project environment:  python3 scripts/thermal_selfcheck.py
It builds the procedural original set, runs the ledger + repeat handlers with
the canonical click centres, and exercises pending / retreat / both-signable
branches.  No server or network needed.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/workspace")

import numpy as np
from PIL import Image, ImageDraw

from slidefolio import thermal as T
from slidefolio import thermal_fixture as F
from slidefolio.frame import Frame


def check(name, condition, detail=""):
    print(("PASS" if condition else "FAIL"), "-", name, detail)
    if not condition:
        raise SystemExit(f"self-check failed: {name} {detail}")


def main():
    frames = F.thermal_frames()
    ledger_frames = frames[:3]
    paper = frames[3]
    clicks = F.canonical_ledger_clicks()
    click_payload = [{"station": c["station"], "role": c["role"], "x": c["x"], "y": c["y"]}
                     for c in clicks]

    params = {
        "column_scale_mm": 0.1,
        "common_line_tolerance_mm": 0.1,
        "end_error_limit_mm": 0.2,
        "stop_extension_limit_mm": 3.6,
        "colour_tolerance": 42.0,
        "c": F.SEAT_C_MM, "q": F.SEAT_Q_MM,
        "thermal_clicks": click_payload,
    }
    report, arrays = T.thermal_ledger(ledger_frames, params)
    print("\n=== LEDGER ===")
    print("decision:", report["decision"]["state"], "| usable:", report["decision"]["usable"])
    print("reason:", report["decision"]["reason"])
    for s in report["stations"]:
        print(f" u={s['u']} {s['temperature_c']}C "
              f"zero=({s['zero_mark']['center_x']},{s['zero_mark']['center_y']}) "
              f"rgb={s['zero_mark']['matched_rgb']} n={s['zero_mark']['pixel_count']} "
              f"off=({s['offset_mark']['center_x']},{s['offset_mark']['center_y']}) "
              f"rgb={s['offset_mark']['matched_rgb']} n={s['offset_mark']['pixel_count']} "
              f"dcol={s.get('delta_columns')} mm={s.get('thermal_offset_mm')} "
              f"status={s['zero_mark']['status']}/{s['offset_mark']['status']}")
    line = report["common_line"]
    print("line:", line["a"], line["b"], "resid", line["residuals_mm"],
          "max", line["max_abs_residual_mm"])
    adopted = report["seat_design"]["adopted"]
    print("adopted:", {k: adopted[k] for k in ("c_mm", "q_mm", "cold_error_mm", "hot_error_mm",
                                              "cold_signed", "hot_signed", "mid_extension_mm",
                                              "stop_constraint_ok", "pareto_optimal_on_scan")})
    print("proposal:", report["seat_design"]["proposal"]["adopted_proposal"])
    check("ledger adopted", report["decision"]["state"] == "adopted")
    check("line a=3 b=1", abs(line["a"] - 3.0) < 1e-6 and abs(line["b"] - 1.0) < 1e-6, str(line))
    check("zero residual", line["max_abs_residual_mm"] < 1e-6)
    check("all 6 marks found", report["statistics"]["marks_located"] == 6,
          str(report["statistics"]))
    check("cold signed exact", adopted["cold_signed"] and adopted["cold_abs_error_mm"] == 0.0)
    check("hot not signed 0.8", (not adopted["hot_signed"]) and
          abs(adopted["hot_abs_error_mm"] - 0.8) < 1e-6, str(adopted))
    check("mid stop 3.6 ok", adopted["mid_extension_mm"] == 3.6 and adopted["stop_constraint_ok"])
    check("arrays shaped", arrays["main"].shape == ledger_frames[0].shape and
          {"main", "support", "selection", "zero_marks", "offset_marks"} <= arrays.keys())
    guide = report["guidance"]
    check("guidance kind", guide["kind"] == T.GUIDE_KIND)

    print("\n=== REPEAT (rail-repeat bridge handler) ===")
    paper_clicks = [{"u": c["u"], "x": c["x"], "y": c["y"]} for c in F.canonical_paper_extension_clicks()]
    rparams = {"extension_clicks": paper_clicks, "colour_tolerance": 42.0}
    rreport, rarrays = T.thermal_repeat(paper, rparams, guide=guide)
    print("decision:", rreport["decision"]["state"], "| usable:", rreport["decision"]["usable"])
    print("reason:", rreport["decision"]["reason"])
    for row in rreport["witness_rows"]:
        z, e = row["zero_mark"], row["extension_mark"]
        print(f" u={row['u']} row={row['original_row']} zero=({z['center_x']},{z['center_y']}) "
              f"ext=({e['center_x']},{e['center_y']}) rgb={e['matched_rgb']} "
              f"meas={row.get('measured_extension_mm')} card={row.get('card_seat_extension_mm')} "
              f"res={row.get('seat_residual_mm')}")
    for b in rreport["body_identity"]:
        print(" body:", b["anchor_xy"], b["declared_rgb"], "->",
              b["mark"].get("center_x"), b["mark"].get("center_y"),
              b["mark"].get("matched_rgb"), "dist", b["anchor_distance_px"],
              "match", b["matches_body_anchor"], b["mark"]["status"])
    for c in rreport["checks"]:
        print(" check:", c["check"], c["passed"], c.get("detail", ""))
    check("repeat confirmed", rreport["decision"]["state"] == "evidence_confirmed",
          rreport["decision"].get("reason", ""))
    check("all repeat checks pass", rreport["statistics"]["all_checks_passed"] is True)
    check("paper fit c=3 q=0.6",
          abs(rreport["paper_fit"]["c_mm"] - 3.0) < 1e-6 and
          abs(rreport["paper_fit"]["q_mm"] - 0.6) < 1e-6, str(rreport["paper_fit"]))
    check("mid measured 3.6", rreport["statistics"]["mid_extension_measured_mm"] == 3.6)
    check("body identity", rreport["statistics"]["body_identity_ok"] is True)
    check("cold recheck passes", any(
        c["check"] == "signed_cold_end_still_within_error" and c["passed"]
        for c in rreport["checks"]))
    check("repeat arrays", {"main", "support", "selection", "zero_marks",
                            "extension_marks", "body_marks"} <= rarrays.keys())

    # --- Branch: both ends signable when the bench line is inside seat reach.
    both = T.propose_seat(1.2, 0.8)
    print("\n=== BOTH-SIGNABLE PROPOSAL a=1.2 b=0.8 ===")
    print(both["adopted_proposal"])
    check("both ends feasible mirror", both["adopted_proposal"]["signed_ends"] == 2,
          str(both["adopted_proposal"]))

    # --- Branch: no common line (three values that no boxed line explains).
    weird = T.fit_constrained_line([0, 1, 2], [1.0, 3.2, 1.0], 4, 4)
    print("\n=== NO-COMMON-LINE FIT ===", weird["a"], weird["b"], weird["residuals_mm"],
          weird["max_abs_residual_mm"])
    check("weird line residual large", weird["max_abs_residual_mm"] > 0.5)

    # --- Branch: pending when a mark colour is absent.
    bad_params = dict(params)
    bad_params["thermal_clicks"] = [
        {"station": 0, "role": "zero", "x": 40, "y": 58},
        {"station": 0, "role": "offset", "x": 70, "y": 58},
        {"station": 1, "role": "zero", "x": 40, "y": 58},
        {"station": 1, "role": "offset", "x": 80, "y": 58},
        {"station": 2, "role": "zero", "x": 40, "y": 58},
        {"station": 2, "role": "offset", "x": 90, "y": 58},
    ]
    # Replace the u=2 offset target by an impossible colour via explicit stations.
    bad_params.pop("thermal_clicks")
    bad_params["stations"] = [
        {"u": 0, "zero": {"rgb": F.ZERO_RGB, "row": 58, "x_hint": 40},
         "offset": {"rgb": F.EXTENSION_RGB[0], "row": 58, "x_hint": 70}},
        {"u": 1, "zero": {"rgb": F.ZERO_RGB, "row": 58, "x_hint": 40},
         "offset": {"rgb": F.EXTENSION_RGB[1], "row": 58, "x_hint": 80}},
        {"u": 2, "zero": {"rgb": F.ZERO_RGB, "row": 58, "x_hint": 40},
         "offset": {"rgb": (1, 2, 3), "row": 58, "x_hint": 90}},
    ]
    pending_report, _ = T.thermal_ledger(ledger_frames, bad_params)
    print("\n=== PENDING BRANCH ===", pending_report["decision"]["state"],
          pending_report["decision"]["pending"])
    check("pending state", pending_report["decision"]["state"] == "pending_supplement")
    check("pending unusable", pending_report["decision"]["usable"] is False)

    # --- Branch: repeat evidence contradiction (mid mark pushed past stop).
    bad_paper = F.paper_image()
    # Repaint the 40 C extension one column too far (col 67 -> 3.7 mm > 3.6).
    from PIL import ImageDraw
    pic = Image.fromarray(bad_paper.rgb)
    draw = ImageDraw.Draw(pic)
    # Erase original green disk at (66,33) with paper background, paint at 67.
    draw.ellipse((66 - 4, 33 - 4, 66 + 3, 33 + 3), fill=(238, 232, 216))
    draw.ellipse((67 - 4, 33 - 4, 67 + 3, 33 + 3), fill=F.EXTENSION_RGB[1])
    bad_paper = Frame(np.asarray(pic), bad_paper.valid, bad_paper.metadata)
    bad_repeat, _ = T.thermal_repeat(bad_paper, {}, guide=guide)
    print("\n=== CONTRADICTION BRANCH ===", bad_repeat["decision"]["state"],
          bad_repeat["decision"].get("failed_checks"))
    check("contradiction rejected", bad_repeat["decision"]["state"] == "rejected_evidence",
          bad_repeat["decision"].get("reason", ""))
    check("mid stop check failed",
          any(c["check"] == "mid_temperature_stop_travel" and not c["passed"]
              for c in bad_repeat["checks"]))

    # --- Branch: occluded mark via support mask hole.
    occluded = F.paper_image()
    occluded_valid = occluded.valid.copy()
    occluded_valid[12:21, 26:35] = False  # punch through the 20 C zero mark
    occluded = Frame(occluded.rgb, occluded_valid, occluded.metadata)
    occ_repeat, _ = T.thermal_repeat(occluded, {}, guide=guide)
    print("\n=== OCCLUDED BRANCH ===", occ_repeat["decision"]["state"],
          occ_repeat["decision"].get("pending"))
    check("occluded pending", occ_repeat["decision"]["state"] == "pending_supplement")

    print("\nALL SELF-CHECKS PASSED")


PAPER_MID_X = 66

if __name__ == "__main__":
    main()
