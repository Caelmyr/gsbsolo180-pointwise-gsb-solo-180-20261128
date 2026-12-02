"""Thermal compensation seat workflow on the original detector grid.

The bench keeps three independent witness rows at 20/40/60 C (u = 0/1/2).
A horizontal ruler is graduated at 0.1 mm per original column, so the true
thermal offset of one row is ``(offset_column - zero_column) * 0.1`` mm.
The same bench follows the work-card line ``offset = a + b * u`` with
``a, b in [0, 4]``; the single compensation seat delivers
``c + q * u`` with ``c, q in [0, 3]`` and ``c + q <= 3.6`` at the 40 C stop.

Everything here reads the original RGB raster and returns plain JSON-ready
reports plus image-sized evidence planes; the store persists them exactly like
the other Rail finish findings.
"""

from datetime import datetime, timezone

import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame
from .values import InputError, rounded, sequence, value_range

COLUMN_SCALE_MM = 0.1
TEMPERATURES = (20, 40, 60)
U_VALUES = (0, 1, 2)
A_B_LIMIT_MM = 4.0
C_Q_LIMIT_MM = 3.0
STOP_U = 1
STOP_EXTENSION_LIMIT_MM = 3.6
END_SIGN_OFF_LIMIT_MM = 0.2
DEFAULT_COLOUR_TOLERANCE = 42.0
DEFAULT_LINE_TOLERANCE_MM = 0.1
DEFAULT_SEAT_MATCH_TOLERANCE_MM = 0.12
DEFAULT_STOP_TOLERANCE_MM = 0.05
MARK_MIN_PIXELS = 5

# Work-card paper specification for the independent same-grid print.
PAPER_SPEC = {
    "zero_column": 30,
    "rows": {0: 16, 1: 33, 2: 50},
    "zero_rgb": [185, 160, 58],
    "extension_rgb": {
        0: [62, 117, 184],   # 20 C - blue
        1: [77, 154, 81],    # 40 C - green
        2: [184, 82, 47],    # 60 C - rust
    },
    "body_marks": [
        {"x": 12, "y": 62, "rgb": [161, 70, 87]},
        {"x": 132, "y": 62, "rgb": [53, 129, 174]},
    ],
    "body_anchor_tolerance_px": 3.0,
}

GUIDE_KIND = "thermal-ledger-v1"


# ---------------------------------------------------------------------------
# Original-pixel colour mark localisation
# ---------------------------------------------------------------------------

def _rgb_target(spec, frame, click):
    target = spec.get("rgb") if isinstance(spec, dict) else None
    if target is None and click is not None:
        cx, cy = int(round(click[0])), int(round(click[1]))
        height, width = frame.shape
        if 0 <= cx < width and 0 <= cy < height and frame.valid[cy, cx]:
            window = frame.rgb[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2]
            target = np.median(window.reshape(-1, 3), axis=0).tolist()
    if target is None:
        return None
    values = sequence(target, "Mark RGB", 3, 3)
    return [int(v) for v in values]


def _components(mask, min_pixels):
    labelled, count = label(mask)
    found = []
    for index in range(1, count + 1):
        rows, cols = np.where(labelled == index)
        size = int(len(cols))
        if size < min_pixels:
            continue
        found.append({
            "pixels": size,
            "center_x": float(cols.mean()),
            "center_y": float(rows.mean()),
            "min_x": int(cols.min()), "max_x": int(cols.max()),
            "min_y": int(rows.min()), "max_y": int(rows.max()),
            "cols": cols, "rows": rows,
        })
    return found


def locate_mark(frame, target_rgb, *, click=None, row=None, row_band=7,
                x_hint=None, tolerance=DEFAULT_COLOUR_TOLERANCE,
                min_pixels=MARK_MIN_PIXELS, click_radius=22):
    """Locate one coloured original mark and return its sub-pixel centre.

    A click seeds the search around the clicked detector pixel (the target
    colour is read from that pixel when no RGB is declared).  Without a click
    the search is constrained to a row band / column hint from the work card.
    Missing, clipped (out of frame) and support-covered marks are reported with
    an explicit status instead of being guessed.
    """
    height, width = frame.shape
    if target_rgb is None:
        return {"status": "missing", "found": False, "reason": "No target colour or click seed."}
    target = np.asarray(target_rgb, dtype=float)
    distance = np.sqrt(((frame.rgb.astype(float) - target) ** 2).sum(axis=-1))
    matched = frame.valid & (distance <= float(tolerance))

    click_xy = None
    if click is not None:
        click_xy = (float(click[0]), float(click[1]))
        cx, cy = int(round(click_xy[0])), int(round(click_xy[1]))
        if not (0 <= cx < width and 0 <= cy < height):
            return {"status": "out_of_frame", "found": False,
                    "reason": "The clicked centre lies outside the original raster.",
                    "click": [click_xy[0], click_xy[1]]}

    candidates = _components(matched, min_pixels)
    chosen = None
    if candidates and click_xy is not None:
        cx, cy = click_xy
        windowed = [comp for comp in candidates
                    if abs(comp["center_x"] - cx) <= click_radius
                    and abs(comp["center_y"] - cy) <= click_radius]
        if windowed:
            chosen = min(windowed, key=lambda comp:
                         (comp["center_x"] - cx) ** 2 + (comp["center_y"] - cy) ** 2)
    if chosen is None and click_xy is None and row is not None:
        # A work-card row hint is authoritative: same-colour marks on other
        # rows must not be substituted when this row's mark is absent/covered.
        row = float(row)
        banded = [comp for comp in candidates
                  if abs(comp["center_y"] - row) <= row_band]
        if banded:
            def score(comp):
                return (abs(comp["center_y"] - row) * 4.0
                        + (abs(comp["center_x"] - x_hint) if x_hint is not None else 0.0))
            chosen = min(banded, key=score)
    if chosen is None and click_xy is None and row is None and x_hint is not None:
        chosen = min(candidates, key=lambda comp: abs(comp["center_x"] - float(x_hint)))
    if chosen is None and click_xy is None and row is None and candidates:
        chosen = max(candidates, key=lambda comp: comp["pixels"])

    if chosen is None:
        if click_xy is not None:
            reason = f"No matching colour component within {click_radius:g} px of the clicked centre."
        elif row is not None:
            reason = f"No matching colour mark within {row_band:g} px of original row {row:g}."
        else:
            reason = "No original pixels match the declared mark colour."
        return {"status": "missing", "found": False,
                "target_rgb": [int(v) for v in target],
                "row_hint": row, "x_hint": x_hint,
                "click": [rounded(click_xy[0], 2), rounded(click_xy[1], 2)] if click_xy else None,
                "reason": reason}

    cx, cy = chosen["center_x"], chosen["center_y"]
    touches_edge = (chosen["min_x"] <= 0 or chosen["max_x"] >= width - 1
                    or chosen["min_y"] <= 0 or chosen["max_y"] >= height - 1)
    x0, x1 = max(0, chosen["min_x"] - 1), min(width, chosen["max_x"] + 2)
    y0, y1 = max(0, chosen["min_y"] - 1), min(height, chosen["max_y"] + 2)
    support_fraction = float(frame.valid[y0:y1, x0:x1].mean()) if (x1 > x0 and y1 > y0) else 0.0
    local_rgb = frame.rgb[chosen["rows"], chosen["cols"]]
    median_rgb = [int(v) for v in np.median(local_rgb, axis=0)]
    status = "ok"
    reason = ""
    if touches_edge:
        status, reason = "out_of_frame", "The mark component is clipped by the raster edge."
    elif support_fraction < 0.985:
        status, reason = "occluded", "Independent detector support is missing over part of the mark."
    elif click_xy is not None:
        offset = float(np.hypot(cx - click_xy[0], cy - click_xy[1]))
        if offset > 6.0 and chosen["pixels"] < 24:
            status, reason = "occluded", "The visible colour component is displaced from the clicked centre (possible cover)."
    return {
        "status": status, "found": status == "ok", "reason": reason,
        "center_x": rounded(cx, 4), "center_y": rounded(cy, 4),
        "column": rounded(cx, 4), "row": rounded(cy, 4),
        "target_rgb": [int(v) for v in target], "matched_rgb": median_rgb,
        "pixel_count": chosen["pixels"],
        "bbox_xyxy": [chosen["min_x"], chosen["min_y"], chosen["max_x"], chosen["max_y"]],
        "support_fraction": rounded(support_fraction, 4),
        "click": [rounded(click_xy[0], 2), rounded(click_xy[1], 2)] if click_xy else None,
    }


def mark_plane(frame, mark):
    plane = np.zeros(frame.shape, dtype=bool)
    if mark and mark.get("found"):
        x, y = int(round(mark["center_x"])), int(round(mark["center_y"]))
        radius = 5
        yy, xx = np.ogrid[max(0, y - radius):min(frame.shape[0], y + radius + 1),
                           max(0, x - radius):min(frame.shape[1], x + radius + 1)]
        disk = (yy - y) ** 2 + (xx - x) ** 2 <= radius ** 2
        plane[yy, xx] |= disk
    return plane


# ---------------------------------------------------------------------------
# Work-card line and compensation seat mathematics
# ---------------------------------------------------------------------------

def fit_constrained_line(u, y, a_max=A_B_LIMIT_MM, b_max=A_B_LIMIT_MM):
    """Exact box-constrained least squares for y = a + b*u on u in (0,1,2).

    A convex quadratic over a rectangle has its minimum at the unconstrained
    OLS point when feasible, otherwise on one of the four edges or a corner;
    enumerating those candidates is deterministic and needs no random search.
    """
    u = np.asarray(u, dtype=float)
    y = np.asarray(y, dtype=float)
    candidates = []

    def add(a, b):
        if not (np.isfinite(a) and np.isfinite(b)):
            return
        a = float(np.clip(a, 0.0, a_max))
        b = float(np.clip(b, 0.0, b_max))
        resid = y - (a + b * u)
        candidates.append((float(np.sum(resid ** 2)), a, b, resid))

    # Unconstrained OLS (equally spaced u = 0,1,2).
    b_ols = float(np.dot(u - u.mean(), y - y.mean()) / np.dot(u - u.mean(), u - u.mean()))
    a_ols = float(y.mean() - b_ols * u.mean())
    add(a_ols, b_ols)
    # Edges a = 0 and a = A.
    for a_edge in (0.0, a_max):
        b_edge = float(np.dot(u, y - a_edge) / np.dot(u, u))
        add(a_edge, b_edge)
    # Edges b = 0 and b = B.
    for b_edge in (0.0, b_max):
        a_edge = float(np.mean(y - b_edge * u))
        add(a_edge, b_edge)
    # Corners.
    for a_edge in (0.0, a_max):
        for b_edge in (0.0, b_max):
            add(a_edge, b_edge)

    sse, a, b, resid = min(candidates, key=lambda item: item[0])
    return {
        "a": rounded(a, 6), "b": rounded(b, 6),
        "residuals_mm": [rounded(v, 6) for v in resid],
        "max_abs_residual_mm": rounded(float(np.max(np.abs(resid))), 6),
        "sse": rounded(float(sse), 9),
        "model": "thermal_offset_mm = a + b * u (u=0,1,2 for 20,40,60 C)",
        "bounds_mm": {"a": [0.0, a_max], "b": [0.0, b_max]},
        "fit_method": "box-constrained least squares via OLS/edge/corner candidates",
    }


def seat_errors(a, b, c, q):
    cold_target = float(a)                       # T(0) = a
    hot_target = float(a + 2.0 * b)              # T(2) = a + 2b
    cold_comp = float(c)                         # E(0) = c
    hot_comp = float(c + 2.0 * q)                # E(2) = c + 2q
    mid_comp = float(c + q)                      # E(1) at the 40 C stop
    return {
        "cold_target_mm": rounded(cold_target, 6),
        "hot_target_mm": rounded(hot_target, 6),
        "cold_compensation_mm": rounded(cold_comp, 6),
        "hot_compensation_mm": rounded(hot_comp, 6),
        "mid_extension_mm": rounded(mid_comp, 6),
        "cold_error_mm": rounded(cold_target - cold_comp, 6),
        "hot_error_mm": rounded(hot_target - hot_comp, 6),
        "cold_abs_error_mm": rounded(abs(cold_target - cold_comp), 6),
        "hot_abs_error_mm": rounded(abs(hot_target - hot_comp), 6),
        "extensions_mm": [rounded(c, 6), rounded(c + q, 6), rounded(c + 2 * q, 6)],
    }


def seat_feasible(c, q, *, c_max=C_Q_LIMIT_MM, q_max=C_Q_LIMIT_MM,
                  stop_limit=STOP_EXTENSION_LIMIT_MM):
    return (0.0 <= c <= c_max + 1e-9 and 0.0 <= q <= q_max + 1e-9
            and c + q <= stop_limit + 1e-9)


def evaluate_seat(a, b, c, q, *, end_limit=END_SIGN_OFF_LIMIT_MM,
                  c_max=C_Q_LIMIT_MM, q_max=C_Q_LIMIT_MM,
                  stop_limit=STOP_EXTENSION_LIMIT_MM):
    c = float(c)
    q = float(q)
    errors = seat_errors(a, b, c, q)
    c_ok = 0.0 <= c <= c_max + 1e-9
    q_ok = 0.0 <= q <= q_max + 1e-9
    stop_ok = c + q <= stop_limit + 1e-9
    cold_signed = errors["cold_abs_error_mm"] <= end_limit + 1e-9
    hot_signed = errors["hot_abs_error_mm"] <= end_limit + 1e-9
    return {
        "c_mm": rounded(c, 6), "q_mm": rounded(q, 6),
        "ranges_mm": {"c": [0.0, c_max], "q": [0.0, q_max]},
        "stop_extension_limit_mm": stop_limit,
        "end_sign_off_limit_mm": end_limit,
        "range_constraints_ok": bool(c_ok and q_ok),
        "stop_constraint_ok": bool(stop_ok),
        "constraints_ok": bool(c_ok and q_ok and stop_ok),
        "cold_signed": bool(cold_signed), "hot_signed": bool(hot_signed),
        "signed_ends": int(cold_signed) + int(hot_signed),
        **errors,
    }


def seat_grid(a, b, *, step=0.01, end_limit=END_SIGN_OFF_LIMIT_MM,
              c_max=C_Q_LIMIT_MM, q_max=C_Q_LIMIT_MM,
              stop_limit=STOP_EXTENSION_LIMIT_MM):
    """Dense deterministic scan of the continuous (c,q) adjustment domain."""
    c_grid = np.arange(0.0, c_max + step * 0.5, step)
    q_grid = np.arange(0.0, q_max + step * 0.5, step)
    cc, qq = np.meshgrid(c_grid, q_grid, indexing="ij")
    feasible = cc + qq <= stop_limit + 1e-9
    e0 = np.abs(a - cc)
    e2 = np.abs(a + 2.0 * b - cc - 2.0 * qq)
    return cc[feasible], qq[feasible], e0[feasible], e2[feasible]


def pareto_sweep(c_values, q_values, e0, e2):
    """Pareto-minimal points of (cold error, hot error) via a sorted sweep."""
    order = np.argsort(e0, kind="mergesort")
    front = []
    best_e2 = np.inf
    for idx in order:
        if e2[idx] < best_e2 - 1e-9:
            best_e2 = float(e2[idx])
            front.append({
                "cold_abs_error_mm": rounded(float(e0[idx]), 4),
                "hot_abs_error_mm": rounded(float(e2[idx]), 4),
                "c_mm": rounded(float(c_values[idx]), 3),
                "q_mm": rounded(float(q_values[idx]), 3),
                "cold_signed": bool(e0[idx] <= END_SIGN_OFF_LIMIT_MM + 1e-9),
                "hot_signed": bool(e2[idx] <= END_SIGN_OFF_LIMIT_MM + 1e-9),
            })
    return front


def propose_seat(a, b, *, end_limit=END_SIGN_OFF_LIMIT_MM,
                 c_max=C_Q_LIMIT_MM, q_max=C_Q_LIMIT_MM,
                 stop_limit=STOP_EXTENSION_LIMIT_MM):
    """Choose one adoptable (c,q) with the work-card selection rule.

    1. Keep only pairs inside c,q in [0,3] and c+q <= 3.6.
    2. Maximise the number of ends that meet the 0.2 mm sign-off error.
    3. Among ties, follow the Pareto rule: prefer a pair whose endpoint errors
       are jointly minimal (smallest total absolute error), then the balanced
       minimax point; ties resolve toward the cold-setting knob c (the cold
       end is the u=0 reference).  The full Pareto frontier is returned so a
       human engineer can override the suggestion, as in this work order.
    """
    c_vals, q_vals, e0, e2 = seat_grid(a, b, end_limit=end_limit, c_max=c_max,
                                      q_max=q_max, stop_limit=stop_limit)
    frontier = pareto_sweep(c_vals, q_vals, e0, e2)

    records = []
    for cv, qv, e0v, e2v in zip(c_vals, q_vals, e0, e2, strict=True):
        cold_signed = e0v <= end_limit + 1e-9
        hot_signed = e2v <= end_limit + 1e-9
        records.append({
            "c": float(cv), "q": float(qv),
            "e0": float(e0v), "e2": float(e2v),
            "signed": int(cold_signed) + int(hot_signed),
        })
    # Exact mirror of the bench line is the ideal seat when its own bounds fit.
    mirror = evaluate_seat(a, b, a, b, end_limit=end_limit, c_max=c_max, q_max=q_max,
                           stop_limit=stop_limit)
    if mirror["constraints_ok"]:
        records.append({"c": float(a), "q": float(b),
                        "e0": mirror["cold_abs_error_mm"], "e2": mirror["hot_abs_error_mm"],
                        "signed": mirror["signed_ends"]})

    best_count = max(item["signed"] for item in records)
    tied = [item for item in records if item["signed"] == best_count]
    tied.sort(key=lambda item: (
        item["e0"] + item["e2"],
        max(item["e0"], item["e2"]),
        -item["c"],
        item["q"],
    ))
    chosen_raw = tied[0]
    chosen = evaluate_seat(a, b, chosen_raw["c"], chosen_raw["q"], end_limit=end_limit,
                           c_max=c_max, q_max=q_max, stop_limit=stop_limit)
    return {
        "adopted_proposal": {key: chosen[key] for key in
                             ("c_mm", "q_mm", "cold_error_mm", "hot_error_mm",
                              "cold_abs_error_mm", "hot_abs_error_mm", "cold_signed",
                              "hot_signed", "signed_ends", "mid_extension_mm",
                              "stop_constraint_ok")},
        "mirror_if_feasible": mirror if mirror["constraints_ok"] else None,
        "pareto_frontier": frontier,
        "selection_rule": (
            "Hard limits c,q in [0,3] mm and c+q<=3.6 mm at the 40 C stop; "
            "maximise signed ends (|thermal-compensation|<=0.2 mm); among ties "
            "choose a Pareto-minimal pair with smallest total endpoint error, "
            "then smallest worst-end error; ties favour the cold knob c."),
    }


def check_adopted_choice(a, b, adopted, proposal, *, end_limit, c_max, q_max, stop_limit):
    """Audit an engineer's explicit (c,q) against the Pareto selection rule."""
    c, q = adopted["c_mm"], adopted["q_mm"]
    evaluation = evaluate_seat(a, b, c, q, end_limit=end_limit, c_max=c_max,
                               q_max=q_max, stop_limit=stop_limit)
    if not evaluation["constraints_ok"]:
        raise InputError(
            f"Adopted seat c={c:g}, q={q:g} violates the work-card limits "
            "(c,q in 0..{q_max:g} mm; c+q<= {stop_limit:g} mm at the stop).")
    frontier = proposal["pareto_frontier"] if proposal else []
    pareto_optimal = True
    dominator = None
    for point in frontier:
        if (point["cold_abs_error_mm"] + 1e-6 < evaluation["cold_abs_error_mm"]
                and point["hot_abs_error_mm"] <= evaluation["hot_abs_error_mm"] + 1e-6) or \
           (point["hot_abs_error_mm"] + 1e-6 < evaluation["hot_abs_error_mm"]
                and point["cold_abs_error_mm"] <= evaluation["cold_abs_error_mm"] + 1e-6):
            pareto_optimal = False
            dominator = point
            break
    evaluation["pareto_optimal_on_scan"] = bool(pareto_optimal)
    evaluation["pareto_dominator"] = dominator
    return evaluation


# ---------------------------------------------------------------------------
# Ledger operation: three independent temperature originals
# ---------------------------------------------------------------------------

def _station_click_specs(params, frame_count):
    """Build one mark-spec pair per frame from clicks or explicit stations."""
    stations = params.get("stations")
    if isinstance(stations, list) and len(stations) == frame_count:
        specs = []
        for index, station in enumerate(stations):
            if not isinstance(station, dict):
                raise InputError("Each thermal station must be an object.")
            u = station.get("u", index)
            u = integer_u(u, f"Station {index} u")
            specs.append({
                "u": u,
                "temperature": station.get("temperature", TEMPERATURES[u]),
                "zero": station.get("zero") or {},
                "offset": station.get("offset") or {},
            })
        return specs
    clicks = params.get("thermal_clicks")
    if clicks is None and isinstance(params.get("points"), list):
        clicks = params.get("points")
    if clicks is None:
        raise InputError("Mark each row's zero and offset centre on the original pages (six clicks) or supply station specs.")
    raw_clicks = sequence(clicks, "Thermal mark clicks", 6, 24)

    tagged = []
    positional = []
    for item in raw_clicks:
        if isinstance(item, dict) and "x" in item and "y" in item:
            coords = sequence([item["x"], item["y"]], "Mark centre", 2, 2)
            entry = {"x": float(coords[0]), "y": float(coords[1])}
            if "station" in item:
                entry["u"] = integer_u(item["station"], "Thermal click station")
            if item.get("role") in ("zero", "offset"):
                entry["role"] = item["role"]
            tagged.append(entry)
        else:
            coords = sequence(item, "Mark centre", 2, 2)
            positional.append([float(coords[0]), float(coords[1])])

    specs = []
    if all("u" in entry and "role" in entry for entry in tagged) and len(tagged) == 6:
        by_key = {(entry["u"], entry["role"]): entry for entry in tagged}
        missing = [(u, role) for u in U_VALUES for role in ("zero", "offset")
                   if (u, role) not in by_key]
        if missing:
            raise InputError(f"Thermal clicks must cover every station/role; missing {missing}.")
        for u in U_VALUES:
            specs.append({
                "u": u, "temperature": TEMPERATURES[u],
                "zero": {"click": [by_key[(u, "zero")]["x"], by_key[(u, "zero")]["y"]]},
                "offset": {"click": [by_key[(u, "offset")]["x"], by_key[(u, "offset")]["y"]]},
            })
        return specs

    # Canonical positional order: for u in 0,1,2 -> zero click then offset.
    flat = positional if positional else [[entry["x"], entry["y"]] for entry in tagged]
    if len(flat) != 6:
        raise InputError("The thermal ledger needs exactly six centres: zero+offset for 20, 40 and 60 C.")
    for u in U_VALUES:
        specs.append({
            "u": u, "temperature": TEMPERATURES[u],
            "zero": {"click": flat[2 * u]},
            "offset": {"click": flat[2 * u + 1]},
        })
    return specs


def integer_u(value, label):
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{label} must be 0, 1 or 2.") from exc
    if result not in U_VALUES:
        raise InputError(f"{label} must be 0 (20 C), 1 (40 C) or 2 (60 C).")
    return result


def _mark_spec(spec, frame, role, tolerance):
    if not isinstance(spec, dict):
        spec = {"click": spec}
    click = spec.get("click") or spec.get("point")
    if click is not None:
        click = sequence(click, f"{role} click", 2, 2)
        click = [float(click[0]), float(click[1])]
    target = _rgb_target(spec, frame, click)
    row_hint = spec.get("row")
    x_hint = spec.get("x_hint")
    return locate_mark(
        frame, target, click=click,
        row=row_hint, row_band=int(spec.get("row_band", 7)),
        x_hint=x_hint,
        tolerance=float(spec.get("tolerance", tolerance)),
    )


def thermal_ledger(frames, params):
    if len(frames) != 3:
        raise InputError("Thermal ledger needs the three independent 20/40/60 C original witnesses.")
    first = frames[0]
    for frame in frames[1:]:
        if frame.metadata.orientation != first.metadata.orientation:
            raise InputError("Use the same camera orientation for the three thermal witnesses.")
        if abs(frame.metadata.mm_per_pixel / first.metadata.mm_per_pixel - 1.0) > 0.005:
            raise InputError("Use the same detector sampling for the three thermal witnesses.")
        if frame.shape != first.shape:
            raise InputError("The three thermal witness originals must share one detector grid.")

    scale = value_range(params.get("column_scale_mm", COLUMN_SCALE_MM),
                        "Ruler scale in mm per original column", 0.001, 10.0)
    line_tol = value_range(params.get("common_line_tolerance_mm", DEFAULT_LINE_TOLERANCE_MM),
                           "Common-line residual tolerance (mm)", 0.001, 5.0)
    end_limit = value_range(params.get("end_error_limit_mm", END_SIGN_OFF_LIMIT_MM),
                             "End axis-use error limit (mm)", 0.01, 2.0)
    stop_limit = value_range(params.get("stop_extension_limit_mm", STOP_EXTENSION_LIMIT_MM),
                              "40 C stop maximum seat extension (mm)", 0.01, 10.0)
    a_max = value_range(params.get("a_limit_mm", A_B_LIMIT_MM), "Work-card a upper bound (mm)", 0.01, 10.0)
    b_max = value_range(params.get("b_limit_mm", A_B_LIMIT_MM), "Work-card b upper bound (mm)", 0.01, 10.0)
    c_max = value_range(params.get("c_limit_mm", C_Q_LIMIT_MM), "Cold seat c upper bound (mm)", 0.01, 10.0)
    q_max = value_range(params.get("q_limit_mm", C_Q_LIMIT_MM), "Per-step q upper bound (mm)", 0.01, 10.0)
    colour_tol = value_range(params.get("colour_tolerance", DEFAULT_COLOUR_TOLERANCE),
                             "Mark colour distance tolerance", 4.0, 160.0)

    station_specs = _station_click_specs(params, len(frames))
    ordered = sorted(station_specs, key=lambda item: item["u"])
    if [item["u"] for item in ordered] != list(U_VALUES):
        raise InputError("The three stations must cover u=0,1,2 (20,40,60 C) exactly once.")

    stations = []
    zero_planes = np.zeros(first.shape, dtype=bool)
    offset_planes = np.zeros(first.shape, dtype=bool)
    all_marks = np.zeros(first.shape, dtype=bool)
    pending = []
    observed = {}
    for frame, spec in zip(frames, ordered, strict=True):
        u = spec["u"]
        zero = _mark_spec(spec["zero"], frame, f"u{u} zero", colour_tol)
        offset = _mark_spec(spec["offset"], frame, f"u{u} offset", colour_tol)
        zero_planes |= mark_plane(frame, zero)
        offset_planes |= mark_plane(frame, offset)
        all_marks |= mark_plane(frame, zero) | mark_plane(frame, offset)
        station = {
            "u": u,
            "temperature_c": int(spec["temperature"]),
            "capture_name": frame.metadata.name,
            "capture_time": frame.metadata.captured_at,
            "zero_mark": zero,
            "offset_mark": offset,
        }
        if not zero.get("found"):
            pending.append(f"{spec['temperature']} C zero mark: {zero.get('reason', 'not found')}")
        if not offset.get("found"):
            pending.append(f"{spec['temperature']} C slide offset mark: {offset.get('reason', 'not found')}")
        if zero.get("found") and offset.get("found"):
            delta_columns = offset["center_x"] - zero["center_x"]
            offset_mm = delta_columns * scale
            station["delta_columns"] = rounded(delta_columns, 5)
            station["thermal_offset_mm"] = rounded(offset_mm, 6)
            observed[u] = offset_mm
        else:
            station["delta_columns"] = None
            station["thermal_offset_mm"] = None
        stations.append(station)

    light, valid = luminance_from_frame(first)
    arrays = {
        "main": np.where(valid, light, np.nan), "support": valid,
        "selection": all_marks, "zero_marks": zero_planes, "offset_marks": offset_planes,
    }

    report = {
        "title": "Thermal compensation ledger · 20/40/60 °C",
        "legend": ("Preserves the original 0.1 mm-per-column ruler and the three real "
                   "zero/offset mark pairs; offsets use one shared work-card line."),
        "ruler": {
            "mm_per_original_column": rounded(scale, 6),
            "direction": "horizontal original detector columns",
            "baseline": "Each row's own zero mark is the same baseline convention.",
        },
        "stations": stations,
        "statistics": {
            "temperature_stations": 3,
            "marks_expected": 6,
            "marks_located": sum(1 for s in stations for role in ("zero_mark", "offset_mark")
                                 if s[role].get("found")),
            "pending_rows": len(pending),
        },
    }

    # Card cannot be completed while an original mark is missing/covered.
    if pending:
        report["decision"] = {
            "state": "pending_supplement", "usable": False,
            "reason": "One or more original marks are missing, clipped or covered; "
                      "挂待补 before the common line and seat can be adopted.",
            "pending": pending,
        }
        report["guidance"] = None
        report["statistics"].update({"common_line_fits": None, "adopted_c_mm": None,
                                     "adopted_q_mm": None, "signed_ends": 0})
        report["legend"] += " The card is saved as pending supplement."
        return report, arrays

    y_values = [observed[u] for u in U_VALUES]
    line = fit_constrained_line(U_VALUES, y_values, a_max=a_max, b_max=b_max)
    line_fits = line["max_abs_residual_mm"] <= line_tol + 1e-9
    report["common_line"] = line
    report["common_line"]["acceptance_tolerance_mm"] = rounded(line_tol, 6)
    report["common_line"]["observed_offsets_mm"] = [rounded(v, 6) for v in y_values]
    report["statistics"].update({
        "common_line_max_residual_mm": line["max_abs_residual_mm"],
        "common_line_tolerance_mm": rounded(line_tol, 6),
        "common_line_fits": bool(line_fits),
        "line_a_mm": line["a"], "line_b_mm": line["b"],
    })

    if not line_fits:
        report["decision"] = {
            "state": "rejected_no_common_line", "usable": False,
            "reason": (f"All three real offsets are present but no a+b*u line with "
                       f"a,b in [0,{a_max:g}] mm explains them within {line_tol:g} mm "
                       f"(max residual {line['max_abs_residual_mm']:g} mm); 退 instead "
                       f"of forcing a per-pair line."),
            "max_residual_mm": line["max_abs_residual_mm"],
        }
        report["guidance"] = None
        report["statistics"].update({"adopted_c_mm": None, "adopted_q_mm": None,
                                     "signed_ends": 0})
        report["legend"] += " No shared work-card line exists; the case is retreated."
        return report, arrays

    proposal = propose_seat(line["a"], line["b"], end_limit=end_limit, c_max=c_max,
                            q_max=q_max, stop_limit=stop_limit)
    explicit_c = params.get("c")
    explicit_q = params.get("q")
    if explicit_c is not None and explicit_q is not None:
        c = value_range(explicit_c, "Adopted cold seat c", 0.0, c_max)
        q = value_range(explicit_q, "Adopted per-step q", 0.0, q_max)
        adopted = check_adopted_choice(line["a"], line["b"], {"c_mm": c, "q_mm": q},
                                       proposal, end_limit=end_limit, c_max=c_max,
                                       q_max=q_max, stop_limit=stop_limit)
        choice_source = "engineer_explicit"
    else:
        adopted = proposal["adopted_proposal"]
        c, q = adopted["c_mm"], adopted["q_mm"]
        adopted = evaluate_seat(line["a"], line["b"], c, q, end_limit=end_limit,
                                c_max=c_max, q_max=q_max, stop_limit=stop_limit)
        choice_source = "work_card_rule"

    report["seat_design"] = {
        "choice_source": choice_source,
        "adopted": adopted,
        "proposal": proposal,
        "sign_off_rule": f"An end is signable for axis use only when |thermal - compensation| <= {end_limit:g} mm.",
        "stop_rule": f"At u=1 (40 C) the seat passes the original stop and c+q must be <= {stop_limit:g} mm.",
    }
    signed = [name for name, flag in (("20 C cold end", adopted["cold_signed"]),
                                      ("60 C hot end", adopted["hot_signed"])) if flag]
    unsigned = [name for name, flag in (("20 C cold end", adopted["cold_signed"]),
                                        ("60 C hot end", adopted["hot_signed"])) if not flag]
    reason = (f"Common line T(u)={line['a']:g}+{line['b']:g}u mm fits all three real "
              f"marks (max residual {line['max_abs_residual_mm']:g} mm). Adopted one seat "
              f"c={c:g}, q={q:g} mm (40 C extension {adopted['mid_extension_mm']:g} mm "
              f"<= {stop_limit:g}). Signed ends: {', '.join(signed) if signed else 'none'}. "
              + (f"Remaining deviation: cold {adopted['cold_abs_error_mm']:g} mm, "
                 f"hot {adopted['hot_abs_error_mm']:g} mm." if unsigned else
                 "Both ends meet the 0.2 mm axis-use limit."))
    report["decision"] = {"state": "adopted", "usable": True, "reason": reason,
                          "signed_ends": signed, "unsigned_ends": unsigned}
    report["statistics"].update({
        "adopted_c_mm": adopted["c_mm"], "adopted_q_mm": adopted["q_mm"],
        "mid_extension_40c_mm": adopted["mid_extension_mm"],
        "stop_limit_mm": stop_limit, "stop_respected": bool(adopted["stop_constraint_ok"]),
        "cold_end_error_mm": adopted["cold_abs_error_mm"],
        "hot_end_error_mm": adopted["hot_abs_error_mm"],
        "cold_signed": bool(adopted["cold_signed"]), "hot_signed": bool(adopted["hot_signed"]),
        "signed_ends": int(adopted["signed_ends"]),
        "pareto_optimal": bool(adopted.get("pareto_optimal_on_scan", True)),
    })
    report["guidance"] = {
        "kind": GUIDE_KIND,
        "created_for": "Thermal compensation seat repeat verification",
        "column_scale_mm": scale,
        "orientation": first.metadata.orientation,
        "camera_mm_per_pixel": first.metadata.mm_per_pixel,
        "grids": [list(frame.shape) for frame in frames],
        "u_values": list(U_VALUES), "temperatures_c": list(TEMPERATURES),
        "stations": [{
            "u": s["u"], "temperature_c": s["temperature_c"],
            "zero_center": [s["zero_mark"]["center_x"], s["zero_mark"]["center_y"]],
            "offset_center": [s["offset_mark"]["center_x"], s["offset_mark"]["center_y"]],
            "zero_column": s["zero_mark"]["column"], "offset_column": s["offset_mark"]["column"],
            "delta_columns": s["delta_columns"], "thermal_offset_mm": s["thermal_offset_mm"],
            "zero_rgb": s["zero_mark"]["matched_rgb"], "offset_rgb": s["offset_mark"]["matched_rgb"],
        } for s in stations],
        "common_line": {"a": line["a"], "b": line["b"],
                        "max_abs_residual_mm": line["max_abs_residual_mm"],
                        "tolerance_mm": line_tol},
        "seat": {"c_mm": adopted["c_mm"], "q_mm": adopted["q_mm"]},
        "limits": {"c_max_mm": c_max, "q_max_mm": q_max,
                   "stop_extension_mm": stop_limit, "end_error_limit_mm": end_limit},
        "end_signing": {"cold_signed": adopted["cold_signed"], "hot_signed": adopted["hot_signed"],
                        "cold_abs_error_mm": adopted["cold_abs_error_mm"],
                        "hot_abs_error_mm": adopted["hot_abs_error_mm"]},
    }
    return report, arrays


# ---------------------------------------------------------------------------
# Repeat operation: one independent same-grid print paper
# ---------------------------------------------------------------------------

def _paper_spec(params):
    spec = {
        "zero_column": PAPER_SPEC["zero_column"],
        "rows": {int(k): v for k, v in PAPER_SPEC["rows"].items()},
        "zero_rgb": list(PAPER_SPEC["zero_rgb"]),
        "extension_rgb": {int(k): list(v) for k, v in PAPER_SPEC["extension_rgb"].items()},
        "body_marks": [dict(item) for item in PAPER_SPEC["body_marks"]],
        "body_anchor_tolerance_px": PAPER_SPEC["body_anchor_tolerance_px"],
    }
    override = params.get("paper")
    if isinstance(override, dict):
        if "zero_column" in override:
            spec["zero_column"] = int(override["zero_column"])
        if isinstance(override.get("rows"), dict):
            spec["rows"] = {int(k): int(v) for k, v in override["rows"].items()}
        if isinstance(override.get("zero_rgb"), list):
            spec["zero_rgb"] = [int(v) for v in override["zero_rgb"]]
        if isinstance(override.get("extension_rgb"), dict):
            spec["extension_rgb"] = {int(k): [int(v) for v in vv]
                                     for k, vv in override["extension_rgb"].items()}
        if isinstance(override.get("body_marks"), list):
            spec["body_marks"] = [{
                "x": int(item["x"]), "y": int(item["y"]),
                "rgb": [int(v) for v in item["rgb"]],
            } for item in override["body_marks"]]
        if "body_anchor_tolerance_px" in override:
            spec["body_anchor_tolerance_px"] = float(override["body_anchor_tolerance_px"])
    for key in ("paper_zero_column",):
        if params.get(key) is not None:
            spec["zero_column"] = int(params[key])
    for u in U_VALUES:
        row_key = f"paper_row_{TEMPERATURES[u]}"
        if params.get(row_key) is not None:
            spec["rows"][u] = int(params[row_key])
    return spec


def _extension_clicks(params):
    raw = params.get("extension_clicks")
    clicks = {}
    if raw is None:
        return clicks
    if isinstance(raw, dict):
        for key, value in raw.items():
            coords = sequence(value, "Extension click", 2, 2)
            clicks[integer_u(key, "Extension click station")] = [float(coords[0]), float(coords[1])]
        return clicks
    items = sequence(raw, "Extension clicks", 0, 6)
    for index, item in enumerate(items):
        if isinstance(item, dict):
            u = integer_u(item.get("u", index), "Extension click station")
            coords = sequence(item.get("click") or [item.get("x"), item.get("y")],
                              "Extension click", 2, 2)
        else:
            coords = sequence(item, "Extension click", 2, 2)
            u = index
        clicks[u] = [float(coords[0]), float(coords[1])]
    return clicks


def thermal_repeat(frame, params, guide=None):
    if guide is None:
        guide = params.get("thermal_finding")
    if not isinstance(guide, dict) or guide.get("kind") != GUIDE_KIND:
        raise InputError("Choose the saved Thermal compensation ledger card (this sheet) "
                         "in the saved-measurement selector before the repeat proof.")
    if guide.get("orientation") != frame.metadata.orientation:
        raise InputError("The repeat print must use the same camera orientation as the saved card.")
    if abs(guide.get("camera_mm_per_pixel", frame.metadata.mm_per_pixel)
           / frame.metadata.mm_per_pixel - 1.0) > 0.005:
        raise InputError("The repeat print must be on the same detector sampling grid as the card.")

    limits = guide.get("limits", {})
    scale = value_range(params.get("column_scale_mm", guide.get("column_scale_mm", COLUMN_SCALE_MM)),
                        "Ruler scale in mm per original column", 0.001, 10.0)
    if abs(scale - float(guide.get("column_scale_mm", scale))) > 1e-9:
        raise InputError("The repeat paper must keep the card's 0.1 mm-per-column ruler calibration.")
    colour_tol = value_range(params.get("colour_tolerance", DEFAULT_COLOUR_TOLERANCE),
                             "Mark colour distance tolerance", 4.0, 160.0)
    seat_match_tol = value_range(params.get("seat_match_tolerance_mm", DEFAULT_SEAT_MATCH_TOLERANCE_MM),
                                 "Same-seat line match tolerance (mm)", 0.005, 1.0)
    stop_tol = value_range(params.get("stop_tolerance_mm", DEFAULT_STOP_TOLERANCE_MM),
                           "Stop travel measurement tolerance (mm)", 0.0, 1.0)
    end_limit = float(limits.get("end_error_limit_mm", END_SIGN_OFF_LIMIT_MM))
    stop_limit = float(limits.get("stop_extension_mm", STOP_EXTENSION_LIMIT_MM))
    line_a = float(guide["common_line"]["a"])
    line_b = float(guide["common_line"]["b"])
    adopted_c = float(guide["seat"]["c_mm"])
    adopted_q = float(guide["seat"]["q_mm"])
    signing = guide.get("end_signing", {})

    # The operator may re-tune c/q at the repeat bench; the work-card ranges
    # and the 40 C stop cap still bind.  The paper's own fit is always reported
    # so the print—not the entered numbers—proves the same seat explanation.
    c_max = float(limits.get("c_max_mm", C_Q_LIMIT_MM))
    q_max = float(limits.get("q_max_mm", C_Q_LIMIT_MM))
    retune = None
    if params.get("c") is not None and params.get("q") is not None:
        retune_c = value_range(params.get("c"), "Re-tuned cold seat c", 0.0, c_max)
        retune_q = value_range(params.get("q"), "Re-tuned per-step q", 0.0, q_max)
        if retune_c + retune_q > stop_limit + 1e-9:
            raise InputError(f"Re-tuned seat c+q={retune_c + retune_q:g} mm exceeds the {stop_limit:g} mm stop travel.")
        retune = {"c_mm": rounded(retune_c, 6), "q_mm": rounded(retune_q, 6)}
    check_c = retune["c_mm"] if retune else adopted_c
    check_q = retune["q_mm"] if retune else adopted_q

    spec = _paper_spec(params)
    clicks = _extension_clicks(params)

    zero_planes = np.zeros(frame.shape, dtype=bool)
    ext_planes = np.zeros(frame.shape, dtype=bool)
    body_planes = np.zeros(frame.shape, dtype=bool)
    selection = np.zeros(frame.shape, dtype=bool)

    rows = []
    pending = []
    measured = {}
    zero_columns = {}
    for u in U_VALUES:
        y = spec["rows"][u]
        zero = locate_mark(frame, spec["zero_rgb"], row=y, x_hint=spec["zero_column"],
                            tolerance=colour_tol)
        ext_click = clicks.get(u)
        ext = locate_mark(frame, spec["extension_rgb"][u], click=ext_click, row=y,
                         tolerance=colour_tol)
        zero_planes |= mark_plane(frame, zero)
        ext_planes |= mark_plane(frame, ext)
        selection |= mark_plane(frame, zero) | mark_plane(frame, ext)
        zero_columns[u] = zero.get("center_x")
        row_record = {
            "u": u, "temperature_c": TEMPERATURES[u], "original_row": y,
            "zero_mark": zero, "extension_mark": ext,
            "click_center": [rounded(v, 2) for v in ext_click] if ext_click else None,
        }
        if not zero.get("found"):
            pending.append(f"{TEMPERATURES[u]} C row {y} zero mark ({spec['zero_rgb']}) not readable: {zero.get('reason')}")
        if not ext.get("found"):
            pending.append(f"{TEMPERATURES[u]} C row {y} extension mark ({spec['extension_rgb'][u]}) not readable: {ext.get('reason')}")
        if zero.get("found") and ext.get("found"):
            delta_columns = ext["center_x"] - zero["center_x"]
            measured_mm = delta_columns * scale
            measured[u] = measured_mm
            card_mm = adopted_c + adopted_q * u
            check_mm = check_c + check_q * u
            row_record.update({
                "zero_column_observed": zero["column"],
                "extension_column_observed": ext["column"],
                "delta_columns": rounded(delta_columns, 5),
                "measured_extension_mm": rounded(measured_mm, 6),
                "card_seat_extension_mm": rounded(card_mm, 6),
                "check_seat_extension_mm": rounded(check_mm, 6),
                "card_seat_residual_mm": rounded(measured_mm - card_mm, 6),
                "seat_residual_mm": rounded(measured_mm - check_mm, 6),
            })
        rows.append(row_record)

    body_records = []
    for anchor in spec["body_marks"]:
        body = locate_mark(frame, anchor["rgb"], click=[anchor["x"], anchor["y"]],
                           x_hint=anchor["x"], tolerance=colour_tol, click_radius=8)
        body_planes |= mark_plane(frame, body)
        selection |= mark_plane(frame, body)
        anchor_distance = None
        matches_anchor = False
        if body.get("found"):
            anchor_distance = float(np.hypot(body["center_x"] - anchor["x"],
                                              body["center_y"] - anchor["y"]))
            matches_anchor = anchor_distance <= spec["body_anchor_tolerance_px"]
        body_records.append({
            "anchor_xy": [anchor["x"], anchor["y"]], "declared_rgb": anchor["rgb"],
            "mark": body, "anchor_distance_px": rounded(anchor_distance, 3) if anchor_distance is not None else None,
            "matches_body_anchor": bool(matches_anchor),
        })
        if not body.get("found"):
            pending.append(f"Seat body mark at ({anchor['x']},{anchor['y']}) {anchor['rgb']} missing: {body.get('reason')}")
        elif not matches_anchor:
            pending.append(f"Seat body mark at ({anchor['x']},{anchor['y']}) is {anchor_distance:.1f} px from its anchor.")

    light, valid = luminance_from_frame(frame)
    arrays = {"main": np.where(valid, light, np.nan), "support": valid,
              "selection": selection, "zero_marks": zero_planes,
              "extension_marks": ext_planes, "body_marks": body_planes}

    report = {
        "title": "Rail finish repeat · thermal seat same-print proof",
        "legend": ("Reads the three real extension marks left on one independent same-grid "
                   "cycle print (rows 16/33/50); the middle mark is measured, never drawn "
                   "from the two ends."),
        "saved_card": {"guide_kind": guide.get("kind"), "adopted_c_mm": adopted_c,
                       "adopted_q_mm": adopted_q, "line_a_mm": line_a, "line_b_mm": line_b,
                       "card_decision": guide.get("end_signing", {}),
                       "retuned_seat": retune,
                       "effective_check_seat": {"c_mm": rounded(check_c, 6), "q_mm": rounded(check_q, 6)}},
        "paper_spec": {
            "zero_column": spec["zero_column"], "rows": {str(k): v for k, v in spec["rows"].items()},
            "zero_rgb": spec["zero_rgb"],
            "extension_rgb": {str(k): v for k, v in spec["extension_rgb"].items()},
            "body_marks": spec["body_marks"],
            "column_scale_mm": scale,
        },
        "witness_rows": rows,
        "body_identity": body_records,
        "statistics": {
            "witness_rows": 3, "marks_expected": 6,
            "extension_marks_read": sum(1 for r in rows if r.get("extension_mark", {}).get("found")),
            "zero_marks_read": sum(1 for r in rows if r.get("zero_mark", {}).get("found")),
            "body_marks_read": sum(1 for b in body_records if b["mark"].get("found")),
            "pending_evidence": len(pending),
        },
    }

    if pending:
        report["decision"] = {
            "state": "pending_supplement", "usable": False,
            "reason": "The independent print is missing, independently covered, clipped or "
                      "off-grid for a required mark; 待补 before Verify finding.",
            "pending": pending,
        }
        report["checks"] = []
        return report, arrays

    # Fit the paper's own three real extensions to one free seat line.
    m_values = np.array([measured[u] for u in U_VALUES], dtype=float)
    # With u = 0,1,2 the OLS intercept is the u=0 value and the slope is
    # (m(2)-m(0))/2; the middle point independently checks the straight line.
    c_hat = float(m_values[0])
    q_hat = float((m_values[2] - m_values[0]) / 2.0)
    paper_residuals = [rounded(m_values[u] - (c_hat + q_hat * u), 6) for u in U_VALUES]
    max_paper_resid = rounded(float(np.max(np.abs(paper_residuals))), 6)
    card_residuals = {u: rounded(m_values[u] - (adopted_c + adopted_q * u), 6) for u in U_VALUES}
    check_residuals = {u: rounded(m_values[u] - (check_c + check_q * u), 6) for u in U_VALUES}
    max_card_resid = rounded(max(abs(v) for v in card_residuals.values()), 6)
    max_check_resid = rounded(max(abs(v) for v in check_residuals.values()), 6)
    mid_measured = float(m_values[STOP_U])
    cold_measured = float(m_values[0])
    hot_measured = float(m_values[2])
    cold_end_residual = line_a - cold_measured          # T(0)=a
    hot_end_residual = line_a + 2 * line_b - hot_measured  # T(2)=a+2b

    body_ok = all(item["matches_body_anchor"] for item in body_records)
    same_seat_ok = (max_check_resid <= seat_match_tol + 1e-9
                    and max_paper_resid <= seat_match_tol + 1e-9)
    if retune is not None:
        retune_close = (abs(retune["c_mm"] - adopted_c) <= 0.25 + 1e-9
                        and abs(retune["q_mm"] - adopted_q) <= 0.25 + 1e-9)
    else:
        retune_close = True
    stop_ok = mid_measured <= stop_limit + stop_tol + 1e-9
    stop_raw_ok = mid_measured <= stop_limit + 1e-9

    checks = [
        {"check": "same_body_seat_marks", "passed": bool(body_ok),
         "detail": "Both machine-body marks match the declared anchors and original RGBs.",
         "measured": [item["anchor_distance_px"] for item in body_records],
         "limit_px": spec["body_anchor_tolerance_px"]},
        {"check": "three_real_extension_marks", "passed": True,
         "detail": "20/40/60 C extension centres read at original rows 16/33/50 by their work-card RGBs.",
         "measured_mm": [rounded(v, 6) for v in m_values]},
        {"check": "paper_one_seat_line", "passed": bool(max_paper_resid <= seat_match_tol + 1e-9),
         "detail": "The three printed extensions (middle included) are explained by one c+q*u line.",
         "paper_fit_c_mm": rounded(c_hat, 6), "paper_fit_q_mm": rounded(q_hat, 6),
         "max_residual_mm": max_paper_resid, "limit_mm": rounded(seat_match_tol, 6)},
        {"check": "same_seat_as_saved_card", "passed": bool(same_seat_ok),
         "detail": (f"Paper line agrees with the "
                    + (f"operator-retuned seat c={check_c:g}, q={check_q:g} (card c={adopted_c:g}, q={adopted_q:g})."
                       if retune is not None else
                       f"adopted card seat c={adopted_c:g}, q={adopted_q:g}.")),
         "card_residuals_mm": card_residuals, "card_max_abs_residual_mm": max_card_resid,
         "check_residuals_mm": check_residuals, "max_abs_residual_mm": max_check_resid,
         "limit_mm": rounded(seat_match_tol, 6)},
        {"check": "mid_temperature_stop_travel", "passed": bool(stop_ok),
         "detail": f"Real 40 C (row 33, green) extension must not cross the original {stop_limit:g} mm stop travel.",
         "measured_mid_mm": rounded(mid_measured, 6), "limit_mm": stop_limit,
         "raw_without_measure_tolerance": bool(stop_raw_ok)},
    ]
    if retune is not None:
        checks.append({"check": "retuned_seat_still_the_same_card", "passed": bool(retune_close),
                       "detail": "A re-tuned c/q may be used only if it stays within 0.25 mm of the saved card seat (same physical compensation seat).",
                       "retune_c_mm": retune["c_mm"], "retune_q_mm": retune["q_mm"],
                       "card_c_mm": adopted_c, "card_q_mm": adopted_q, "limit_mm": 0.25})

    # The original card only signed the ends it actually approved.
    end_checks = []
    if signing.get("cold_signed"):
        passed = abs(cold_end_residual) <= end_limit + 1e-9
        end_checks.append({"end": "20 C cold", "card_signed": True,
                           "thermal_target_mm": rounded(line_a, 6),
                           "paper_extension_mm": rounded(cold_measured, 6),
                           "residual_mm": rounded(cold_end_residual, 6),
                           "abs_error_mm": rounded(abs(cold_end_residual), 6),
                           "limit_mm": end_limit, "passed": bool(passed)})
        checks.append({"check": "signed_cold_end_still_within_error", "passed": bool(passed),
                       "detail": "The card's signed 20 C axis-use end remains within 0.2 mm on the real print.",
                       **end_checks[-1]})
    else:
        end_checks.append({"end": "20 C cold", "card_signed": False,
                           "abs_error_mm": rounded(abs(cold_end_residual), 6),
                           "note": "The original card did not sign this end; it is reported, not gated."})
    if signing.get("hot_signed"):
        passed = abs(hot_end_residual) <= end_limit + 1e-9
        end_checks.append({"end": "60 C hot", "card_signed": True,
                           "thermal_target_mm": rounded(line_a + 2 * line_b, 6),
                           "paper_extension_mm": rounded(hot_measured, 6),
                           "residual_mm": rounded(hot_end_residual, 6),
                           "abs_error_mm": rounded(abs(hot_end_residual), 6),
                           "limit_mm": end_limit, "passed": bool(passed)})
        checks.append({"check": "signed_hot_end_still_within_error", "passed": bool(passed),
                       "detail": "The card's signed 60 C axis-use end remains within 0.2 mm on the real print.",
                       **end_checks[-1]})
    else:
        end_checks.append({"end": "60 C hot", "card_signed": False,
                           "abs_error_mm": rounded(abs(hot_end_residual), 6),
                           "note": "The original card did not sign this end; it is reported, not gated."})

    report["end_rechecks"] = end_checks
    report["paper_fit"] = {"c_mm": rounded(c_hat, 6), "q_mm": rounded(q_hat, 6),
                           "residuals_mm": paper_residuals, "max_abs_residual_mm": max_paper_resid}
    report["checks"] = checks
    report["statistics"].update({
        "paper_fit_c_mm": rounded(c_hat, 6), "paper_fit_q_mm": rounded(q_hat, 6),
        "paper_line_max_residual_mm": max_paper_resid,
        "card_match_max_residual_mm": max_card_resid,
        "check_seat_match_max_residual_mm": max_check_resid,
        "retuned": bool(retune is not None),
        "mid_extension_measured_mm": rounded(mid_measured, 6),
        "mid_stop_limit_mm": stop_limit, "mid_stop_ok": bool(stop_ok),
        "cold_end_paper_error_mm": rounded(abs(cold_end_residual), 6),
        "hot_end_paper_error_mm": rounded(abs(hot_end_residual), 6),
        "body_identity_ok": bool(body_ok),
        "same_seat_explained": bool(same_seat_ok and retune_close),
        "all_checks_passed": bool(all(check["passed"] for check in checks)),
    })

    hard_failed = [check["check"] for check in checks if not check["passed"]]
    if hard_failed:
        report["decision"] = {
            "state": "rejected_evidence", "usable": False,
            "reason": "The real same-body print contradicts the saved seat/order: "
                      + ", ".join(hard_failed) + ". 真见不符就退; do not Verify.",
            "failed_checks": hard_failed,
        }
        report["legend"] += " The print evidence does not support the finding."
    else:
        signed_now = [row["end"] for row in end_checks if row.get("card_signed") and row.get("passed")]
        report["decision"] = {
            "state": "evidence_confirmed", "usable": True,
            "reason": ("The independent same-grid print itself confirms one same seat explains "
                       f"all three real extensions (paper c={c_hat:g}, q={q_hat:g}); the 40 C middle "
                       f"mark reads {mid_measured:g} mm <= {stop_limit:g} mm stop travel; the originally "
                       f"signed end(s) still meet the {end_limit:g} mm error: {', '.join(signed_now)}."),
            "confirmed_signed_ends": signed_now,
        }
        report["legend"] += " True print evidence is sufficient for Verify finding."
    return report, arrays
