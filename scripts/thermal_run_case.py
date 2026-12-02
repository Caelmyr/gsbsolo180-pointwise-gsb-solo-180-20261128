#!/usr/bin/env python3
"""End-to-end GSB-180-19 thermal compensation case through the live SlideFolio API.

Flow (mirrors the operator's work order):
  1. Generate the four ordinary original PNGs (3 temperature witnesses + paper).
  2. Create a survey and import the originals through the capture upload path.
  3. Thermal ledger: six clicked centres -> real columns -> 0.1 mm/col offsets
     -> shared a+b*u line (a,b in 0..4) -> adopt c,q (limits + 40 C stop).
     Save finding (the card) and reopen it via GET /api/results/<id>.
  4. Rail finish repeat: select that saved card (rail_finding guide) plus the
     one independent same-grid print, click the three real extension centres;
     the bridged Rail finish repeat verifies same-seat explanation, the real
     middle (40 C) stop travel and the signed cold end error. Save finding.
  5. Record the inspector Verify decision on the repeat finding and rerun
     Reproduce on both findings to prove the saved evidence recomputes.

Writes data/thermal-run-summary.json with the recorded ids and numbers.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slidefolio import thermal_fixture as F  # noqa: E402

BASE = os.environ.get("SLIDEFOLIO_BASE", "http://127.0.0.1:8255")
DATA_DIR = ROOT / "data"
FIXTURE_DIR = DATA_DIR / "thermal-fixtures"
SUMMARY_PATH = DATA_DIR / "thermal-run-summary.json"


def http(method, url, body=None, raw=None, content_type=None, timeout=180):
    headers = {}
    data = None
    if raw is not None:
        data = raw
        headers["Content-Type"] = content_type or "application/octet-stream"
    elif body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            payload = response.read()
            ctype = response.headers.get("Content-Type", "")
            if "application/json" in ctype:
                return response.status, json.loads(payload.decode("utf-8"))
            return response.status, payload
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail).get("error", detail)
        except json.JSONDecodeError:
            pass
        raise RuntimeError(f"{method} {url} -> HTTP {exc.code}: {detail}") from None


def wait_for_health():
    for _ in range(60):
        try:
            status, payload = http("GET", f"{BASE}/health", timeout=5)
            if status == 200 and payload.get("status") == "ready":
                return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("SlideFolio server did not become ready")


def multipart_upload(url, path, fields):
    boundary = "----slidefolio" + uuid.uuid4().hex
    chunks = []
    for name, value in fields.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n"
            f"{value}\r\n".encode("utf-8"))
    content = Path(path).read_bytes()
    chunks.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; "
        f"filename=\"{Path(path).name}\"\r\nContent-Type: image/png\r\n\r\n".encode("utf-8"))
    chunks.append(content)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return http("POST", url, raw=b"".join(chunks),
                content_type=f"multipart/form-data; boundary={boundary}")


def assert_true(condition, message):
    if not condition:
        raise AssertionError(message)
    print("  ✓", message)


def main():
    wait_for_health()
    paths = F.write_fixture_pngs(FIXTURE_DIR)
    print("fixtures written:", [p.name for p in paths])

    status, workspace = http("POST", f"{BASE}/api/workspaces", {
        "title": "GSB-180-19 · 滑台热补偿座证据单",
        "location": "Thermal bench TB-3 · 20/40/60 °C",
    })
    ws_id = workspace["id"]
    print("workspace:", ws_id, workspace["title"])

    names = [
        ("thermal-ledger-20c.png", "TB-3 · 20 °C witness original (u=0)",
         "2026-12-01T09:00:00+00:00", "Independent 20C witness row; zero col 40, offset col 70; procedural GSB-180-19 original."),
        ("thermal-ledger-40c.png", "TB-3 · 40 °C witness original (u=1)",
         "2026-12-01T12:00:00+00:00", "Independent 40C witness row; zero col 40, offset col 80; machine passes the original stop here."),
        ("thermal-ledger-60c.png", "TB-3 · 60 °C witness original (u=2)",
         "2026-12-01T15:00:00+00:00", "Independent 60C witness row; zero col 40, offset col 90."),
        ("thermal-cycle-print-paper.png", "TB-3 · thermal-cycle print paper (same seat body)",
         "2026-12-01T18:30:00+00:00", "One independent same-grid print; rows 16/33/50; three real extension stamps; two body marks."),
    ]
    capture_ids = []
    for (filename, name, stamp, notes), path in zip(names, paths):
        fields = {
            "name": name,
            "mm_per_pixel": "0.1",
            "orientation": "upright",
            "light_mode": "reflected",
            "specimen_kind": "rail-reference",
            "specimen_part": "rail-finish",
            "instrument": "Thermal bench camera TB-3",
            "captured_at": stamp,
            "notes": notes,
        }
        _, capture = multipart_upload(f"{BASE}/api/workspaces/{ws_id}/captures", path, fields)
        capture_ids.append(capture["id"])
        print("uploaded", filename, "->", capture["id"], f"{capture['width']}x{capture['height']}")
    ledger_ids = capture_ids[:3]
    paper_id = capture_ids[3]

    # --- Step 1: thermal ledger card with the six clicked centres ----------
    ledger_clicks = [{"station": c["station"], "role": c["role"], "x": c["x"], "y": c["y"]}
                     for c in F.canonical_ledger_clicks()]
    ledger_params = {
        "column_scale_mm": 0.1,
        "common_line_tolerance_mm": 0.1,
        "end_error_limit_mm": 0.2,
        "stop_extension_limit_mm": 3.6,
        "colour_tolerance": 42.0,
        "c": F.SEAT_C_MM,
        "q": F.SEAT_Q_MM,
        "thermal_clicks": ledger_clicks,
    }
    status, ledger_result = http("POST", f"{BASE}/api/workspaces/{ws_id}/measure", {
        "operation": "thermal-ledger",
        "captures": ledger_ids,
        "params": ledger_params,
        "save": True,
    })
    ledger_id = ledger_result["id"]
    ledger_report = ledger_result["report"]
    print("\nLEDGER finding saved:", ledger_id)
    print("decision:", ledger_report["decision"]["state"], "-", ledger_report["decision"]["reason"])

    # Reopen the saved card exactly as the UI does.
    _, ledger_reopened = http("GET", f"{BASE}/api/results/{ledger_id}")
    guide = ledger_reopened["report"]["guidance"]
    assert_true(guide is not None and guide["kind"] == "thermal-ledger-v1", "saved card reopens with thermal guidance")
    line = ledger_report["common_line"]
    adopted = ledger_report["seat_design"]["adopted"]
    assert_true(ledger_report["decision"]["state"] == "adopted", "ledger common line adopted")
    assert_true(abs(line["a"] - 3.0) < 1e-6 and abs(line["b"] - 1.0) < 1e-6,
                f"shared line a={line['a']} b={line['b']} (expect 3.0/1.0)")
    assert_true(line["max_abs_residual_mm"] < 1e-6, "three real offsets lie on one shared line")
    assert_true(adopted["c_mm"] == 3.0 and adopted["q_mm"] == 0.6, "adopted seat c=3.0 q=0.6")
    assert_true(adopted["constraints_ok"] and adopted["stop_constraint_ok"], "c,q ranges and 3.6 mm stop respected")
    assert_true(adopted["cold_signed"] and adopted["cold_abs_error_mm"] == 0.0, "20 C cold end signed with zero error")
    assert_true((not adopted["hot_signed"]) and adopted["hot_abs_error_mm"] == 0.8,
                "60 C hot end not signed; remaining deviation 0.8 mm")

    # --- Step 2: Rail finish repeat selecting this card + the print -------
    paper_clicks = [{"u": c["u"], "x": c["x"], "y": c["y"]} for c in F.canonical_paper_extension_clicks()]
    repeat_params = {
        "rail_finding": guide,
        "extension_clicks": paper_clicks,
        "colour_tolerance": 42.0,
    }
    status, repeat_result = http("POST", f"{BASE}/api/workspaces/{ws_id}/measure", {
        "operation": "rail-repeat",
        "captures": [paper_id],
        "params": repeat_params,
        "save": True,
    })
    repeat_id = repeat_result["id"]
    repeat_report = repeat_result["report"]
    print("\nRAIL-REPEAT finding saved:", repeat_id, "operation:", repeat_result["operation"])
    print("decision:", repeat_report["decision"]["state"], "-", repeat_report["decision"]["reason"])
    for row in repeat_report["witness_rows"]:
        print(f"  u={row['u']} row={row['original_row']} measured={row.get('measured_extension_mm')} mm "
              f"centre=({row['extension_mark']['center_x']},{row['extension_mark']['center_y']}) "
              f"rgb={row['extension_mark']['matched_rgb']}")
    for check in repeat_report["checks"]:
        print("  check", check["check"], "->", check["passed"])
    assert_true(repeat_report["decision"]["usable"] is True, "repeat evidence sufficient and usable")
    assert_true(repeat_report["statistics"]["all_checks_passed"] is True, "all repeat checks pass")
    assert_true(repeat_report["statistics"]["mid_extension_measured_mm"] == 3.6,
                "real 40 C middle stamp reads exactly 3.6 mm (no stop crossing)")
    assert_true(repeat_report["statistics"]["body_identity_ok"] is True,
                "both same-body marks match anchors and original RGBs")
    assert_true(repeat_report["statistics"]["same_seat_explained"] is True,
                "the paper's three extensions are explained by the same adopted seat")

    # --- Step 3: Verify finding (inspector decision) -----------------------
    _, review = http("POST", f"{BASE}/api/results/{repeat_id}/review", {
        "status": "verified",
        "revision": 0,
        "reviewer": "GSB-180-19 bench agent",
        "note": "Three real extension stamps read from the same-grid cycle print at rows 16/33/50; "
                "body marks confirmed; middle 3.6 mm at the stop limit; signed 20 C end within 0.2 mm.",
    })
    print("\nreview recorded:", review["record"]["status"], "revision", review["record"]["revision"])
    assert_true(review["record"]["status"] == "verified", "Repeat finding Verify finding recorded")

    # --- Step 4: reproduce both saved findings from originals -------------
    _, repro_ledger = http("POST", f"{BASE}/api/results/{ledger_id}/reproduce", {})
    _, repro_repeat = http("POST", f"{BASE}/api/results/{repeat_id}/reproduce", {})
    print("reproduce ledger match:", repro_ledger["match"], "| repeat match:", repro_repeat["match"])
    assert_true(repro_ledger["match"], "ledger rerun matches saved report and planes")
    assert_true(repro_repeat["match"], "repeat rerun matches saved report and planes")

    summary = {
        "base": BASE,
        "workspace_id": ws_id,
        "workspace_title": workspace["title"],
        "capture_ids": {"ledger_20": ledger_ids[0], "ledger_40": ledger_ids[1],
                        "ledger_60": ledger_ids[2], "print_paper": paper_id},
        "ledger_result_id": ledger_id,
        "repeat_result_id": repeat_id,
        "line": {"a_mm": line["a"], "b_mm": line["b"],
                 "observed_mm": ledger_report["common_line"]["observed_offsets_mm"],
                 "max_residual_mm": line["max_abs_residual_mm"]},
        "adopted_seat": {"c_mm": adopted["c_mm"], "q_mm": adopted["q_mm"],
                         "mid_40c_extension_mm": adopted["mid_extension_mm"],
                         "cold_error_abs_mm": adopted["cold_abs_error_mm"],
                         "hot_error_abs_mm": adopted["hot_abs_error_mm"],
                         "cold_signed": adopted["cold_signed"],
                         "hot_signed": adopted["hot_signed"]},
        "repeat": {"decision": repeat_report["decision"]["state"],
                   "paper_fit": repeat_report["paper_fit"],
                   "mid_measured_mm": repeat_report["statistics"]["mid_extension_measured_mm"],
                   "checks": {c["check"]: c["passed"] for c in repeat_report["checks"]}},
        "review": {"status": review["record"]["status"], "reviewer": review["record"]["reviewer"]},
        "reproduce": {"ledger": repro_ledger["match"], "repeat": repro_repeat["match"]},
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSUMMARY written:", SUMMARY_PATH)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
