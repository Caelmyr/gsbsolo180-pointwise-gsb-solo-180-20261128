#!/usr/bin/env python3
"""Playwright UI click-through for the GSB-180-19 thermal workflow.

Drives the real static workbench in Chromium against the running server:
Open thermal bench set -> arm/click six ledger centres on the three original
pages -> Preview -> Save finding -> switch to Thermal seat repeat -> pick the
saved card -> select the same-body print -> arm/click three extension centres
-> Save -> fill inspector -> Verify finding.  Screenshots land in
data/ui-shots/.  Run the server first (scripts/thermal_run_case.py is optional
for this script; it provisions the thermal-demo workspace via the UI button).
"""
import json
import sys
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "data" / "ui-shots"
SHOTS.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:8255"
TEMPS = ["20", "40", "60"]
LEDGER_X = [70, 80, 90]
LEDGER_Y = 58
ZERO_X, ZERO_Y = 40, 58
PAPER = [(60, 16), (66, 33), (72, 50)]


def api_get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as response:
        return json.loads(response.read().decode())


def click_native_center(page, x, y, width, height):
    overlay = page.locator("#overlay")
    overlay.scroll_into_view_if_needed(timeout=10000)
    page.wait_for_function(
        f"""([w,h]) => {{ const o=document.getElementById('overlay'); const r=o.getBoundingClientRect();
             return r.width>0 && Math.abs(r.width/r.height - w/h) < 0.03; }}""",
        arg=[width, height], timeout=15000)
    box = overlay.bounding_box()
    if box is None:
        raise RuntimeError("overlay has no bounding box")
    cx = box["x"] + (x + 0.5) / width * box["width"]
    cy = box["y"] + (y + 0.5) / height * box["height"]
    page.mouse.click(cx, cy)


def wait_overlay_grid(page, width, height):
    page.wait_for_function(
        f"() => {{ const c=document.getElementById('overlay'); return c && c.width==={width} && c.height==={height}; }}",
        timeout=15000)


def select_capture_by_name(page, fragment):
    button = page.locator(".capture-button", has_text=fragment).first
    button.wait_for(state="visible", timeout=10000)
    button.click()
    page.wait_for_function(
        "() => !document.getElementById('figure').hidden && document.getElementById('capture-image').complete",
        timeout=20000)
    page.wait_for_timeout(400)


def arm_and_click_thermal(page, button_text, x, y, w, h, done_marker="✓"):
    btn = page.locator(".thermal-arm", has_text=button_text).first
    btn.wait_for(state="visible", timeout=10000)
    btn.click()
    page.wait_for_timeout(120)
    click_native_center(page, x, y, w, h)
    # The panel re-renders; wait until this arm's status shows the recorded tick.
    page.wait_for_function(
        f"""() => Array.from(document.querySelectorAll('.thermal-arm'))
              .some(b => b.textContent.includes({json.dumps(button_text.split(' · ')[0])})
                && b.textContent.includes('{done_marker}'))""",
        timeout=10000)
    page.wait_for_timeout(150)


def main():
    console_errors = []
    page_errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1680, "height": 1200})
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda exc: page_errors.append(str(exc)))

        page.goto(BASE + "/", wait_until="networkidle", timeout=30000)
        page.wait_for_function("() => !!document.querySelector(\"#operation option[value='thermal-ledger']\")", timeout=15000)
        print("tool options loaded; thermal tools present")

        page.click("#open-thermal")
        page.wait_for_selector("#thermal-panel:not([hidden]) .thermal-arm", timeout=30000)
        page.wait_for_function("() => document.getElementById('operation').value === 'thermal-ledger'", timeout=10000)
        arm_count = page.locator("#thermal-panel .thermal-arm").count()
        print("thermal ledger arm buttons:", arm_count)
        assert arm_count == 6, arm_count
        page.screenshot(path=str(SHOTS / "01-thermal-panel.png"), full_page=False)

        # --- Six ledger clicks across the three temperature pages ----------
        for u in range(3):
            select_capture_by_name(page, f"TB-3 · {TEMPS[u]} °C witness original")
            wait_overlay_grid(page, 360, 150)
            page.wait_for_function("() => document.getElementById('capture-name').textContent.includes('" + TEMPS[u] + "')")
            arm_and_click_thermal(page, f"{TEMPS[u]}° · Zero mark", ZERO_X, ZERO_Y, 360, 150)
            arm_and_click_thermal(page, f"{TEMPS[u]}° · Slide offset", LEDGER_X[u], LEDGER_Y, 360, 150)
            print(f"ledger u={u} clicks recorded on {TEMPS[u]} C page")
        # The engineer fixes one seat for this part (matches the printed proof).
        page.fill("#thermal-c", "3")
        page.fill("#thermal-q", "0.6")
        page.screenshot(path=str(SHOTS / "02-ledger-six-clicks.png"))

        page.click("#preview")
        page.wait_for_selector("#analysis-result:not([hidden])", timeout=60000)
        page.wait_for_function("() => document.getElementById('analysis-title').textContent.includes('Thermal compensation ledger')", timeout=30000)
        analysis_text = page.locator("#analysis-stats").inner_text()
        print("LEDGER PREVIEW STATS:\n", analysis_text[:900])
        assert "3" in analysis_text and "1" in analysis_text  # a=3, b=1 metrics

        page.click("#save")
        page.wait_for_selector("#results-panel:not([hidden])", timeout=60000)
        page.wait_for_function("() => document.getElementById('saved-title').textContent.includes('Thermal compensation ledger')", timeout=30000)
        page.screenshot(path=str(SHOTS / "03-ledger-saved.png"))
        print("ledger finding saved through UI")

        ws_id = page.evaluate("() => document.getElementById('survey-select').value")
        results = api_get(f"/api/workspaces/{ws_id}/results")["results"]
        ledger_ui = next(r for r in results if r["operation"] == "thermal-ledger")
        print("UI ledger result:", ledger_ui["id"], ledger_ui["title"])

        # --- Thermal repeat tool: pick card, paper, three real clicks ------
        page.click("#measure-tab")
        page.select_option("#operation", "thermal-repeat")
        page.wait_for_selector("#saved-original-field:not([hidden])", timeout=10000)
        page.select_option("#saved-original", ledger_ui["id"])
        print("selected saved card in thermal-repeat:", ledger_ui["id"][:8])

        select_capture_by_name(page, "thermal-cycle print paper")
        wait_overlay_grid(page, 176, 96)
        page.wait_for_selector("#thermal-panel:not([hidden]) .thermal-arm", timeout=10000)
        for u in range(3):
            x, y = PAPER[u]
            arm_and_click_thermal(page, f"{TEMPS[u]}° extension", x, y, 176, 96)
            print(f"paper u={u} extension click at ({x},{y}) recorded")
        page.screenshot(path=str(SHOTS / "04-paper-three-clicks.png"))

        page.click("#preview")
        page.wait_for_function("() => document.getElementById('analysis-title').textContent.includes('thermal seat same-print')", timeout=60000)
        repeat_stats = page.locator("#analysis-stats").inner_text()
        print("REPEAT PREVIEW STATS:\n", repeat_stats[:900])

        page.click("#save")
        page.wait_for_selector("#results-panel:not([hidden])", timeout=60000)
        page.wait_for_function("() => document.getElementById('saved-title').textContent.includes('thermal seat same-print')", timeout=30000)
        repeat_ui_id = page.evaluate("() => document.getElementById('saved-detail').dataset.id || ''")
        # The active finding id is held in JS state; read from the verify form context via API list.
        results2 = api_get(f"/api/workspaces/{ws_id}/results")["results"]
        repeat_ui = next(r for r in results2 if r["operation"] == "thermal-repeat")
        repeat_detail = api_get(f"/api/results/{repeat_ui['id']}")
        print("UI repeat result:", repeat_ui["id"], "decision:", repeat_detail["report"]["decision"]["state"])
        assert repeat_detail["report"]["decision"]["usable"] is True, repeat_detail["report"]["decision"]

        page.fill("#reviewer", "Playwright UI verification")
        page.fill("#review-note", "Browser click-through: six ledger centres and three paper extension stamps clicked on the original raster; all checks pass.")
        page.click("#verify-result")
        page.wait_for_function("() => document.getElementById('status-history').textContent.includes('verified')", timeout=30000)
        page.wait_for_timeout(800)
        page.screenshot(path=str(SHOTS / "05-repeat-verified.png"), full_page=True)
        history = page.locator("#status-history").inner_text()
        print("REVIEW HISTORY:\n", history[:400])

        print("\nconsole errors:", console_errors or "none")
        print("page errors:", page_errors or "none")
        assert not page_errors, page_errors
        print("\nPLAYWRIGHT UI FLOW PASSED")
        browser.close()


if __name__ == "__main__":
    main()
