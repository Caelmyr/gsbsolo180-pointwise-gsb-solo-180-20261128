#!/usr/bin/env python3
"""Exercise the real HTTP API against the verified one-press data root."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

os.environ["SLIDEFOLIO_DATA"] = "/workspace/analysis/rail_press/data"
from slidefolio.web import create_app  # noqa: E402

finding = json.loads(Path("/workspace/analysis/rail_press/finding.json").read_text())
app = create_app()
client = app.test_client()

print("health:", client.get("/health").get_json())
ws = client.get(f"/api/workspaces/{finding['workspace_id']}").get_json()
print("survey:", ws["workspace"]["title"], "| captures:", len(ws["captures"]))

results = client.get(f"/api/workspaces/{finding['workspace_id']}/results").get_json()["results"]
for row in results:
    status = row["review"]["status"] if row.get("review") else "unreviewed"
    print(" result:", row["operation"], status, "|", row["title"])

for key in ("ledger_result_id", "repeat_result_id"):
    rid = finding[key]
    detail = client.get(f"/api/results/{rid}").get_json()
    layers = client.get(f"/api/results/{rid}/layers").get_json()["layers"]
    png = client.get(f"/api/results/{rid}/view.png")
    print(f"\n{key}: {rid}")
    decision = detail["review"]["decision"]
    print("  review decision:", decision["status"] if decision else "unreviewed",
          "eligible:", detail["review"]["eligibility"]["eligible"])
    print("  layers:", layers, "| png:", png.status_code, png.mimetype, len(png.data), "bytes")
    repro = client.post(f"/api/results/{rid}/reproduce", json={}).get_json()
    print("  HTTP reproduce match:", repro["match"], "| report:", repro["report_match"])

# Original detector pixels are downloadable; mask coverage retained.
cap = ws["captures"][0]["id"]
photo = client.get(f"/api/captures/{cap}/data/photo.png")
print("\noriginal photo export:", photo.status_code, photo.mimetype, len(photo.data), "bytes")
