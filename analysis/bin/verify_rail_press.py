#!/usr/bin/env python3
"""Independent re-verification through the application's own checks."""
from pathlib import Path
import json
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

from slidefolio.operations import reproduce  # noqa: E402
from slidefolio.colour import luminance_from_frame  # noqa: E402
from slidefolio.reviews import review_directory  # noqa: E402
from slidefolio.store import WorkspaceStore  # noqa: E402

ROOT = Path("/workspace/analysis/rail_press")
finding = json.loads((ROOT / "finding.json").read_text(encoding="utf-8"))
store = WorkspaceStore(str(ROOT / "data"))
ws = finding["workspace_id"]

captures = store.list_captures(ws)
result_rows = {r["operation"]: r for r in store.list_results(ws)}
ledger, repeat = (store.find_result(result_rows["rail-ledger"]["id"]),
                  store.find_result(result_rows["rail-repeat"]["id"]))

print("== captures (original mask + grid retained) ==")
for h in captures:
    frame = store.load_frame(h)
    print(f"  {h.measurement.name:18s} {frame.shape} valid={int(frame.valid.sum())} "
          f"orientation={frame.metadata.orientation} scale={frame.metadata.mm_per_pixel}")

print("\n== ledger original-face statistics (preserved) ==")
print(json.dumps(ledger.report["statistics"], indent=2))
print("guidance floor:", ledger.report["guidance"]["rail_light_floor"],
      "bounds:", ledger.report["guidance"]["bounds_xyxy"])

print("\n== application reproduction (report + every plane) ==")
for label, result in (("ledger", ledger), ("repeat", repeat)):
    check = reproduce(store, result)
    print(f"  {label}: match={check['match']} report_match={check['report_match']} "
          f"planes={[p['match'] for p in check['compared_planes']]}")

print("\n== review trail ==")
state = review_directory(store, repeat)
print("  eligible:", state["eligibility"]["eligible"], "|", state["eligibility"]["reason"])
for rec in state["history"]:
    print(f"  {rec['status']:9s} {rec['reviewer']} rev={rec['revision']} :: {rec['note']}")

print("\n== before-face cell class counts recomputed independently ==")
before = store.load_frame(captures[0])
light, valid = luminance_from_frame(before)
import numpy as np
shallow = sealed = 0
for r in range(8):
    for c in range(8):
        block = light[r*24:(r+1)*24, c*24:(c+1)*24]
        if np.median(block[valid[r*24:(r+1)*24, c*24:(c+1)*24]]) >= 0.48:
            shallow += 1
        else:
            sealed += 1
print(f"  shallow={shallow} sealed={sealed} total={shallow+sealed}")

print("\n== source binding / fingerprint integrity ==")
for label, result in (("ledger", ledger), ("repeat", repeat)):
    handles = store.verify_result_sources(result)
    print(f"  {label}: sources verified against {len(handles)} capture(s), fingerprint intact")
