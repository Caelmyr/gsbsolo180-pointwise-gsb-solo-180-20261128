#!/usr/bin/env python3
"""Command line entry point for the exact slide-code solver.

The rail finish sheet is a JSON document with this shape::

    {
      "cell_count": 10,
      "calibration": {"black": 1, "white": 0},
      "exposures": [
        {"first": 0, "last": 1, "reading": 0.5},
        {"first": 2, "last": 4, "reading": "2/3"},
        {"first": 8, "last": 9}
      ],
      "stops": [{"stop_id": "S1", "first": 1, "last": 3}],
      "inscriptions": [
        {"name": "MARK-A", "cells": [1, 2, 3], "registered": "011"}
      ]
    }

An exposure without ``reading`` is a missing acquisition: it creates no
constraint and is never treated as a grey cell.  Readings may be JSON numbers
or exact rational strings such as ``"2/3"``.

The repeat payload adds the selected inscription and the actually re-shot
window, where ``observed`` is 0/1 or null for a missed native position::

    {
      "inscription": "MARK-A",
      "window": [
        {"cell": 1, "observed": 0},
        {"cell": 2, "observed": 1},
        {"cell": 3, "observed": null}
      ]
    }
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slidefolio.graycode import CodeSheetError, plan, repeat


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    plan_cmd = sub.add_parser("plan", help="choose a stop that guarantees an inscription")
    plan_cmd.add_argument("sheet", type=Path)
    repeat_cmd = sub.add_parser("repeat", help="verify an actual re-shot window")
    repeat_cmd.add_argument("sheet", type=Path)
    repeat_cmd.add_argument("repeat_payload", type=Path)
    args = parser.parse_args()

    payload = json.loads(Path(args.sheet).read_text(encoding="utf-8"))
    try:
        if args.phase == "plan":
            result = plan(payload)
        else:
            extra = json.loads(Path(args.repeat_payload).read_text(encoding="utf-8"))
            result = repeat({**payload, **extra})
    except CodeSheetError as exc:
        print(json.dumps({"status": "invalid_sheet", "reason": str(exc)},
                         ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
