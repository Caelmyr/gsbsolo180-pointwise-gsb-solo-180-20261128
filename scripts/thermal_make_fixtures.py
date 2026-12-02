#!/usr/bin/env python3
"""Write the GSB-180-19 thermal bench original PNG set to a directory.

These are the ordinary original-light photos used by the repeatable workflow:
three independent 20/40/60 C witness originals plus one independent same-grid
cycle print paper.  The driver and any later real-photo import reuse the same
click -> card -> save/reopen -> repeat path.

Usage:  python3 scripts/thermal_make_fixtures.py [output_dir]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slidefolio.thermal_fixture import write_fixture_pngs  # noqa: E402


def main():
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/thermal-fixtures")
    paths = write_fixture_pngs(target)
    for path in paths:
        print(path.resolve(), path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
