"""Procedural original thermal-bench witnesses for the GSB-180-19 case.

The work order fixes every anchor colour and row/column.  This module paints
those anchors as real detector pixels (solid fills, no anti-aliased colour
mixing at the centres) so the colour-centre workflow reads genuine original
raster evidence.  Like ``demo.py`` these are explicitly labelled synthetic
exercise originals; a later real photo set uses the same click/card/repeat
path through the upload intake.

Chosen bench truth (the three ledger originals):
    T(u) = a + b*u with a = 3.0 mm, b = 1.0 mm  ->  3.0 / 4.0 / 5.0 mm
    ruler = 0.1 mm per original column, ledger zero column 40, witness row 58.
Adopted one compensation seat (engineer choice recorded on the card):
    c = 3.0 mm (cold knob at the measured 20 C offset), q = 0.6 mm per step
    E(u) = 3.0 + 0.6*u -> 3.0 / 3.6 / 4.2 mm.
    The 40 C middle extension equals the 3.6 mm stop cap; the 20 C end is
    signed with zero error; the 60 C end retains 0.8 mm deviation.
The independent cycle print carries exactly the brief's paper anchors:
    rows 16/33/50, zero column 30 RGB (185,160,58), extension RGBs
    (62,117,184)/(77,154,81)/(184,82,47) at columns 60/66/72, and the two
    same-body marks at (12,62) RGB (161,70,87) and (132,62) RGB (53,129,174).
"""

from datetime import datetime, timedelta, timezone
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene
from .render import png_bytes

THERMAL_SOURCE = "slidefolio-thermal-compensation-gsb18019-v1"
THERMAL_LABEL = "Thermal bench TB-3 · compensation seat (20/40/60 °C)"

COLUMN_SCALE_MM = 0.1
TEMPERATURES = (20, 40, 60)
U_VALUES = (0, 1, 2)

ZERO_RGB = (185, 160, 58)
EXTENSION_RGB = {
    0: (62, 117, 184),
    1: (77, 154, 81),
    2: (184, 82, 47),
}
BODY_MARKS = [
    {"x": 12, "y": 62, "rgb": (161, 70, 87)},
    {"x": 132, "y": 62, "rgb": (53, 129, 174)},
]
PAPER_ROWS = {0: 16, 1: 33, 2: 50}
PAPER_ZERO_COLUMN = 30
MARK_RADIUS = 4

LEDGER_WIDTH, LEDGER_HEIGHT = 360, 150
LEDGER_ZERO_COLUMN = 40
LEDGER_WITNESS_ROW = 58
LEDGER_RULER_LEFT, LEDGER_RULER_RIGHT = 20, 340

LINE_A_MM = 3.0
LINE_B_MM = 1.0
SEAT_C_MM = 3.0
SEAT_Q_MM = 0.6


def thermal_offset_mm(u):
    return LINE_A_MM + LINE_B_MM * u


def seat_extension_mm(u):
    return SEAT_C_MM + SEAT_Q_MM * u


def _base_canvas(width, height, base, seed, amplitude=2.0):
    rng = np.random.default_rng(seed)
    canvas = np.full((height, width, 3), base, dtype=float)
    noise = rng.normal(0.0, amplitude, size=(height, width, 1))
    canvas = np.clip(canvas + noise, 0, 255)
    return np.rint(canvas).astype(np.uint8)


def _metadata(name, stamp, notes):
    return Scene.read({
        "name": name,
        "captured_at": stamp.isoformat(),
        "orientation": "upright",
        "light_mode": "reflected",
        "instrument": "Thermal bench camera TB-3 (GSB-180-19 exercise original)",
        "specimen_kind": "rail-reference",
        "specimen_part": "rail-finish",
        "mm_per_pixel": COLUMN_SCALE_MM,
        "notes": notes,
    }, synthetic=True)


def ledger_image(u):
    """One independent temperature witness original."""
    temperature = TEMPERATURES[u]
    width, height = LEDGER_WIDTH, LEDGER_HEIGHT
    image = _base_canvas(width, height, (58, 66, 64), seed=18019 + u, amplitude=2.2)
    picture = Image.fromarray(image)
    draw = ImageDraw.Draw(picture)

    # Bench rail and the brushed horizontal ruler band.
    draw.rectangle((14, 40, width - 16, 96), fill=(118, 130, 124))
    draw.rectangle((LEDGER_RULER_LEFT, 50, LEDGER_RULER_RIGHT, 80), fill=(205, 198, 176))
    draw.line((LEDGER_RULER_LEFT, LEDGER_WITNESS_ROW, LEDGER_RULER_RIGHT, LEDGER_WITNESS_ROW),
              fill=(96, 100, 92), width=1)

    # Ruler ticks: one original column = 0.1 mm; major ticks every 10 columns.
    zero_x = LEDGER_ZERO_COLUMN
    for x in range(LEDGER_RULER_LEFT, LEDGER_RULER_RIGHT + 1):
        reading_mm = (x - zero_x) * COLUMN_SCALE_MM
        major = abs(round(reading_mm * 10) % 10) == 0 and x >= zero_x
        if major:
            draw.line((x, LEDGER_WITNESS_ROW, x, LEDGER_WITNESS_ROW + 12), fill=(70, 66, 54))
            draw.text((x - 4, LEDGER_WITNESS_ROW + 14), f"{int(round(reading_mm))}",
                      fill=(64, 60, 48))
        elif (x - LEDGER_RULER_LEFT) % 5 == 0:
            draw.line((x, LEDGER_WITNESS_ROW, x, LEDGER_WITNESS_ROW + 8), fill=(96, 92, 78))
        else:
            draw.line((x, LEDGER_WITNESS_ROW, x, LEDGER_WITNESS_ROW + 4), fill=(120, 116, 100))
    draw.text((LEDGER_RULER_LEFT, 84), "RULER  0.1 mm / original column", fill=(70, 74, 68))

    # Header and temperature badge.
    draw.text((12, 10), f"THERMAL BENCH TB-3  ·  {temperature} C  ·  WITNESS ROW",
              fill=(226, 232, 222))
    draw.rectangle((width - 78, 8, width - 16, 30), fill=(40, 48, 46))
    draw.text((width - 70, 12), f"{temperature} C", fill=(240, 236, 214))

    # The three real mark pairs: amber zero + temperature-coloured slide offset.
    offset_x = zero_x + int(round(thermal_offset_mm(u) / COLUMN_SCALE_MM))
    y = LEDGER_WITNESS_ROW
    draw.ellipse((zero_x - MARK_RADIUS, y - MARK_RADIUS,
                  zero_x + MARK_RADIUS - 1, y + MARK_RADIUS - 1), fill=ZERO_RGB)
    draw.ellipse((offset_x - MARK_RADIUS, y - MARK_RADIUS,
                  offset_x + MARK_RADIUS - 1, y + MARK_RADIUS - 1), fill=EXTENSION_RGB[u])
    draw.text((zero_x - 6, y - 16), "ZERO", fill=(238, 232, 200))
    draw.text((offset_x - 14, y - 16), "SLIDE", fill=(238, 232, 200))

    rgb = np.asarray(picture)
    valid = np.ones((height, width), dtype=bool)
    stamp = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc) + timedelta(hours=u * 3)
    meta = _metadata(
        f"TB-3 · {temperature} °C witness original (u={u})",
        stamp,
        f"Independent thermal bench witness row at {temperature} C; zero column {zero_x}, "
        f"offset centre column {offset_x}; ruler 0.1 mm per original column.")
    return Frame(rgb, valid, meta)


def paper_image():
    """The one independent same-grid thermal-cycle print with three real marks."""
    width, height = 176, 96
    image = _base_canvas(width, height, (238, 232, 216), seed=1801919, amplitude=1.6)
    picture = Image.fromarray(image)
    draw = ImageDraw.Draw(picture)
    draw.rectangle((0, 0, width - 1, height - 1), outline=(176, 166, 138), width=1)
    draw.text((6, 3), "THERMAL CYCLE PRINT · SAME SEAT BODY", fill=(74, 78, 72))
    draw.text((6, 11), "rows 16 / 33 / 50 · zero col 30 · 0.1 mm/col", fill=(110, 104, 88))

    # Faint column grid of the same ruler grid.
    for x in range(20, 152, 5):
        shade = (206, 198, 178) if x % 10 else (190, 182, 158)
        draw.line((x, 14, x, 72), fill=shade, width=1)

    # Seat body bar carrying the two machine-body identity marks.
    draw.rectangle((6, 56, 170, 74), fill=(94, 102, 108))
    draw.line((6, 56, 170, 56), fill=(128, 138, 142))
    for index, anchor in enumerate(BODY_MARKS):
        x, y = anchor["x"], anchor["y"]
        draw.ellipse((x - MARK_RADIUS, y - MARK_RADIUS,
                      x + MARK_RADIUS - 1, y + MARK_RADIUS - 1), fill=anchor["rgb"])
    draw.text((24, 60), "SEAT BODY", fill=(214, 220, 218))

    # Three witness rows after the thermal cycle: zero + real extension mark.
    for u in U_VALUES:
        y = PAPER_ROWS[u]
        draw.line((18, y, 150, y), fill=(196, 188, 164), width=1)
        draw.text((2, y - 5), f"{TEMPERATURES[u]}", fill=(96, 92, 78))
        zx = PAPER_ZERO_COLUMN
        ex = zx + int(round(seat_extension_mm(u) / COLUMN_SCALE_MM))
        draw.ellipse((zx - MARK_RADIUS, y - MARK_RADIUS,
                      zx + MARK_RADIUS - 1, y + MARK_RADIUS - 1), fill=ZERO_RGB)
        draw.ellipse((ex - MARK_RADIUS, y - MARK_RADIUS,
                      ex + MARK_RADIUS - 1, y + MARK_RADIUS - 1), fill=EXTENSION_RGB[u])

    draw.text((6, 82), "One paper · three real extension stamps (not end interpolation)",
              fill=(110, 104, 88))

    rgb = np.asarray(picture)
    valid = np.ones((height, width), dtype=bool)
    stamp = datetime(2026, 12, 1, 18, 30, tzinfo=timezone.utc)
    meta = _metadata(
        "TB-3 · thermal-cycle print paper (same seat body)",
        stamp,
        "Independent same-grid print after the 20->40->60 C cycle; witness rows 16,33,50; "
        "zero column 30 RGB(185,160,58); extension RGBs blue/green/rust; body marks "
        "(12,62) RGB(161,70,87) and (132,62) RGB(53,129,174).")
    return Frame(rgb, valid, meta)


def thermal_frames():
    """The full four-capture exercise set in ledger order then the print."""
    return [ledger_image(u) for u in U_VALUES] + [paper_image()]


def canonical_ledger_clicks():
    """Integer centre clicks a human/agent would place on the three originals."""
    clicks = []
    for u in U_VALUES:
        offset_x = LEDGER_ZERO_COLUMN + int(round(thermal_offset_mm(u) / COLUMN_SCALE_MM))
        clicks.append({"station": u, "role": "zero",
                        "x": LEDGER_ZERO_COLUMN, "y": LEDGER_WITNESS_ROW})
        clicks.append({"station": u, "role": "offset",
                        "x": offset_x, "y": LEDGER_WITNESS_ROW})
    return clicks


def canonical_paper_extension_clicks():
    return [
        {"u": u, "x": PAPER_ZERO_COLUMN + int(round(seat_extension_mm(u) / COLUMN_SCALE_MM)),
         "y": PAPER_ROWS[u]}
        for u in U_VALUES
    ]


def write_fixture_pngs(directory):
    from pathlib import Path
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for u in U_VALUES:
        frame = ledger_image(u)
        path = directory / f"thermal-ledger-{TEMPERATURES[u]}c.png"
        path.write_bytes(png_bytes(frame.rgb))
        paths.append(path)
    paper = paper_image()
    paper_path = directory / "thermal-cycle-print-paper.png"
    paper_path.write_bytes(png_bytes(paper.rgb))
    paths.append(paper_path)
    return paths


def png_bytes_for(frame):
    buffer = BytesIO()
    Image.fromarray(frame.rgb).save(buffer, format="PNG")
    return buffer.getvalue()
