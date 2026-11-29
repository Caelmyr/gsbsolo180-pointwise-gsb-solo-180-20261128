# Slide-code rail finish solver

`slidefolio/graycode.py` implements the exact black/white engraved-code
workflow described by the rail finish ledger. It is deliberately separate from
the image evidence tools: the inputs are the registered linear-array
measurements and native cell positions, not pixels.

## Model

- The slide is one row of `cell_count` equal-width cells. Each cell holds a
  black tooth or white ground, encoded as two distinct binary codes
  (calibration gives which value means black).
- A moving linear-array exposure covers cells `first..last` inclusive. When it
  has a reading, the calibrated linear original reading must equal the
  arithmetic mean of the covered cell codes:
  `sum(codes[first..last]) / (last-first+1) == reading`.
- An exposure with no reading is a missing acquisition. It creates **no**
  constraint and is never filled in as grey.
- A stop is one of the given landing positions; shooting it reveals a short
  clear native window `first..last`.
- An inscription is an ordered list of native cells plus the manufacturer's
  registered 0/1 string of the same length.

All arithmetic is exact (`fractions.Fraction`). A reading that cannot be an
average of the covered number of binary cells (e.g. `0.5` over three cells) is
rejected as a malformed sheet.

## Planning phase — `plan(payload)`

The constraints are compiled to CNF and solved with an exact DPLL SAT core, so
a guarantee is a proof over *every* feasible engraved line, not a guess from
the registered string.

For every inscription and every offered stop, the planner enumerates each
window projection that some feasible line can produce, then checks whether all
feasible lines sharing that projection fix the inscription to one string.

- `guaranteed_stop_ids` lists every stop that identifies the inscription no
  matter which feasible line is actually engraved.
- A failing stop includes a concrete `counterexample`: one window reading with
  at least two compatible inscription strings.
- `guaranteed_choices` / `adoptable` name the inscriptions that genuinely have
  a protecting stop, with the stop to record. If two inscriptions cannot both
  be protected by one stop, only those that can be guaranteed are adoptable —
  pick the one that holds.
- If the valid exposures already contradict each other, `consistent` is false
  and no stop is proposed.

## Repeat phase — `repeat(payload)`

The actual re-shot window is supplied as 0/1 observations, with `null` for a
native position the short window missed. The seen cells are checked on the
same engraved line as the original integrals:

- `return_mismatch` — the seen black/white cells contradict a valid integral,
  or the evidence uniquely fixes an inscription string that differs from the
  factory registration (the two cases have distinct reasons).
- `ambiguous` — at least two inscription strings remain possible; it must not
  be signed off.
- `verify` — every feasible line fixes the complete inscription to the
  factory-registered string. A window cell that was missed but whose value is
  forced by the other evidence is listed in `inferred_inscription_cells`, so a
  missed shot can still be signed when the bit is independently proven.

## Encoding

Narrow exposures use a direct "forbid every wrong black count" encoding.
Exposures wider than ten cells use a linear-size Sinz sequential unary counter
with O(width × target) clauses and auxiliary variables, so a wide half-black
exposure does not explode into exponentially many clauses. The cardinality
encoding is checked exhaustively against brute force for small widths and by
sampled extendability for wide ones.

## Running

```
python -I scripts/graycode_sheet.py plan sheet.json
python -I scripts/graycode_sheet.py repeat sheet.json repeat.json
```

Tests (23 cases, including randomized brute-force cross-validation harnesses):

```
python -I -m unittest discover -s tests -p 'test_*.py'
```
