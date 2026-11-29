"""Exact black/white slide-code constraint engine.

The engraved slide is one row of equal-width cells, each holding a black tooth
(code 1) or a white ground cell (code 0).  A moving linear-array exposure
averages the cells it covers; an exposure with a reading therefore gives the
exact constraint ``sum(covered cell codes) / covered count == reading``.

Everything here uses exact arithmetic and an exact DPLL SAT core, so a
guarantee is a proof over *every* feasible engraved line rather than a guess
from the manufacturer's registered string.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Iterable, Optional


class CodeSheetError(ValueError):
    """The rail finish sheet is malformed or internally contradictory."""


# --------------------------------------------------------------------------- #
# Exact numeric parsing                                                        #
# --------------------------------------------------------------------------- #
def exact_ratio(value, label="reading") -> Fraction:
    """Parse an instrument reading as an exact rational number."""
    if isinstance(value, bool):
        raise CodeSheetError(f"{label} must be numeric, not a boolean.")
    if isinstance(value, int):
        ratio = Fraction(value)
    elif isinstance(value, float):
        ratio = Fraction(value)  # exact binary expansion of the stored float
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise CodeSheetError(f"{label} is blank.")
        try:
            ratio = Fraction(text)
        except (ValueError, ZeroDivisionError) as exc:
            raise CodeSheetError(f"{label} {value!r} is not a valid number.") from exc
    else:
        raise CodeSheetError(f"{label} must be numeric.")
    if ratio < 0 or ratio > 1:
        raise CodeSheetError(f"{label} {value!r} must lie between 0 and 1.")
    return ratio


def _as_index(value, label, cell_count: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CodeSheetError(f"{label} must be a whole cell index.")
    if value < 0 or value >= cell_count:
        raise CodeSheetError(f"{label} {value} is outside the 0..{cell_count - 1} grid.")
    return value


# --------------------------------------------------------------------------- #
# SAT core: recursive DPLL with occurrence-list unit propagation               #
# --------------------------------------------------------------------------- #
_UNASSIGNED = 0
_VALUE_TRUE = 1
_VALUE_FALSE = -1


class SATSolver:
    """Exact DPLL solver over signed 1-based integer literals.

    Only the first ``decision_variables`` variables are branched on; encoding
    auxiliary variables are filled in by unit propagation, which keeps the
    search tree on the actual cell variables.
    """

    def __init__(self, clauses: Iterable[Iterable[int]], variable_count: int,
                 decision_variables: Optional[int] = None):
        self.clauses: list[list[int]] = [list(clause) for clause in clauses]
        if any(not clause for clause in self.clauses):
            raise CodeSheetError("The exposure constraints contain an empty clause.")
        self.n = variable_count
        self.decision_variables = self.n if decision_variables is None else decision_variables
        self.node_budget = 4_000_000
        self.nodes = 0
        self._values = [_UNASSIGNED] * self.n
        self._assignment_queue: list[int] = []
        # Literal occurrence lists drive queue-based unit propagation.
        self._occurrences: dict[int, list[list[int]]] = {}
        self._literal_count = {lit: 0 for lit in range(-self.n, self.n + 1)}
        for clause in self.clauses:
            for literal in clause:
                self._literal_count[literal] = self._literal_count.get(literal, 0) + 1
                self._occurrences.setdefault(literal, []).append(clause)

    def add_clauses(self, new_clauses: list[list[int]]) -> None:
        """Register additional clauses and their occurrences (for blocking)."""
        for clause in new_clauses:
            clause = list(clause)
            if not clause:
                raise CodeSheetError("The exposure constraints contain an empty clause.")
            self.clauses.append(clause)
            for literal in clause:
                self._literal_count[literal] = self._literal_count.get(literal, 0) + 1
                self._occurrences.setdefault(literal, []).append(clause)

    def _rebuild_occurrences(self) -> None:
        """Build occurrence lists used by queue-based unit propagation."""
        self._occurrences = {}
        self._literal_count = {lit: 0 for lit in range(-self.n, self.n + 1)}
        for clause in self.clauses:
            for literal in clause:
                self._literal_count[literal] = self._literal_count.get(literal, 0) + 1
                self._occurrences.setdefault(literal, []).append(clause)

    @staticmethod
    def _lit(var: int, truth: bool) -> int:
        return var + 1 if truth else -(var + 1)

    @staticmethod
    def _var_of(literal: int) -> int:
        return abs(literal) - 1

    @staticmethod
    def _neg(literal: int) -> int:
        return -literal

    def _literal_value(self, literal: int) -> int:
        value = self._values[self._var_of(literal)]
        if value == _UNASSIGNED:
            return _UNASSIGNED
        return value if literal > 0 else -value

    def _assign(self, literal: int) -> bool:
        var = self._var_of(literal)
        current = self._values[var]
        if current != _UNASSIGNED:
            expected = _VALUE_TRUE if literal > 0 else _VALUE_FALSE
            return current == expected
        self._values[var] = _VALUE_TRUE if literal > 0 else _VALUE_FALSE
        self._assignment_queue.append(literal)
        return True

    def _propagate(self) -> bool:
        """Unit propagation fixpoint using literal occurrence lists."""
        # Only clauses containing a newly assigned literal can become unit.
        pending = list(self._assignment_queue)
        self._assignment_queue.clear()
        head = 0
        while head < len(pending):
            assigned = pending[head]
            head += 1
            for clause in self._occurrences.get(self._neg(assigned), ()):
                free_literal: Optional[int] = None
                satisfied = False
                for literal in clause:
                    value = self._literal_value(literal)
                    if value == _VALUE_TRUE:
                        satisfied = True
                        break
                    if value == _UNASSIGNED:
                        if free_literal is not None:
                            free_literal = 0
                            break
                        free_literal = literal
                if satisfied:
                    continue
                if free_literal is None:
                    return False
                if free_literal != 0 and self._assign(free_literal):
                    pending.append(free_literal)
        return True

    def _new_decision_var(self) -> Optional[int]:
        best_var: Optional[int] = None
        best_score = -1
        # Prefer genuine cell variables; encoding auxiliaries are only branched
        # on once every cell is fixed (and usually propagation fixes them first).
        ordered = list(range(self.decision_variables)) + [
            var for var in range(self.decision_variables, self.n)
        ]
        for var in ordered:
            if self._values[var] != _UNASSIGNED:
                continue
            score = self._literal_count.get(var + 1, 0) + self._literal_count.get(-(var + 1), 0)
            if score > best_score:
                best_score, best_var = score, var
        return best_var

    def solve(self, assumptions: Optional[list[int]] = None) -> Optional[dict[int, bool]]:
        self._rebuild_occurrences()  # refresh occurrences for any added clauses
        self._values = [_UNASSIGNED] * self.n
        self._assignment_queue = []
        for literal in assumptions or []:
            if not self._assign(literal):
                return None
        return self._search()

    def _search(self) -> Optional[dict[int, bool]]:
        self.nodes += 1
        if self.nodes > self.node_budget:
            raise CodeSheetError("The constraint search exceeded its node budget.")
        if not self._propagate():
            return None
        var = self._new_decision_var()
        if var is None:
            return {index: value == _VALUE_TRUE for index, value in enumerate(self._values)}
        positive = self._literal_count.get(var + 1, 0) >= self._literal_count.get(-(var + 1), 0)
        for truth in (positive, not positive):
            snapshot = list(self._values)
            queued = list(self._assignment_queue)
            self._values[var] = _VALUE_TRUE if truth else _VALUE_FALSE
            self._assignment_queue = [self._lit(var, truth)]
            found = self._search()
            if found is not None:
                return found
            self._values = snapshot
            self._assignment_queue = queued
        return None

    def models(self, variables: Optional[list[int]] = None, limit: Optional[int] = None,
               assumptions: Optional[list[int]] = None,
               extra_clauses: Optional[list[list[int]]] = None) -> tuple[list[tuple[int, ...]], bool]:
        """Enumerate distinct projections of models onto ``variables``.

        Returns ``(projections, capped)`` where ``capped`` is true only when the
        requested limit was reached, so callers know the enumeration may be partial.
        """
        watch = list(range(self.decision_variables)) if variables is None else list(variables)
        seen: set[tuple[int, ...]] = set()
        block_clauses: list[list[int]] = list(extra_clauses or [])
        base_count = len(self.clauses)
        if block_clauses:
            self.add_clauses(block_clauses)

        def restore() -> None:
            del self.clauses[base_count:]
            self._rebuild_occurrences()

        guard = 0
        while limit is None or len(seen) < limit:
            guard += 1
            if guard > self.node_budget:
                restore()
                raise CodeSheetError("The model enumeration exceeded its budget.")
            model = self.solve(assumptions)
            if model is None:
                restore()
                return sorted(seen), False
            projection = tuple(1 if model[var] else 0 for var in watch)
            seen.add(projection)
            # Block every model with this projection on the watched variables.
            block = [self._lit(var, not model[var]) for var in watch]
            block_clauses.append(block)
            self.add_clauses([block])
        restore()
        return sorted(seen), True


# --------------------------------------------------------------------------- #
# Sheet model                                                                  #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Exposure:
    first: int
    last: int
    reading: Fraction
    raw: object = None

    @property
    def cells(self) -> list[int]:
        return list(range(self.first, self.last + 1))

    @property
    def width(self) -> int:
        return self.last - self.first + 1


@dataclass(frozen=True)
class Stop:
    stop_id: str
    first: int
    last: int

    @property
    def cells(self) -> list[int]:
        return list(range(self.first, self.last + 1))


@dataclass(frozen=True)
class Inscription:
    name: str
    cells: tuple[int, ...]
    registered: str


@dataclass
class CodeSheet:
    cell_count: int
    black_code: int
    white_code: int
    exposures: list[Exposure]
    stops: list[Stop]
    inscriptions: list[Inscription]
    clauses: list[list[int]] = field(default_factory=list)
    variable_count: int = 0

    def solver(self) -> SATSolver:
        return SATSolver(self.clauses, self.variable_count or self.cell_count, self.cell_count)

    def literal(self, cell: int, bit: int) -> int:
        return cell + 1 if bit == 1 else -(cell + 1)

    def assumptions_from_window(self, cells: Iterable[int], bits: Iterable[Optional[int]]) -> list[int]:
        assumptions: list[int] = []
        for cell, bit in zip(cells, bits):
            if bit is None:
                continue  # a missed native position gives no constraint
            if bit not in (0, 1):
                raise CodeSheetError(f"Observed cell {cell} must be 0, 1 or null (missed).")
            assumptions.append(self.literal(cell, bit))
        return assumptions


# Exposures no wider than this use the direct "forbid every wrong assignment"
# encoding; wider ones use the linear sequential counter to avoid exponential
# clause growth (e.g. a 20-cell mean would otherwise need a million clauses).
_DIRECT_ENCODING_LIMIT = 10


def _naive_clause_count(width: int, target: int) -> int:
    from itertools import combinations

    return sum(1 for black_count in range(width + 1)
               if black_count != target for _ in combinations(range(width), black_count))


def _exact_count_clauses(cell_literals: list[int], target: int, next_variable: int) -> tuple[list[list[int]], int]:
    """Exact-cardinality constraint via a Sinz sequential unary counter.

    Auxiliary variable ``r[i, j]`` means "among the first i+1 cell literals, at
    least j are true".  The encoding uses O(n*k) clauses instead of the
    exponential naive set of forbidding clauses.
    """
    width = len(cell_literals)
    if target == 0:
        return [[-literal] for literal in cell_literals], next_variable
    if target == width:
        return [[literal] for literal in cell_literals], next_variable

    def r_literal(i: int, j: int) -> int:
        # i in 0..width-1, j in 1..target (1-based SAT literal numbering).
        index = next_variable + i * target + (j - 1)
        return index + 1

    end_variable = next_variable + width * target
    x = cell_literals
    clauses: list[list[int]] = []
    # Base prefix i = 0: r[0,1] is exactly x[0]; r[0,j] for j>=2 are impossible.
    clauses.append([-x[0], r_literal(0, 1)])
    clauses.append([x[0], -r_literal(0, 1)])
    for j in range(2, target + 1):
        clauses.append([-r_literal(0, j)])
    for i in range(1, width):
        for j in range(1, target + 1):
            # r[i-1,j] -> r[i,j]
            clauses.append([-r_literal(i - 1, j), r_literal(i, j)])
            # x[i] and r[i-1,j-1] -> r[i,j] (r[i-1,0] is treated as true)
            tail = r_literal(i, j)
            if j == 1:
                clauses.append([-x[i], tail])
            else:
                clauses.append([-x[i], -r_literal(i - 1, j - 1), tail])
            # r[i,j] -> x[i] or r[i-1,j]: a register cannot be active unless a
            # cell is black here or the count was already reached earlier.
            clauses.append([-tail, x[i], r_literal(i - 1, j)])
            if j >= 2:
                # r[i,j] -> r[i-1,j] or r[i-1,j-1]: reaching count j here needs
                # count j-1 in the prior prefix when it arrives via x[i].
                clauses.append([-tail, r_literal(i - 1, j), r_literal(i - 1, j - 1)])
        # At-most target: x[i] -> not r[i-1,target]
        clauses.append([-x[i], -r_literal(i - 1, target)])
    # At-least target over the whole prefix.
    clauses.append([r_literal(width - 1, target)])
    return clauses, end_variable


def _exposure_clauses(exposure: Exposure, next_variable: int) -> tuple[list[list[int]], int]:
    """Encode the exact-mean equation, choosing a compact CNF encoding."""
    cells = exposure.cells
    width = len(cells)
    required_black = exposure.reading * width
    if required_black.denominator != 1:
        raise CodeSheetError(
            f"Exposure {exposure.first}..{exposure.last} reading {exposure.reading} "
            f"cannot be an average of {width} binary cells."
        )
    target = required_black.numerator
    if not 0 <= target <= width:
        raise CodeSheetError(f"Exposure {exposure.first}..{exposure.last} demands {target} black cells.")
    cell_literals = [cell + 1 for cell in cells]

    if target in (0, width) or (
        width <= _DIRECT_ENCODING_LIMIT
        and _naive_clause_count(width, target) <= 6 * width * width
    ):
        if target == 0:
            return [[-literal] for literal in cell_literals], next_variable
        if target == width:
            return [[literal] for literal in cell_literals], next_variable

        def forbidden(choices: tuple[int, ...]) -> list[int]:
            chosen = set(choices)
            return [-(cell + 1) if cell in chosen else (cell + 1) for cell in cells]

        from itertools import combinations

        clauses = [
            forbidden(choices)
            for black_count in range(width + 1)
            if black_count != target
            for choices in combinations(cells, black_count)
        ]
        return clauses, next_variable

    return _exact_count_clauses(cell_literals, target, next_variable)


def parse_sheet(payload: dict) -> CodeSheet:
    if not isinstance(payload, dict):
        raise CodeSheetError("The rail finish sheet must be a JSON object.")
    cell_count = payload.get("cell_count")
    if isinstance(cell_count, bool) or not isinstance(cell_count, int) or cell_count < 1:
        raise CodeSheetError("cell_count must be a positive integer.")

    calibration = payload.get("calibration", {})
    if not isinstance(calibration, dict):
        raise CodeSheetError("calibration must be an object.")
    black = calibration.get("black", 1)
    white = calibration.get("white", 0)
    if black not in (0, 1) or white not in (0, 1) or black == white:
        raise CodeSheetError("calibration must give two distinct binary codes for black and white.")

    exposures: list[Exposure] = []
    clauses: list[list[int]] = []
    next_variable = cell_count  # auxiliary SAT variables start after the cells
    for position, item in enumerate(payload.get("exposures", [])):
        if not isinstance(item, dict):
            raise CodeSheetError(f"exposure #{position} must be an object.")
        first = _as_index(item.get("first"), f"exposure #{position} first cell", cell_count)
        last = _as_index(item.get("last"), f"exposure #{position} last cell", cell_count)
        if first > last:
            raise CodeSheetError(f"exposure #{position} first cell cannot exceed its last cell.")
        reading = item.get("reading")
        if reading is None:
            continue  # missing reading: no constraint, never treated as grey
        ratio = exact_ratio(reading, f"exposure #{position} reading")
        exposure = Exposure(first, last, ratio, reading)
        exposures.append(exposure)
        extra, next_variable = _exposure_clauses(exposure, next_variable)
        clauses.extend(extra)

    stops: list[Stop] = []
    seen_stop_ids: set[str] = set()
    for position, item in enumerate(payload.get("stops", [])):
        if not isinstance(item, dict):
            raise CodeSheetError(f"stop #{position} must be an object.")
        stop_id = str(item.get("stop_id", f"stop-{position}"))
        if stop_id in seen_stop_ids:
            raise CodeSheetError(f"duplicate stop id {stop_id!r}.")
        seen_stop_ids.add(stop_id)
        first = _as_index(item.get("first"), f"stop {stop_id} first cell", cell_count)
        last = _as_index(item.get("last"), f"stop {stop_id} last cell", cell_count)
        if first > last:
            raise CodeSheetError(f"stop {stop_id} first cell cannot exceed its last cell.")
        stops.append(Stop(stop_id, first, last))

    inscriptions: list[Inscription] = []
    seen_names: set[str] = set()
    for position, item in enumerate(payload.get("inscriptions", [])):
        if not isinstance(item, dict):
            raise CodeSheetError(f"inscription #{position} must be an object.")
        name = str(item.get("name", f"inscription-{position}"))
        if name in seen_names:
            raise CodeSheetError(f"duplicate inscription name {name!r}.")
        seen_names.add(name)
        raw_cells = item.get("cells")
        if not isinstance(raw_cells, list) or not raw_cells:
            raise CodeSheetError(f"inscription {name} must list at least one native cell.")
        cells = tuple(_as_index(value, f"inscription {name} cell", cell_count) for value in raw_cells)
        if len(set(cells)) != len(cells):
            raise CodeSheetError(f"inscription {name} repeats a native cell.")
        registered = item.get("registered")
        if not isinstance(registered, str) or len(registered) != len(cells) or any(ch not in "01" for ch in registered):
            raise CodeSheetError(
                f"inscription {name} registered string must be a {len(cells)}-character 0/1 string."
            )
        inscriptions.append(Inscription(name, cells, registered))

    return CodeSheet(cell_count, black, white, exposures, stops, inscriptions, clauses, next_variable)


# --------------------------------------------------------------------------- #
# Planning: which stop genuinely guarantees which inscription                  #
# --------------------------------------------------------------------------- #
def _projection_strings(solver: SATSolver, variables: list[int], limit: int,
                        assumptions: Optional[list[int]] = None) -> tuple[list[str], bool]:
    rows, capped = solver.models(variables, limit, assumptions)
    return ["".join(str(bit) for bit in row) for row in rows], capped


def plan(payload: dict, *, enum_limit: int = 4096) -> dict:
    sheet = parse_sheet(payload)
    solver = sheet.solver()
    witness = solver.solve()
    if witness is None:
        return {
            "phase": "plan",
            "consistent": False,
            "reason": "The valid integral exposures contradict one another; no engraved line satisfies them.",
            "stops": [],
            "inscriptions": [],
        }

    # Is the whole engraved line already pinned down by the exposures?
    full_rows, _ = solver.models(list(range(sheet.cell_count)), 2)
    line_unique = len(full_rows) == 1

    inscription_reports = []
    guaranteed_choices: list[dict] = []
    for inscription in sheet.inscriptions:
        variables = list(inscription.cells)
        strings, capped = _projection_strings(solver, variables, enum_limit)
        stop_reports = []
        for stop in sheet.stops:
            window_vars = stop.cells
            window_strings, window_capped = _projection_strings(solver, window_vars, enum_limit)
            guaranteed = True
            shared: Optional[dict[str, str]] = None
            for projection in window_strings:
                assumptions = [
                    sheet.literal(cell, int(bit)) for cell, bit in zip(window_vars, projection)
                ]
                full_strings, _ = _projection_strings(solver, variables, enum_limit, assumptions)
                if len(set(full_strings)) != 1:
                    guaranteed = False
                    shared = {
                        "window_projection": projection,
                        "compatible_inscription_strings": full_strings,
                    }
                    break
            report = {
                "stop_id": stop.stop_id,
                "window_cells": window_vars,
                "guarantees_inscription": guaranteed,
                "possible_window_readings": window_strings,
                "window_enumeration_capped": window_capped,
            }
            if shared is not None:
                report["counterexample"] = shared
            stop_reports.append(report)
        guaranteed_stops = [report["stop_id"] for report in stop_reports if report["guarantees_inscription"]]
        report = {
            "name": inscription.name,
            "cells": list(inscription.cells),
            "registered": inscription.registered,
            "feasible_strings": strings,
            "string_enumeration_capped": capped,
            "already_determined_by_exposures": len(strings) == 1,
            "guaranteed_stop_ids": guaranteed_stops,
            "stop_checks": stop_reports,
        }
        inscription_reports.append(report)
        if guaranteed_stops:
            guaranteed_choices.append(
                {"inscription": inscription.name, "stop_id": guaranteed_stops[0],
                 "all_guaranteed_stop_ids": guaranteed_stops}
            )

    return {
        "phase": "plan",
        "consistent": True,
        "cell_count": sheet.cell_count,
        "calibration": {"black": sheet.black_code, "white": sheet.white_code},
        "valid_exposures": [
            {"first": item.first, "last": item.last, "cells": item.cells,
             "reading": str(item.reading), "raw_reading": item.raw}
            for item in sheet.exposures
        ],
        "engraved_line_unique_without_window": line_unique,
        "inscriptions": inscription_reports,
        "guaranteed_choices": guaranteed_choices,
        "adoptable": [choice["inscription"] for choice in guaranteed_choices],
    }


# --------------------------------------------------------------------------- #
# Repeat: verify the actual short re-shot window against the integrals         #
# --------------------------------------------------------------------------- #
def _parse_repeat_window(sheet: CodeSheet, payload: dict) -> tuple[list[int], list[Optional[int]], list[int]]:
    window = payload.get("window")
    if not isinstance(window, list) or not window:
        raise CodeSheetError("repeat window must be a non-empty list of cell observations.")
    cells: list[int] = []
    bits: list[Optional[int]] = []
    for position, item in enumerate(window):
        if not isinstance(item, dict):
            raise CodeSheetError(f"window observation #{position} must be an object.")
        cell = _as_index(item.get("cell"), f"window observation #{position} cell", sheet.cell_count)
        bit = item.get("observed")
        if bit is not None and bit not in (0, 1):
            raise CodeSheetError(f"window observation at cell {cell} must be 0, 1 or null.")
        cells.append(cell)
        bits.append(None if bit is None else int(bit))
    if len(set(cells)) != len(cells):
        raise CodeSheetError("the repeat window lists a native cell more than once.")
    observed_cells = [cell for cell, bit in zip(cells, bits) if bit is not None]
    return cells, bits, observed_cells


def repeat(payload: dict, *, enum_limit: int = 4096) -> dict:
    sheet = parse_sheet(payload)
    name = payload.get("inscription")
    matches = [item for item in sheet.inscriptions if item.name == name]
    if not matches:
        raise CodeSheetError(f"inscription {name!r} is not on this sheet.")
    inscription = matches[0]
    window_cells, window_bits, observed_cells = _parse_repeat_window(sheet, payload)

    solver = sheet.solver()
    assumptions = sheet.assumptions_from_window(window_cells, window_bits)

    baseline = solver.solve()
    if baseline is None:
        return {
            "phase": "repeat",
            "inscription": inscription.name,
            "status": "contradiction",
            "reason": "The exposure integrals already contradict one another before re-shooting.",
        }

    observed_model = solver.solve(assumptions)
    if observed_model is None:
        return {
            "phase": "repeat",
            "inscription": inscription.name,
            "status": "return_mismatch",
            "reason": "The seen black/white cells contradict at least one valid integral exposure.",
            "observed_cells": observed_cells,
        }

    variables = list(inscription.cells)
    strings, capped = _projection_strings(solver, variables, enum_limit, assumptions)
    if capped:
        # The projection cap was hit: settle the exact registered-vs-other
        # question by adding clauses that forbid the factory string directly.
        forbid_registered = [
            [sheet.literal(cell, 0 if bit == "1" else 1)]
            for cell, bit in zip(variables, inscription.registered)
        ]
        differing_rows, differing_capped = solver.models(
            variables, 1, assumptions, forbid_registered
        )
        if differing_rows:
            other = "".join(str(bit) for bit in differing_rows[0])
            strings = sorted(set(strings) | {other})
        else:
            strings = [inscription.registered]
    strings = sorted(set(strings))

    registered = inscription.registered
    observed_in_inscription = {
        cell: bit for cell, bit in zip(window_cells, window_bits)
        if bit is not None and cell in inscription.cells
    }
    inferred_cells = [
        cell for cell in inscription.cells
        if cell not in observed_in_inscription and len(strings) == 1
    ]
    if len(strings) == 1 and strings[0] == registered:
        status = "verify"
        reason = "Every feasible engraved line fixes the full inscription to the factory string."
    elif len(strings) == 1:
        status = "return_mismatch"
        reason = "The evidence fixes the inscription to a string that differs from the factory registration."
    else:
        status = "ambiguous"
        reason = "Two or more inscription strings remain possible after the re-shot window."

    # Full-line uniqueness under the new evidence.
    full_models, _ = solver.models(list(range(sheet.cell_count)), 2, assumptions)
    full_line_unique = len(full_models) == 1
    return {
        "phase": "repeat",
        "inscription": inscription.name,
        "cells": list(inscription.cells),
        "registered": registered,
        "status": status,
        "reason": reason,
        "observed_cells": observed_cells,
        "missed_window_cells": [cell for cell, bit in zip(window_cells, window_bits) if bit is None],
        "directly_seen_inscription_cells": sorted(observed_in_inscription),
        "inferred_inscription_cells": inferred_cells,
        "feasible_strings": strings,
        "string_enumeration_capped": capped,
        "full_engraved_line_unique": full_line_unique,
        "committed_string": strings[0] if len(strings) == 1 else None,
        "matches_factory_registration": strings == [registered],
    }
