"""Tests for the exact black/white slide-code constraint engine."""
import unittest

from slidefolio.graycode import (
    CodeSheetError,
    SATSolver,
    exact_ratio,
    parse_sheet,
    plan,
    repeat,
)


def sheet(*, cells=8, exposures=None, stops=None, inscriptions=None, calibration=None):
    return {
        "cell_count": cells,
        "calibration": calibration or {"black": 1, "white": 0},
        "exposures": exposures or [],
        "stops": stops or [],
        "inscriptions": inscriptions or [],
    }


class SATCoreTests(unittest.TestCase):
    def test_models_enumerate_all_assignments(self):
        rows, capped = SATSolver([], 3).models([0, 1, 2])
        self.assertEqual(len(rows), 8)
        self.assertFalse(capped)

    def test_limit_is_signalled_as_capped(self):
        rows, capped = SATSolver([], 4).models([0, 1, 2, 3], limit=5)
        self.assertEqual(len(rows), 5)
        self.assertTrue(capped)

    def test_unit_clause_and_conflicting_assumption(self):
        solver = SATSolver([[1], [-2]], 2)
        model = solver.solve()
        self.assertTrue(model[0])
        self.assertFalse(model[1])
        self.assertIsNone(solver.solve([-1]))

    def test_contradictory_clauses(self):
        self.assertIsNone(SATSolver([[1], [-1]], 1).solve())

    def test_extra_clauses_filter_models(self):
        rows, _ = SATSolver([], 2).models([0, 1], extra_clauses=[[1, 2]])
        self.assertNotIn((0, 0), rows)
        self.assertIn((1, 0), rows)


class ParsingTests(unittest.TestCase):
    def test_missing_reading_is_ignored_not_grey(self):
        parsed = parse_sheet(sheet(exposures=[{"first": 0, "last": 2}]))
        self.assertEqual(parsed.exposures, [])
        self.assertEqual(parsed.clauses, [])

    def test_non_averageable_reading_rejected(self):
        with self.assertRaises(CodeSheetError):
            parse_sheet(sheet(exposures=[{"first": 0, "last": 2, "reading": 0.5}]))

    def test_duplicate_inscription_cell_rejected(self):
        with self.assertRaises(CodeSheetError):
            parse_sheet(sheet(inscriptions=[{"name": "x", "cells": [1, 1], "registered": "01"}]))

    def test_registered_length_must_match(self):
        with self.assertRaises(CodeSheetError):
            parse_sheet(sheet(inscriptions=[{"name": "x", "cells": [1, 2], "registered": "010"}]))

    def test_exact_ratio_forms(self):
        self.assertEqual(exact_ratio("2/3"), exact_ratio(0.5) + exact_ratio("1/6"))
        with self.assertRaises(CodeSheetError):
            exact_ratio(1.2)
        with self.assertRaises(CodeSheetError):
            exact_ratio(True)


class PlanningTests(unittest.TestCase):
    def base_sheet(self):
        # 0,1 differ; cells 2,3,4 contain two black teeth; 4,5,6 one black;
        # cells 6..9 contain two black teeth. One exposure has no reading.
        return sheet(
            cells=10,
            exposures=[
                {"first": 0, "last": 1, "reading": 0.5},
                {"first": 2, "last": 4, "reading": "2/3"},
                {"first": 4, "last": 6, "reading": "1/3"},
                {"first": 6, "last": 9, "reading": 0.5},
                {"first": 8, "last": 9},
            ],
            stops=[
                {"stop_id": "S1", "first": 1, "last": 3},
                {"stop_id": "S2", "first": 5, "last": 7},
                {"stop_id": "S3", "first": 0, "last": 9},
            ],
            inscriptions=[
                {"name": "MARK-A", "cells": [1, 2, 3], "registered": "011"},
                {"name": "MARK-B", "cells": [6, 7, 8], "registered": "100"},
            ],
        )

    def test_guarantee_is_exhaustive_not_a_registration_guess(self):
        result = plan(self.base_sheet())
        self.assertTrue(result["consistent"])
        self.assertFalse(result["engraved_line_unique_without_window"])
        reports = {item["name"]: item for item in result["inscriptions"]}
        self.assertEqual(reports["MARK-A"]["guaranteed_stop_ids"], ["S1", "S3"])
        self.assertEqual(reports["MARK-B"]["guaranteed_stop_ids"], ["S3"])
        # S2 demonstrably fails with a concrete shared window / two strings.
        s2 = next(item for item in reports["MARK-A"]["stop_checks"] if item["stop_id"] == "S2")
        self.assertFalse(s2["guarantees_inscription"])
        self.assertIn("counterexample", s2)
        self.assertEqual(result["adoptable"], ["MARK-A", "MARK-B"])

    def test_full_line_window_guarantees_every_inscription(self):
        payload = self.base_sheet()
        result = plan(payload)
        for item in result["inscriptions"]:
            s3 = next(check for check in item["stop_checks"] if check["stop_id"] == "S3")
            self.assertTrue(s3["guarantees_inscription"])

    def test_contradictory_exposures_are_reported(self):
        payload = sheet(
            cells=2,
            exposures=[
                {"first": 0, "last": 0, "reading": 1},
                {"first": 0, "last": 0, "reading": 0},
            ],
            stops=[{"stop_id": "S", "first": 0, "last": 1}],
            inscriptions=[{"name": "M", "cells": [0, 1], "registered": "10"}],
        )
        result = plan(payload)
        self.assertFalse(result["consistent"])
        self.assertEqual(result["inscriptions"], [])

    def test_already_determined_inscription_needs_no_stop(self):
        payload = sheet(
            cells=2,
            exposures=[{"first": 0, "last": 1, "reading": 0}],
            stops=[{"stop_id": "S", "first": 0, "last": 1}],
            inscriptions=[{"name": "M", "cells": [0, 1], "registered": "00"}],
        )
        result = plan(payload)
        inscription = result["inscriptions"][0]
        self.assertTrue(inscription["already_determined_by_exposures"])
        self.assertEqual(inscription["feasible_strings"], ["00"])

    def test_calibration_inversion_is_honoured(self):
        payload = self.base_sheet()
        payload["calibration"] = {"black": 0, "white": 1}
        result = plan(payload)
        self.assertEqual(result["calibration"], {"black": 0, "white": 1})
        # Constraints are on codes 0/1; inverting calibration keeps feasibility.
        self.assertTrue(result["consistent"])


class RepeatTests(unittest.TestCase):
    def base_sheet(self):
        return sheet(
            cells=10,
            exposures=[
                {"first": 0, "last": 1, "reading": 0.5},
                {"first": 2, "last": 4, "reading": "2/3"},
                {"first": 4, "last": 6, "reading": "1/3"},
                {"first": 6, "last": 9, "reading": 0.5},
            ],
            inscriptions=[
                {"name": "MARK-A", "cells": [1, 2, 3], "registered": "011"},
                {"name": "MARK-B", "cells": [6, 7, 8], "registered": "100"},
            ],
        )

    def run_repeat(self, name, window):
        payload = self.base_sheet()
        payload["inscription"] = name
        payload["window"] = window
        return repeat(payload)

    def test_verify_when_all_remaining_lines_match_factory(self):
        result = self.run_repeat(
            "MARK-A",
            [{"cell": 1, "observed": 0}, {"cell": 2, "observed": 1}, {"cell": 3, "observed": 1}],
        )
        self.assertEqual(result["status"], "verify")
        self.assertEqual(result["committed_string"], "011")
        self.assertTrue(result["matches_factory_registration"])

    def test_missed_cell_can_be_signed_off_by_inference(self):
        result = self.run_repeat(
            "MARK-A",
            [
                {"cell": 1, "observed": 0},
                {"cell": 2, "observed": 1},
                {"cell": 3, "observed": None},
                {"cell": 4, "observed": 0},
            ],
        )
        self.assertEqual(result["status"], "verify")
        self.assertEqual(result["missed_window_cells"], [3])
        self.assertEqual(result["inferred_inscription_cells"], [3])
        self.assertEqual(result["committed_string"], "011")

    def test_ambiguous_when_two_strings_remain(self):
        result = self.run_repeat(
            "MARK-B",
            [{"cell": 5, "observed": 0}, {"cell": 6, "observed": 1}, {"cell": 7, "observed": 0}],
        )
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(result["feasible_strings"], ["100", "101"])
        self.assertIsNone(result["committed_string"])

    def test_window_conflicting_with_integral_is_return_mismatch(self):
        result = self.run_repeat(
            "MARK-A",
            [{"cell": 1, "observed": 0}, {"cell": 2, "observed": 0}, {"cell": 3, "observed": 0}],
        )
        self.assertEqual(result["status"], "return_mismatch")
        self.assertIn("contradict", result["reason"])

    def test_unique_but_wrong_string_is_distinct_from_ambiguous(self):
        result = self.run_repeat(
            "MARK-B",
            [{"cell": 6, "observed": 1}, {"cell": 7, "observed": 0}, {"cell": 8, "observed": 1}],
        )
        self.assertEqual(result["status"], "return_mismatch")
        self.assertEqual(result["committed_string"], "101")
        self.assertFalse(result["matches_factory_registration"])

    def test_unknown_inscription_rejected(self):
        payload = self.base_sheet()
        payload["inscription"] = "NOPE"
        payload["window"] = [{"cell": 0, "observed": 1}]
        with self.assertRaises(CodeSheetError):
            repeat(payload)


class PerformanceTests(unittest.TestCase):
    def test_twenty_four_cell_sheet_stays_exact_and_fast(self):
        # 24 cells, 12 overlapping exposures; brute force would be 2^24 lines.
        exposures = []
        for start in range(0, 24, 2):
            exposures.append({"first": start, "last": min(start + 3, 23), "reading": 0.5})
        payload = sheet(
            cells=24,
            exposures=exposures,
            stops=[{"stop_id": "S", "first": 20, "last": 23}],
            inscriptions=[{"name": "M", "cells": [20, 21, 22, 23], "registered": "0000"}],
        )
        result = plan(payload)
        self.assertTrue(result["consistent"])
        self.assertIn("M", result["adoptable"])

    def test_wide_exposure_uses_linear_counter_without_explosion(self):
        # A 16-cell exposure with reading 1/2 forces exactly 8 black cells;
        # the direct encoding would create 2^16-12870 forbidding clauses.
        payload = sheet(
            cells=16,
            exposures=[{"first": 0, "last": 15, "reading": 0.5}],
            stops=[{"stop_id": "S", "first": 0, "last": 15}],
            inscriptions=[{"name": "M", "cells": [0, 1, 2], "registered": "000"}],
        )
        parsed = parse_sheet(payload)
        # Linear counter: 16*8 auxiliary variables, far fewer clauses than naive.
        self.assertGreater(parsed.variable_count, parsed.cell_count)
        self.assertLess(len(parsed.clauses), 2000)
        # Exactly eight black cells: both nine and seven black windows are unsat.
        solver = parsed.solver()
        nine_black = [[-(cell + 1)] for cell in range(16)]
        for cell in range(9):
            nine_black[cell] = [cell + 1]
        self.assertIsNone(solver.solve([lit for clause in nine_black for lit in clause]))
        seven_black = [[-(cell + 1)] for cell in range(16)]
        for cell in range(7):
            seven_black[cell] = [cell + 1]
        self.assertIsNone(solver.solve([lit for clause in seven_black for lit in clause]))
        # An eight-black assignment is feasible.
        eight = [[-(cell + 1)] for cell in range(16)]
        for cell in range(8):
            eight[cell] = [cell + 1]
        self.assertIsNotNone(solver.solve([lit for clause in eight for lit in clause]))
        # A small stop keeps the planning enumeration tractable while still
        # exercising the linear-counter clauses built for the wide exposure.
        small = dict(payload)
        small["stops"] = [{"stop_id": "S", "first": 0, "last": 3}]
        result = plan(small)
        self.assertTrue(result["consistent"])
        self.assertFalse(result["engraved_line_unique_without_window"])


if __name__ == "__main__":
    unittest.main()
