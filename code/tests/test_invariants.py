"""Tests for the §3.5 episode-log invariant checker."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from ttc_replan.invariants import check_episode_invariants


def _row(mode: str, *, collision: int = 0) -> dict[str, object]:
    logs = [{"t": 0.5, "planning_time_ms": 2.0}]
    return {
        "schema_version": "2.0",
        "run_id": "run-1",
        "phase": "main",
        "scenario": "open",
        "tau": 1.0,
        "mode": mode,
        "seed": 11,
        "success": 0 if collision else 1,
        "collision": collision,
        "timeout": 0,
        "n_replans": 1,
        "sum_planning_time_ms": 2.0,
        "mean_planning_time_ms": 2.0,
        "initial_planning_time_ms": 20.0,
        "replan_logs": json.dumps(logs),
        "min_ttc_pre_event": 1.2,
        "min_positive_ttc": 0.4,
        "frac_finite_ttc": 0.75,
        "time_to_first_zero_ttc_s": 0.8,
        "min_predicted_path_clearance_m": 0.1,
        "min_actual_clearance_m": -0.01 if collision else 0.2,
        "footprint_overlap_observed": collision,
    }


class InvariantCheckerTests(unittest.TestCase):
    def test_valid_paired_table_passes_available_checks(self) -> None:
        rows = [_row("ET"), _row("PER", collision=1)]

        report = check_episode_invariants(
            rows, expected_per_cell=1, expected_phase="main"
        )

        self.assertTrue(report.ok, report.to_dict())
        for code in (
            "I1_UNIQUE_EPISODE_KEY",
            "I2_CELL_CARDINALITY",
            "I3_PAIRED_SEEDS",
            "I4_REPLAN_COUNT",
            "I5_REPLAN_TIME_SUM",
            "I6_INITIAL_PLAN_EXCLUDED",
            "I7_TERMINAL_OUTCOME",
            "I8_COLLISION_OVERLAP_EVIDENCE",
            "I9_DIAGNOSTIC_POLICY",
            "I12_PHASE_SEPARATION",
        ):
            self.assertIn(code, report.passed_checks)

    def test_detects_duplicate_outcome_and_replan_sum_failures(self) -> None:
        first = _row("ET")
        duplicate = dict(first)
        duplicate.update(
            {
                "success": 1,
                "collision": 1,
                "sum_planning_time_ms": 102.0,
            }
        )

        report = check_episode_invariants([first, duplicate])
        codes = {issue.code for issue in report.errors}

        self.assertIn("I1_UNIQUE_EPISODE_KEY", codes)
        self.assertIn("I5_REPLAN_TIME_SUM", codes)
        self.assertIn("I7_TERMINAL_OUTCOME", codes)

    def test_detects_initial_plan_in_replan_logs(self) -> None:
        row = _row("ET")
        row["replan_logs"] = json.dumps(
            [{"t": 0.0, "planning_time_ms": 2.0, "is_initial": True}]
        )

        report = check_episode_invariants([row])

        self.assertIn(
            "I6_INITIAL_PLAN_EXCLUDED",
            {issue.code for issue in report.errors},
        )

    def test_csv_jsonl_keys_and_aggregate_recalculation(self) -> None:
        rows = [_row("ET"), _row("PER")]
        aggregates = [
            {
                "scenario": "open",
                "tau": 1.0,
                "mode": mode,
                "n_episodes": 1,
                "collision_rate": 0.0,
                "mean_n_replans": 1.0,
                "mean_sum_planning_time_ms": 2.0,
            }
            for mode in ("ET", "PER")
        ]
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "episodes.csv"
            jsonl_path = Path(directory) / "episodes.jsonl"
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with jsonl_path.open("w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row) + "\n")

            report = check_episode_invariants(
                rows,
                csv_path=csv_path,
                jsonl_path=jsonl_path,
                aggregates=aggregates,
            )

        self.assertTrue(report.ok, report.to_dict())
        self.assertIn("I10_RAW_FORMAT_EQUIVALENCE", report.passed_checks)
        self.assertIn("I11_AGGREGATE_RECALCULATION", report.passed_checks)


if __name__ == "__main__":
    unittest.main()

