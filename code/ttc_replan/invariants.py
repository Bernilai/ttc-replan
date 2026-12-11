"""Invariant checks for episode-level v2 experiment logs."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence


@dataclass(frozen=True)
class InvariantIssue:
    """One failed or unavailable invariant."""

    code: str
    message: str
    rows: tuple[int, ...] = ()


@dataclass
class InvariantReport:
    """Machine-readable result of checking §3.5."""

    n_episodes: int
    errors: list[InvariantIssue] = field(default_factory=list)
    warnings: list[InvariantIssue] = field(default_factory=list)
    passed_checks: list[str] = field(default_factory=list)
    skipped_checks: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_for_errors(self) -> None:
        if self.errors:
            details = "; ".join(f"{item.code}: {item.message}" for item in self.errors)
            raise ValueError(f"Episode invariant check failed: {details}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "n_episodes": self.n_episodes,
            "errors": [asdict(item) for item in self.errors],
            "warnings": [asdict(item) for item in self.warnings],
            "passed_checks": self.passed_checks,
            "skipped_checks": self.skipped_checks,
        }


def _records(table: Any) -> list[dict[str, Any]]:
    if hasattr(table, "to_dict"):
        try:
            return [dict(row) for row in table.to_dict(orient="records")]
        except TypeError:
            pass
    if isinstance(table, Mapping):
        return [dict(table)]
    return [dict(row) for row in table]


def _json_value(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return None
    return value


def _number(value: Any, default: float = math.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _flag(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def _tau(row: Mapping[str, Any]) -> Any:
    return row.get("tau", row.get("τ"))


def _cell(row: Mapping[str, Any]) -> tuple[str, float, str]:
    return str(row.get("scenario", "")), _number(_tau(row)), str(row.get("mode", ""))


def _close(left: float, right: float, tolerance: float) -> bool:
    return math.isclose(left, right, rel_tol=tolerance, abs_tol=tolerance)


def _check_file_equivalence(
    csv_path: Path, jsonl_path: Path, report: InvariantReport
) -> None:
    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        csv_rows = list(reader)
        csv_keys = set(reader.fieldnames or ())
    with jsonl_path.open(encoding="utf-8") as stream:
        json_rows = [json.loads(line) for line in stream if line.strip()]
    json_key_sets = [set(row) for row in json_rows]
    same_keys = all(keys == csv_keys for keys in json_key_sets)
    if len(csv_rows) != len(json_rows) or not same_keys:
        report.errors.append(
            InvariantIssue(
                "I10_RAW_FORMAT_EQUIVALENCE",
                "CSV and JSONL must have equal row counts and identical keys",
            )
        )
    else:
        report.passed_checks.append("I10_RAW_FORMAT_EQUIVALENCE")


def _check_aggregates(
    rows: Sequence[Mapping[str, Any]],
    aggregates: Any,
    report: InvariantReport,
    tolerance: float,
) -> None:
    published = {_cell(row): row for row in _records(aggregates)}
    grouped: dict[tuple[str, float, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(_cell(row), []).append(row)
    mismatches: list[str] = []
    for cell, part in grouped.items():
        target = published.get(cell)
        if target is None:
            mismatches.append(f"missing aggregate for {cell}")
            continue
        expected = {
            "n_episodes": float(len(part)),
            "collision_rate": sum(_flag(row.get("collision")) for row in part)
            / len(part),
            "mean_n_replans": sum(_number(row.get("n_replans")) for row in part)
            / len(part),
            "mean_sum_planning_time_ms": sum(
                _number(row.get("sum_planning_time_ms")) for row in part
            )
            / len(part),
        }
        for name, value in expected.items():
            if name in target and not _close(_number(target[name]), value, tolerance):
                mismatches.append(f"{cell} {name}")
    if mismatches:
        report.errors.append(
            InvariantIssue(
                "I11_AGGREGATE_RECALCULATION",
                "Independent aggregates differ: " + ", ".join(mismatches[:8]),
            )
        )
    else:
        report.passed_checks.append("I11_AGGREGATE_RECALCULATION")


def check_episode_invariants(
    episodes: Any,
    *,
    expected_per_cell: Optional[int | Mapping[tuple[str, float, str], int]] = None,
    default_run_id: str = "",
    csv_path: Optional[str | Path] = None,
    jsonl_path: Optional[str | Path] = None,
    aggregates: Any = None,
    expected_phase: Optional[str] = None,
    timing_tolerance: float = 1e-6,
) -> InvariantReport:
    """Check all §3.5 invariants supported by the supplied artifacts.

    Checks that require unavailable tick/replan logs, aggregate tables, or
    paired files are reported as skipped instead of being silently treated as
    passed. Call :meth:`InvariantReport.raise_for_errors` for a blocking gate.
    """

    rows = _records(episodes)
    report = InvariantReport(n_episodes=len(rows))
    if not rows:
        report.errors.append(InvariantIssue("EMPTY", "Episode table is empty"))
        return report

    # I1: unique run/scenario/tau/mode/seed keys.
    seen: dict[tuple[Any, ...], int] = {}
    duplicate_rows: list[int] = []
    for index, row in enumerate(rows):
        key = (
            row.get("run_id", default_run_id),
            row.get("scenario"),
            _tau(row),
            row.get("mode"),
            row.get("seed"),
        )
        if key in seen:
            duplicate_rows.extend((seen[key], index))
        else:
            seen[key] = index
    if duplicate_rows:
        report.errors.append(
            InvariantIssue(
                "I1_UNIQUE_EPISODE_KEY",
                "Duplicate (run_id, scenario, tau, mode, seed)",
                tuple(sorted(set(duplicate_rows))),
            )
        )
    else:
        report.passed_checks.append("I1_UNIQUE_EPISODE_KEY")

    # I2: exact cardinality for declared cells.
    counts: dict[tuple[str, float, str], int] = {}
    for row in rows:
        counts[_cell(row)] = counts.get(_cell(row), 0) + 1
    if expected_per_cell is None:
        report.skipped_checks.append("I2_CELL_CARDINALITY")
    else:
        mismatches = []
        for cell, count in counts.items():
            expected = (
                int(expected_per_cell)
                if isinstance(expected_per_cell, int)
                else int(expected_per_cell.get(cell, -1))
            )
            if count != expected:
                mismatches.append(f"{cell}: {count} != {expected}")
        if isinstance(expected_per_cell, Mapping):
            for cell in set(expected_per_cell).difference(counts):
                mismatches.append(f"{cell}: missing")
        if mismatches:
            report.errors.append(
                InvariantIssue(
                    "I2_CELL_CARDINALITY",
                    "Incorrect episode count: " + ", ".join(mismatches[:8]),
                )
            )
        else:
            report.passed_checks.append("I2_CELL_CARDINALITY")

    # I3: identical ET and PER seed sets per scenario/tau.
    pair_groups: dict[tuple[str, float], dict[str, set[Any]]] = {}
    for row in rows:
        mode = str(row.get("mode"))
        if mode in {"ET", "PER"}:
            pair_groups.setdefault(
                (str(row.get("scenario")), _number(_tau(row))),
                {"ET": set(), "PER": set()},
            )[mode].add(row.get("seed"))
    seed_mismatches = [
        key for key, modes in pair_groups.items() if modes["ET"] != modes["PER"]
    ]
    if seed_mismatches:
        report.errors.append(
            InvariantIssue(
                "I3_PAIRED_SEEDS",
                f"ET/PER seed sets differ for {seed_mismatches[:8]}",
            )
        )
    else:
        report.passed_checks.append("I3_PAIRED_SEEDS")

    # I4-I6: replan count, sum, and initial-plan exclusion.
    rows_with_logs = 0
    for index, row in enumerate(rows):
        logs = _json_value(row.get("replan_logs"))
        if not isinstance(logs, list):
            continue
        rows_with_logs += 1
        n_replans = int(_number(row.get("n_replans"), -1))
        if n_replans != len(logs):
            report.errors.append(
                InvariantIssue(
                    "I4_REPLAN_COUNT",
                    f"n_replans={n_replans}, len(replan_logs)={len(logs)}",
                    (index,),
                )
            )
        log_sum = sum(_number(item.get("planning_time_ms")) for item in logs)
        recorded_sum = _number(row.get("sum_planning_time_ms"))
        if not _close(log_sum, recorded_sum, timing_tolerance):
            report.errors.append(
                InvariantIssue(
                    "I5_REPLAN_TIME_SUM",
                    f"sum_planning_time_ms={recorded_sum}, log sum={log_sum}",
                    (index,),
                )
            )
        initial_in_replans = any(
            _flag(item.get("is_initial", False))
            or (
                "t" in item
                and _number(item.get("t"), math.inf) <= timing_tolerance
            )
            for item in logs
        )
        if initial_in_replans or (
            not logs and not _close(recorded_sum, 0.0, timing_tolerance)
        ):
            report.errors.append(
                InvariantIssue(
                    "I6_INITIAL_PLAN_EXCLUDED",
                    "Initial planning appears in post-initial replan metrics",
                    (index,),
                )
            )
    if rows_with_logs:
        for code in ("I4_REPLAN_COUNT", "I5_REPLAN_TIME_SUM", "I6_INITIAL_PLAN_EXCLUDED"):
            if not any(issue.code == code for issue in report.errors):
                report.passed_checks.append(code)
    else:
        report.skipped_checks.extend(
            ("I4_REPLAN_COUNT", "I5_REPLAN_TIME_SUM", "I6_INITIAL_PLAN_EXCLUDED")
        )

    # I7: exactly one terminal outcome.
    bad_outcomes = [
        index
        for index, row in enumerate(rows)
        if sum(_flag(row.get(name)) for name in ("success", "collision", "timeout"))
        != 1
    ]
    if bad_outcomes:
        report.errors.append(
            InvariantIssue(
                "I7_TERMINAL_OUTCOME",
                "Terminal outcomes must be mutually exclusive and exhaustive",
                tuple(bad_outcomes),
            )
        )
    else:
        report.passed_checks.append("I7_TERMINAL_OUTCOME")

    # I8: collision must have independently logged footprint overlap evidence.
    collision_rows = [
        (index, row) for index, row in enumerate(rows) if _flag(row.get("collision"))
    ]
    if not collision_rows:
        report.passed_checks.append("I8_COLLISION_OVERLAP_EVIDENCE")
    evidence_available = any(
        "footprint_overlap_observed" in row or "tick_logs" in row
        for _, row in collision_rows
    )
    unsupported_collision_rows: list[int] = []
    if collision_rows and evidence_available:
        for index, row in collision_rows:
            overlap = _flag(row.get("footprint_overlap_observed"))
            ticks = _json_value(row.get("tick_logs"))
            if isinstance(ticks, list):
                overlap = overlap or any(
                    _flag(tick.get("footprint_overlap", tick.get("collision", False)))
                    for tick in ticks
                )
            if not overlap:
                unsupported_collision_rows.append(index)
        if unsupported_collision_rows:
            report.errors.append(
                InvariantIssue(
                    "I8_COLLISION_OVERLAP_EVIDENCE",
                    "Collision lacks a tick with footprint overlap",
                    tuple(unsupported_collision_rows),
                )
            )
        else:
            report.passed_checks.append("I8_COLLISION_OVERLAP_EVIDENCE")
    elif collision_rows:
        report.skipped_checks.append("I8_COLLISION_OVERLAP_EVIDENCE")

    # I9: documented missing-event policy and explicit v2 clearance names.
    bad_diagnostics: list[int] = []
    missing_actual: list[int] = []
    for index, row in enumerate(rows):
        fraction = _number(row.get("frac_finite_ttc"))
        positive = _number(row.get("min_positive_ttc"))
        pre_event = _number(row.get("min_ttc_pre_event"))
        first_zero = _number(row.get("time_to_first_zero_ttc_s"))
        valid = (
            0.0 <= fraction <= 1.0
            and (math.isinf(positive) or positive > 0.0)
            and (math.isinf(pre_event) or pre_event > 0.0)
            and (math.isinf(first_zero) or first_zero >= 0.0)
        )
        if not valid:
            bad_diagnostics.append(index)
        if str(row.get("schema_version", "")).startswith("2"):
            if "min_predicted_path_clearance_m" not in row:
                bad_diagnostics.append(index)
            actual = _number(row.get("min_actual_clearance_m"))
            if math.isnan(actual):
                missing_actual.append(index)
    if bad_diagnostics:
        report.errors.append(
            InvariantIssue(
                "I9_DIAGNOSTIC_POLICY",
                "TTC/clearance fields violate the v2 inf/NaN/event policy",
                tuple(sorted(set(bad_diagnostics))),
            )
        )
    else:
        report.passed_checks.append("I9_DIAGNOSTIC_POLICY")
    if missing_actual:
        report.warnings.append(
            InvariantIssue(
                "I9_ACTUAL_CLEARANCE_NOT_LOGGED",
                "Actual minimum clearance is unavailable (NaN); it is not "
                "interchangeable with predicted-path clearance",
                tuple(missing_actual),
            )
        )

    # I10: CSV/JSONL row and key equivalence.
    if csv_path is not None and jsonl_path is not None:
        _check_file_equivalence(Path(csv_path), Path(jsonl_path), report)
    else:
        report.skipped_checks.append("I10_RAW_FORMAT_EQUIVALENCE")

    # I11: independently recalculate supported aggregates.
    if aggregates is None:
        report.skipped_checks.append("I11_AGGREGATE_RECALCULATION")
    else:
        _check_aggregates(rows, aggregates, report, timing_tolerance)

    # I12: phase separation.
    phases = {str(row["phase"]) for row in rows if row.get("phase") not in (None, "")}
    if expected_phase is not None and phases and phases != {expected_phase}:
        report.errors.append(
            InvariantIssue(
                "I12_PHASE_SEPARATION",
                f"Expected only phase {expected_phase!r}, found {sorted(phases)}",
            )
        )
    elif len(phases) > 1:
        report.errors.append(
            InvariantIssue(
                "I12_PHASE_SEPARATION",
                f"Multiple phases share one table: {sorted(phases)}",
            )
        )
    elif phases:
        report.passed_checks.append("I12_PHASE_SEPARATION")
    else:
        report.skipped_checks.append("I12_PHASE_SEPARATION")

    return report


def write_invariant_report(report: InvariantReport, path: str | Path) -> None:
    """Write a report suitable for a canonical run artifact."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

