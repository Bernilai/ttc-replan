"""Run calibration, validation, and gated main experiment sweeps.

Uses D* Lite for every episode. Calibrates a PER period per (scenario, tau), validates the 0.95-1.05 rate band, then runs paired ET/PER main (including the H1–H3 main confirmatory grid).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

from .dstar_lite import DStarLite
from .invariants import check_episode_invariants, write_invariant_report
from .matching import (
    pooled_rate,
    validation_passed,
    write_matching_reports,
)
from .reproducibility import git_state, process_memory_snapshot
from .scenarios import get_scenario
from .schema import EPISODE_SCHEMA_VERSION
from .simulator import (
    DStarLitePlannerAdapter,
    SimulationMode,
    SimulatorConfig,
    load_config,
    run_episode,
)


ROOT = Path(__file__).resolve().parents[1]
EPISODE_COLUMNS = (
    "schema_version",
    "run_id",
    "phase",
    "scenario",
    "tau",
    "mode",
    "seed",
    "success",
    "collision",
    "footprint_overlap_observed",
    "timeout",
    "elapsed_s",
    "n_replans",
    "sum_planning_time_ms",
    "mean_planning_time_ms",
    "initial_planning_time_ms",
    "path_length_final",
    "min_clearance",
    "min_predicted_path_clearance_m",
    "min_actual_clearance_m",
    "min_ttc",
    "min_ttc_pre_event",
    "min_positive_ttc",
    "frac_finite_ttc",
    "time_to_first_zero_ttc_s",
    "clearance_violation",
    "expanded_nodes_sum",
    "expanded_nodes_mean",
    "time_to_first_replan_s",
    "inter_replan_intervals_s",
    "ttc_at_replan_s",
    "mean_inter_replan_interval_s",
    "mean_ttc_at_replan_s",
    "fraction_replans_ttc_0_to_1_s",
    "matching_iteration",
    "replan_logs",
)


def load_seeds(path: Path | str) -> list[int]:
    """Load one integer seed per non-empty, non-comment line."""

    values: list[int] = []
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        value = line.split("#", 1)[0].strip()
        if not value:
            continue
        try:
            values.append(int(value))
        except ValueError as exc:
            raise ValueError(f"Invalid seed on line {line_number}: {value!r}") from exc
    if not values:
        raise ValueError(f"No seeds found in {path}")
    if len(values) != len(set(values)):
        raise ValueError("Seed file contains duplicates")
    return values


def role_seed(role: str, index: int) -> int:
    """Positive 31-bit seed from SHA-256 of ``ttc-replan-v2:{role}:{index}``."""

    if index < 0:
        raise ValueError("seed index must be non-negative")
    digest = hashlib.sha256(f"ttc-replan-v2:{role}:{index}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def generate_disjoint_role_seeds(
    role: str, count: int, reserved: set[int]
) -> tuple[list[int], list[int]]:
    """Draw ``count`` role seeds, skipping values already reserved.

    Indices start at 0 and increase by one. A candidate is rejected when it
    collides with ``reserved`` or with a seed already kept for this role.
    The returned rejection list contains those source indices. Cycle-2 files
    use roles ``calibration-c2`` and ``validation-v2``. Cycle-3 files use
    ``calibration-c3`` and ``validation-v3``. Each validation draw adds that
    cycle's calibration seeds to the reserved set.
    """

    if count < 1:
        raise ValueError("seed count must be positive")
    seeds: list[int] = []
    rejected: list[int] = []
    index = 0
    while len(seeds) < count:
        if index > count * 100 + 1000:
            raise RuntimeError(f"Could not draw {count} disjoint seeds for {role}")
        candidate = role_seed(role, index)
        if candidate in reserved or candidate in seeds:
            rejected.append(index)
        else:
            seeds.append(candidate)
        index += 1
    return seeds, rejected


# Cycle-1 and pilot files are frozen. Cycle 2 must not reuse them.
RESERVED_SEED_FILES = (
    ("calibration", "configs/seeds_calibration.txt"),
    ("validation", "configs/seeds_validation.txt"),
    ("main", "configs/seeds_main.txt"),
    ("pilot", "configs/seeds_pilot.txt"),
)


def load_reserved_seeds() -> dict[str, set[int]]:
    """Load the frozen C, V, M, and pilot seed sets."""

    return {
        role: set(load_seeds(ROOT / relative))
        for role, relative in RESERVED_SEED_FILES
    }


def assert_cycle2_seeds_disjoint(seed_sets: Mapping[str, Sequence[int]]) -> None:
    """Reject cycle-2 C/V seeds that touch frozen C, V, M, or pilot seeds.

    The main file is the frozen main set, so it is not compared with itself.
    It is still required to stay clear of frozen calibration, validation, and
    pilot seeds. Overlap among the loaded cycle-2 roles is checked separately.
    """

    reserved = load_reserved_seeds()
    reserved_union = set().union(*reserved.values())
    for role, values in seed_sets.items():
        if role == "main":
            pool = reserved_union - reserved.get("main", set())
            label = "cycle-1 calibration, validation, and pilot"
        else:
            pool = reserved_union
            label = "cycle-1 C/V/M and pilot"
        overlap = set(values) & pool
        if overlap:
            preview = ", ".join(str(seed) for seed in sorted(overlap)[:5])
            raise ValueError(f"Cycle-2 {role} seeds overlap {label}: {preview}")


# Cycle 3 also stays clear of the cycle-2 batches. Main remains the frozen file.
WAVE3_RESERVED_SEED_FILES = RESERVED_SEED_FILES + (
    ("calibration-c2", "configs/seeds_matching_wave2_calibration.txt"),
    ("validation-v2", "configs/seeds_matching_wave2_validation.txt"),
)


def load_wave3_reserved_seeds() -> dict[str, set[int]]:
    """Load pilot, cycle-1 C/V/M, and cycle-2 C2/V2 seeds."""

    return {
        role: set(load_seeds(ROOT / relative))
        for role, relative in WAVE3_RESERVED_SEED_FILES
    }


def assert_wave3_seeds_disjoint(seed_sets: Mapping[str, Sequence[int]]) -> None:
    """Reject matching-wave-3 C/V seeds that touch an earlier reserved batch.

    The loaded main file is checked against every reserved batch except
    itself. Overlap among wave-3 calibration, validation, and main is
    checked separately.
    """

    reserved = load_wave3_reserved_seeds()
    reserved_union = set().union(*reserved.values())
    for role, values in seed_sets.items():
        if role == "main":
            pool = reserved_union - reserved.get("main", set())
            label = "pilot, matching-wave-1 C/V, and matching-wave-2 C/V"
        else:
            pool = reserved_union
            label = "pilot, matching-wave-1 C/V/M, and matching-wave-2 C/V"
        overlap = set(values) & pool
        if overlap:
            preview = ", ".join(str(seed) for seed in sorted(overlap)[:5])
            raise ValueError(f"Matching-wave-3 {role} seeds overlap {label}: {preview}")


def resolve_matching_cycle(
    raw_config: Mapping[str, Any], args: argparse.Namespace
) -> int:
    """Return 1, 2, or 3. ``--matching-cycle`` overrides ``matching.cycle``."""

    configured = raw_config.get("matching", {}).get("cycle", 1)
    selected = configured if args.matching_cycle is None else args.matching_cycle
    cycle = int(selected)
    if cycle not in (1, 2, 3):
        raise ValueError("matching.cycle must be 1, 2, or 3")
    return cycle


def cell_failed_all_three_cycles(
    passed_now: bool, prior_passed: Sequence[bool | None]
) -> bool:
    """True when this cycle failed and every earlier cycle also failed.

    ``None`` means that earlier cycle has no record for the cell, which is
    not enough to call a triple failure.
    """

    if passed_now or not prior_passed:
        return False
    return all(flag is False for flag in prior_passed)


def wave3_main_clearance(
    quality: Sequence[Mapping[str, Any]],
    *,
    development_scenarios: Sequence[str],
    tau_levels: Sequence[float],
    min_passed: int = 18,
) -> dict[str, Any]:
    """Apply the pre-registered matching-wave-3 main rule to validation quality rows.

    The decision uses only the point-ratio ``accepted`` flag. Restricted main
    is cleared when at least ``min_passed`` cells pass, or when every
    development scenario passes at every supplied tau. All-pairs acceptance
    remains a separate full-main flag. Fewer than half the reported cells
    requires a protocol redesign and does not widen the band.
    """

    def _passed(row: Mapping[str, Any]) -> bool:
        return int(row["accepted"]) == 1

    def _entry(row: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "scenario": str(row["scenario"]),
            "tau": float(row["tau"]),
            "ratio": float(row["ratio_r_per_over_r_et"]),
        }

    confirmatory = [_entry(row) for row in quality if _passed(row)]
    excluded = [_entry(row) for row in quality if not _passed(row)]
    n_pairs = len(list(quality))
    n_passed = len(confirmatory)

    def _covers(scenario: str, tau: float) -> bool:
        return any(
            str(row["scenario"]) == scenario
            and math.isclose(float(row["tau"]), float(tau), rel_tol=0.0, abs_tol=1e-9)
            and _passed(row)
            for row in quality
        )

    development_fully_passed = bool(development_scenarios) and bool(tau_levels) and all(
        _covers(scenario, tau)
        for scenario in development_scenarios
        for tau in tau_levels
    )
    full_main = n_pairs > 0 and n_passed == n_pairs
    redesign = n_pairs > 0 and n_passed * 2 < n_pairs
    restricted = (n_passed >= int(min_passed) or development_fully_passed) and not full_main
    return {
        "cleared": bool(restricted),
        "full_main_cleared": bool(full_main),
        "protocol_redesign_required": bool(redesign),
        "n_pairs": n_pairs,
        "n_passed": n_passed,
        "min_passed_for_restricted_main": int(min_passed),
        "development_scenarios": [str(name) for name in development_scenarios],
        "development_scenarios_fully_passed": bool(development_fully_passed),
        "confirmatory_pairs": confirmatory,
        "excluded_pairs": excluded,
        "rule": (
            "Restricted main requires at least 18 matching-wave-3 point-ratio passes, "
            "or every development scenario inside 0.95-1.05 at every tau. "
            "Confirmatory cells are the passes. Fewer than half the cells "
            "requires a protocol redesign. The band is not widened."
        ),
    }


# Named cells for the H1–H3 main confirmatory grid.
# Automatic matching-wave-3 clearance is a separate rule and stays at 18 passes.
MAIN_CONFIRMATORY_CELLS: tuple[tuple[str, float], ...] = (
    ("open-crossing", 1.5),
    ("open-crossing", 2.5),
    ("open-crossing", 4.0),
    ("maze-office", 0.3),
    ("maze-office", 0.6),
    ("maze-office", 1.5),
    ("maze-office", 2.5),
    ("maze-office", 4.0),
    ("corridor-hard", 0.3),
    ("corridor-hard", 0.6),
    ("corridor-hard", 1.0),
    ("corridor-hard", 1.5),
    ("corridor-hard", 2.5),
    ("corridor-hard", 4.0),
)
MAIN_CONFIRMATORY_EXCLUDED_CELLS: tuple[tuple[str, float], ...] = (
    ("open-crossing", 0.3),
    ("open-crossing", 0.6),
    ("open-crossing", 1.0),
    ("maze-office", 1.0),
    ("heldout-intersection-cut-in", 0.3),
    ("heldout-intersection-cut-in", 0.6),
    ("heldout-intersection-cut-in", 1.0),
    ("heldout-intersection-cut-in", 1.5),
    ("heldout-intersection-cut-in", 2.5),
    ("heldout-intersection-cut-in", 4.0),
)


def _pair_key(scenario: str, tau: float) -> tuple[str, float]:
    return (str(scenario), _tau_key(float(tau)))


def assert_main_confirmatory_invocation(
    *,
    cycle: int,
    phase: str,
    is_full: bool,
    force_main: bool,
) -> None:
    """Refuse a main-confirmatory launch that could start the 24-cell main."""

    if cycle != 3 or phase != "main" or not is_full or force_main:
        raise RuntimeError(
            "Main confirmatory requires --full --phase main "
            "--matching-cycle 3 and refuses --force-main. "
            "The 24-cell main stays blocked, and 0.95-1.05 is not widened."
        )


def main_confirmatory_whitelist(
    flags: Mapping[str, Any],
) -> list[tuple[str, float]]:
    """Return the 14 adopted confirmatory cells, or refuse the flags file.

    Confirmatory membership has to match the named whitelist exactly.
    A cell outside that list cannot be marked confirmatory here. Held-out
    stays in the file as a non-confirmatory triple failure.
    """

    cells = flags.get("cells")
    if not isinstance(cells, list):
        raise ValueError("analysis_flags.json must contain a cells list")
    expected = {
        _pair_key(scenario, tau): (scenario, float(tau))
        for scenario, tau in MAIN_CONFIRMATORY_CELLS
    }
    excluded = {
        _pair_key(scenario, tau): (scenario, float(tau))
        for scenario, tau in MAIN_CONFIRMATORY_EXCLUDED_CELLS
    }
    if set(expected) & set(excluded):
        raise RuntimeError("Main confirmatory and excluded lists overlap")
    if len(expected) + len(excluded) != 24:
        raise RuntimeError("Main confirmatory lists must cover 24 cells")
    seen: dict[tuple[str, float], Mapping[str, Any]] = {}
    for cell in cells:
        if not isinstance(cell, Mapping):
            raise ValueError("analysis flag cell must be a mapping")
        key = _pair_key(str(cell["scenario"]), float(cell["tau"]))
        if key in seen:
            raise ValueError(f"Duplicate analysis flag for {key}")
        seen[key] = cell
    if set(seen) != set(expected) | set(excluded):
        raise ValueError(
            "analysis_flags.json must list the 14 confirmatory cells and "
            "the 10 non-confirmatory cells, including held-out"
        )
    for key, named in expected.items():
        cell = seen[key]
        if not bool(cell.get("confirmatory")) or not bool(
            cell.get("et_per_safety_claim")
        ):
            raise ValueError(
                f"{named[0]} tau={named[1]} is not marked confirmatory "
                "in main-confirmatory flags"
            )
        if bool(cell.get("match_unstable")) or bool(
            cell.get("failed_all_three_cycles")
        ):
            raise ValueError(
                f"{named[0]} tau={named[1]} cannot be confirmatory and unstable"
            )
        if not bool(cell.get("band_accepted")):
            raise ValueError(
                f"{named[0]} tau={named[1]} did not pass the matching-wave-3 "
                "point-ratio gate"
            )
    for key, named in excluded.items():
        cell = seen[key]
        if bool(cell.get("confirmatory")) or bool(cell.get("et_per_safety_claim")):
            raise ValueError(
                f"{named[0]} tau={named[1]} is outside the confirmatory whitelist"
            )
        if not bool(cell.get("match_unstable")):
            raise ValueError(f"{named[0]} tau={named[1]} must stay match-unstable")
        heldout = named[0] == "heldout-intersection-cut-in"
        if heldout and not bool(cell.get("failed_all_three_cycles")):
            raise ValueError(
                f"{named[0]} tau={named[1]} must keep the triple-failure mark"
            )
        if (not heldout) and bool(cell.get("failed_all_three_cycles")):
            raise ValueError(
                f"{named[0]} tau={named[1]} is match-unstable without a "
                "triple failure"
            )
    return [
        expected[_pair_key(scenario, tau)]
        for scenario, tau in MAIN_CONFIRMATORY_CELLS
    ]


def _episode_job(
    payload: tuple[Mapping[str, Any], str, float, str, int, float | None]
) -> dict[str, Any]:
    """Run one independent episode; suitable for spawn-based multiprocessing."""

    raw_config, scenario_name, tau, mode_value, seed, period_s = payload
    config = SimulatorConfig.from_mapping(raw_config)
    scenario = get_scenario(scenario_name, config.cell_size_m, seed)
    height, width = scenario.static_mask.shape
    planner = DStarLitePlannerAdapter(
        DStarLite(width=width, height=height, connectivity=config.connectivity)
    )
    result = run_episode(
        scenario,
        planner,
        config,
        SimulationMode(mode_value),
        seed=seed,
        tau_s=tau,
        period_s=period_s,
    )
    row = dict(result.summary)
    expanded = [log.expanded_nodes for log in result.replan_logs]
    replan_times = [float(log.t) for log in result.replan_logs]
    inter_replan = [
        later - earlier for earlier, later in zip(replan_times[:-1], replan_times[1:])
    ]
    tick_ttc = {round(float(log.t), 12): float(log.TTC_min) for log in result.tick_logs}
    ttc_at_replan = [
        float(getattr(log, "ttc_at_replan_s", tick_ttc.get(round(float(log.t), 12), math.nan)))
        for log in result.replan_logs
    ]
    finite_replan_ttc = [value for value in ttc_at_replan if math.isfinite(value)]
    row.update(
        {
            "success": int(result.success),
            "collision": int(result.collision),
            # EpisodeResult.collision is set only by the simulator's
            # tick-level closed-footprint overlap check.
            "footprint_overlap_observed": int(result.collision),
            "timeout": int(result.timeout),
            "clearance_violation": int(
                bool(result.summary["clearance_violation"])
            ),
            "elapsed_s": float(result.elapsed_s),
            "initial_planning_time_ms": float(
                result.initial_plan_stats.planning_time_ms
            ),
            "expanded_nodes_sum": int(sum(expanded)),
            "expanded_nodes_mean": (
                float(sum(expanded) / len(expanded)) if expanded else 0.0
            ),
            "time_to_first_replan_s": (
                replan_times[0] if replan_times else math.nan
            ),
            "inter_replan_intervals_s": json.dumps(inter_replan),
            "ttc_at_replan_s": json.dumps(ttc_at_replan, allow_nan=True),
            "mean_inter_replan_interval_s": (
                sum(inter_replan) / len(inter_replan) if inter_replan else math.nan
            ),
            "mean_ttc_at_replan_s": (
                sum(finite_replan_ttc) / len(finite_replan_ttc)
                if finite_replan_ttc
                else math.nan
            ),
            "fraction_replans_ttc_0_to_1_s": (
                sum(0.0 <= value <= 1.0 for value in finite_replan_ttc)
                / len(finite_replan_ttc)
                if finite_replan_ttc
                else math.nan
            ),
            "matching_iteration": "",
            "replan_logs": json.dumps(
                [
                    {
                        "t": log.t,
                        "planning_time_ms": log.planning_time_ms,
                        "expanded_nodes": log.expanded_nodes,
                        "path_len": log.path_len,
                    }
                    for log in result.replan_logs
                ],
                allow_nan=True,
            ),
        }
    )
    return row


def _run_jobs(
    jobs: Sequence[tuple[Mapping[str, Any], str, float, str, int, float | None]],
    workers: int,
    label: str,
) -> list[dict[str, Any]]:
    """Run jobs in deterministic content order and report coarse progress."""

    if not jobs:
        return []
    rows: list[dict[str, Any]] = []
    report_every = max(1, len(jobs) // 10)
    if workers == 1:
        iterator: Iterable[dict[str, Any]] = map(_episode_job, jobs)
        pool = None
    else:
        context = mp.get_context("spawn")
        pool = context.Pool(processes=workers)
        iterator = pool.imap_unordered(_episode_job, jobs, chunksize=1)
    try:
        for completed, row in enumerate(iterator, start=1):
            rows.append(row)
            if completed == len(jobs) or completed % report_every == 0:
                print(f"{label}: {completed}/{len(jobs)} episodes", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return sorted(
        rows,
        key=lambda row: (
            str(row["scenario"]),
            float(row["tau"]),
            str(row["mode"]),
            int(row["seed"]),
        ),
    )


def _write_csv(
    path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(dict(row), ensure_ascii=False, allow_nan=True))
            stream.write("\n")


def calibrate_periods(
    raw_config: Mapping[str, Any],
    scenarios: Sequence[str],
    tau_levels: Sequence[float],
    seeds: Sequence[int],
    workers: int,
    output_dir: Path,
) -> tuple[dict[tuple[str, float], float], list[dict[str, Any]]]:
    """Estimate and empirically correct one period per scenario and threshold."""

    jobs = [
        (raw_config, scenario, tau, SimulationMode.ET.value, seed, None)
        for scenario in scenarios
        for tau in tau_levels
        for seed in seeds
    ]
    rows = _run_jobs(jobs, workers, "Calibration ET")
    config = SimulatorConfig.from_mapping(raw_config)
    diagnostics: list[dict[str, Any]] = []
    periods: dict[tuple[str, float], float] = {}

    for scenario in scenarios:
        for tau in tau_levels:
            part = [
                row
                for row in rows
                if row["scenario"] == scenario
                and math.isclose(float(row["tau"]), tau)
            ]
            total_replans = sum(int(row["n_replans"]) for row in part)
            total_duration = sum(float(row["elapsed_s"]) for row in part)
            rate_hz = total_replans / total_duration if total_duration > 0 else 0.0
            period_s = (
                1.0 / rate_hz if rate_hz > 0 else config.t_max_s + 1.0
            )
            periods[(scenario, tau)] = period_s
            diagnostics.append(
                {
                    "scope": "SCENARIO_TAU",
                    "scenario": scenario,
                    "tau": tau,
                    "n_episodes": len(part),
                    "total_replans": total_replans,
                    "total_duration_s": total_duration,
                    "replan_rate_hz": rate_hz,
                    "initial_period_s": period_s,
                }
            )

    # A nominal 1/r_ET period can under-shoot because periodic decisions are
    # quantized to perception ticks and episodes end at different times. Run
    # PER on the calibration subset and correct that realized rate bias before
    # freezing periods for the main sweep.
    initial_per_jobs = [
        (
            raw_config,
            scenario,
            tau,
            SimulationMode.PER.value,
            seed,
            periods[(scenario, tau)],
        )
        for scenario in scenarios
        for tau in tau_levels
        for seed in seeds
    ]
    initial_per_rows = _run_jobs(
        initial_per_jobs, workers, "Calibration PER correction"
    )
    for diagnostic in diagnostics:
        scenario = str(diagnostic["scenario"])
        tau = float(diagnostic["tau"])
        part = [
            row
            for row in initial_per_rows
            if row["scenario"] == scenario
            and math.isclose(float(row["tau"]), tau)
        ]
        duration = sum(float(row["elapsed_s"]) for row in part)
        replans = sum(int(row["n_replans"]) for row in part)
        per_rate = replans / duration if duration > 0 else 0.0
        et_rate = float(diagnostic["replan_rate_hz"])
        ratio = per_rate / et_rate if et_rate > 0 else 1.0
        corrected_period = periods[(scenario, tau)] * ratio
        periods[(scenario, tau)] = corrected_period
        diagnostic.update(
            {
                "initial_per_rate_hz": per_rate,
                "initial_ratio_r_per_over_r_et": ratio,
                "period_s": corrected_period,
            }
        )

    final_per_jobs = [
        (
            raw_config,
            scenario,
            tau,
            SimulationMode.PER.value,
            seed,
            periods[(scenario, tau)],
        )
        for scenario in scenarios
        for tau in tau_levels
        for seed in seeds
    ]
    final_per_rows = _run_jobs(final_per_jobs, workers, "Calibration PER check")
    for diagnostic in diagnostics:
        scenario = str(diagnostic["scenario"])
        tau = float(diagnostic["tau"])
        part = [
            row
            for row in final_per_rows
            if row["scenario"] == scenario
            and math.isclose(float(row["tau"]), tau)
        ]
        duration = sum(float(row["elapsed_s"]) for row in part)
        replans = sum(int(row["n_replans"]) for row in part)
        per_rate = replans / duration if duration > 0 else 0.0
        et_rate = float(diagnostic["replan_rate_hz"])
        ratio = per_rate / et_rate if et_rate > 0 else math.nan
        diagnostic.update(
            {
                "checked_per_rate_hz": per_rate,
                "checked_ratio_r_per_over_r_et": ratio,
                "checked_within_0_9_1_1": int(0.9 <= ratio <= 1.1),
            }
        )

    calibration_document = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": (
            "For each (scenario, tau), pool ET replans and elapsed time over "
            "calibration seeds. Start with T=1/r_ET, measure realized PER rate "
            "on the same calibration subset, correct T by r_PER/r_ET, then "
            "freeze the corrected period after a second PER check."
        ),
        "calibration_seeds": list(seeds),
        "scenarios": list(scenarios),
        "periods_s": {
            scenario: {
                str(tau): periods[(scenario, tau)] for tau in tau_levels
            }
            for scenario in scenarios
        },
        "initial_periods_s": {
            scenario: {
                str(tau): next(
                    row["initial_period_s"]
                    for row in diagnostics
                    if row["scenario"] == scenario
                    and math.isclose(float(row["tau"]), tau)
                )
                for tau in tau_levels
            }
            for scenario in scenarios
        },
        "rates_hz": {
            scenario: {
                str(tau): next(
                    row["replan_rate_hz"]
                    for row in diagnostics
                    if row["scenario"] == scenario
                    and math.isclose(float(row["tau"]), tau)
                )
                for tau in tau_levels
            }
            for scenario in scenarios
        },
        "calibration_matching": {
            scenario: {
                str(tau): {
                    "initial_ratio_r_per_over_r_et": next(
                        row["initial_ratio_r_per_over_r_et"]
                        for row in diagnostics
                        if row["scenario"] == scenario
                        and math.isclose(float(row["tau"]), tau)
                    ),
                    "checked_ratio_r_per_over_r_et": next(
                        row["checked_ratio_r_per_over_r_et"]
                        for row in diagnostics
                        if row["scenario"] == scenario
                        and math.isclose(float(row["tau"]), tau)
                    ),
                }
                for tau in tau_levels
            }
            for scenario in scenarios
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "calibration_periods.yaml").write_text(
        yaml.safe_dump(calibration_document, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    _write_csv(
        output_dir / "calibration.csv",
        diagnostics,
        (
            "scope",
            "scenario",
            "tau",
            "n_episodes",
            "total_replans",
            "total_duration_s",
            "replan_rate_hz",
            "initial_period_s",
            "initial_per_rate_hz",
            "initial_ratio_r_per_over_r_et",
            "period_s",
            "checked_per_rate_hz",
            "checked_ratio_r_per_over_r_et",
            "checked_within_0_9_1_1",
        ),
    )
    _write_csv(
        output_dir / "calibration_episodes.csv",
        rows + final_per_rows,
        EPISODE_COLUMNS,
    )
    return periods, diagnostics


def run_main_sweep(
    raw_config: Mapping[str, Any],
    scenarios: Sequence[str],
    tau_levels: Sequence[float],
    seeds: Sequence[int],
    periods: Mapping[tuple[str, float], float],
    workers: int,
) -> list[dict[str, Any]]:
    """Run paired ET and PER-matched episodes for every configured condition."""

    jobs = [
        (
            raw_config,
            scenario,
            tau,
            mode.value,
            seed,
            periods[(scenario, tau)] if mode is SimulationMode.PER else None,
        )
        for scenario in scenarios
        for tau in tau_levels
        for seed in seeds
        for mode in (SimulationMode.ET, SimulationMode.PER)
    ]
    # Randomize dispatch to avoid confounding wall-clock drift with conditions.
    random.Random(20_261_207).shuffle(jobs)
    return _run_jobs(jobs, workers, "Main sweep")


def _write_matching_quality(
    output_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    scenarios: Sequence[str],
    tau_levels: Sequence[float],
) -> list[dict[str, Any]]:
    """Report realized pooled-time ET/PER rates for every matched condition."""

    report: list[dict[str, Any]] = []
    for scenario in scenarios:
        for tau in tau_levels:
            rates: dict[str, float] = {}
            for mode in (SimulationMode.ET.value, SimulationMode.PER.value):
                part = [
                    row
                    for row in rows
                    if row["scenario"] == scenario
                    and math.isclose(float(row["tau"]), tau)
                    and row["mode"] == mode
                ]
                duration = sum(float(row["elapsed_s"]) for row in part)
                replans = sum(int(row["n_replans"]) for row in part)
                rates[mode] = replans / duration if duration > 0 else math.nan
            ratio = (
                rates[SimulationMode.PER.value] / rates[SimulationMode.ET.value]
                if rates[SimulationMode.ET.value] > 0
                else math.nan
            )
            report.append(
                {
                    "scenario": scenario,
                    "tau": tau,
                    "r_et_hz": rates[SimulationMode.ET.value],
                    "r_per_hz": rates[SimulationMode.PER.value],
                    "ratio_r_per_over_r_et": ratio,
                    "within_0_9_1_1": int(0.9 <= ratio <= 1.1),
                }
            )

    columns = (
        "scenario",
        "tau",
        "r_et_hz",
        "r_per_hz",
        "ratio_r_per_over_r_et",
        "within_0_9_1_1",
    )
    _write_csv(output_dir / "matching_quality.csv", report, columns)
    lines = [
        "# PER-matched quality",
        "",
        "Rates pool replans and elapsed episode time within each condition.",
        "",
        "| scenario | tau | r_ET (Hz) | r_PER (Hz) | r_PER/r_ET | within 0.9–1.1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(
        "| {scenario} | {tau:.1f} | {r_et_hz:.4f} | {r_per_hz:.4f} | "
        "{ratio_r_per_over_r_et:.4f} | {within_0_9_1_1} |".format(**row)
        for row in report
    )
    (output_dir / "matching_quality.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return report


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _write_manifest(
    output_dir: Path,
    config_path: Path,
    seeds_path: Path,
    mode: str,
    workers: int,
    n_episodes: int,
) -> None:
    source_files = sorted((ROOT / "ttc_replan").glob("*.py"))
    scenario_spec = ROOT / "configs" / "scenarios_v2.yaml"
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_mode": mode,
        "planner": "D* Lite",
        "baseline": "PER-matched",
        "episode_schema_version": EPISODE_SCHEMA_VERSION,
        "python": sys.version,
        "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "workers": workers,
        "n_main_episodes": n_episodes,
        "config_path": str(config_path.resolve()),
        "config_sha256": _sha256(config_path),
        "seeds_path": str(seeds_path.resolve()),
        "seeds_sha256": _sha256(seeds_path),
        "source_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in source_files
        },
    }
    manifest.update(git_state(ROOT))
    manifest.update(process_memory_snapshot())
    if scenario_spec.exists():
        manifest.update(
            {
                "scenario_spec_path": str(scenario_spec.resolve()),
                "scenario_spec_sha256": _sha256(scenario_spec),
            }
        )
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _copy_canonical_outputs(run_dir: Path, results_dir: Path) -> None:
    """Promote full-run primary artifacts to stable paths under results/."""

    for name in (
        "episodes.csv",
        "episodes.jsonl",
        "calibration_periods.yaml",
        "calibration.csv",
        "calibration_episodes.csv",
        "matching_quality.csv",
        "matching_quality.md",
        "run_manifest.json",
        "invariant_report.json",
    ):
        shutil.copy2(run_dir / name, results_dir / name)


def _matching_settings(raw_config: Mapping[str, Any]) -> dict[str, Any]:
    settings = dict(raw_config.get("matching", {}))
    result = {
        "acceptance_min": float(settings.get("acceptance_min", 0.95)),
        "acceptance_max": float(settings.get("acceptance_max", 1.05)),
        "max_corrections": int(settings.get("max_corrections", 2)),
        "near_zero_rate_hz": float(settings.get("near_zero_rate_hz", 1e-9)),
        "bootstrap_samples": int(settings.get("bootstrap_samples", 2000)),
        "bootstrap_seed": int(settings.get("bootstrap_seed", 20_261_207)),
        "dispatch_seed": int(settings.get("dispatch_seed", 20_261_207)),
    }
    if not 0.0 < result["acceptance_min"] <= result["acceptance_max"]:
        raise ValueError("Invalid matching acceptance band")
    if result["max_corrections"] not in (0, 1, 2):
        raise ValueError("matching.max_corrections must be 0, 1, or 2")
    return result


def _seed_paths(
    raw_config: Mapping[str, Any], args: argparse.Namespace, cycle: int
) -> dict[str, Path]:
    configured = raw_config.get("seeds", {})

    def resolve(value: Path | str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else ROOT / path

    if cycle == 1:
        default_calibration = configured.get(
            "calibration_file", "configs/seeds_calibration.txt"
        )
        default_validation = configured.get(
            "validation_file", "configs/seeds_validation.txt"
        )
    elif cycle == 2:
        # Do not inherit seeds.calibration_file / validation_file: those are
        # the frozen cycle-1 lists. CLI overrides still win.
        default_calibration = configured.get(
            "calibration_c2_file", "configs/seeds_matching_wave2_calibration.txt"
        )
        default_validation = configured.get(
            "validation_v2_file", "configs/seeds_matching_wave2_validation.txt"
        )
    elif cycle == 3:
        # Same rule as cycle 2: do not inherit the frozen cycle-1 seed lists.
        default_calibration = configured.get(
            "calibration_c3_file", "configs/seeds_matching_wave3_calibration.txt"
        )
        default_validation = configured.get(
            "validation_v3_file", "configs/seeds_matching_wave3_validation.txt"
        )
    else:
        raise ValueError("matching.cycle must be 1, 2, or 3")
    return {
        "calibration": resolve(args.calibration_seeds or default_calibration),
        "validation": resolve(args.validation_seeds or default_validation),
        "main": resolve(
            args.main_seeds or configured.get("main_file", "configs/seeds_main.txt")
        ),
    }


def _required_seed_counts(
    seed_config: Mapping[str, Any], *, cycle: int, is_full: bool
) -> dict[str, int]:
    """Return how many seeds each role contributes to this run.

    Cycle 3 full calibration and validation use 50 seeds. Cycle 1 and cycle 2
    stay at the frozen 30. Quick runs stay at two seeds per role.
    """

    if not is_full:
        return {"calibration": 2, "validation": 2, "main": 2}
    required = {
        "calibration": int(seed_config.get("n_calibration", 30)),
        "validation": int(seed_config.get("n_validation", 30)),
        "main": int(seed_config.get("n_main", 100)),
    }
    if cycle == 3:
        required["calibration"] = int(seed_config.get("n_calibration_c3", 50))
        required["validation"] = int(seed_config.get("n_validation_v3", 50))
    return required


def _validate_seed_roles(seed_sets: Mapping[str, Sequence[int]]) -> None:
    for left_index, left in enumerate(seed_sets):
        for right in list(seed_sets)[left_index + 1 :]:
            overlap = set(seed_sets[left]) & set(seed_sets[right])
            if overlap:
                preview = ", ".join(str(seed) for seed in sorted(overlap)[:5])
                raise ValueError(
                    f"Seed roles {left!r} and {right!r} overlap: {preview}"
                )


def _annotate_iteration(
    rows: Sequence[dict[str, Any]],
    iteration: str,
    *,
    phase: str = "calibration",
    run_id: str = "",
) -> list[dict[str, Any]]:
    for row in rows:
        row["matching_iteration"] = iteration
        row["phase"] = phase
        row["run_id"] = run_id
    return list(rows)


def _pair_rows(
    rows: Sequence[Mapping[str, Any]], scenario: str, tau: float
) -> list[Mapping[str, Any]]:
    return [
        row
        for row in rows
        if str(row["scenario"]) == scenario
        and math.isclose(float(row["tau"]), float(tau))
    ]


def calibrate_periods_v2(
    raw_config: Mapping[str, Any],
    scenarios: Sequence[str],
    tau_levels: Sequence[float],
    seeds: Sequence[int],
    workers: int,
    output_dir: Path,
    settings: Mapping[str, Any],
    matching_cycle: int = 1,
) -> dict[tuple[str, float], float]:
    """Calibrate scenario/tau periods with at most two rate corrections."""

    et_jobs = [
        (raw_config, scenario, tau, SimulationMode.ET.value, seed, None)
        for scenario in scenarios
        for tau in tau_levels
        for seed in seeds
    ]
    et_rows = _annotate_iteration(
        _run_jobs(et_jobs, workers, "Calibration ET"),
        "et",
        run_id=output_dir.name,
    )
    periods: dict[tuple[str, float], float] = {}
    et_rates: dict[tuple[str, float], float] = {}
    initial_periods: dict[tuple[str, float], float] = {}
    active: set[tuple[str, float]] = set()
    for scenario in scenarios:
        for tau in tau_levels:
            pair = (scenario, float(tau))
            rate = pooled_rate(_pair_rows(et_rows, scenario, tau))
            if not math.isfinite(rate) or rate <= float(settings["near_zero_rate_hz"]):
                raise RuntimeError(
                    f"Degenerate ET rate for {scenario}, tau={tau}: {rate!r} Hz"
                )
            et_rates[pair] = rate
            periods[pair] = 1.0 / rate
            initial_periods[pair] = periods[pair]
            active.add(pair)

    all_per_rows: list[dict[str, Any]] = []
    final_per_rows: dict[tuple[str, float], list[dict[str, Any]]] = {}
    diagnostics: list[dict[str, Any]] = []
    max_corrections = int(settings["max_corrections"])
    for check_index in range(max_corrections + 1):
        if not active:
            break
        tested_periods = {pair: periods[pair] for pair in active}
        jobs = [
            (
                raw_config,
                scenario,
                tau,
                SimulationMode.PER.value,
                seed,
                tested_periods[(scenario, tau)],
            )
            for scenario, tau in sorted(active)
            for seed in seeds
        ]
        check_rows = _annotate_iteration(
            _run_jobs(jobs, workers, f"Calibration PER check {check_index}"),
            f"per_check_{check_index}",
            run_id=output_dir.name,
        )
        all_per_rows.extend(check_rows)
        completed: set[tuple[str, float]] = set()
        for pair in sorted(active):
            scenario, tau = pair
            pair_rows = [
                dict(row) for row in _pair_rows(check_rows, scenario, tau)
            ]
            final_per_rows[pair] = pair_rows
            per_rate = pooled_rate(pair_rows)
            ratio = per_rate / et_rates[pair]
            accepted = (
                math.isfinite(ratio)
                and float(settings["acceptance_min"])
                <= ratio
                <= float(settings["acceptance_max"])
            )
            diagnostics.append(
                {
                    "scenario": scenario,
                    "tau": tau,
                    "check_index": check_index,
                    "corrections_applied": check_index,
                    "n_episodes": len(pair_rows),
                    "r_et_hz": et_rates[pair],
                    "r_per_hz": per_rate,
                    "ratio_r_per_over_r_et": ratio,
                    "period_tested_s": tested_periods[pair],
                    "accepted_calibration_check": int(accepted),
                }
            )
            if accepted or check_index == max_corrections:
                completed.add(pair)
            else:
                if not math.isfinite(ratio) or ratio <= 0.0:
                    raise RuntimeError(
                        f"Invalid PER correction ratio for {scenario}, tau={tau}"
                    )
                # Protocol correction: T_next = T_current * (r_PER / r_ET).
                periods[pair] = tested_periods[pair] * ratio
        active.difference_update(completed)

    report_rows: list[dict[str, Any]] = list(et_rows)
    for pair in sorted(final_per_rows):
        report_rows.extend(final_per_rows[pair])
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_dir / "calibration_episodes.csv",
        list(et_rows) + all_per_rows,
        EPISODE_COLUMNS,
    )
    _write_csv(
        output_dir / "calibration.csv",
        diagnostics,
        (
            "scenario",
            "tau",
            "check_index",
            "corrections_applied",
            "n_episodes",
            "r_et_hz",
            "r_per_hz",
            "ratio_r_per_over_r_et",
            "period_tested_s",
            "accepted_calibration_check",
        ),
    )
    write_matching_reports(
        output_dir,
        report_rows,
        scenarios,
        tau_levels,
        phase="calibration",
        acceptance_min=float(settings["acceptance_min"]),
        acceptance_max=float(settings["acceptance_max"]),
        bootstrap_samples=int(settings["bootstrap_samples"]),
        bootstrap_seed=int(settings["bootstrap_seed"]),
    )
    document = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": (
            "ET on C; T0=1/r_ET; PER on C; each correction uses "
            "T_next=T_current*(r_PER/r_ET); no more than max_corrections; "
            "periods are frozen before independent validation."
        ),
        "matching_cycle": int(matching_cycle),
        "max_corrections": max_corrections,
        "calibration_seeds": list(seeds),
        "periods_s": {
            scenario: {
                str(tau): periods[(scenario, float(tau))] for tau in tau_levels
            }
            for scenario in scenarios
        },
        "initial_periods_s": {
            scenario: {
                str(tau): initial_periods[(scenario, float(tau))]
                for tau in tau_levels
            }
            for scenario in scenarios
        },
    }
    (output_dir / "calibration_periods.yaml").write_text(
        yaml.safe_dump(document, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return periods


def _load_periods(
    path: Path, scenarios: Sequence[str], tau_levels: Sequence[float]
) -> dict[tuple[str, float], float]:
    if not path.exists():
        raise FileNotFoundError(
            f"Frozen periods not found: {path}. Run --phase calibrate first."
        )
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    nested = document["periods_s"]
    return {
        (scenario, float(tau)): float(nested[scenario][str(tau)])
        for scenario in scenarios
        for tau in tau_levels
    }


def _pair_selected(
    scenario: str,
    tau: float,
    pairs: Sequence[tuple[str, float]] | None,
) -> bool:
    if pairs is None:
        return True
    return any(
        scenario == name
        and math.isclose(float(tau), float(level), rel_tol=0.0, abs_tol=1e-9)
        for name, level in pairs
    )


def run_paired_sweep(
    raw_config: Mapping[str, Any],
    scenarios: Sequence[str],
    tau_levels: Sequence[float],
    seeds: Sequence[int],
    periods: Mapping[tuple[str, float], float],
    workers: int,
    label: str,
    dispatch_seed: int,
    pairs: Sequence[tuple[str, float]] | None = None,
) -> list[dict[str, Any]]:
    """Run paired ET/PER episodes with deterministic randomized dispatch.

    ``pairs`` limits the sweep to a confirmatory subset. ``None`` keeps the
    full scenario by tau grid.
    """

    jobs = [
        (
            raw_config,
            scenario,
            tau,
            mode.value,
            seed,
            periods[(scenario, float(tau))]
            if mode is SimulationMode.PER
            else None,
        )
        for scenario in scenarios
        for tau in tau_levels
        if _pair_selected(scenario, tau, pairs)
        for seed in seeds
        for mode in (SimulationMode.ET, SimulationMode.PER)
    ]
    random.Random(dispatch_seed).shuffle(jobs)
    return _run_jobs(jobs, workers, label)


def _run_validation_v2(
    raw_config: Mapping[str, Any],
    scenarios: Sequence[str],
    tau_levels: Sequence[float],
    seeds: Sequence[int],
    periods: Mapping[tuple[str, float], float],
    workers: int,
    output_dir: Path,
    settings: Mapping[str, Any],
    matching_cycle: int = 1,
    apply_wave3_policy: bool = False,
    development_scenarios: Sequence[str] = (),
) -> bool:
    rows = run_paired_sweep(
        raw_config,
        scenarios,
        tau_levels,
        seeds,
        periods,
        workers,
        "Independent validation",
        int(settings["dispatch_seed"]) + 1,
    )
    for row in rows:
        row["run_id"] = output_dir.name
        row["phase"] = "validation"
    _write_csv(output_dir / "validation_episodes.csv", rows, EPISODE_COLUMNS)
    _write_jsonl(output_dir / "validation_episodes.jsonl", rows)
    quality, _ = write_matching_reports(
        output_dir,
        rows,
        scenarios,
        tau_levels,
        phase="validation",
        acceptance_min=float(settings["acceptance_min"]),
        acceptance_max=float(settings["acceptance_max"]),
        bootstrap_samples=int(settings["bootstrap_samples"]),
        bootstrap_seed=int(settings["bootstrap_seed"]) + 1,
    )
    accepted = validation_passed(quality)
    gate = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "matching_cycle": int(matching_cycle),
        "accepted": accepted,
        "required_for_main": True,
        "acceptance_band": [
            float(settings["acceptance_min"]),
            float(settings["acceptance_max"]),
        ],
        "failed_pairs": [
            {"scenario": row["scenario"], "tau": row["tau"]}
            for row in quality
            if not int(row["accepted"])
        ],
    }
    if apply_wave3_policy:
        clearance = wave3_main_clearance(
            quality,
            development_scenarios=development_scenarios,
            tau_levels=tau_levels,
        )
        gate["n_pairs"] = clearance["n_pairs"]
        gate["n_passed"] = clearance["n_passed"]
        gate["restricted_main"] = clearance
        _write_wave3_analysis_flags(output_dir, quality)
    (output_dir / "validation_gate.json").write_text(
        json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return accepted


PRIOR_VALIDATION_QUALITY_FILES = (
    ROOT / "results" / "matching" / "v2_cv" / "matching_quality_validation.csv",
    ROOT
    / "results"
    / "matching"
    / "matching_wave2"
    / "matching_quality_validation.csv",
)


def _tau_key(tau: float) -> float:
    return round(float(tau), 6)


def _read_prior_accepted(path: Path) -> dict[tuple[str, float], bool] | None:
    """Load point-ratio acceptance from an earlier validation quality CSV."""

    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as stream:
        return {
            (row["scenario"], _tau_key(row["tau"])): int(row["accepted"]) == 1
            for row in csv.DictReader(stream)
        }


def _write_wave3_analysis_flags(
    output_dir: Path, quality: Sequence[Mapping[str, Any]]
) -> None:
    """Record which cells may support an ET-vs-PER safety claim.

    Confirmatory membership follows the matching-wave-3 point ratio only.
    Earlier waves are read solely to mark a cell that failed all three waves.
    """

    prior_maps = [_read_prior_accepted(path) for path in PRIOR_VALIDATION_QUALITY_FILES]
    cells: list[dict[str, Any]] = []
    for row in quality:
        passed = int(row["accepted"]) == 1
        key = (str(row["scenario"]), _tau_key(float(row["tau"])))
        prior_flags: list[bool | None] = []
        for mapping in prior_maps:
            if mapping is None or key not in mapping:
                prior_flags.append(None)
            else:
                prior_flags.append(bool(mapping[key]))
        triple = cell_failed_all_three_cycles(passed, prior_flags)
        cells.append(
            {
                "scenario": str(row["scenario"]),
                "tau": float(row["tau"]),
                "ratio": float(row["ratio_r_per_over_r_et"]),
                "band_accepted": passed,
                "confirmatory": passed,
                "match_unstable": not passed,
                "et_per_safety_claim": passed,
                "failed_all_three_cycles": triple,
            }
        )
    document = {
        "matching_cycle": 3,
        "point_ratio_band": [0.95, 1.05],
        "canonical_confirmatory_rule": (
            "A cell is in the canonical confirmatory ET-vs-PER set only when "
            "its matching-wave-3 validation point ratio is inside 0.95-1.05. "
            "Match-unstable cells are omitted from that comparison. "
            "A cell that failed matching waves 1, 2, and 3 is excluded "
            "from primary confirmatory ET-vs-PER safety claims."
        ),
        "cells": cells,
    }
    (output_dir / "analysis_flags.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _wave3_restricted_clearance(output_dir: Path) -> dict[str, Any] | None:
    path = output_dir / "validation_gate.json"
    if not path.exists():
        return None
    block = json.loads(path.read_text(encoding="utf-8")).get("restricted_main")
    if not isinstance(block, dict):
        return None
    return block


def _confirmatory_pairs_from_clearance(
    clearance: Mapping[str, Any], tau_levels: Sequence[float]
) -> list[tuple[str, float]]:
    resolved: list[tuple[str, float]] = []
    for item in clearance.get("confirmatory_pairs", []):
        scenario = str(item["scenario"])
        raw_tau = float(item["tau"])
        match = next(
            (
                float(tau)
                for tau in tau_levels
                if math.isclose(float(tau), raw_tau, rel_tol=0.0, abs_tol=1e-9)
            ),
            None,
        )
        if match is None:
            raise RuntimeError(
                f"Confirmatory tau {raw_tau} for {scenario} is not a configured level"
            )
        resolved.append((scenario, match))
    return resolved


def _prepare_main_confirmatory(
    output_dir: Path,
    scenarios: Sequence[str],
    tau_levels: Sequence[float],
    n_main_seeds: int,
) -> tuple[dict[tuple[str, float], float], list[tuple[str, float]], dict[str, Any]]:
    """Load frozen main-confirmatory periods and the confirmatory whitelist.

    Periods are copied, not refit. The wave-3 all-pairs gate is left failed,
    so this path cannot schedule the 24-cell main.
    """

    main_confirmatory_dir = ROOT / "configs" / "frozen" / "main_confirmatory"
    periods_source = main_confirmatory_dir / "calibration_periods.yaml"
    flags_path = main_confirmatory_dir / "analysis_flags.json"
    gate_path = main_confirmatory_dir / "validation_gate.json"
    for path in (periods_source, flags_path, gate_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Main-confirmatory artifact required: {path}"
            )
    if _validation_gate_passed(output_dir):
        raise RuntimeError(
            "Main confirmatory refuses a run directory whose validation "
            "gate is accepted. The 24-cell main stays blocked."
        )
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    block = gate.get("restricted_main") or {}
    if bool(gate.get("accepted")) or bool(block.get("full_main_cleared")):
        raise RuntimeError("Wave-3 gate does not leave the 24-cell main blocked.")
    flags = json.loads(flags_path.read_text(encoding="utf-8"))
    named = main_confirmatory_whitelist(flags)
    whitelist = _confirmatory_pairs_from_clearance(
        {
            "confirmatory_pairs": [
                {"scenario": scenario, "tau": tau} for scenario, tau in named
            ]
        },
        tau_levels,
    )
    gate_pairs = _confirmatory_pairs_from_clearance(block, tau_levels)
    if {_pair_key(scenario, tau) for scenario, tau in gate_pairs} != {
        _pair_key(scenario, tau) for scenario, tau in whitelist
    }:
        raise RuntimeError(
            "Wave-3 confirmatory_pairs do not match the main confirmatory whitelist"
        )
    if len(whitelist) != 14:
        raise RuntimeError("Main confirmatory whitelist must contain 14 cells")
    periods = _load_periods(periods_source, scenarios, tau_levels)
    dest = output_dir / "calibration_periods.yaml"
    shutil.copyfile(periods_source, dest)
    periods_sha = _sha256(periods_source)
    if _sha256(dest) != periods_sha:
        raise RuntimeError("Frozen period copy does not match main confirmatory")
    meta = {
        "periods_source": str(periods_source.resolve()),
        "periods_sha256": periods_sha,
        "flags_source": str(flags_path.resolve()),
        "flags_sha256": _sha256(flags_path),
        "gate_source": str(gate_path.resolve()),
        "gate_sha256": _sha256(gate_path),
        "n_main_seeds": int(n_main_seeds),
        "expected_episodes": 14 * 2 * int(n_main_seeds),
    }
    authorization = {
        "adopted": "main-confirmatory",
        "amendment": "configs/frozen/main_confirmatory/MAIN_CONFIRMATORY_ADOPTED.md",
        "full_main_blocked": True,
        "acceptance_band": [0.95, 1.05],
        "band_widened": False,
        "periods_refit": False,
        "planner": "D* Lite",
        **meta,
        "n_confirmatory_cells": len(whitelist),
        "cells": [
            {"scenario": scenario, "tau": tau} for scenario, tau in whitelist
        ],
        "excluded_from_et_per_safety_claim": [
            {"scenario": scenario, "tau": tau}
            for scenario, tau in MAIN_CONFIRMATORY_EXCLUDED_CELLS
        ],
        "heldout_remains_in_scenario_list": True,
        "modes": ["ET", "PER"],
        "confirmatory_claim": (
            "ET-vs-PER safety comparison on the whitelist only"
        ),
    }
    (output_dir / "main_confirmatory_authorization.json").write_text(
        json.dumps(authorization, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return periods, whitelist, meta


def _validation_gate_passed(output_dir: Path) -> bool:
    path = output_dir / "validation_gate.json"
    if not path.exists():
        return False
    return bool(json.loads(path.read_text(encoding="utf-8")).get("accepted", False))


def _scenario_spec() -> dict[str, Any]:
    path = ROOT / "configs" / "scenarios_v2.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"Scenario spec must be a mapping: {path}")
    return document


def _assert_v2_scenarios(
    configured: Sequence[str], spec: Mapping[str, Any]
) -> list[str]:
    """Require config.yaml and the frozen spec to list the same scenario ids."""

    spec_ids = [str(item["id"]) for item in spec.get("scenarios", [])]
    if list(configured) != spec_ids:
        raise ValueError(
            "configs/config.yaml scenarios must match configs/scenarios_v2.yaml "
            f"ids in order: config={list(configured)} spec={spec_ids}"
        )
    return spec_ids


def _write_manifest_v2(
    output_dir: Path,
    config_path: Path,
    seed_paths: Mapping[str, Path],
    *,
    requested_phase: str,
    workers: int,
    quick: bool,
    validation_accepted: bool,
    forced_main: bool,
    n_main_episodes: int,
    ignore_paths: Sequence[Path] = (),
    matching_cycle: int = 1,
    restricted_main: bool = False,
    n_confirmatory_cells: int = 0,
    main_confirmatory_adopted: bool = False,
    full_main_blocked: bool = False,
    periods_source: str | None = None,
    periods_sha256: str | None = None,
) -> None:
    source_files = sorted((ROOT / "ttc_replan").glob("*.py"))
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "v2-phase-2",
        "matching_cycle": int(matching_cycle),
        "episode_schema_version": EPISODE_SCHEMA_VERSION,
        "requested_phase": requested_phase,
        "planner": "D* Lite",
        "baseline": "PER-matched",
        "quick_smoke": quick,
        "python": sys.version,
        "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "workers": workers,
        "validation_accepted": validation_accepted,
        "forced_main_debug_override": forced_main,
        "restricted_main": bool(restricted_main),
        "n_confirmatory_cells": int(n_confirmatory_cells),
        "n_main_episodes": n_main_episodes,
        "main_confirmatory_adopted": bool(main_confirmatory_adopted),
        "full_main_blocked": bool(full_main_blocked),
        "config_path": str(config_path.resolve()),
        "config_sha256": _sha256(config_path),
        "seed_files": {
            role: {"path": str(path.resolve()), "sha256": _sha256(path)}
            for role, path in seed_paths.items()
        },
        "source_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in source_files
        },
    }
    if periods_source is not None:
        manifest["periods_source"] = periods_source
        manifest["periods_sha256"] = periods_sha256
        manifest["periods_refit"] = False
        manifest["band_widened"] = False
    manifest.update(git_state(ROOT, ignore_paths=ignore_paths))
    manifest.update(process_memory_snapshot())
    scenario_spec = ROOT / "configs" / "scenarios_v2.yaml"
    if scenario_spec.exists():
        manifest["scenario_spec_path"] = str(scenario_spec.resolve())
        manifest["scenario_spec_sha256"] = _sha256(scenario_spec)
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _resolve_output_dir(
    args: argparse.Namespace,
    results_dir: Path,
    phase: str,
    quick: bool,
    cycle: int = 1,
) -> Path:
    if args.run_dir is not None:
        return args.run_dir.resolve()
    matching_root = results_dir / "matching"
    if cycle in (2, 3):
        # Fixed directory so calibrate and validate share one frozen table.
        # Quick runs stay out of that directory. Later cycles do not rewrite
        # LATEST_V2_RUN.txt, which remains the cycle-1 pointer when present.
        if cycle == 2:
            name = "smoke_matching_wave2" if quick else "matching_wave2"
        else:
            name = "smoke_matching_wave3" if quick else "matching_wave3"
        return matching_root / name
    pointer = matching_root / "LATEST_V2_RUN.txt"
    if phase in ("validate", "main"):
        if not pointer.exists():
            raise FileNotFoundError(
                "No Phase 2 run pointer found; pass --run-dir or calibrate first."
            )
        return Path(pointer.read_text(encoding="utf-8").strip())
    if quick:
        output_dir = matching_root / "smoke_v2"
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = results_dir / f"run_{timestamp}"
    matching_root.mkdir(parents=True, exist_ok=True)
    pointer.write_text(str(output_dir.resolve()) + "\n", encoding="utf-8")
    return output_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run v2 calibration, validation, and gated main phases."
    )
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "config.yaml"
    )
    parser.add_argument(
        "--calibration-seeds",
        type=Path,
        help="Override seeds.calibration_file from config.",
    )
    parser.add_argument(
        "--validation-seeds",
        type=Path,
        help="Override seeds.validation_file from config.",
    )
    parser.add_argument(
        "--main-seeds",
        type=Path,
        help="Override seeds.main_file from config.",
    )
    parser.add_argument(
        "--results-dir", type=Path, default=ROOT / "results"
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="Reuse an exact run directory for a later phase.",
    )
    parser.add_argument(
        "--phase",
        choices=("calibrate", "validate", "main", "all"),
        default="all",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--quick",
        action="store_true",
        help="Smoke run: first scenario, first two tau levels, first two seeds.",
    )
    mode.add_argument(
        "--full",
        action="store_true",
        help="Use all configured C/V/M seeds.",
    )
    parser.add_argument(
        "--force-main",
        action="store_true",
        help="Debug only: bypass a missing/failed validation gate.",
    )
    parser.add_argument(
        "--main-confirmatory",
        action="store_true",
        help=(
            "H1–H3 main confirmatory: 14 matched cells only. "
            "Requires --full --phase main --matching-cycle 3. "
            "Does not clear the 24-cell main and does not widen 0.95-1.05. "
            "Refuses --force-main."
        ),
    )
    parser.add_argument(
        "--matching-cycle",
        type=int,
        choices=(1, 2, 3),
        default=None,
        help=(
            "PER-matching wave. 1 uses C/V. 2 uses wave-2 seeds and writes "
            "results/matching/matching_wave2/. 3 uses wave-3 seeds (50) and "
            "writes results/matching/matching_wave3/. Waves 2 and 3 do not "
            "retarget the wave-1 run pointer. Overrides matching.cycle."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="Episode worker processes (default: logical CPU count minus one).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the requested phase; no mode flag means a safe quick smoke."""

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = _build_parser().parse_args(raw_argv)
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    raw_config, _ = load_config(args.config)
    settings = _matching_settings(raw_config)
    cycle = resolve_matching_cycle(raw_config, args)
    scenario_spec = _scenario_spec()
    seed_paths = _seed_paths(raw_config, args, cycle)
    all_seed_sets = {role: load_seeds(path) for role, path in seed_paths.items()}
    _validate_seed_roles(all_seed_sets)
    if cycle == 2:
        assert_cycle2_seeds_disjoint(all_seed_sets)
    elif cycle == 3:
        assert_wave3_seeds_disjoint(all_seed_sets)
    seed_config = raw_config.get("seeds", {})
    configured_scenarios = [str(item) for item in raw_config["scenarios"]]
    _assert_v2_scenarios(configured_scenarios, scenario_spec)
    configured_taus = [float(item) for item in raw_config["tau_levels"]]

    is_full = bool(args.full)
    main_confirmatory = bool(args.main_confirmatory)
    if main_confirmatory:
        assert_main_confirmatory_invocation(
            cycle=cycle,
            phase=args.phase,
            is_full=is_full,
            force_main=bool(args.force_main),
        )
    if is_full and not bool(scenario_spec.get("canonical_run_allowed", False)):
        blocker = " ".join(
            str(scenario_spec.get("canonical_run_blocker", "")).split()
        )
        raise RuntimeError(
            "Full C/V/M is blocked by configs/scenarios_v2.yaml. " + blocker
        )
    if is_full:
        scenarios = configured_scenarios
        tau_levels = configured_taus
    else:
        scenarios = configured_scenarios[:1]
        tau_levels = configured_taus[:2]
    required = _required_seed_counts(seed_config, cycle=cycle, is_full=is_full)
    development_scenarios = [
        str(item["id"])
        for item in scenario_spec.get("scenarios", [])
        if str(item.get("role")) == "development"
    ]

    for role, count in required.items():
        if len(all_seed_sets[role]) < count:
            raise ValueError(
                f"{seed_paths[role]} has {len(all_seed_sets[role])} seeds; "
                f"{count} required for {role}"
            )
    seeds = {
        role: values[: required[role]] for role, values in all_seed_sets.items()
    }
    if main_confirmatory:
        expected_main = (ROOT / "configs" / "seeds_main.txt").resolve()
        if seed_paths["main"].resolve() != expected_main:
            raise RuntimeError(
                "Main confirmatory must use configs/seeds_main.txt"
            )
        if len(seeds["main"]) != 100:
            raise RuntimeError(
                "Main confirmatory requires 100 seeds from seeds_main.txt"
            )
    if main_confirmatory:
        if args.run_dir is not None:
            output_dir = args.run_dir.resolve()
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = (
                args.results_dir.resolve()
                / f"run_main_confirmatory_{timestamp}"
            )
    else:
        output_dir = _resolve_output_dir(
            args,
            args.results_dir.resolve(),
            args.phase,
            quick=not is_full,
            cycle=cycle,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_ignore = (
        output_dir,
        args.results_dir.resolve() / "matching" / "LATEST_V2_RUN.txt",
        args.results_dir.resolve() / "LATEST_RUN.txt",
    )
    print(
        f"Starting Phase 2 cycle {cycle} {args.phase} in {output_dir} "
        f"with {args.workers} workers "
        f"(C={len(seeds['calibration'])}, V={len(seeds['validation'])}, "
        f"M={len(seeds['main'])})",
        flush=True,
    )

    periods_path = output_dir / "calibration_periods.yaml"
    main_confirmatory_whitelist_cells: list[tuple[str, float]] = []
    main_confirmatory_meta: dict[str, Any] = {}
    if main_confirmatory:
        periods, main_confirmatory_whitelist_cells, main_confirmatory_meta = _prepare_main_confirmatory(
            output_dir,
            scenarios,
            tau_levels,
            n_main_seeds=len(seeds["main"]),
        )
    elif args.phase in ("calibrate", "all"):
        periods = calibrate_periods_v2(
            raw_config,
            scenarios,
            tau_levels,
            seeds["calibration"],
            args.workers,
            output_dir,
            settings,
            matching_cycle=cycle,
        )
    else:
        periods = _load_periods(periods_path, scenarios, tau_levels)

    if main_confirmatory:
        accepted = False
    else:
        accepted = _validation_gate_passed(output_dir)
    if (not main_confirmatory) and args.phase in ("validate", "all"):
        accepted = _run_validation_v2(
            raw_config,
            scenarios,
            tau_levels,
            seeds["validation"],
            periods,
            args.workers,
            output_dir,
            settings,
            matching_cycle=cycle,
            apply_wave3_policy=bool(is_full and cycle == 3),
            development_scenarios=development_scenarios,
        )
        print(
            "Validation gate: " + ("PASS" if accepted else "FAIL"),
            flush=True,
        )
        if is_full and cycle == 3:
            clearance_now = _wave3_restricted_clearance(output_dir)
            if clearance_now is not None:
                print(
                    "Cycle-3 clearance: "
                    f"passed {clearance_now['n_passed']}/{clearance_now['n_pairs']}, "
                    f"restricted_main={clearance_now['cleared']}, "
                    f"full_main={clearance_now['full_main_cleared']}, "
                    f"redesign={clearance_now['protocol_redesign_required']}",
                    flush=True,
                )

    clearance = (
        None
        if main_confirmatory
        else (_wave3_restricted_clearance(output_dir) if cycle == 3 else None)
    )
    run_restricted = bool(
        main_confirmatory
        or (
            cycle == 3
            and is_full
            and not accepted
            and not args.force_main
            and clearance
            and clearance.get("cleared")
        )
    )
    run_full = bool(
        (not main_confirmatory)
        and (accepted or (args.force_main and args.phase in ("main", "all")))
    )

    main_rows: list[dict[str, Any]] = []
    cell_list: list[tuple[str, float]] = []
    if args.phase in ("main", "all"):
        if not run_full and not run_restricted:
            _write_manifest_v2(
                output_dir,
                args.config,
                seed_paths,
                requested_phase=args.phase,
                workers=args.workers,
                quick=not is_full,
                validation_accepted=False,
                forced_main=False,
                n_main_episodes=0,
                ignore_paths=manifest_ignore,
                matching_cycle=cycle,
                restricted_main=False,
                n_confirmatory_cells=0,
            )
            if clearance and clearance.get("protocol_redesign_required"):
                message = (
                    "Main blocked: fewer than half of the matching-wave-3 validation "
                    "cells passed. A PER-matched confirmatory study needs a "
                    "protocol redesign. The 0.95-1.05 band was not widened."
                )
            elif cycle == 3 and is_full and clearance is not None:
                message = (
                    "Main blocked: matching wave 3 did not clear restricted main "
                    "(at least 18 passing cells, or every development scenario "
                    "fully inside 0.95-1.05). The band was not widened. "
                    "Named confirmatory cells run only with "
                    "--main-confirmatory after the main confirmatory grid is adopted; "
                    "that path does not start the 24-cell sweep."
                )
            else:
                message = (
                    "Main blocked: every validation ratio must be within "
                    "0.95-1.05. Use --force-main only for debugging."
                )
            print(message, file=sys.stderr, flush=True)
            return 2
        confirmatory_pairs: list[tuple[str, float]] | None = None
        if run_restricted:
            if main_confirmatory:
                confirmatory_pairs = list(main_confirmatory_whitelist_cells)
            else:
                assert clearance is not None
                confirmatory_pairs = _confirmatory_pairs_from_clearance(
                    clearance, tau_levels
                )
            if not confirmatory_pairs:
                raise RuntimeError("Restricted main was cleared with no cells")
            cell_list = confirmatory_pairs
            main_label = "Restricted main sweep"
        else:
            cell_list = [
                (scenario, float(tau))
                for scenario in scenarios
                for tau in tau_levels
            ]
            main_label = "Main sweep"
        (output_dir / "main_run.json").write_text(
            json.dumps(
                {
                    "started_at_utc": datetime.now(timezone.utc).isoformat(),
                    "matching_cycle": cycle,
                    "mode": "restricted" if run_restricted else "full",
                    "n_main_seeds": len(seeds["main"]),
                    "n_cells": len(cell_list),
                    "cells": [
                        {"scenario": scenario, "tau": tau}
                        for scenario, tau in cell_list
                    ],
                    "validation_all_pairs_accepted": bool(accepted),
                    "forced_main_debug_override": bool(
                        args.force_main and not accepted
                    ),
                    "main_confirmatory_adopted": bool(main_confirmatory),
                    "full_main_blocked": bool(run_restricted),
                    "band_widened": False,
                    "periods_refit": False,
                    "periods_source": main_confirmatory_meta.get("periods_source"),
                    "periods_sha256": main_confirmatory_meta.get("periods_sha256"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        main_rows = run_paired_sweep(
            raw_config,
            scenarios,
            tau_levels,
            seeds["main"],
            periods,
            args.workers,
            main_label,
            int(settings["dispatch_seed"]) + 2,
            pairs=confirmatory_pairs,
        )
        if main_confirmatory:
            allowed = {
                _pair_key(scenario, tau) for scenario, tau in confirmatory_pairs
            }
            seen = {
                _pair_key(row["scenario"], row["tau"]) for row in main_rows
            }
            if seen != allowed or len(main_rows) != int(
                main_confirmatory_meta["expected_episodes"]
            ):
                raise RuntimeError(
                    "Main confirmatory episode grid does not match the "
                    f"14-cell whitelist ({len(main_rows)} rows)"
                )
        for row in main_rows:
            row["run_id"] = output_dir.name
            row["phase"] = "main"
        csv_path = output_dir / "episodes.csv"
        jsonl_path = output_dir / "episodes.jsonl"
        _write_csv(csv_path, main_rows, EPISODE_COLUMNS)
        _write_jsonl(jsonl_path, main_rows)
        invariant_report = check_episode_invariants(
            main_rows,
            expected_per_cell=len(seeds["main"]),
            default_run_id=output_dir.name,
            csv_path=csv_path,
            jsonl_path=jsonl_path,
            expected_phase="main",
        )
        write_invariant_report(
            invariant_report, output_dir / "invariant_report.json"
        )
        invariant_report.raise_for_errors()
        write_matching_reports(
            output_dir,
            main_rows,
            scenarios,
            tau_levels,
            phase="main",
            acceptance_min=float(settings["acceptance_min"]),
            acceptance_max=float(settings["acceptance_max"]),
            bootstrap_samples=int(settings["bootstrap_samples"]),
            bootstrap_seed=int(settings["bootstrap_seed"]) + 2,
            include_pairs=confirmatory_pairs,
        )
        if main_confirmatory:
            auth_path = output_dir / "main_confirmatory_authorization.json"
            authorization = json.loads(auth_path.read_text(encoding="utf-8"))
            authorization["n_main_episodes"] = len(main_rows)
            auth_path.write_text(
                json.dumps(authorization, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    _write_manifest_v2(
        output_dir,
        args.config,
        seed_paths,
        requested_phase=args.phase,
        workers=args.workers,
        quick=not is_full,
        validation_accepted=accepted,
        forced_main=bool(args.force_main and not accepted and main_rows),
        n_main_episodes=len(main_rows),
        ignore_paths=manifest_ignore,
        matching_cycle=cycle,
        restricted_main=bool(run_restricted and main_rows),
        n_confirmatory_cells=len(cell_list) if main_rows else 0,
        main_confirmatory_adopted=bool(main_confirmatory and main_rows),
        full_main_blocked=bool(main_confirmatory and main_rows),
        periods_source=main_confirmatory_meta.get("periods_source"),
        periods_sha256=main_confirmatory_meta.get("periods_sha256"),
    )
    if main_confirmatory and main_rows:
        latest = args.results_dir.resolve() / "LATEST_RUN.txt"
        latest.write_text(output_dir.name + "\n", encoding="utf-8")
    print(f"Completed Phase 2 {args.phase}: {output_dir}", flush=True)
    if args.phase == "validate" and not accepted:
        return 2
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
