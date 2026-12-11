"""PER-matching statistics and report writers for the v2 protocol."""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence


QUALITY_COLUMNS = (
    "phase",
    "scenario",
    "tau",
    "n_et",
    "n_per",
    "r_et_hz",
    "r_per_hz",
    "absolute_rate_difference_hz",
    "ratio_r_per_over_r_et",
    "ratio_ci_low",
    "ratio_ci_high",
    "acceptance_min",
    "acceptance_max",
    "accepted",
)

TIMING_COLUMNS = (
    "phase",
    "scenario",
    "tau",
    "mode",
    "n_episodes",
    "n_first_replan",
    "mean_time_to_first_replan_s",
    "median_time_to_first_replan_s",
    "n_intervals",
    "mean_inter_replan_interval_s",
    "median_inter_replan_interval_s",
    "n_finite_ttc_at_replan",
    "mean_ttc_at_replan_s",
    "median_ttc_at_replan_s",
    "fraction_replans_ttc_0_to_1_s",
)


def pooled_rate(rows: Sequence[Mapping[str, Any]]) -> float:
    """Return sum(replans) / sum(elapsed time), excluding initial plans."""

    duration = sum(float(row["elapsed_s"]) for row in rows)
    if duration <= 0.0:
        return math.nan
    return sum(int(row["n_replans"]) for row in rows) / duration


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _paired_ratio_ci(
    et_rows: Sequence[Mapping[str, Any]],
    per_rows: Sequence[Mapping[str, Any]],
    *,
    samples: int,
    rng_seed: int,
) -> tuple[float, float]:
    """Bootstrap a pooled-rate ratio while keeping ET/PER seed pairs intact."""

    et_by_seed = {int(row["seed"]): row for row in et_rows}
    per_by_seed = {int(row["seed"]): row for row in per_rows}
    seeds = sorted(set(et_by_seed) & set(per_by_seed))
    if not seeds or samples <= 0:
        return math.nan, math.nan

    rng = random.Random(rng_seed)
    ratios: list[float] = []
    for _ in range(samples):
        selected = [seeds[rng.randrange(len(seeds))] for _ in seeds]
        et_replans = sum(int(et_by_seed[seed]["n_replans"]) for seed in selected)
        et_duration = sum(float(et_by_seed[seed]["elapsed_s"]) for seed in selected)
        per_replans = sum(int(per_by_seed[seed]["n_replans"]) for seed in selected)
        per_duration = sum(float(per_by_seed[seed]["elapsed_s"]) for seed in selected)
        if et_duration <= 0.0 or per_duration <= 0.0 or et_replans <= 0:
            continue
        et_rate = et_replans / et_duration
        per_rate = per_replans / per_duration
        ratios.append(per_rate / et_rate)
    return _percentile(ratios, 0.025), _percentile(ratios, 0.975)


def _include_pair(
    scenario: str,
    tau: float,
    include_pairs: Sequence[tuple[str, float]] | None,
) -> bool:
    """Keep every declared pair unless a restricted cell list is supplied."""

    if include_pairs is None:
        return True
    return any(
        str(scenario) == str(name)
        and math.isclose(float(tau), float(level), rel_tol=0.0, abs_tol=1e-9)
        for name, level in include_pairs
    )


def build_quality_report(
    rows: Sequence[Mapping[str, Any]],
    scenarios: Sequence[str],
    tau_levels: Sequence[float],
    *,
    phase: str,
    acceptance_min: float,
    acceptance_max: float,
    bootstrap_samples: int,
    bootstrap_seed: int,
    include_pairs: Sequence[tuple[str, float]] | None = None,
) -> list[dict[str, Any]]:
    """Build one matching row for every declared ``(scenario, tau)`` pair."""

    report: list[dict[str, Any]] = []
    for scenario_index, scenario in enumerate(scenarios):
        for tau_index, tau in enumerate(tau_levels):
            if not _include_pair(scenario, tau, include_pairs):
                continue
            part = [
                row
                for row in rows
                if str(row["scenario"]) == scenario
                and math.isclose(float(row["tau"]), float(tau))
            ]
            et_rows = [row for row in part if str(row["mode"]) == "ET"]
            per_rows = [row for row in part if str(row["mode"]) == "PER"]
            r_et = pooled_rate(et_rows)
            r_per = pooled_rate(per_rows)
            ratio = r_per / r_et if r_et > 0.0 else math.nan
            ci_low, ci_high = _paired_ratio_ci(
                et_rows,
                per_rows,
                samples=bootstrap_samples,
                rng_seed=bootstrap_seed + scenario_index * 10_000 + tau_index,
            )
            accepted = (
                len(et_rows) > 0
                and len(et_rows) == len(per_rows)
                and math.isfinite(ratio)
                and acceptance_min <= ratio <= acceptance_max
            )
            report.append(
                {
                    "phase": phase,
                    "scenario": scenario,
                    "tau": float(tau),
                    "n_et": len(et_rows),
                    "n_per": len(per_rows),
                    "r_et_hz": r_et,
                    "r_per_hz": r_per,
                    "absolute_rate_difference_hz": r_per - r_et,
                    "ratio_r_per_over_r_et": ratio,
                    "ratio_ci_low": ci_low,
                    "ratio_ci_high": ci_high,
                    "acceptance_min": acceptance_min,
                    "acceptance_max": acceptance_max,
                    "accepted": int(accepted),
                }
            )
    return report


def _json_numbers(value: Any) -> list[float]:
    if value in (None, ""):
        return []
    parsed = json.loads(value) if isinstance(value, str) else value
    return [float(item) for item in parsed]


def _finite_summary(values: Sequence[float]) -> tuple[int, float, float]:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return 0, math.nan, math.nan
    return len(finite), statistics.fmean(finite), statistics.median(finite)


def build_timing_report(
    rows: Sequence[Mapping[str, Any]],
    scenarios: Sequence[str],
    tau_levels: Sequence[float],
    *,
    phase: str,
    include_pairs: Sequence[tuple[str, float]] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate first/inter-replan timing and TTC-at-replan diagnostics."""

    report: list[dict[str, Any]] = []
    for scenario in scenarios:
        for tau in tau_levels:
            if not _include_pair(scenario, tau, include_pairs):
                continue
            for mode in ("ET", "PER"):
                part = [
                    row
                    for row in rows
                    if str(row["scenario"]) == scenario
                    and math.isclose(float(row["tau"]), float(tau))
                    and str(row["mode"]) == mode
                ]
                first = [
                    float(row["time_to_first_replan_s"])
                    for row in part
                    if math.isfinite(float(row.get("time_to_first_replan_s", math.nan)))
                ]
                intervals = [
                    value
                    for row in part
                    for value in _json_numbers(row.get("inter_replan_intervals_s", "[]"))
                ]
                ttc_values = [
                    value
                    for row in part
                    for value in _json_numbers(row.get("ttc_at_replan_s", "[]"))
                ]
                n_first, mean_first, median_first = _finite_summary(first)
                n_intervals, mean_interval, median_interval = _finite_summary(intervals)
                n_ttc, mean_ttc, median_ttc = _finite_summary(ttc_values)
                finite_ttc = [value for value in ttc_values if math.isfinite(value)]
                fraction_near = (
                    sum(0.0 <= value <= 1.0 for value in finite_ttc) / len(finite_ttc)
                    if finite_ttc
                    else math.nan
                )
                report.append(
                    {
                        "phase": phase,
                        "scenario": scenario,
                        "tau": float(tau),
                        "mode": mode,
                        "n_episodes": len(part),
                        "n_first_replan": n_first,
                        "mean_time_to_first_replan_s": mean_first,
                        "median_time_to_first_replan_s": median_first,
                        "n_intervals": n_intervals,
                        "mean_inter_replan_interval_s": mean_interval,
                        "median_inter_replan_interval_s": median_interval,
                        "n_finite_ttc_at_replan": n_ttc,
                        "mean_ttc_at_replan_s": mean_ttc,
                        "median_ttc_at_replan_s": median_ttc,
                        "fraction_replans_ttc_0_to_1_s": fraction_near,
                    }
                )
    return report


def _write_csv(
    path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_matching_reports(
    output_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    scenarios: Sequence[str],
    tau_levels: Sequence[float],
    *,
    phase: str,
    acceptance_min: float,
    acceptance_max: float,
    bootstrap_samples: int,
    bootstrap_seed: int,
    include_pairs: Sequence[tuple[str, float]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Write phase-specific quality and timing reports under ``matching/``."""

    quality = build_quality_report(
        rows,
        scenarios,
        tau_levels,
        phase=phase,
        acceptance_min=acceptance_min,
        acceptance_max=acceptance_max,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        include_pairs=include_pairs,
    )
    timing = build_timing_report(
        rows, scenarios, tau_levels, phase=phase, include_pairs=include_pairs
    )
    matching_dir = output_dir / "matching"
    quality_path = matching_dir / f"matching_quality_{phase}.csv"
    timing_path = matching_dir / f"matching_timing_{phase}.csv"
    _write_csv(quality_path, quality, QUALITY_COLUMNS)
    _write_csv(timing_path, timing, TIMING_COLUMNS)

    lines = [
        f"# PER-matched quality: {phase}",
        "",
        "Rates use pooled post-initial replans / pooled elapsed time. "
        "The CI is a paired seed bootstrap of the rate ratio.",
        "",
        "| scenario | tau | r_ET | r_PER | ratio | 95% CI | accepted |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in quality:
        lines.append(
            "| {scenario} | {tau:.3g} | {r_et_hz:.6g} | {r_per_hz:.6g} | "
            "{ratio_r_per_over_r_et:.6g} | [{ratio_ci_low:.6g}, "
            "{ratio_ci_high:.6g}] | {accepted} |".format(**row)
        )
    (matching_dir / f"matching_quality_{phase}.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    # Protocol-named top-level copies make canonical run artifacts easy to audit.
    _write_csv(output_dir / f"matching_quality_{phase}.csv", quality, QUALITY_COLUMNS)
    _write_csv(output_dir / f"matching_timing_{phase}.csv", timing, TIMING_COLUMNS)
    return quality, timing


def validation_passed(report: Sequence[Mapping[str, Any]]) -> bool:
    """Return true only when every declared pair passed validation."""

    return bool(report) and all(int(row["accepted"]) == 1 for row in report)
