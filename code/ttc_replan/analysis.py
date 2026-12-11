"""Statistical analysis for the real TTC replan-threshold experiment.

The module accepts episode-level CSV or JSONL logs and produces bootstrap
summaries, paired ET/PER tests, and paper-ready figures. Missing input is an
error: the analysis CLI never substitutes synthetic observations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .stats import (
    adjust_pvalues,
    bootstrap_knee_stability,
    fit_log_tau_models,
    mcnemar_exact,
    paired_bootstrap_mean_ci,
    planning_time_log_sensitivity_table,
    seed_equal_operating_points,
    select_pareto_knee,
)

TAU_LEVELS = (0.3, 0.6, 1.0, 1.5, 2.5, 4.0)
SCENARIOS = (
    "open-crossing",
    "maze-office",
    "corridor-hard",
    "heldout-intersection-cut-in",
)
MODES = ("ET", "PER", "NO_REPLAN")
BOOTSTRAP_RESAMPLES = 2_000
BOOTSTRAP_SEED = 20_261_207

REQUIRED_COLUMNS = {
    "scenario",
    "tau",
    "mode",
    "seed",
    "success",
    "collision",
    "timeout",
    "n_replans",
    "sum_planning_time_ms",
    "mean_planning_time_ms",
}

SUMMARY_METRICS = {
    "collision_rate": "collision",
    "success_rate": "success",
    "timeout_rate": "timeout",
    "mean_n_replans": "n_replans",
    "mean_sum_planning_time_ms": "sum_planning_time_ms",
}

PAIRED_METRICS = {
    "collision": "collision",
    "n_replans": "n_replans",
    "sum_planning_time_ms": "sum_planning_time_ms",
}

OPTIONAL_SUMMARY_METRICS = {
    "mean_per_call_latency_ms": "mean_planning_time_ms",
    "mean_min_predicted_path_clearance_m": "min_predicted_path_clearance_m",
    "mean_min_actual_clearance_m": "min_actual_clearance_m",
    "clearance_violation_rate": "clearance_violation",
    "mean_min_ttc_pre_event": "min_ttc_pre_event",
    "mean_min_positive_ttc": "min_positive_ttc",
    "mean_frac_finite_ttc": "frac_finite_ttc",
    "mean_expanded_nodes": "expanded_nodes_mean",
    "mean_expanded_nodes_sum": "expanded_nodes_sum",
}

OPTIONAL_PAIRED_METRICS = {
    "success": "success",
    "per_call_latency_ms": "mean_planning_time_ms",
    "min_predicted_path_clearance_m": "min_predicted_path_clearance_m",
    "min_actual_clearance_m": "min_actual_clearance_m",
    "min_ttc_pre_event": "min_ttc_pre_event",
    "min_positive_ttc": "min_positive_ttc",
    "frac_finite_ttc": "frac_finite_ttc",
    "expanded_nodes_mean": "expanded_nodes_mean",
}

PRIMARY_METRICS = {"collision", "n_replans", "sum_planning_time_ms"}
# V1 min_ttc is never an outcome. min_clearance is only a v1 alias for
# predicted-path clearance and is not aggregated under its old name.
BANNED_OUTCOME_SOURCES = {"min_ttc", "min_clearance"}
DIAGNOSTIC_FIELDS = (
    "min_ttc_pre_event",
    "min_positive_ttc",
    "frac_finite_ttc",
    "time_to_first_zero_ttc_s",
    "min_actual_clearance_m",
    "min_predicted_path_clearance_m",
)
CONDITIONAL_ON_FINITE = {
    "min_ttc_pre_event",
    "min_positive_ttc",
    "time_to_first_zero_ttc_s",
    "min_actual_clearance_m",
    "min_predicted_path_clearance_m",
}


def is_heldout_scenario(name: object) -> bool:
    """Detect held-out scenarios by their frozen scenario name."""
    return "heldout" in str(name).lower()


def _validate_episodes(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize an episode table."""
    missing = sorted(REQUIRED_COLUMNS.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required episode columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("Episode table is empty.")

    result = df.copy()
    # V1 compatibility only: min_clearance was predicted clearance.
    if (
        "min_predicted_path_clearance_m" not in result.columns
        and "min_clearance" in result.columns
    ):
        result["min_predicted_path_clearance_m"] = result["min_clearance"]
    result["scenario"] = result["scenario"].astype(str).str.strip()
    result["mode"] = result["mode"].astype(str).str.strip().str.upper()

    invalid_modes = sorted(set(result["mode"]).difference(MODES))
    if invalid_modes:
        raise ValueError(
            f"Unsupported mode values: {invalid_modes}. Expected one of {MODES}."
        )

    possible_numeric_columns = [
        "tau",
        "seed",
        "success",
        "collision",
        "timeout",
        "n_replans",
        "sum_planning_time_ms",
        "mean_planning_time_ms",
        "min_clearance",
        "min_predicted_path_clearance_m",
        "min_actual_clearance_m",
        "min_ttc",
        "min_ttc_pre_event",
        "min_positive_ttc",
        "frac_finite_ttc",
        "time_to_first_zero_ttc_s",
        "clearance_violation",
        "path_length_final",
        "expanded_nodes_mean",
    ]
    numeric_columns = [
        column for column in possible_numeric_columns if column in result.columns
    ]

    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    required_numeric = list(set(numeric_columns).intersection(REQUIRED_COLUMNS))
    bad_numeric = [column for column in required_numeric if result[column].isna().any()]
    if bad_numeric:
        raise ValueError(
            "Required numeric columns contain missing or non-numeric values: "
            + ", ".join(sorted(bad_numeric))
        )

    for column in ("success", "collision", "timeout", "clearance_violation"):
        if column not in result.columns:
            continue
        invalid = ~result[column].isin([0, 1])
        if invalid.any():
            raise ValueError(f"Column '{column}' must contain only 0/1 values.")
        result[column] = result[column].astype(int)

    if (result["tau"] < 0).any():
        raise ValueError("Column 'tau' must be non-negative.")
    if (result["n_replans"] < 0).any():
        raise ValueError("Column 'n_replans' must be non-negative.")
    if (
        "frac_finite_ttc" in result
        and (
            (result["frac_finite_ttc"] < 0)
            | (result["frac_finite_ttc"] > 1)
        ).any()
    ):
        raise ValueError("Column 'frac_finite_ttc' must lie in [0, 1].")
    if (result[["sum_planning_time_ms", "mean_planning_time_ms"]] < 0).any().any():
        raise ValueError("Planning-time columns must be non-negative.")

    result["seed"] = result["seed"].astype(int)
    if not {"min_ttc_pre_event", "min_positive_ttc"}.intersection(result.columns):
        # V1 min_ttc is deliberately not promoted to an outcome.
        result.attrs["ttc_diagnostics_warning"] = (
            "No pre-event/positive TTC diagnostic is present; min_ttc ignored as outcome."
        )
    return result.sort_values(["scenario", "tau", "mode", "seed"]).reset_index(drop=True)


def load_episodes(path: str | Path) -> pd.DataFrame:
    """Load and validate episode-level CSV or JSONL data.

    Parameters
    ----------
    path:
        Input file ending in ``.csv``, ``.jsonl``, ``.ndjson``, or ``.json``.
    """
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Episode file not found: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(input_path)
    elif suffix in {".jsonl", ".ndjson"}:
        frame = pd.read_json(input_path, lines=True)
    elif suffix == ".json":
        try:
            frame = pd.read_json(input_path, lines=True)
        except ValueError:
            frame = pd.read_json(input_path)
    else:
        raise ValueError(
            f"Unsupported episode format '{suffix}'. Use CSV or JSONL."
        )
    return _validate_episodes(frame)


def _bootstrap_mean_ci(
    values: Iterable[float],
    rng: np.random.Generator,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[float, float, float]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return np.nan, np.nan, np.nan

    mean = float(np.mean(array))
    if array.size == 1 or np.all(array == array[0]):
        return mean, mean, mean

    indices = rng.integers(0, array.size, size=(n_resamples, array.size))
    bootstrap_means = np.mean(array[indices], axis=1)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    return mean, float(low), float(high)


def _bootstrap_median_ci(
    values: Iterable[float],
    rng: np.random.Generator,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[float, float, float]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return np.nan, np.nan, np.nan
    estimate = float(np.median(array))
    if array.size == 1 or np.all(array == array[0]):
        return estimate, estimate, estimate
    indices = rng.integers(0, array.size, size=(n_resamples, array.size))
    medians = np.median(array[indices], axis=1)
    low, high = np.quantile(medians, [0.025, 0.975])
    return estimate, float(low), float(high)


def _wilson_ci(values: Iterable[float]) -> tuple[float, float, float]:
    """Mean binary rate and 95% Wilson interval."""
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return np.nan, np.nan, np.nan
    proportion = float(array.mean())
    z = 1.959963984540054
    denominator = 1.0 + z**2 / array.size
    center = (proportion + z**2 / (2 * array.size)) / denominator
    half_width = (
        z
        * np.sqrt(
            proportion * (1 - proportion) / array.size
            + z**2 / (4 * array.size**2)
        )
        / denominator
    )
    return proportion, float(center - half_width), float(center + half_width)


def aggregate_by_condition(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate each scenario × tau × mode with 95% bootstrap CIs.

    Every metric has numeric ``*_ci_low`` and ``*_ci_high`` columns plus a
    paper-friendly ``*_mean_ci`` string.
    """
    episodes = _validate_episodes(df)
    banned = (
        set(SUMMARY_METRICS.values())
        | set(PAIRED_METRICS.values())
        | set(OPTIONAL_SUMMARY_METRICS.values())
        | set(OPTIONAL_PAIRED_METRICS.values())
    ) & BANNED_OUTCOME_SOURCES
    if banned:
        raise RuntimeError(
            "Banned V1 fields are configured as outcomes: " + ", ".join(sorted(banned))
        )
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows: list[dict[str, object]] = []

    grouped = episodes.groupby(["scenario", "tau", "mode"], sort=True, observed=True)
    for (scenario, tau, mode), group in grouped:
        row: dict[str, object] = {
            "scenario": scenario,
            "tau": float(tau),
            "mode": mode,
            "n_episodes": int(len(group)),
        }
        available_metrics = {
            **SUMMARY_METRICS,
            **{
                output: source
                for output, source in OPTIONAL_SUMMARY_METRICS.items()
                if source in group.columns
            },
        }
        for output_name, source_name in available_metrics.items():
            if source_name in {"collision", "success", "timeout"}:
                mean, low, high = _wilson_ci(group[source_name])
            else:
                mean, low, high = _bootstrap_mean_ci(group[source_name], rng)
            row[output_name] = mean
            row[f"{output_name}_ci_low"] = low
            row[f"{output_name}_ci_high"] = high
            row[f"{output_name}_mean_ci"] = (
                f"{mean:.3f} [{low:.3f}, {high:.3f}]"
            )
        median_rng = np.random.default_rng(BOOTSTRAP_SEED + 17 + len(rows))
        for median_name, source_name in (
            ("median_n_replans", "n_replans"),
            ("median_sum_planning_time_ms", "sum_planning_time_ms"),
        ):
            median, low, high = _bootstrap_median_ci(group[source_name], median_rng)
            row[median_name] = median
            row[f"{median_name}_ci_low"] = low
            row[f"{median_name}_ci_high"] = high
            row[f"{median_name}_mean_ci"] = f"{median:.3f} [{low:.3f}, {high:.3f}]"
        rows.append(row)

    return pd.DataFrame(rows)


def paired_et_vs_per(
    df: pd.DataFrame,
    tau: float,
    scenario: str | None = None,
    n_resamples: int = 10_000,
) -> pd.DataFrame:
    """Compare ET and PER on matched scenario/seed pairs.

    Returns Wilcoxon signed-rank p-values and a paired-bootstrap 95% CI for
    the mean difference ``ET - PER``. When ``scenario`` is omitted, scenario
    remains part of the pairing key, so seeds are never mixed across maps.
    """
    episodes = _validate_episodes(df)
    selected = episodes[
        np.isclose(episodes["tau"].to_numpy(dtype=float), float(tau))
        & episodes["mode"].isin(["ET", "PER"])
    ].copy()
    if scenario is not None:
        selected = selected[selected["scenario"] == scenario]

    if selected.empty:
        raise ValueError(f"No ET/PER episodes found for tau={tau}, scenario={scenario}.")

    pair_keys = ["scenario", "seed"]
    # Averaging duplicate logs prevents a repeated row from creating a false pair.
    available_metrics = {
        **PAIRED_METRICS,
        **{
            output: source
            for output, source in OPTIONAL_PAIRED_METRICS.items()
            if source in selected.columns
        },
    }
    paired_source = (
        selected.groupby(pair_keys + ["mode"], as_index=False, observed=True)[
            list(dict.fromkeys(available_metrics.values()))
        ]
        .mean()
    )
    pivot = paired_source.pivot(index=pair_keys, columns="mode")
    rng = np.random.default_rng(BOOTSTRAP_SEED + int(round(float(tau) * 1_000)))
    rows: list[dict[str, object]] = []

    for metric_name, source_name in available_metrics.items():
        if (source_name, "ET") not in pivot or (source_name, "PER") not in pivot:
            continue
        metric_pairs = pivot[[(source_name, "ET"), (source_name, "PER")]].dropna()
        et_values = metric_pairs[(source_name, "ET")].to_numpy(dtype=float)
        per_values = metric_pairs[(source_name, "PER")].to_numpy(dtype=float)
        finite_pairs = np.isfinite(et_values) & np.isfinite(per_values)
        et_values = et_values[finite_pairs]
        per_values = per_values[finite_pairs]
        differences = et_values - per_values
        if differences.size == 0:
            continue

        if source_name == "collision":
            et_only, per_only, p_value = mcnemar_exact(et_values, per_values)
            statistic = float(min(et_only, per_only))
            test_name = "mcnemar_exact"
            discordant_et_only = et_only
            discordant_per_only = per_only
        elif np.allclose(differences, 0.0):
            statistic, p_value = 0.0, 1.0
            test_name = "wilcoxon"
            discordant_et_only = np.nan
            discordant_per_only = np.nan
        else:
            test = wilcoxon(
                differences,
                zero_method="pratt",
                alternative="two-sided",
                method="auto",
            )
            statistic, p_value = float(test.statistic), float(test.pvalue)
            test_name = "wilcoxon"
            discordant_et_only = np.nan
            discordant_per_only = np.nan

        _, ci_low, ci_high = paired_bootstrap_mean_ci(
            differences,
            n_resamples=n_resamples,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        rows.append(
            {
                "scenario": scenario if scenario is not None else "ALL",
                "tau": float(tau),
                "metric": metric_name,
                "n_pairs": int(differences.size),
                "et_mean": float(np.mean(et_values)),
                "per_mean": float(np.mean(per_values)),
                "mean_difference_et_minus_per": float(np.mean(differences)),
                "difference_ci_low": ci_low,
                "difference_ci_high": ci_high,
                "test": test_name,
                "wilcoxon_statistic": statistic,
                "discordant_et_only": discordant_et_only,
                "discordant_per_only": discordant_per_only,
                "p_value_two_sided": p_value,
            }
        )

    if not rows:
        raise ValueError(
            f"No matched ET/PER seed pairs found for tau={tau}, scenario={scenario}."
        )
    return pd.DataFrame(rows)


def _format_markdown_value(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value).replace("|", r"\|").replace("\n", " ")


def _to_markdown(df: pd.DataFrame) -> str:
    """Render Markdown without adding a dependency on ``tabulate``."""
    columns = [str(column) for column in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(_format_markdown_value(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def _knee_table(episodes: pd.DataFrame, compute_col: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    et = episodes[episodes["mode"] == "ET"]
    for scenario, group in et.groupby("scenario", sort=True, observed=True):
        points = seed_equal_operating_points(group, compute_col)
        knee = select_pareto_knee(points)
        rows.append(
            {
                "scenario": scenario,
                "compute_metric": compute_col,
                "tau_star": np.nan if knee is None else knee["tau"],
                "knee_defined": knee is not None,
                "chord_distance": np.nan if knee is None else knee["distance"],
                "n_pareto": np.nan if knee is None else knee["n_pareto"],
                "heldout": is_heldout_scenario(scenario),
            }
        )
    return pd.DataFrame(rows)


def apply_multiplicity_adjustment(
    paired: pd.DataFrame, exploratory_adjustment: str = "none"
) -> pd.DataFrame:
    """Holm for each primary endpoint; optional FDR for exploratory endpoints.

    Development and held-out cohorts are separate families.  A held-out
    comparison does not spend or inherit the development adjustment.
    """
    result = paired.copy()
    if result.empty:
        return result
    if "heldout" not in result.columns:
        result["heldout"] = result["scenario"].map(is_heldout_scenario)
    result["p_value_adjusted"] = np.nan
    result["adjustment_method"] = "none"
    result["comparison_family"] = ""
    grouped = result.groupby(["metric", "heldout"], sort=False).groups
    for (metric, heldout_flag), indices in grouped.items():
        method = "holm" if metric in PRIMARY_METRICS else exploratory_adjustment
        cohort = "heldout" if bool(heldout_flag) else "development"
        role = "primary" if metric in PRIMARY_METRICS else "exploratory"
        values = result.loc[indices, "p_value_two_sided"]
        result.loc[indices, "p_value_adjusted"] = pd.Series(
            adjust_pvalues(values, method), index=values.index
        )
        result.loc[indices, "adjustment_method"] = method
        result.loc[indices, "comparison_family"] = f"{role}:{metric}:{cohort}"
    return result


def build_diagnostic_table(df: pd.DataFrame) -> pd.DataFrame:
    """TTC and clearance diagnostics.  V1 ``min_ttc`` is not summarized."""
    episodes = _validate_episodes(df)
    rng = np.random.default_rng(BOOTSTRAP_SEED + 29)
    rows: list[dict[str, object]] = []
    grouped = episodes.groupby(["scenario", "tau", "mode"], sort=True, observed=True)
    for (scenario, tau, mode), group in grouped:
        row: dict[str, object] = {
            "scenario": scenario,
            "tau": float(tau),
            "mode": mode,
            "heldout": is_heldout_scenario(scenario),
            "n_episodes": int(len(group)),
            "v1_min_ttc_present": "min_ttc" in group.columns,
            "v1_min_ttc_used": False,
        }
        for field in DIAGNOSTIC_FIELDS:
            prefix = field
            if field not in group.columns:
                row[f"{prefix}_mean"] = np.nan
                row[f"{prefix}_ci_low"] = np.nan
                row[f"{prefix}_ci_high"] = np.nan
                row[f"{prefix}_n_finite"] = 0
                row[f"{prefix}_fraction_finite"] = np.nan
                continue
            values = pd.to_numeric(group[field], errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(values)
            row[f"{prefix}_n_finite"] = int(finite.sum())
            row[f"{prefix}_fraction_finite"] = (
                float(finite.mean()) if values.size else np.nan
            )
            summarized = values[finite] if field in CONDITIONAL_ON_FINITE else values
            mean, low, high = _bootstrap_mean_ci(summarized, rng)
            row[f"{prefix}_mean"] = mean
            row[f"{prefix}_ci_low"] = low
            row[f"{prefix}_ci_high"] = high
        if "clearance_violation" in group.columns:
            rate, low, high = _wilson_ci(group["clearance_violation"])
            row["clearance_violation_rate"] = rate
            row["clearance_violation_rate_ci_low"] = low
            row["clearance_violation_rate_ci_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def _compute_detail_table(summary: pd.DataFrame) -> pd.DataFrame:
    preferred = [
        "scenario",
        "tau",
        "mode",
        "heldout",
        "n_episodes",
        "mean_n_replans",
        "mean_n_replans_ci_low",
        "mean_n_replans_ci_high",
        "median_n_replans",
        "median_n_replans_ci_low",
        "median_n_replans_ci_high",
        "mean_sum_planning_time_ms",
        "mean_sum_planning_time_ms_ci_low",
        "mean_sum_planning_time_ms_ci_high",
        "median_sum_planning_time_ms",
        "median_sum_planning_time_ms_ci_low",
        "median_sum_planning_time_ms_ci_high",
        "mean_per_call_latency_ms",
        "mean_per_call_latency_ms_ci_low",
        "mean_per_call_latency_ms_ci_high",
        "mean_expanded_nodes",
        "mean_expanded_nodes_ci_low",
        "mean_expanded_nodes_ci_high",
        "mean_expanded_nodes_sum",
        "mean_expanded_nodes_sum_ci_low",
        "mean_expanded_nodes_sum_ci_high",
    ]
    columns = [column for column in preferred if column in summary.columns]
    return summary.loc[:, columns].copy()


def _knee_decision_table(stability: pd.DataFrame) -> pd.DataFrame:
    if stability.empty:
        return stability.copy()
    columns = [
        "scenario",
        "compute_metric",
        "heldout",
        "tau_star",
        "tau_star_selection_frequency",
        "undefined_frequency",
        "most_selected_tau",
        "max_selection_frequency",
        "stable",
        "decision",
        "knee_defined",
        "stability_threshold",
        "n_resamples",
    ]
    present = [column for column in columns if column in stability.columns]
    return (
        stability.sort_values(["scenario", "compute_metric", "tau"], kind="stable")
        .drop_duplicates(["scenario", "compute_metric"], keep="first")
        .loc[:, present]
        .reset_index(drop=True)
    )


def _decision_markdown(decisions: pd.DataFrame) -> str:
    lines = [
        "# Решение по τ*",
        "",
        "Основная метрика колена — `n_replans`. Повтор с `sum_planning_time_ms` "
        "является sensitivity и не заменяет основное колено.",
        "τ* берётся из предрегистрированного правила §7.4 на полной выборке. "
        "Он устойчив только если seed-block bootstrap выбирает это же значение "
        "не менее чем в 70% реплик; неопределённые реплики остаются в знаменателе.",
        "Иначе вывод формулируется как «устойчивое колено не найдено». "
        "Совпадение scenario-specific τ* не объявляется универсальным порогом.",
        "",
    ]
    if decisions.empty:
        lines.append("_Нет ET-эпизодов для правила колена._")
        return "\n".join(lines) + "\n"
    for row in decisions.itertuples(index=False):
        cohort = "held-out" if bool(getattr(row, "heldout", False)) else "development"
        metric = row.compute_metric
        if row.decision == "stable_knee" and pd.notna(row.tau_star):
            statement = (
                f"устойчивое колено τ*={float(row.tau_star):g} "
                f"(частота {float(row.tau_star_selection_frequency):.1%})"
            )
        elif row.decision == "undefined_knee":
            statement = "устойчивое колено не найдено: колено не определяется"
        else:
            frequency = getattr(row, "tau_star_selection_frequency", np.nan)
            frequency_text = (
                "не определена" if pd.isna(frequency) else f"{float(frequency):.1%}"
            )
            statement = (
                "устойчивое колено не найдено: "
                f"частота выбора τ* полной выборки равна {frequency_text}"
            )
        lines.append(f"- `{row.scenario}` / `{metric}` ({cohort}): {statement}")
    return "\n".join(lines) + "\n"


def _read_sidecar_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.insert(0, "source_file", str(path))
    return frame


def collect_result_sidecars(
    results_dir: str | Path | None, tables_dir: str | Path
) -> dict[str, Path]:
    """Copy matching and invariant artifacts already written by the runner.

    The analysis does not recompute matching and does not require those files.
    Absence is recorded instead of being omitted.
    """
    tables = Path(tables_dir)
    tables.mkdir(parents=True, exist_ok=True)
    quality_frames: list[pd.DataFrame] = []
    timing_frames: list[pd.DataFrame] = []
    if results_dir is not None:
        root = Path(results_dir)
        for kind, bucket in (
            ("matching_quality", quality_frames),
            ("matching_timing", timing_frames),
        ):
            seen_phases: set[str] = set()
            for folder in (root / "matching", root):
                if not folder.is_dir():
                    continue
                for path in sorted(folder.glob(f"{kind}_*.csv")):
                    phase = path.stem.removeprefix(f"{kind}_")
                    if phase in seen_phases:
                        continue
                    seen_phases.add(phase)
                    bucket.append(_read_sidecar_csv(path))

    def _empty(kind: str) -> pd.DataFrame:
        return pd.DataFrame({"status": ["not_found"], "artifact": [kind]})

    quality = (
        pd.concat(quality_frames, ignore_index=True)
        if quality_frames
        else _empty("matching_quality")
    )
    timing = (
        pd.concat(timing_frames, ignore_index=True)
        if timing_frames
        else _empty("matching_timing")
    )
    quality_path = tables / "matching_quality_summary.csv"
    timing_path = tables / "matching_timing_summary.csv"
    quality.to_csv(quality_path, index=False)
    timing.to_csv(timing_path, index=False)

    audit: dict[str, object] = {
        "invariant_status": "not_found",
        "validation_gate_status": "not_found",
        "n_episodes": np.nan,
        "n_errors": np.nan,
        "n_warnings": np.nan,
        "passed_checks": "",
        "skipped_checks": "",
        "error_codes": "",
        "validation_required_for_main": np.nan,
        "n_failed_matching_pairs": np.nan,
    }
    if results_dir is not None:
        root = Path(results_dir)
        invariant_path = root / "invariant_report.json"
        gate_path = root / "validation_gate.json"
        if invariant_path.exists():
            try:
                payload = json.loads(invariant_path.read_text(encoding="utf-8"))
                errors = payload.get("errors") or []
                warnings = payload.get("warnings") or []
                audit.update(
                    {
                        "invariant_status": "ok" if payload.get("ok") else "failed",
                        "n_episodes": payload.get("n_episodes", np.nan),
                        "n_errors": len(errors),
                        "n_warnings": len(warnings),
                        "passed_checks": ";".join(payload.get("passed_checks") or []),
                        "skipped_checks": ";".join(payload.get("skipped_checks") or []),
                        "error_codes": ";".join(
                            str(item.get("code", ""))
                            for item in errors
                            if isinstance(item, dict)
                        ),
                    }
                )
            except (OSError, json.JSONDecodeError, AttributeError):
                audit["invariant_status"] = "unreadable"
        if gate_path.exists():
            try:
                gate = json.loads(gate_path.read_text(encoding="utf-8"))
                failed_pairs = gate.get("failed_pairs") or []
                audit["validation_gate_status"] = (
                    "accepted" if gate.get("accepted") else "rejected"
                )
                audit["validation_required_for_main"] = gate.get("required_for_main")
                audit["n_failed_matching_pairs"] = len(failed_pairs)
            except (OSError, json.JSONDecodeError, AttributeError):
                audit["validation_gate_status"] = "unreadable"
    audit_frame = pd.DataFrame([audit])
    audit_path = tables / "invariant_audit_summary.csv"
    audit_frame.to_csv(audit_path, index=False)
    audit_md = tables / "invariant_audit_summary.md"
    audit_md.write_text(
        "# Invariant и matching audit\n\n"
        "Файл только переносит уже записанные runner-артефакты. "
        "Отсутствие отчёта не подменяется пересчётом matching.\n\n"
        + _to_markdown(audit_frame),
        encoding="utf-8",
    )
    return {
        "matching_quality_summary": quality_path,
        "matching_timing_summary": timing_path,
        "invariant_audit_summary": audit_path,
        "invariant_audit_markdown": audit_md,
    }


def save_summary_tables(
    df: pd.DataFrame,
    out_dir: str | Path,
    *,
    exploratory_adjustment: str = "none",
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    results_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Write v2 scenario-stratified tables, paired tests, and knee stability."""
    episodes = _validate_episodes(df)
    tables_dir = Path(out_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    summary = aggregate_by_condition(episodes)
    summary["heldout"] = summary["scenario"].map(is_heldout_scenario)
    compact_columns = ["scenario", "tau", "mode", "n_episodes"] + [
        f"{metric}_mean_ci" for metric in SUMMARY_METRICS
    ]
    compact = summary[compact_columns].copy()

    paired_parts: list[pd.DataFrame] = []
    et_per = episodes[episodes["mode"].isin(["ET", "PER"])]
    for scenario_name in sorted(et_per["scenario"].unique()):
        for tau in sorted(et_per["tau"].unique()):
            try:
                paired_parts.append(
                    paired_et_vs_per(
                        episodes,
                        float(tau),
                        scenario_name,
                        n_resamples=max(1, bootstrap_resamples),
                    )
                )
            except ValueError:
                pass
    paired = pd.concat(paired_parts, ignore_index=True) if paired_parts else pd.DataFrame()
    if not paired.empty:
        paired["heldout"] = paired["scenario"].map(is_heldout_scenario)
        paired = apply_multiplicity_adjustment(paired, exploratory_adjustment)

    knee = pd.concat(
        [
            _knee_table(episodes, "n_replans"),
            _knee_table(episodes, "sum_planning_time_ms"),
        ],
        ignore_index=True,
    )
    stability = pd.concat(
        [
            bootstrap_knee_stability(
                episodes,
                compute_col="n_replans",
                n_resamples=max(1, bootstrap_resamples),
                seed=BOOTSTRAP_SEED,
            ),
            bootstrap_knee_stability(
                episodes,
                compute_col="sum_planning_time_ms",
                n_resamples=max(1, bootstrap_resamples),
                seed=BOOTSTRAP_SEED + 10_000,
            ),
        ],
        ignore_index=True,
    )
    if not stability.empty:
        stability["heldout"] = stability["scenario"].map(is_heldout_scenario)
    decisions = _knee_decision_table(stability)
    diagnostics = build_diagnostic_table(episodes)
    log_sensitivity = planning_time_log_sensitivity_table(
        episodes,
        n_resamples=max(1, bootstrap_resamples),
        seed=BOOTSTRAP_SEED + 20_000,
    )
    models = fit_log_tau_models(
        episodes,
        n_resamples=max(1, bootstrap_resamples),
        seed=BOOTSTRAP_SEED + 30_000,
    )
    compute_detail = _compute_detail_table(summary)

    paths = {
        "summary_csv": tables_dir / "summary_by_condition.csv",
        "summary_markdown": tables_dir / "summary_by_condition.md",
        "summary_development_csv": tables_dir / "summary_development.csv",
        "summary_heldout_csv": tables_dir / "summary_heldout.csv",
        "paper_csv": tables_dir / "paper_summary.csv",
        "paper_markdown": tables_dir / "paper_summary.md",
        "paired_csv": tables_dir / "paired_et_vs_per.csv",
        "paired_markdown": tables_dir / "paired_et_vs_per.md",
        "paired_development_csv": tables_dir / "paired_development.csv",
        "paired_heldout_csv": tables_dir / "paired_heldout.csv",
        "knee_csv": tables_dir / "tau_star_knee.csv",
        "knee_stability_csv": tables_dir / "tau_star_bootstrap_stability.csv",
        "knee_decision_csv": tables_dir / "tau_star_decision.csv",
        "knee_decision_markdown": tables_dir / "tau_star_decision.md",
        "diagnostics_csv": tables_dir / "ttc_clearance_diagnostics.csv",
        "diagnostics_development_csv": tables_dir / "ttc_clearance_diagnostics_development.csv",
        "diagnostics_heldout_csv": tables_dir / "ttc_clearance_diagnostics_heldout.csv",
        "log_sensitivity_csv": tables_dir / "planning_time_log_sensitivity.csv",
        "models_csv": tables_dir / "log_tau_models.csv",
        "compute_csv": tables_dir / "compute_by_condition.csv",
    }
    summary.to_csv(paths["summary_csv"], index=False)
    summary[~summary["heldout"]].to_csv(
        paths["summary_development_csv"], index=False
    )
    summary[summary["heldout"]].to_csv(paths["summary_heldout_csv"], index=False)
    paths["summary_markdown"].write_text(
        "# Сводные результаты по условиям\n\n"
        "Binary endpoints use Wilson 95% CI; continuous endpoints use bootstrap "
        "95% CI. Held-out rows are explicitly labelled and exported separately.\n\n"
        + _to_markdown(summary),
        encoding="utf-8",
    )
    compact.to_csv(paths["paper_csv"], index=False)
    paths["paper_markdown"].write_text(
        "# Компактная таблица для статьи\n\n" + _to_markdown(compact),
        encoding="utf-8",
    )
    paired.to_csv(paths["paired_csv"], index=False)
    if not paired.empty:
        paired[~paired["heldout"]].to_csv(
            paths["paired_development_csv"], index=False
        )
        paired[paired["heldout"]].to_csv(paths["paired_heldout_csv"], index=False)
    else:
        paired.to_csv(paths["paired_development_csv"], index=False)
        paired.to_csv(paths["paired_heldout_csv"], index=False)
    paths["paired_markdown"].write_text(
        "# Парные сравнения ET и PER-matched\n\n"
        "Разность определена как ET − PER. Для collision это paired risk "
        "difference; CI получен парным bootstrap по seed внутри `(scenario, τ)`. "
        "Первичная семья Holm — точечные ET−PER сравнения одного primary endpoint "
        "(`collision`, `n_replans` или `sum_planning_time_ms`) отдельно для "
        "development и отдельно для held-out. Exploratory endpoints в Holm не входят; "
        "`--exploratory-adjustment fdr_bh` применяет Benjamini–Hochberg внутри "
        "endpoint и когорты. Незначимость не означает эквивалентность.\n\n"
        + (_to_markdown(paired) if not paired.empty else "_Нет полных пар._\n"),
        encoding="utf-8",
    )
    knee.to_csv(paths["knee_csv"], index=False)
    stability.to_csv(paths["knee_stability_csv"], index=False)
    decisions.to_csv(paths["knee_decision_csv"], index=False)
    paths["knee_decision_markdown"].write_text(
        _decision_markdown(decisions), encoding="utf-8"
    )
    diagnostics.to_csv(paths["diagnostics_csv"], index=False)
    if not diagnostics.empty:
        diagnostics[~diagnostics["heldout"]].to_csv(
            paths["diagnostics_development_csv"], index=False
        )
        diagnostics[diagnostics["heldout"]].to_csv(
            paths["diagnostics_heldout_csv"], index=False
        )
    else:
        diagnostics.to_csv(paths["diagnostics_development_csv"], index=False)
        diagnostics.to_csv(paths["diagnostics_heldout_csv"], index=False)
    log_sensitivity.to_csv(paths["log_sensitivity_csv"], index=False)
    models.to_csv(paths["models_csv"], index=False)
    compute_detail.to_csv(paths["compute_csv"], index=False)
    paths.update(collect_result_sidecars(results_dir, tables_dir))
    return paths


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze the TTC replan-threshold experiment."
    )
    parser.add_argument(
        "--episodes",
        type=Path,
        default=None,
        help="Episode-level CSV or JSONL. Overrides --results-dir discovery.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Canonical run directory containing episodes.csv.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: results dir or input parent).",
    )
    parser.add_argument(
        "--exploratory-adjustment",
        choices=("none", "fdr_bh"),
        default="none",
        help="Optional FDR adjustment for exploratory paired endpoints.",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=BOOTSTRAP_RESAMPLES,
        help="Bootstrap resamples for CI and tau-star stability.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.bootstrap_resamples < 1:
        raise ValueError("--bootstrap-resamples must be positive.")
    if args.episodes is not None:
        episode_path = args.episodes
    elif args.results_dir is not None:
        candidates = [
            args.results_dir / "episodes.csv",
            args.results_dir / "main_episodes.csv",
            args.results_dir / "episodes.jsonl",
        ]
        episode_path = next((path for path in candidates if path.exists()), candidates[0])
    else:
        episode_path = Path("results/episodes.csv")
    source_dir = args.results_dir or episode_path.parent
    out_dir = args.out or source_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes(episode_path)
    print(f"Loaded {len(episodes)} real episodes from {episode_path}")

    table_paths = save_summary_tables(
        episodes,
        out_dir,
        exploratory_adjustment=args.exploratory_adjustment,
        bootstrap_resamples=args.bootstrap_resamples,
        results_dir=source_dir,
    )

    from .plotting import generate_all_plots

    figure_paths = generate_all_plots(
        episodes,
        out_dir / "figures",
        synthetic=False,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    print(f"Wrote {len(table_paths)} tables and {len(figure_paths)} figure files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
