"""Paper-ready plots for the TTC replan-threshold experiment."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .stats import bootstrap_knee_stability, pareto_front, select_pareto_knee


MODE_COLORS = {"ET": "#16697A", "PER": "#DB6400"}
MODE_LABELS = {"ET": "ET (по событию)", "PER": "PER-matched"}
MODE_MARKERS = {"ET": "o", "PER": "s"}
PLOT_MODES = ("ET", "PER")


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "tau",
        "mode",
        "collision",
        "success",
        "n_replans",
        "sum_planning_time_ms",
        "mean_planning_time_ms",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Plotting input is missing columns: {', '.join(missing)}")
    selected = df[df["mode"].isin(PLOT_MODES)].copy()
    if selected.empty:
        raise ValueError("Plotting requires ET and/or PER episodes.")
    selected["tau"] = pd.to_numeric(selected["tau"], errors="raise")
    return selected


def _bootstrap_curve(
    df: pd.DataFrame,
    value_column: str,
    seed: int,
    n_resamples: int = 2_000,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | str]] = []
    for (scenario, mode, tau), group in df.groupby(
        ["scenario", "mode", "tau"], sort=True
    ):
        values = group[value_column].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        mean = float(values.mean())
        if values.size == 1 or np.all(values == values[0]):
            low = high = mean
        else:
            indices = rng.integers(0, values.size, size=(n_resamples, values.size))
            means = values[indices].mean(axis=1)
            low, high = np.quantile(means, [0.025, 0.975])
        rows.append(
            {
                "scenario": str(scenario),
                "mode": str(mode),
                "tau": float(tau),
                "mean": mean,
                "low": float(low),
                "high": float(high),
            }
        )
    return pd.DataFrame(rows)


def _style_axes(ax: plt.Axes) -> None:
    ax.grid(True, color="#D9D9D9", linewidth=0.7, alpha=0.75)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _synthetic_label(fig: plt.Figure, synthetic: bool) -> None:
    if synthetic:
        fig.text(
            0.5,
            0.5,
            "СИНТЕТИЧЕСКИЕ ДАННЫЕ",
            ha="center",
            va="center",
            fontsize=24,
            color="#B22222",
            alpha=0.11,
            rotation=28,
            weight="bold",
        )


def _save_figure(
    fig: plt.Figure,
    output_dir: Path,
    stem: str,
    synthetic: bool,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    _synthetic_label(fig, synthetic)
    fig.tight_layout()
    paths = [output_dir / f"{stem}.png", output_dir / f"{stem}.pdf"]
    fig.savefig(paths[0], dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(paths[1], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return paths


def _plot_curve(
    ax: plt.Axes,
    curve: pd.DataFrame,
    ylabel: str,
    percent: bool = False,
) -> None:
    for mode in PLOT_MODES:
        part = curve[curve["mode"] == mode].sort_values("tau")
        if part.empty:
            continue
        x = part["tau"].to_numpy(dtype=float)
        y = part["mean"].to_numpy(dtype=float)
        low = part["low"].to_numpy(dtype=float)
        high = part["high"].to_numpy(dtype=float)
        ax.plot(
            x,
            y,
            marker=MODE_MARKERS[mode],
            color=MODE_COLORS[mode],
            linewidth=2.0,
            markersize=6,
            label=MODE_LABELS[mode],
        )
        ax.fill_between(x, low, high, color=MODE_COLORS[mode], alpha=0.16)
    ax.set_xlabel("Порог TTC, τ (с)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(sorted(curve["tau"].unique()))
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
        ax.set_ylim(bottom=0)
    _style_axes(ax)
    ax.legend(frameon=False)


def _curve_facets(
    episodes: pd.DataFrame,
    value_column: str,
    *,
    seed: int,
    ylabel: str,
    title: str,
    output_dir: Path,
    stem: str,
    percent: bool = False,
    synthetic: bool = False,
    n_resamples: int = 2_000,
) -> list[Path]:
    paths: list[Path] = []
    heldout_mask = episodes["scenario"].astype(str).str.contains(
        "heldout", case=False, regex=False
    )
    cohorts = [("development", episodes[~heldout_mask])]
    if heldout_mask.any():
        cohorts.append(("heldout", episodes[heldout_mask]))
    for cohort_name, cohort in cohorts:
        if cohort.empty:
            continue
        curve = _bootstrap_curve(
            cohort, value_column, seed=seed, n_resamples=n_resamples
        )
        scenarios = sorted(curve["scenario"].unique())
        fig, axes = plt.subplots(
            1,
            len(scenarios),
            figsize=(6.3 * len(scenarios), 4.5),
            squeeze=False,
        )
        for ax, scenario in zip(axes[0], scenarios):
            _plot_curve(
                ax,
                curve[curve["scenario"] == scenario],
                ylabel,
                percent=percent,
            )
            ax.set_title(str(scenario))
        fig.suptitle(
            f"{title} — {'held-out' if cohort_name == 'heldout' else 'development'}",
            y=1.03,
        )
        output_stem = stem if cohort_name == "development" else f"{stem}_heldout"
        paths.extend(_save_figure(fig, output_dir, output_stem, synthetic))
    return paths


def plot_collision_rate_vs_tau(
    df: pd.DataFrame,
    output_dir: Path,
    synthetic: bool = False,
    n_resamples: int = 2_000,
) -> list[Path]:
    episodes = _prepare(df)
    return _curve_facets(
        episodes,
        "collision",
        seed=101,
        ylabel="Доля столкновений / Collision rate",
        title="Столкновения в зависимости от порога TTC",
        output_dir=output_dir,
        stem="collision_rate_vs_tau",
        percent=True,
        synthetic=synthetic,
        n_resamples=n_resamples,
    )


def plot_compute_vs_tau(
    df: pd.DataFrame,
    output_dir: Path,
    synthetic: bool = False,
    n_resamples: int = 2_000,
) -> list[Path]:
    episodes = _prepare(df)
    return _curve_facets(
        episodes,
        "n_replans",
        seed=202,
        ylabel="Среднее число перепланирований",
        title="Primary compute load: n_replans",
        output_dir=output_dir,
        stem="n_replans_vs_tau",
        synthetic=synthetic,
        n_resamples=n_resamples,
    ) + _curve_facets(
        episodes,
        "sum_planning_time_ms",
        seed=203,
        ylabel="Суммарное время на эпизод (мс)",
        title="Primary compute load: total planning time",
        output_dir=output_dir,
        stem="sum_planning_time_vs_tau",
        synthetic=synthetic,
        n_resamples=n_resamples,
    )


def _detect_knee(points: pd.DataFrame) -> pd.Series | None:
    """Compatibility wrapper around the pre-registered v2 knee rule."""
    knee = select_pareto_knee(points)
    if knee is None:
        return None
    return pd.Series(knee)


def plot_pareto_collision_vs_compute(
    df: pd.DataFrame, output_dir: Path, synthetic: bool = False
) -> list[Path]:
    episodes = _prepare(df)
    et = episodes[episodes["mode"] == "ET"]
    paths: list[Path] = []
    heldout = et["scenario"].astype(str).str.contains(
        "heldout", case=False, regex=False
    )
    for metric, ylabel, suffix in (
        ("n_replans", "Среднее число перепланирований", ""),
        (
            "sum_planning_time_ms",
            "Суммарное время планирования (мс)",
            "_planning_time_sensitivity",
        ),
    ):
        for cohort_name, cohort in (
            ("development", et[~heldout]),
            ("heldout", et[heldout]),
        ):
            if cohort.empty:
                continue
            scenarios = sorted(cohort["scenario"].unique())
            fig, axes = plt.subplots(
                1,
                len(scenarios),
                figsize=(6.2 * len(scenarios), 4.8),
                squeeze=False,
            )
            for ax, scenario in zip(axes[0], scenarios):
                points = (
                    cohort[cohort["scenario"] == scenario]
                    .groupby("tau", as_index=False)
                    .agg(collision=("collision", "mean"), compute=(metric, "mean"))
                )
                front = pareto_front(points)
                ax.scatter(
                    points["collision"],
                    points["compute"],
                    color="#999999",
                    alpha=0.65,
                    label="all τ",
                )
                ax.plot(
                    front["collision"],
                    front["compute"],
                    marker="o",
                    color=MODE_COLORS["ET"],
                    linewidth=2,
                    label="Pareto front",
                )
                for row in points.itertuples(index=False):
                    ax.annotate(
                        f"τ={row.tau:g}",
                        (row.collision, row.compute),
                        xytext=(5, 6),
                        textcoords="offset points",
                        fontsize=8,
                    )
                knee = select_pareto_knee(points)
                if knee is not None:
                    ax.scatter(
                        [knee["collision"]],
                        [knee["compute"]],
                        s=145,
                        facecolors="none",
                        edgecolors="#B22222",
                        linewidths=2,
                        label=f"τ*={knee['tau']:g}",
                    )
                ax.set_xlabel("Collision rate")
                ax.set_ylabel(ylabel)
                ax.set_title(str(scenario))
                ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0))
                _style_axes(ax)
                ax.legend(frameon=False)
            fig.suptitle("Scenario-specific ET Pareto fronts", y=1.03)
            cohort_suffix = "_heldout" if cohort_name == "heldout" else ""
            paths.extend(
                _save_figure(
                    fig,
                    output_dir,
                    f"pareto_collision_vs_compute{suffix}{cohort_suffix}",
                    synthetic,
                )
            )
    return paths


def plot_success_vs_tau(
    df: pd.DataFrame,
    output_dir: Path,
    synthetic: bool = False,
    n_resamples: int = 2_000,
) -> list[Path]:
    episodes = _prepare(df)
    return _curve_facets(
        episodes,
        "success",
        seed=303,
        ylabel="Доля успешных эпизодов / Success rate",
        title="Успешность в зависимости от порога TTC",
        output_dir=output_dir,
        stem="success_vs_tau",
        percent=True,
        synthetic=synthetic,
        n_resamples=n_resamples,
    )


def plot_knee_stability(
    df: pd.DataFrame,
    output_dir: Path,
    synthetic: bool = False,
    n_resamples: int = 2_000,
) -> list[Path]:
    """Plot bootstrap selection frequencies for the primary tau-star rule."""
    episodes = _prepare(df)
    stability = bootstrap_knee_stability(
        episodes,
        compute_col="n_replans",
        n_resamples=n_resamples,
        seed=20_261_207,
    )
    paths: list[Path] = []
    if stability.empty:
        return paths
    heldout = stability["scenario"].astype(str).str.contains(
        "heldout", case=False, regex=False
    )
    for cohort_name, cohort in (
        ("development", stability[~heldout]),
        ("heldout", stability[heldout]),
    ):
        if cohort.empty:
            continue
        scenarios = sorted(cohort["scenario"].unique())
        fig, axes = plt.subplots(
            1,
            len(scenarios),
            figsize=(5.8 * len(scenarios), 4.3),
            squeeze=False,
        )
        for ax, scenario in zip(axes[0], scenarios):
            part = cohort[cohort["scenario"] == scenario].sort_values("tau")
            colors = [
                "#16697A" if value >= 0.70 else "#9CB7BD"
                for value in part["selection_frequency"]
            ]
            ax.bar(part["tau"].astype(str), part["selection_frequency"], color=colors)
            ax.axhline(0.70, color="#B22222", linestyle="--", label="70% stability")
            ax.set_ylim(0, 1)
            ax.set_xlabel("τ")
            ax.set_ylabel("Bootstrap selection frequency")
            decision = (
                str(part["decision"].iloc[0]) if "decision" in part.columns else ""
            )
            tau_star = (
                part["tau_star"].iloc[0] if "tau_star" in part.columns else np.nan
            )
            tau_text = "не определён" if pd.isna(tau_star) else f"{float(tau_star):g}"
            ax.set_title(f"{scenario}\n{decision}; τ*={tau_text}")
            _style_axes(ax)
            ax.legend(frameon=False)
        fig.suptitle("Bootstrap stability of scenario-specific τ*", y=1.03)
        suffix = "_heldout" if cohort_name == "heldout" else ""
        paths.extend(
            _save_figure(
                fig, output_dir, f"tau_star_stability{suffix}", synthetic
            )
        )
    return paths


def plot_planning_time_boxplot(
    df: pd.DataFrame, output_dir: Path, synthetic: bool = False
) -> list[Path]:
    episodes = _prepare(df)
    taus = sorted(episodes["tau"].unique())
    width = 0.32
    base_positions = np.arange(len(taus), dtype=float)
    fig, ax = plt.subplots(figsize=(8.5, 4.9))

    for mode, shift in (("ET", -width / 1.8), ("PER", width / 1.8)):
        values = [
            episodes[
                (episodes["mode"] == mode) & np.isclose(episodes["tau"], tau)
            ]["sum_planning_time_ms"].to_numpy(dtype=float)
            for tau in taus
        ]
        box = ax.boxplot(
            values,
            positions=base_positions + shift,
            widths=width,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "white", "linewidth": 1.5},
            whiskerprops={"color": MODE_COLORS[mode]},
            capprops={"color": MODE_COLORS[mode]},
        )
        for patch in box["boxes"]:
            patch.set_facecolor(MODE_COLORS[mode])
            patch.set_alpha(0.78)
            patch.set_edgecolor(MODE_COLORS[mode])

    ax.set_xticks(base_positions, [f"{tau:g}" for tau in taus])
    ax.set_xlabel("Порог TTC, τ (с)")
    ax.set_ylabel("Суммарное время планирования на эпизод (мс)")
    ax.set_title("Распределение вычислительного времени по τ")
    _style_axes(ax)
    ax.legend(
        handles=[
            Patch(facecolor=MODE_COLORS[mode], label=MODE_LABELS[mode])
            for mode in PLOT_MODES
        ],
        frameon=False,
    )
    return _save_figure(fig, output_dir, "planning_time_boxplot", synthetic)


def _boxplot_modes(ax: plt.Axes, episodes: pd.DataFrame, column: str) -> None:
    taus = sorted(episodes["tau"].unique())
    width = 0.32
    base_positions = np.arange(len(taus), dtype=float)
    for mode, shift in (("ET", -width / 1.8), ("PER", width / 1.8)):
        values = [
            episodes[
                (episodes["mode"] == mode) & np.isclose(episodes["tau"], tau)
            ][column].to_numpy(dtype=float)
            for tau in taus
        ]
        box = ax.boxplot(
            values,
            positions=base_positions + shift,
            widths=width,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "white", "linewidth": 1.5},
            whiskerprops={"color": MODE_COLORS[mode]},
            capprops={"color": MODE_COLORS[mode]},
        )
        for patch in box["boxes"]:
            patch.set_facecolor(MODE_COLORS[mode])
            patch.set_alpha(0.78)
            patch.set_edgecolor(MODE_COLORS[mode])
    ax.set_xticks(base_positions, [f"{tau:g}" for tau in taus])
    ax.set_xlabel("Порог TTC, τ (с)")
    _style_axes(ax)


def plot_timing_distributions(
    df: pd.DataFrame, output_dir: Path, synthetic: bool = False
) -> list[Path]:
    """Separate episode-load and per-call latency distributions.

    ``sum_planning_time_ms`` is the episode compute load.  ``mean_planning_time_ms``
    is the latency of one planner call and is not a load endpoint.
    """
    episodes = _prepare(df)
    heldout = episodes["scenario"].astype(str).str.contains(
        "heldout", case=False, regex=False
    )
    paths: list[Path] = []
    specs = (
        (
            "sum_planning_time_ms",
            "Суммарное время планирования на эпизод (мс)",
            "Нагрузка эпизода: sum_planning_time_ms",
            "timing_episode_load",
        ),
        (
            "mean_planning_time_ms",
            "Latency одного вызова планировщика (мс)",
            "Latency вызова, не нагрузка эпизода",
            "timing_per_call_latency",
        ),
    )
    for column, ylabel, title, stem in specs:
        for cohort_name, cohort in (
            ("development", episodes[~heldout]),
            ("heldout", episodes[heldout]),
        ):
            if cohort.empty:
                continue
            scenarios = sorted(cohort["scenario"].unique())
            fig, axes = plt.subplots(
                1,
                len(scenarios),
                figsize=(6.4 * len(scenarios), 4.6),
                squeeze=False,
            )
            for ax, scenario in zip(axes[0], scenarios):
                _boxplot_modes(
                    ax, cohort[cohort["scenario"] == scenario], column
                )
                ax.set_ylabel(ylabel)
                ax.set_title(str(scenario))
                ax.legend(
                    handles=[
                        Patch(facecolor=MODE_COLORS[mode], label=MODE_LABELS[mode])
                        for mode in PLOT_MODES
                    ],
                    frameon=False,
                )
            fig.suptitle(title, y=1.03)
            suffix = "_heldout" if cohort_name == "heldout" else ""
            paths.extend(_save_figure(fig, output_dir, f"{stem}{suffix}", synthetic))
    return paths


def plot_paired_risk_differences(
    df: pd.DataFrame,
    output_dir: Path,
    synthetic: bool = False,
    n_resamples: int = 2_000,
) -> list[Path]:
    """Paired ET−PER collision risk differences, held-out kept separate."""
    from .analysis import paired_et_vs_per

    episodes = _prepare(df)
    parts: list[pd.DataFrame] = []
    for scenario in sorted(episodes["scenario"].astype(str).unique()):
        for tau in sorted(episodes["tau"].unique()):
            try:
                comparison = paired_et_vs_per(
                    df, float(tau), scenario, n_resamples=n_resamples
                )
            except ValueError:
                continue
            parts.append(comparison[comparison["metric"] == "collision"])
    if not parts:
        return []
    paired = pd.concat(parts, ignore_index=True)
    heldout = paired["scenario"].astype(str).str.contains(
        "heldout", case=False, regex=False
    )
    paths: list[Path] = []
    for cohort_name, cohort in (
        ("development", paired[~heldout]),
        ("heldout", paired[heldout]),
    ):
        if cohort.empty:
            continue
        scenarios = sorted(cohort["scenario"].unique())
        fig, axes = plt.subplots(
            1,
            len(scenarios),
            figsize=(6.2 * len(scenarios), 4.5),
            squeeze=False,
        )
        for ax, scenario in zip(axes[0], scenarios):
            part = cohort[cohort["scenario"] == scenario].sort_values("tau")
            estimate = part["mean_difference_et_minus_per"].to_numpy(dtype=float)
            low = part["difference_ci_low"].to_numpy(dtype=float)
            high = part["difference_ci_high"].to_numpy(dtype=float)
            yerr = np.vstack([np.maximum(0, estimate - low), np.maximum(0, high - estimate)])
            ax.errorbar(
                part["tau"].to_numpy(dtype=float),
                estimate,
                yerr=yerr,
                fmt="o",
                color=MODE_COLORS["ET"],
                capsize=3,
                linewidth=1.5,
            )
            ax.axhline(0.0, color="#666666", linewidth=1.0)
            ax.set_xlabel("Порог TTC, τ (с)")
            ax.set_ylabel("Разность риска столкновения ET − PER")
            ax.set_title(str(scenario))
            _style_axes(ax)
        fig.suptitle("Парная разность риска столкновения ET − PER", y=1.03)
        suffix = "_heldout" if cohort_name == "heldout" else ""
        paths.extend(
            _save_figure(
                fig, output_dir, f"paired_collision_risk_difference{suffix}", synthetic
            )
        )
    return paths


def generate_all_plots(
    df: pd.DataFrame,
    output_dir: str | Path,
    synthetic: bool = False,
    bootstrap_resamples: int = 2_000,
) -> list[Path]:
    """Generate every required figure as both high-resolution PNG and PDF."""
    destination = Path(output_dir)
    paths = plot_collision_rate_vs_tau(
        df, destination, synthetic, bootstrap_resamples
    )
    paths.extend(plot_compute_vs_tau(df, destination, synthetic, bootstrap_resamples))
    paths.extend(plot_pareto_collision_vs_compute(df, destination, synthetic))
    paths.extend(plot_success_vs_tau(df, destination, synthetic, bootstrap_resamples))
    paths.extend(plot_timing_distributions(df, destination, synthetic))
    paths.extend(
        plot_paired_risk_differences(
            df, destination, synthetic, bootstrap_resamples
        )
    )
    paths.extend(plot_knee_stability(df, destination, synthetic, bootstrap_resamples))
    return paths
