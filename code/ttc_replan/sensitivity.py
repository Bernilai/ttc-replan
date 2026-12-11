"""Sensitivity / ablation protocols: perception, horizon, clearance screen.

Profiles:

- ``sensitivity_perception`` — corridor-hard × {5,10,20} Hz (article §4.6)
- ``sensitivity_horizon`` — corridor-hard × H∈{3,6,9} (App. B)
- ``ablation_clearance`` — Δclearance screen (article §4.7)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from .batch import clearance_jobs, et_grid_jobs, paired_jobs, run_jobs, with_overrides, write_csv
from .experiment import load_seeds
from .protocol import (
    ROOT,
    ProtocolSpec,
    load_protocol,
    new_run_dir,
    resolve_seed_file,
    seed_take,
    sha256_file,
    write_json,
)
from .reproducibility import git_state
from .simulator import load_config


EPISODE_COLUMNS = (
    "scenario",
    "tau",
    "seed",
    "mode",
    "perception_hz",
    "prediction_horizon_s",
    "period_s",
    "delta_clearance_m",
    "c_min_m",
    "success",
    "collision",
    "timeout",
    "elapsed_s",
    "n_replans",
    "sum_planning_time_ms",
    "phase",
    "label",
    "slug",
    "factor_name",
    "factor_value",
)


def _load_perception_periods(path: Path) -> dict[float, dict[float, float]]:
    """Map perception_hz -> {tau -> period_s} from frozen screen JSON."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    out: dict[float, dict[float, float]] = {}
    for block in payload:
        hz = float(block["perception_hz"])
        periods = {float(k): float(v) for k, v in dict(block["periods_s"]).items()}
        out[hz] = periods
    return out


def run_perception(spec: ProtocolSpec, *, workers: int, smoke: bool) -> Path:
    raw_config, _ = load_config(
        spec.resolve(spec.raw.get("simulation_config", "configs/config.yaml"))
    )
    seeds = seed_take(spec, load_seeds(resolve_seed_file(spec)))
    if smoke:
        seeds = seeds[:2]
    scenario = str(spec.raw["scenario"])
    taus = [float(t) for t in spec.raw["taus"]]
    rates = [float(h) for h in spec.raw["perception_hz"]]
    if smoke:
        taus = taus[:2]
        rates = rates[:2]
    include_per = bool(spec.raw.get("include_per", False))
    periods_map: dict[float, dict[float, float]] = {}
    if include_per:
        periods_map = _load_perception_periods(spec.resolve(spec.raw["frozen_periods"]))

    jobs: list[dict[str, Any]] = []
    for hz in rates:
        raw = with_overrides(raw_config, perception_hz=hz)
        for tau in taus:
            if include_per:
                period = periods_map[hz][tau]
                jobs.extend(
                    paired_jobs(
                        raw_config=raw,
                        scenario=scenario,
                        tau=tau,
                        seeds=seeds,
                        period_s=period,
                        phase=spec.phase,
                        label=spec.label,
                        batch="confirm",
                        perception_hz=hz,
                    )
                )
            else:
                jobs.extend(
                    et_grid_jobs(
                        raw_config=raw,
                        scenarios=[scenario],
                        taus=[tau],
                        seeds=seeds,
                        phase=spec.phase,
                        label=spec.label,
                        perception_hz=hz,
                    )
                )
    rows = run_jobs(jobs, workers=workers, label=spec.name)
    return _finalize(spec, rows, smoke=smoke, extra={"include_per": include_per})


def run_horizon(spec: ProtocolSpec, *, workers: int, smoke: bool) -> Path:
    raw_config, _ = load_config(
        spec.resolve(spec.raw.get("simulation_config", "configs/config.yaml"))
    )
    seeds = seed_take(spec, load_seeds(resolve_seed_file(spec)))
    if smoke:
        seeds = seeds[:2]
    scenario = str(spec.raw["scenario"])
    taus = [float(t) for t in spec.raw["taus"]]
    horizons = [float(h) for h in spec.raw["horizons_s"]]
    if smoke:
        taus = taus[:2]
        horizons = horizons[:2]
    jobs: list[dict[str, Any]] = []
    for horizon in horizons:
        raw = with_overrides(raw_config, prediction_horizon_s=horizon)
        jobs.extend(
            et_grid_jobs(
                raw_config=raw,
                scenarios=[scenario],
                taus=taus,
                seeds=seeds,
                phase=spec.phase,
                label=spec.label,
                prediction_horizon_s=horizon,
            )
        )
    rows = run_jobs(jobs, workers=workers, label=spec.name)
    return _finalize(spec, rows, smoke=smoke)


def run_clearance(spec: ProtocolSpec, *, workers: int, smoke: bool) -> Path:
    raw_config, _ = load_config(
        spec.resolve(spec.raw.get("simulation_config", "configs/config.yaml"))
    )
    seeds = seed_take(spec, load_seeds(resolve_seed_file(spec)))
    if smoke:
        seeds = seeds[:2]
    deltas = [float(d) for d in spec.raw["deltas_m"]]
    if smoke:
        deltas = deltas[:2]
    jobs = clearance_jobs(
        raw_config=raw_config,
        scenario=str(spec.raw["scenario"]),
        deltas=deltas,
        seeds=seeds,
        c_min_m=float(spec.raw.get("c_min_m", 0.0)),
        phase=spec.phase,
        label=spec.label,
    )
    rows = run_jobs(jobs, workers=workers, label=spec.name)
    return _finalize(spec, rows, smoke=smoke)


def _summarize(rows: Sequence[Mapping[str, Any]], factor: str) -> list[dict[str, Any]]:
    frame = pd.DataFrame(rows)
    if factor not in frame.columns:
        return []
    out: list[dict[str, Any]] = []
    group_cols = ["scenario", factor]
    if "tau" in frame.columns and frame["tau"].notna().any():
        group_cols.append("tau")
    for keys, group in frame.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        record = {col: keys[i] for i, col in enumerate(group_cols)}
        n = len(group)
        record.update(
            {
                "n_episodes": n,
                "collision_rate": float(group["collision"].astype(bool).mean()) if n else math.nan,
                "mean_n_replans": float(group["n_replans"].mean()) if n else math.nan,
                "mean_sum_planning_time_ms": float(group["sum_planning_time_ms"].mean())
                if n
                else math.nan,
            }
        )
        out.append(record)
    return out


def _finalize(
    spec: ProtocolSpec,
    rows: Sequence[Mapping[str, Any]],
    *,
    smoke: bool,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    prefix = str(spec.raw.get("output_prefix", spec.name))
    run_dir = new_run_dir(prefix)
    tables = run_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    write_csv(run_dir / "episodes.csv", rows, EPISODE_COLUMNS)

    kind = str(spec.raw.get("kind", spec.name))
    if kind == "sensitivity_perception":
        summary = _summarize(rows, "perception_hz")
        # Article table 11 style: mean over tau within each rate (ET)
        frame = pd.DataFrame(rows)
        et = frame[frame["mode"].astype(str).str.upper().str.startswith("ET")]
        rate_means = (
            et.groupby("perception_hz", sort=True)
            .agg(
                collision_rate=("collision", "mean"),
                mean_n_replans=("n_replans", "mean"),
                n_episodes=("seed", "count"),
            )
            .reset_index()
        )
        rate_means.to_csv(tables / "perception_means_over_tau.csv", index=False)
    elif kind == "sensitivity_horizon":
        summary = _summarize(rows, "prediction_horizon_s")
    else:
        summary = _summarize(rows, "delta_clearance_m")

    if summary:
        write_csv(
            tables / "summary_by_factor.csv",
            summary,
            list(summary[0].keys()),
        )

    try:
        import matplotlib.pyplot as plt

        fig_dir = run_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        if kind == "sensitivity_perception" and summary:
            by_hz = pd.DataFrame(summary)
            if "tau" in by_hz.columns:
                for hz, group in by_hz.groupby("perception_hz"):
                    g = group.sort_values("tau")
                    fig, ax = plt.subplots(figsize=(5.5, 3.6))
                    ax.plot(g["tau"], g["collision_rate"], "o-", label="collision")
                    ax.set_xlabel("τ")
                    ax.set_ylabel("collision rate")
                    ax.set_title(f"perception {hz} Hz")
                    fig.tight_layout()
                    fig.savefig(fig_dir / f"perception_{hz}hz.png", dpi=140)
                    plt.close(fig)
        elif kind == "sensitivity_horizon" and summary:
            by_h = pd.DataFrame(summary)
            for horizon, group in by_h.groupby("prediction_horizon_s"):
                g = group.sort_values("tau")
                fig, ax = plt.subplots(figsize=(5.5, 3.6))
                ax.plot(g["tau"], g["mean_n_replans"], "s-", color="#1d3557")
                ax.set_xlabel("τ")
                ax.set_ylabel("mean n_replans")
                ax.set_title(f"horizon H={horizon}s")
                fig.tight_layout()
                fig.savefig(fig_dir / f"horizon_{horizon}s.png", dpi=140)
                plt.close(fig)
        elif kind == "ablation_clearance" and summary:
            g = pd.DataFrame(summary).sort_values("delta_clearance_m")
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            ax.plot(g["delta_clearance_m"], g["collision_rate"], "o-", color="#c1121f")
            ax.set_xlabel("δ clearance (m)")
            ax.set_ylabel("collision rate")
            ax.set_title("clearance screen")
            fig.tight_layout()
            fig.savefig(fig_dir / "clearance_screen.png", dpi=140)
            plt.close(fig)
    except Exception as exc:  # pragma: no cover
        extra = {**(extra or {}), "plot_error": str(exc)}

    write_json(
        run_dir / "run_manifest.json",
        {
            "protocol": spec.name,
            "phase": spec.phase,
            "label": spec.label,
            "kind": kind,
            "protocol_sha256": sha256_file(spec.path),
            "n_episodes": len(rows),
            "smoke": smoke,
            "extra": dict(extra or {}),
            "git": git_state(ROOT),
        },
    )
    (ROOT / "results" / "LATEST_RUN.txt").write_text(str(run_dir) + "\n", encoding="utf-8")
    return run_dir


def run_protocol(spec: ProtocolSpec, *, workers: int = 1, smoke: bool = False) -> Path:
    kind = str(spec.raw.get("kind", ""))
    if kind == "sensitivity_perception":
        return run_perception(spec, workers=workers, smoke=smoke)
    if kind == "sensitivity_horizon":
        return run_horizon(spec, workers=workers, smoke=smoke)
    if kind in {"ablation_clearance", "clearance"}:
        return run_clearance(spec, workers=workers, smoke=smoke)
    raise ValueError(f"Unsupported sensitivity kind: {kind}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        default="sensitivity_perception",
        help="sensitivity_perception | sensitivity_horizon | ablation_clearance",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    run_protocol(load_protocol(args.protocol), workers=max(1, args.workers), smoke=args.smoke)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
