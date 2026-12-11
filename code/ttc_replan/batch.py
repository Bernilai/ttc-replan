"""Shared episode batch runner for article protocols.

Wraps the scientific ``run_episode`` path with optional config overrides
(perception rate, prediction horizon) and ET / PER / ET_CLEARANCE modes.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import multiprocessing as mp
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .dstar_lite import DStarLite
from .scenarios import get_scenario
from .simulator import (
    DStarLitePlannerAdapter,
    SimulationMode,
    SimulatorConfig,
    run_episode,
)

Job = dict[str, Any]


def with_overrides(
    raw_config: Mapping[str, Any],
    *,
    perception_hz: float | None = None,
    prediction_horizon_s: float | None = None,
) -> dict[str, Any]:
    """Return a deep-copied simulator config with optional factor overrides."""

    raw = copy.deepcopy(dict(raw_config))
    simulation = dict(raw.get("simulation") or {})
    if perception_hz is not None:
        simulation["perception_hz"] = float(perception_hz)
    if prediction_horizon_s is not None:
        simulation["prediction_horizon_s"] = float(prediction_horizon_s)
    raw["simulation"] = simulation
    return raw


def _init_worker(raw_config: Mapping[str, Any]) -> None:
    global _WORKER_RAW
    _WORKER_RAW = dict(raw_config)


_WORKER_RAW: dict[str, Any] | None = None


def run_one_job(job: Job) -> dict[str, Any]:
    """Execute a single episode job. Used by workers and sequential smoke."""

    raw = job.get("raw_config")
    if raw is None:
        if _WORKER_RAW is None:
            raise RuntimeError("batch worker config was not initialized")
        raw = _WORKER_RAW
    config = SimulatorConfig.from_mapping(raw)
    scenario_name = str(job["scenario"])
    seed = int(job["seed"])
    mode = SimulationMode(str(job["mode"]))
    tau = job.get("tau")
    period_s = job.get("period_s")
    delta = job.get("delta_clearance_m")
    c_min = job.get("c_min_m")
    scenario = get_scenario(scenario_name, config.cell_size_m, seed)
    height, width = scenario.static_mask.shape
    planner = DStarLitePlannerAdapter(
        DStarLite(width=width, height=height, connectivity=config.connectivity)
    )
    result = run_episode(
        scenario,
        planner,
        config,
        mode,
        seed=seed,
        tau_s=None if tau in (None, "") else float(tau),
        period_s=None if period_s in (None, "") else float(period_s),
        delta_clearance_m=None if delta in (None, "") else float(delta),
        c_min_m=None if c_min in (None, "") else float(c_min),
    )
    replan_times = [float(log.t) for log in result.replan_logs]
    row = dict(result.summary)
    row.update(
        {
            "scenario": scenario_name,
            "seed": seed,
            "mode": mode.value if mode is not SimulationMode.ET_CLEARANCE else "ET_CLEARANCE",
            "tau": None if tau in (None, "") else float(tau),
            "period_s": "" if period_s in (None, "") else float(period_s),
            "delta_clearance_m": "" if delta in (None, "") else float(delta),
            "c_min_m": "" if c_min in (None, "") else float(c_min),
            "perception_hz": float(config.perception_hz),
            "prediction_horizon_s": float(
                getattr(config, "prediction_horizon_s", getattr(config, "horizon_s", math.nan))
            ),
            "success": int(result.success),
            "collision": int(result.collision),
            "timeout": int(result.timeout),
            "elapsed_s": float(result.elapsed_s),
            "n_replans": int(result.summary["n_replans"]),
            "sum_planning_time_ms": float(result.summary["sum_planning_time_ms"]),
            "replan_times_s": replan_times,
            "batch": str(job.get("batch", "")),
            "phase": str(job.get("phase", "")),
            "label": str(job.get("label", "")),
            "slug": str(job.get("slug", "")),
        }
    )
    # Keep JSON-serializable extras from the job (matched_claim flags, etc.).
    for key in ("matched_claim", "h4", "per_scheduled", "factor_name", "factor_value"):
        if key in job:
            row[key] = job[key]
    return row


def run_jobs(
    jobs: Sequence[Job],
    *,
    workers: int = 1,
    label: str = "batch",
    shared_raw: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run jobs; when ``shared_raw`` is set, workers receive it once via initializer."""

    if not jobs:
        return []
    if workers < 1:
        raise ValueError("workers must be >= 1")
    report_every = max(1, len(jobs) // 10)
    rows: list[dict[str, Any]] = []

    # Embed config per job when configs differ (perception/horizon sweeps).
    prepared: list[Job] = []
    for job in jobs:
        item = dict(job)
        if "raw_config" not in item and shared_raw is not None:
            item = {**item, "raw_config": None}  # filled via initializer
        prepared.append(item)

    if workers == 1:
        if shared_raw is not None:
            _init_worker(shared_raw)
        iterator: Iterable[dict[str, Any]] = (
            run_one_job(
                {**job, "raw_config": job.get("raw_config") or shared_raw}
                if shared_raw is not None or job.get("raw_config") is not None
                else job
            )
            for job in prepared
        )
        pool = None
    else:
        context = mp.get_context("spawn")
        if shared_raw is not None and all(job.get("raw_config") in (None, shared_raw) for job in prepared):
            pool = context.Pool(
                processes=workers,
                initializer=_init_worker,
                initargs=(dict(shared_raw),),
            )
            payloads = [
                {k: v for k, v in job.items() if k != "raw_config"} for job in prepared
            ]
            iterator = pool.imap_unordered(run_one_job, payloads, chunksize=1)
        else:
            pool = context.Pool(processes=workers)
            iterator = pool.imap_unordered(run_one_job, prepared, chunksize=1)
    try:
        for completed, row in enumerate(iterator, start=1):
            rows.append(row)
            if completed == len(jobs) or completed % report_every == 0:
                print(f"{label}: {completed}/{len(jobs)} episodes", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    def sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
        tau = row.get("tau")
        tau_key = -1.0 if tau in (None, "") else float(tau)
        factor = row.get("delta_clearance_m")
        factor_key = -1.0 if factor in (None, "") else float(factor)
        hz = float(row.get("perception_hz") or 0.0)
        horizon = float(row.get("prediction_horizon_s") or 0.0)
        return (
            str(row.get("scenario", "")),
            tau_key,
            factor_key,
            hz,
            horizon,
            str(row.get("mode", "")),
            int(row["seed"]),
        )

    return sorted(rows, key=sort_key)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            if isinstance(out.get("replan_times_s"), (list, tuple)):
                out["replan_times_s"] = json.dumps(list(out["replan_times_s"]))
            writer.writerow(out)


def et_grid_jobs(
    *,
    raw_config: Mapping[str, Any],
    scenarios: Sequence[str] | Sequence[tuple[str, float]],
    taus: Sequence[float] | None = None,
    seeds: Sequence[int],
    phase: str,
    label: str,
    perception_hz: float | None = None,
    prediction_horizon_s: float | None = None,
) -> list[Job]:
    """Build ET-only jobs for a Cartesian or explicit cell grid."""

    raw = with_overrides(
        raw_config,
        perception_hz=perception_hz,
        prediction_horizon_s=prediction_horizon_s,
    )
    cells: list[tuple[str, float]]
    if taus is None:
        cells = [(str(s), float(t)) for s, t in scenarios]  # type: ignore[misc]
    else:
        cells = [(str(s), float(t)) for s in scenarios for t in taus]  # type: ignore[arg-type]
    jobs: list[Job] = []
    for scenario, tau in cells:
        slug = f"{scenario.replace('-', '_')}_tau{tau:.1f}".replace(".", "")
        for seed in seeds:
            jobs.append(
                {
                    "raw_config": raw,
                    "scenario": scenario,
                    "tau": float(tau),
                    "mode": SimulationMode.ET.value,
                    "seed": int(seed),
                    "period_s": None,
                    "phase": phase,
                    "label": label,
                    "slug": slug,
                    "batch": "ET",
                    "h4": False,
                    "matched_claim": False,
                    "per_scheduled": False,
                }
            )
    return jobs


def paired_jobs(
    *,
    raw_config: Mapping[str, Any],
    scenario: str,
    tau: float,
    seeds: Sequence[int],
    period_s: float,
    phase: str,
    label: str,
    batch: str = "M",
    perception_hz: float | None = None,
    prediction_horizon_s: float | None = None,
) -> list[Job]:
    """Build paired ET + PER jobs for one cell."""

    raw = with_overrides(
        raw_config,
        perception_hz=perception_hz,
        prediction_horizon_s=prediction_horizon_s,
    )
    slug = f"{scenario.replace('-', '_')}_tau{tau:.1f}".replace(".", "")
    jobs: list[Job] = []
    for seed in seeds:
        jobs.append(
            {
                "raw_config": raw,
                "scenario": scenario,
                "tau": float(tau),
                "mode": SimulationMode.ET.value,
                "seed": int(seed),
                "period_s": None,
                "phase": phase,
                "label": label,
                "slug": slug,
                "batch": batch,
            }
        )
        jobs.append(
            {
                "raw_config": raw,
                "scenario": scenario,
                "tau": float(tau),
                "mode": SimulationMode.PER.value,
                "seed": int(seed),
                "period_s": float(period_s),
                "phase": phase,
                "label": label,
                "slug": slug,
                "batch": batch,
            }
        )
    return jobs


def clearance_jobs(
    *,
    raw_config: Mapping[str, Any],
    scenario: str,
    deltas: Sequence[float],
    seeds: Sequence[int],
    c_min_m: float,
    phase: str,
    label: str,
) -> list[Job]:
    jobs: list[Job] = []
    for delta in deltas:
        for seed in seeds:
            jobs.append(
                {
                    "raw_config": dict(raw_config),
                    "scenario": scenario,
                    "tau": None,
                    "mode": SimulationMode.ET_CLEARANCE.value,
                    "seed": int(seed),
                    "delta_clearance_m": float(delta),
                    "c_min_m": float(c_min_m),
                    "phase": phase,
                    "label": label,
                    "slug": f"clearance_d{delta:.2f}".replace(".", ""),
                    "batch": "screen",
                    "factor_name": "delta_clearance_m",
                    "factor_value": float(delta),
                }
            )
    return jobs
