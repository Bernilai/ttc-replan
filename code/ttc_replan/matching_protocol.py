"""YAML-driven H4 matching protocol (shared-censored-exposure estimator A).

Single orchestrator for H4 / App. A matching:

    C: fit T_A (ET + at most two PER corrections)
    V/T: accept only if rho in band
    M: claim only if V∧T pass and rho_M in band

Profiles: ``configs/protocols/h4_matched.yaml``, ``appendix_a_h4_rematch.yaml``,
and archive ``clearance_match_archive.yaml``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import matching_exposure as expo
from .batch import paired_jobs, run_jobs, write_csv
from .experiment import load_seeds
from .protocol import (
    ROOT,
    ProtocolSpec,
    load_protocol,
    new_run_dir,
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
    "batch",
    "period_s",
    "success",
    "collision",
    "timeout",
    "elapsed_s",
    "n_replans",
    "sum_planning_time_ms",
    "replan_times_s",
    "phase",
    "label",
    "slug",
)


def _settings_from_protocol(spec: ProtocolSpec, t_max_s: float) -> expo.MatchingSettings:
    raw = spec.raw
    band = raw.get("band", [expo.ACCEPTANCE_MIN, expo.ACCEPTANCE_MAX])
    generator = str(raw.get("bootstrap_generator", "ttc-replan-matching:bootstrap:0"))
    return expo.MatchingSettings(
        acceptance_min=float(band[0]),
        acceptance_max=float(band[1]),
        max_corrections=int(raw.get("max_corrections", expo.MAX_CORRECTIONS)),
        t_max_s=float(t_max_s),
        bootstrap_samples=int(raw.get("bootstrap_samples", expo.BOOTSTRAP_SAMPLES)),
        bootstrap_seed=expo.bootstrap_seed_from_generator(generator),
    )


def _seed_roles(spec: ProtocolSpec) -> dict[str, list[int]]:
    block = spec.raw["seeds"]
    roles = {
        "C": load_seeds(spec.resolve(block["calibration_file"]))[
            : int(block.get("n_calibration", 30))
        ],
        "V": load_seeds(spec.resolve(block["validation_file"]))[
            : int(block.get("n_validation", 30))
        ],
        "T": load_seeds(spec.resolve(block["transfer_file"]))[
            : int(block.get("n_transfer", 50))
        ],
        "M": load_seeds(spec.resolve(block["main_file"]))[
            : int(block.get("n_main", 100))
        ],
    }
    return roles


def _cells(spec: ProtocolSpec) -> list[tuple[str, float]]:
    if "cells" in spec.raw:
        return [(str(c["scenario"]), float(c["tau"])) for c in spec.raw["cells"]]
    scenarios = [str(s) for s in spec.raw["scenarios"]]
    taus = [float(t) for t in spec.raw["taus"]]
    return [(s, t) for s in scenarios for t in taus]


def _split_arms(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    et = [dict(r) for r in rows if str(r.get("mode", "")).upper().startswith("ET")]
    per = [
        dict(r)
        for r in rows
        if str(r.get("mode", "")).upper().startswith("PER")
    ]
    return et, per


def _run_paired(
    *,
    raw: Mapping[str, Any],
    scenario: str,
    tau: float,
    seeds: Sequence[int],
    period_s: float,
    phase: str,
    label: str,
    batch: str,
    workers: int,
) -> list[dict[str, Any]]:
    jobs = paired_jobs(
        raw_config=raw,
        scenario=scenario,
        tau=tau,
        seeds=seeds,
        period_s=period_s,
        phase=phase,
        label=label,
        batch=batch,
    )
    return run_jobs(jobs, workers=workers, label=f"{scenario} τ={tau} {batch}", shared_raw=None)


def _fit_cell(
    *,
    raw: Mapping[str, Any],
    scenario: str,
    tau: float,
    seeds_c: Sequence[int],
    settings: expo.MatchingSettings,
    phase: str,
    label: str,
    workers: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Calibrate T_A on role C with iterative PER corrections."""

    # ET on C
    et_jobs = paired_jobs(
        raw_config=raw,
        scenario=scenario,
        tau=tau,
        seeds=seeds_c,
        period_s=1.0,  # placeholder; ET arm ignores period
        phase=phase,
        label=label,
        batch="C",
    )
    et_only = [j for j in et_jobs if j["mode"] == "ET"]
    et_rows = run_jobs(et_only, workers=workers, label=f"{scenario} τ={tau} C-ET")
    et_arms = [expo.arm_from_row(r, settings.t_max_s) for r in et_rows]
    t0 = expo.initial_period_s(et_arms)
    all_rows = list(et_rows)
    if t0 is None:
        return (
            {
                "scenario": scenario,
                "tau": tau,
                "T_A_s": None,
                "n_corrections": 0,
                "status": "degenerate",
                "m_licensed": False,
                "matched_claim": False,
                "cell_status": "match-unstable",
            },
            all_rows,
        )

    period = float(t0)
    per_runs: list[list[expo.ArmLog]] = []
    fitted: dict[str, Any] = {"status": "awaiting_per", "next_period_s": period}
    for _ in range(settings.max_corrections + 1):
        per_jobs = [
            j
            for j in paired_jobs(
                raw_config=raw,
                scenario=scenario,
                tau=tau,
                seeds=seeds_c,
                period_s=period,
                phase=phase,
                label=label,
                batch="C",
            )
            if j["mode"] == "PER"
        ]
        per_rows = run_jobs(
            per_jobs, workers=workers, label=f"{scenario} τ={tau} C-PER@{period:.4g}"
        )
        all_rows.extend(per_rows)
        per_arms = [expo.arm_from_row(r, settings.t_max_s) for r in per_rows]
        per_runs.append(per_arms)
        fitted = expo.calibrate_period(et_arms, per_runs, settings)
        fitted = {**fitted, "scenario": scenario, "tau": tau}
        if fitted["status"] in {"frozen", "degenerate"}:
            return fitted, all_rows
        next_period = fitted.get("next_period_s")
        if next_period is None:
            return fitted, all_rows
        period = float(next_period)
    fitted = {**fitted, "scenario": scenario, "tau": tau}
    return fitted, all_rows


def run_cell(
    *,
    raw: Mapping[str, Any],
    scenario: str,
    tau: float,
    roles: Mapping[str, Sequence[int]],
    settings: expo.MatchingSettings,
    phase: str,
    label: str,
    workers: int,
    skip_main_if_unlicensed: bool = True,
) -> dict[str, Any]:
    """Full C→V→T→M pipeline for one (scenario, τ) cell."""

    fitted, c_rows = _fit_cell(
        raw=raw,
        scenario=scenario,
        tau=tau,
        seeds_c=roles["C"],
        settings=settings,
        phase=phase,
        label=label,
        workers=workers,
    )
    t_a = fitted.get("T_A_s")
    result: dict[str, Any] = {
        "scenario": scenario,
        "tau": float(tau),
        "T_A_s": t_a,
        "n_corrections": fitted.get("n_corrections"),
        "calibration_status": fitted.get("status"),
        "rho_V": None,
        "V_in_band": None,
        "rho_T": None,
        "T_in_band": None,
        "rho_M": None,
        "M_in_band": None,
        "m_licensed": False,
        "matched_claim": False,
        "cell_status": "match-unstable",
        "episodes": list(c_rows),
        "m_dir": None,
    }
    if t_a is None or not math.isfinite(float(t_a)):
        return result

    # Validation
    v_rows = _run_paired(
        raw=raw,
        scenario=scenario,
        tau=tau,
        seeds=roles["V"],
        period_s=float(t_a),
        phase=phase,
        label=label,
        batch="V",
        workers=workers,
    )
    result["episodes"].extend(v_rows)
    et_v, per_v = _split_arms(v_rows)
    score_v = expo.score_pair(et_v, per_v, t_max_s=settings.t_max_s, settings=settings)
    result["rho_V"] = score_v["rho"]
    result["V_in_band"] = score_v["in_band"]

    # Transfer
    t_rows = _run_paired(
        raw=raw,
        scenario=scenario,
        tau=tau,
        seeds=roles["T"],
        period_s=float(t_a),
        phase=phase,
        label=label,
        batch="T",
        workers=workers,
    )
    result["episodes"].extend(t_rows)
    et_t, per_t = _split_arms(t_rows)
    score_t = expo.score_pair(et_t, per_t, t_max_s=settings.t_max_s, settings=settings)
    result["rho_T"] = score_t["rho"]
    result["T_in_band"] = score_t["in_band"]

    m_licensed = bool(score_v["in_band"] and score_t["in_band"])
    result["m_licensed"] = m_licensed
    if not m_licensed and skip_main_if_unlicensed:
        result["cell_status"] = "match-unstable"
        return result

    m_rows = _run_paired(
        raw=raw,
        scenario=scenario,
        tau=tau,
        seeds=roles["M"],
        period_s=float(t_a),
        phase=phase,
        label=label,
        batch="M",
        workers=workers,
    )
    result["episodes"].extend(m_rows)
    et_m, per_m = _split_arms(m_rows)
    score_m = expo.score_pair(et_m, per_m, t_max_s=settings.t_max_s, settings=settings)
    result["rho_M"] = score_m["rho"]
    result["M_in_band"] = score_m["in_band"]
    matched = bool(m_licensed and score_m["in_band"])
    result["matched_claim"] = matched
    result["cell_status"] = "confirmatory" if matched else "match-unstable"
    return result


def analyze_h4_cells(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize matched_claim counts and emit figure-ready paired diffs hook."""

    n = len(cells)
    matched = sum(1 for c in cells if c.get("matched_claim"))
    licensed = sum(1 for c in cells if c.get("m_licensed"))
    return {
        "n_cells": n,
        "m_licensed": licensed,
        "matched_claim": matched,
        "failed_vt": sum(1 for c in cells if not c.get("m_licensed")),
        "failed_m": sum(
            1 for c in cells if c.get("m_licensed") and not c.get("matched_claim")
        ),
    }


def write_h4_tables(run_dir: Path, cells: Sequence[Mapping[str, Any]]) -> None:
    tables = run_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    columns = [
        "scenario",
        "tau",
        "T_A_s",
        "n_corrections",
        "rho_V",
        "V_in_band",
        "rho_T",
        "T_in_band",
        "m_licensed",
        "rho_M",
        "M_in_band",
        "matched_claim",
        "cell_status",
    ]
    rows = [{k: c.get(k) for k in columns} for c in cells]
    write_csv(tables / "h4_matched_summary.csv", rows, columns)

    lines = [
        "# H4 matching summary",
        "",
        "| scenario | τ | T_A | ρ_V | V | ρ_T | T | licensed | ρ_M | claim |",
        "| --- | ---: | ---: | ---: | --- | ---: | --- | --- | ---: | --- |",
    ]
    for c in cells:
        lines.append(
            "| {scenario} | {tau} | {T_A_s} | {rho_V} | {V_in_band} | {rho_T} | "
            "{T_in_band} | {m_licensed} | {rho_M} | {matched_claim} |".format(
                scenario=c.get("scenario"),
                tau=c.get("tau"),
                T_A_s="" if c.get("T_A_s") is None else f"{c['T_A_s']:.6g}",
                rho_V="" if c.get("rho_V") is None else f"{c['rho_V']:.4f}",
                V_in_band=c.get("V_in_band"),
                rho_T="" if c.get("rho_T") is None else f"{c['rho_T']:.4f}",
                T_in_band=c.get("T_in_band"),
                m_licensed=c.get("m_licensed"),
                rho_M="" if c.get("rho_M") is None else f"{c['rho_M']:.4f}",
                matched_claim=c.get("matched_claim"),
            )
        )
    (tables / "h4_matched_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_h4_collision_diff(
    run_dir: Path,
    cells: Sequence[Mapping[str, Any]],
) -> Path | None:
    """Paired ET−PER collision rate differences for matched_claim cells."""

    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return None

    matched = [c for c in cells if c.get("matched_claim")]
    if not matched:
        return None

    labels: list[str] = []
    diffs: list[float] = []
    for cell in matched:
        m_rows = [r for r in cell.get("episodes", []) if str(r.get("batch")) == "M"]
        et, per = _split_arms(m_rows)
        if not et or not per:
            continue
        et_by = {int(r["seed"]): r for r in et}
        per_by = {int(r["seed"]): r for r in per}
        seeds = sorted(set(et_by) & set(per_by))
        if not seeds:
            continue
        d = np.mean(
            [
                float(bool(et_by[s].get("collision"))) - float(bool(per_by[s].get("collision")))
                for s in seeds
            ]
        )
        labels.append(f"{cell['scenario']}\nτ={cell['tau']}")
        diffs.append(float(d))

    if not diffs:
        return None

    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(6.0, 0.9 * len(diffs)), 4.2))
    colors = ["#c1121f" if d > 0 else "#2a9d8f" for d in diffs]
    ax.bar(range(len(diffs)), diffs, color=colors)
    ax.axhline(0.0, color="#333", linewidth=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("ET − PER collision rate")
    ax.set_title("H4 matched cells: paired collision difference")
    fig.tight_layout()
    out = fig_dir / "h4_matched_collision_diff.png"
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    return out


def run_protocol(
    spec: ProtocolSpec,
    *,
    workers: int = 1,
    smoke: bool = False,
    cells_filter: Sequence[tuple[str, float]] | None = None,
) -> Path:
    raw_config, sim = load_config(spec.resolve(spec.raw.get("simulation_config", "configs/config.yaml")))
    settings = _settings_from_protocol(spec, sim.t_max_s)
    roles = _seed_roles(spec)
    if smoke:
        roles = {k: v[:2] for k, v in roles.items()}
    cells = cells_filter or _cells(spec)
    if smoke:
        cells = cells[:1]

    prefix = str(spec.raw.get("output_prefix", spec.name))
    run_dir = new_run_dir(prefix)
    outcomes: list[dict[str, Any]] = []
    all_episodes: list[dict[str, Any]] = []

    for scenario, tau in cells:
        print(f"=== matching cell {scenario} τ={tau} ===", flush=True)
        cell = run_cell(
            raw=raw_config,
            scenario=scenario,
            tau=tau,
            roles=roles,
            settings=settings,
            phase=spec.phase,
            label=spec.label,
            workers=workers,
        )
        # Persist per-cell M episodes when claimed/licensed
        cell_dir = run_dir / "cells" / f"{scenario.replace('-', '_')}_tau{tau:.1f}".replace(".", "")
        cell_dir.mkdir(parents=True, exist_ok=True)
        eps = cell.pop("episodes")
        write_csv(cell_dir / "episodes.csv", eps, EPISODE_COLUMNS)
        m_eps = [r for r in eps if str(r.get("batch")) == "M"]
        if m_eps:
            write_csv(cell_dir / "episodes_M.csv", m_eps, EPISODE_COLUMNS)
            cell["m_dir"] = str(cell_dir.relative_to(ROOT)).replace("\\", "/")
        # Keep episodes for figure helper only in-memory via re-attach
        cell["episodes"] = eps
        write_json(cell_dir / "cell_result.json", {k: v for k, v in cell.items() if k != "episodes"})
        outcomes.append(cell)
        all_episodes.extend(eps)

    write_csv(run_dir / "episodes.csv", all_episodes, EPISODE_COLUMNS)
    summary = analyze_h4_cells(outcomes)
    write_h4_tables(run_dir, outcomes)
    plot_h4_collision_diff(run_dir, outcomes)
    write_json(
        run_dir / "run_manifest.json",
        {
            "protocol": spec.name,
            "phase": spec.phase,
            "label": spec.label,
            "protocol_path": str(spec.path),
            "protocol_sha256": sha256_file(spec.path),
            "smoke": smoke,
            "workers": workers,
            "summary": summary,
            "git": git_state(ROOT),
            "cells": [
                {k: v for k, v in c.items() if k != "episodes"} for c in outcomes
            ],
        },
    )
    (ROOT / "results" / "LATEST_RUN.txt").write_text(str(run_dir) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        default="h4_matched",
        help="Protocol stem under configs/protocols/ (h4_matched | appendix_a_h4_rematch | …)",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="One cell, 2 seeds per role (fast API check)",
    )
    parser.add_argument(
        "--cell",
        action="append",
        default=[],
        help="Optional scenario:tau filter (repeatable), e.g. corridor-hard:0.3",
    )
    args = parser.parse_args(argv)
    spec = load_protocol(args.protocol)
    cells_filter = None
    if args.cell:
        cells_filter = []
        for item in args.cell:
            scenario, tau_s = item.rsplit(":", 1)
            cells_filter.append((scenario, float(tau_s)))
    run_protocol(spec, workers=max(1, int(args.workers)), smoke=bool(args.smoke), cells_filter=cells_filter)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
