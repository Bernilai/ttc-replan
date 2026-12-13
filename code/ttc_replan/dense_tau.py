"""Dense-τ and ET-only ladder protocols (article App. C, D, §5.1 holes).

Profiles under ``configs/protocols/``:

- ``appendix_c_dense_tau`` — App. C (seeds_h4_main, knee rules A/B)
- ``appendix_d_dense_tau`` — App. D / H1′ (seeds_main, logit models)
- ``et_ladder_holes`` — four descriptive ET ladder holes (main-grid gaps)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from .batch import et_grid_jobs, run_jobs, write_csv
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
from .stats import (
    bootstrap_knee_stability,
    fit_log_tau_models,
    select_pareto_knee,
    stability_decision,
)


EPISODE_COLUMNS = (
    "scenario",
    "tau",
    "seed",
    "mode",
    "success",
    "collision",
    "timeout",
    "elapsed_s",
    "n_replans",
    "sum_planning_time_ms",
    "phase",
    "label",
    "slug",
    "h4",
    "matched_claim",
    "per_scheduled",
)

EPS_C = 0.02
EPS_R = 10.0


def _cells_from_spec(spec: ProtocolSpec) -> list[tuple[str, float]]:
    if "cells" in spec.raw:
        return [(str(c["scenario"]), float(c["tau"])) for c in spec.raw["cells"]]
    scenario = str(spec.raw["scenario"])
    taus = [float(t) for t in spec.raw["taus"]]
    return [(scenario, t) for t in taus]


def summarize_vs_tau(episodes: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (scenario, tau), group in episodes.groupby(["scenario", "tau"], sort=True):
        n = len(group)
        collisions = int(group["collision"].astype(bool).sum())
        rows.append(
            {
                "scenario": scenario,
                "tau": float(tau),
                "n_episodes": n,
                "collisions": collisions,
                "collision_rate": collisions / n if n else math.nan,
                "mean_n_replans": float(group["n_replans"].mean()),
                "mean_sum_planning_time_ms": float(group["sum_planning_time_ms"].mean()),
            }
        )
    return pd.DataFrame(rows)


def step_pays(delta_c: float, delta_r: float) -> bool:
    dc = float(delta_c)
    dr = float(delta_r)
    if dr > 0.0 and dc * EPS_R > -EPS_C * dr:
        return False
    if dr <= 0.0 and dc >= 0.0:
        return False
    return True


def marginal_return_knee(summary: pd.DataFrame) -> dict[str, Any]:
    """Rule B: first grid step that fails to pay for its replan increase."""

    ordered = summary.sort_values("tau").reset_index(drop=True)
    steps: list[dict[str, Any]] = []
    for index in range(1, len(ordered)):
        delta_c = float(ordered.loc[index, "collision_rate"] - ordered.loc[index - 1, "collision_rate"])
        delta_r = float(ordered.loc[index, "mean_n_replans"] - ordered.loc[index - 1, "mean_n_replans"])
        pays = step_pays(delta_c, delta_r)
        steps.append(
            {
                "from_tau": float(ordered.loc[index - 1, "tau"]),
                "to_tau": float(ordered.loc[index, "tau"]),
                "delta_c": delta_c,
                "delta_r": delta_r,
                "pays": pays,
            }
        )
        if not pays:
            return {
                "rule": "B",
                "tau_star": float(ordered.loc[index - 1, "tau"]),
                "steps": steps,
            }
    return {
        "rule": "B",
        "tau_star": float(ordered.loc[len(ordered) - 1, "tau"]),
        "steps": steps,
    }


def score_knee(episodes: pd.DataFrame, *, bootstrap_seed: int = 20261207) -> dict[str, Any]:
    summary = summarize_vs_tau(episodes)
    points = summary.rename(
        columns={"collision_rate": "collision", "mean_n_replans": "compute"}
    )[["tau", "collision", "compute"]]
    rule_a = select_pareto_knee(points)
    stability = bootstrap_knee_stability(
        episodes.assign(mode="ET"),
        n_resamples=500,
        seed=bootstrap_seed,
    )
    stable: dict[str, Any] | None = None
    if rule_a is not None and not stability.empty:
        # Rows are per-tau; take the tau_star metadata from any row.
        row = stability.iloc[0].to_dict()
        freq = float(row.get("tau_star_selection_frequency", 0.0))
        ok, reason = stability_decision(
            float(row.get("tau_star", rule_a["tau"])),
            freq,
            defined=bool(row.get("knee_defined", True)),
        )
        stable = {
            "tau_star": float(row.get("tau_star", rule_a["tau"])),
            "selection_frequency": freq,
            "stable": bool(ok),
            "reason": reason,
        }
    rule_b = marginal_return_knee(summary)
    return {
        "summary": summary.to_dict(orient="records"),
        "rule_a": rule_a,
        "rule_a_stability": stable,
        "rule_b": rule_b,
    }


def score_h1prime(
    episodes: pd.DataFrame,
    *,
    bootstrap_seed: int = 20261207,
    n_resamples: int = 2000,
) -> dict[str, Any]:
    models = fit_log_tau_models(episodes, n_resamples=n_resamples, seed=bootstrap_seed)
    summary = summarize_vs_tau(episodes)

    def pick(outcome: str) -> dict[str, Any]:
        mask = (
            (models["specification"].astype(str) == "stratified")
            & (models["outcome"].astype(str) == outcome)
            & (models["term"].astype(str) == "log_tau")
        )
        rows = models.loc[mask]
        if rows.empty:
            return {}
        return rows.iloc[0].to_dict()

    collision = pick("collision")
    replans = pick("n_replans")
    safety_ok = bool(
        collision
        and math.isfinite(float(collision.get("ci_high", math.nan)))
        and float(collision["ci_high"]) < 0.0
    )
    load_ok = bool(
        replans
        and math.isfinite(float(replans.get("ci_low", math.nan)))
        and float(replans["ci_low"]) > 0.0
    )
    if safety_ok and load_ok:
        verdict = "fully_supported"
    elif safety_ok or load_ok:
        verdict = "partially_supported"
    else:
        verdict = "not_supported"
    return {
        "summary": summary.to_dict(orient="records"),
        "collision_model": {
            k: collision.get(k)
            for k in ("estimate", "ci_low", "ci_high", "converged", "reason")
            if k in collision
        },
        "replans_model": {
            k: replans.get(k)
            for k in ("estimate", "ci_low", "ci_high", "converged", "reason")
            if k in replans
        },
        "verdict": verdict,
        "safety_supported": safety_ok,
        "load_supported": load_ok,
    }


def run_protocol(
    spec: ProtocolSpec,
    *,
    workers: int = 1,
    smoke: bool = False,
    allow_seed_sha_mismatch: bool = False,
) -> Path:
    raw_config, _ = load_config(
        spec.resolve(spec.raw.get("simulation_config", "configs/config.yaml"))
    )
    seed_path = resolve_seed_file(spec)
    seeds = seed_take(spec, load_seeds(seed_path))
    if smoke:
        seeds = seeds[:2]
    expected_sha = None
    seed_sha_mismatch_allowed = False
    seed_sha_matches_yaml = True
    actual_seed_sha = sha256_file(seed_path) if not smoke else None
    freeze_id = spec.raw.get("freeze_id")
    historical_seed_replay = bool(spec.raw.get("historical_seed_replay", False))
    if isinstance(spec.raw.get("seeds"), Mapping):
        expected_sha = spec.raw["seeds"].get("sha256")
    if expected_sha and not smoke:
        actual = actual_seed_sha or sha256_file(seed_path)
        seed_sha_matches_yaml = actual.lower() == str(expected_sha).lower()
        if not seed_sha_matches_yaml:
            if not allow_seed_sha_mismatch:
                raise SystemExit(
                    f"Seed SHA mismatch for {seed_path}: {actual} != {expected_sha}"
                )
            seed_sha_mismatch_allowed = True
            print(
                "WARNING: proceeding with --allow-seed-sha-mismatch; "
                f"actual={actual} expected={expected_sha}. "
                "This is NOT a bit-identical historical seed replay. "
                "Prefer updating protocol YAML under an explicit freeze manifest.",
                flush=True,
            )
    # Matching YAML under freeze_20261213 still does NOT restore hist 040c581e….
    if freeze_id and not historical_seed_replay:
        historical_seed_replay = False

    cells = _cells_from_spec(spec)
    if smoke:
        cells = cells[:2]
    jobs = et_grid_jobs(
        raw_config=raw_config,
        scenarios=cells,
        seeds=seeds,
        phase=spec.phase,
        label=spec.label,
    )
    rows = run_jobs(jobs, workers=workers, label=spec.name)
    prefix = str(spec.raw.get("output_prefix", spec.name))
    run_dir = new_run_dir(prefix)
    tables = run_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    write_csv(run_dir / "episodes.csv", rows, EPISODE_COLUMNS)

    episodes = pd.DataFrame(rows)
    summary = summarize_vs_tau(episodes)
    summary.to_csv(tables / "summary_vs_tau.csv", index=False)

    analysis_cfg = dict(spec.raw.get("analysis") or {})
    analysis: dict[str, Any] = {"summary_rows": len(summary)}
    if analysis_cfg.get("knee_rule_a") or analysis_cfg.get("knee_rule_b"):
        analysis["knee"] = score_knee(episodes)
        write_json(tables / "knee_analysis.json", analysis["knee"])
    if analysis_cfg.get("h1prime_models"):
        analysis["h1prime"] = score_h1prime(episodes)
        write_json(tables / "h1prime_analysis.json", analysis["h1prime"])

    # Lightweight collision/load curves
    try:
        import matplotlib.pyplot as plt

        fig_dir = run_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        for scenario, group in summary.groupby("scenario"):
            g = group.sort_values("tau")
            fig, ax1 = plt.subplots(figsize=(6.0, 4.0))
            ax1.plot(g["tau"], g["collision_rate"], "o-", color="#c1121f", label="collision")
            ax1.set_xlabel("τ (s)")
            ax1.set_ylabel("collision rate")
            ax2 = ax1.twinx()
            ax2.plot(g["tau"], g["mean_n_replans"], "s--", color="#1d3557", label="n_replans")
            ax2.set_ylabel("mean n_replans")
            ax1.set_title(f"{scenario}: dense/ET grid")
            fig.tight_layout()
            stem = fig_dir / f"curve_{str(scenario).replace('-', '_')}"
            fig.savefig(f"{stem}.png", dpi=140)
            fig.savefig(f"{stem}.pdf")
            plt.close(fig)
    except Exception as exc:  # pragma: no cover
        analysis["plot_error"] = str(exc)

    write_json(
        run_dir / "run_manifest.json",
        {
            "protocol": spec.name,
            "phase": spec.phase,
            "label": spec.label,
            "protocol_sha256": sha256_file(spec.path),
            "seed_file": str(seed_path.relative_to(ROOT)).replace("\\", "/"),
            "seed_file_sha256": actual_seed_sha or sha256_file(seed_path),
            "seed_sha256_expected_in_yaml": (
                str(expected_sha) if expected_sha is not None else None
            ),
            "seed_sha_matches_yaml": bool(seed_sha_matches_yaml),
            "seed_sha_mismatch_allowed": bool(seed_sha_mismatch_allowed),
            # Honest under freeze_20261213: YAML now tracks current seeds_main,
            # but that is a NEW freeze — not restoration of hist 040c581e….
            "bit_identical_historical_seed_replay": bool(historical_seed_replay),
            "freeze_id": freeze_id,
            "n_episodes": len(rows),
            "smoke": smoke,
            "analysis": {
                k: v
                for k, v in analysis.items()
                if k not in {"knee", "h1prime"}
            },
            "knee_tau_star": (analysis.get("knee") or {}).get("rule_a", {}) or None,
            "h1prime_verdict": (analysis.get("h1prime") or {}).get("verdict"),
            "replaces_primary_h1": bool(analysis_cfg.get("replaces_primary_h1", False)),
            "relabels_appendix_c": bool(analysis_cfg.get("relabels_appendix_c", False)),
            "git": git_state(ROOT),
        },
    )
    if "h1prime" in analysis:
        write_json(run_dir / "h1prime_decision.json", analysis["h1prime"])
    if "knee" in analysis:
        write_json(run_dir / "knee_decision.json", analysis["knee"])
    (ROOT / "results" / "LATEST_RUN.txt").write_text(str(run_dir) + "\n", encoding="utf-8")
    return run_dir


def reanalyze_run_dir(run_dir: Path) -> Path:
    """Rewrite App. C/D tables from existing ``episodes.csv`` (no simulator)."""
    run_dir = Path(run_dir)
    episode_path = run_dir / "episodes.csv"
    if not episode_path.is_file():
        raise SystemExit(f"No episodes.csv under {run_dir}")
    episodes = pd.read_csv(episode_path)
    tables = run_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    summary = summarize_vs_tau(episodes)
    summary.to_csv(tables / "summary_vs_tau.csv", index=False)

    protocol = ""
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.is_file():
        try:
            protocol = str(json.loads(manifest_path.read_text(encoding="utf-8")).get("protocol") or "")
        except json.JSONDecodeError:
            protocol = ""

    name = run_dir.name.lower()
    if protocol == "appendix_c_dense_tau":
        want_knee, want_h1 = True, False
    elif protocol == "appendix_d_dense_tau":
        want_knee, want_h1 = False, True
    else:
        want_knee = (run_dir / "knee_decision.json").is_file() or "appendix_c" in name
        want_h1 = (run_dir / "h1prime_decision.json").is_file() or "appendix_d" in name

    if want_knee:
        knee = score_knee(episodes)
        write_json(tables / "knee_analysis.json", knee)
        write_json(run_dir / "knee_decision.json", knee)
    if want_h1:
        h1prime = score_h1prime(episodes)
        write_json(tables / "h1prime_analysis.json", h1prime)
        write_json(run_dir / "h1prime_decision.json", h1prime)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        default="appendix_d_dense_tau",
        help="appendix_c_dense_tau | appendix_d_dense_tau | et_ladder_holes",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--allow-seed-sha-mismatch",
        action="store_true",
        help=(
            "Proceed when seeds file SHA != protocol YAML expectation. "
            "For documented SHA verdict C only; does not rewrite YAML. "
            "Result is not a bit-identical historical replay."
        ),
    )
    parser.add_argument(
        "--from-episodes",
        type=Path,
        default=None,
        help="Recompute tables from an existing run dir (episodes.csv); no simulator.",
    )
    args = parser.parse_args(argv)
    if args.from_episodes is not None:
        reanalyze_run_dir(args.from_episodes)
        return 0
    run_protocol(
        load_protocol(args.protocol),
        workers=max(1, args.workers),
        smoke=args.smoke,
        allow_seed_sha_mismatch=bool(args.allow_seed_sha_mismatch),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
