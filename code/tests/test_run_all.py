"""CLI checks for the root run_all.py orchestrator (no simulator)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def _load_run_all():
    spec = importlib.util.spec_from_file_location("run_all", REPO / "run_all.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_help_documents_recompute():
    completed = subprocess.run(
        [sys.executable, str(REPO / "run_all.py"), "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert "--recompute" in completed.stdout
    assert "ttc_replan.analysis" in completed.stdout
    assert "ttc_replan.tost" in completed.stdout


def test_recompute_missing_episodes_exits_2():
    run_all = _load_run_all()
    assert (
        run_all.main(
            ["--recompute", "--episodes", str(REPO / "no_such_episodes.csv")]
        )
        == 2
    )


def test_recompute_analysis_from_synthetic_csv(tmp_path: Path):
    run_all = _load_run_all()
    episodes = tmp_path / "episodes.csv"
    rows = []
    for seed in range(4):
        for tau in (0.3, 1.0):
            for mode in ("ET", "PER"):
                rows.append(
                    {
                        "scenario": "open-crossing",
                        "tau": tau,
                        "mode": mode,
                        "seed": seed,
                        "batch": "M",
                        "success": 1,
                        "collision": 0,
                        "timeout": 0,
                        "n_replans": 2 if mode == "ET" else 3,
                        "sum_planning_time_ms": 8.0,
                        "mean_planning_time_ms": 4.0,
                        "min_ttc": 0.5,
                        "min_ttc_pre_event": 0.5,
                        "min_positive_ttc": 0.5,
                        "frac_finite_ttc": 1.0,
                        "min_actual_clearance_m": 0.4,
                        "min_predicted_path_clearance_m": 0.9,
                        "clearance_violation": 0,
                        "expanded_nodes_mean": 10.0,
                        "expanded_nodes_sum": 20.0,
                    }
                )
    pd.DataFrame(rows).to_csv(episodes, index=False)
    out = tmp_path / "out"
    code = run_all.main(
        [
            "--recompute",
            "--episodes",
            str(episodes),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert (out / "tables" / "summary_by_condition.csv").is_file()
    assert (out / "tables" / "paper_summary.csv").is_file()


def test_tost_discovers_cells_from_aggregate_episodes_csv(tmp_path: Path):
    """H4 recompute needs only episodes.csv + protocol matched_cells (no manifest)."""
    from ttc_replan.protocol import load_protocol
    from ttc_replan.tost import (
        _discover_cells_from_matching_run,
        load_paired_episodes,
        run_tost,
    )

    rows = []
    matched = load_protocol("tost_h4_equivalence").raw["matched_cells"]
    for cell in matched:
        for seed in range(6):
            for mode in ("ET", "PER"):
                rows.append(
                    {
                        "scenario": cell["scenario"],
                        "tau": cell["tau"],
                        "seed": seed,
                        "mode": mode,
                        "batch": "M",
                        "collision": 0 if mode == "ET" else int(seed % 2 == 0),
                        "n_replans": 5 if mode == "ET" else 6,
                    }
                )
    # Extra non-matched cell must be ignored by discovery via matched_cells.
    for seed in range(4):
        for mode in ("ET", "PER"):
            rows.append(
                {
                    "scenario": "corridor-hard",
                    "tau": 4.0,
                    "seed": seed,
                    "mode": mode,
                    "batch": "M",
                    "collision": 0,
                    "n_replans": 1,
                }
            )
    run_dir = tmp_path / "h4_matched_synthetic"
    run_dir.mkdir()
    pd.DataFrame(rows).to_csv(run_dir / "episodes.csv", index=False)

    cells = _discover_cells_from_matching_run(run_dir, matched_cells=matched)
    assert len(cells) == len(matched)
    assert all(path == run_dir / "episodes.csv" for _, _, path in cells)
    et_c, per_c, et_r, per_r = load_paired_episodes(
        cells[0][2], scenario=cells[0][0], tau=cells[0][1]
    )
    assert len(et_c) == 6
    out = tmp_path / "tost_out"
    summary = run_tost(
        cells,
        delta_c=0.08,
        delta_r=2.0,
        bootstrap_samples=50,
        bootstrap_seed=1,
        out_dir=out,
    )
    assert summary["n_cells"] == len(matched)
    assert (out / "tables" / "tost_t1.csv").is_file()


def test_recompute_tost_writes_inplace_into_matching_run(tmp_path: Path):
    """--recompute TOST must write tables into the h4_matched source dir."""
    from ttc_replan.protocol import load_protocol

    run_all = _load_run_all()
    matched = load_protocol("tost_h4_equivalence").raw["matched_cells"]
    rows = []
    for cell in matched:
        for seed in range(6):
            for mode in ("ET", "PER"):
                rows.append(
                    {
                        "scenario": cell["scenario"],
                        "tau": cell["tau"],
                        "seed": seed,
                        "mode": mode,
                        "batch": "M",
                        "collision": 0 if mode == "ET" else int(seed % 2 == 0),
                        "n_replans": 5 if mode == "ET" else 6,
                    }
                )
    h4_dir = tmp_path / "h4_matched_inplace"
    h4_dir.mkdir()
    pd.DataFrame(rows).to_csv(h4_dir / "episodes.csv", index=False)

    code = run_all.main(
        [
            "--recompute",
            "--matching-run",
            str(h4_dir),
        ]
    )
    assert code == 0
    assert (h4_dir / "tables" / "tost_t1.csv").is_file()
    assert (h4_dir / "summary.json").is_file()
    assert (h4_dir / "run_manifest.json").is_file()
    # Must not create a sibling tost_h4_equivalence_* under tmp_path.
    siblings = [p.name for p in tmp_path.iterdir() if p.is_dir()]
    assert siblings == ["h4_matched_inplace"]
