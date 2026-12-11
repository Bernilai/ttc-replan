"""Smoke-level tests for new protocol modules (no 2800-ep runs)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ttc_replan.dense_tau import marginal_return_knee, summarize_vs_tau
from ttc_replan.plot_scenarios import PAPER_SCENARIOS, render_maps
from ttc_replan.protocol import list_protocols, load_protocol
from ttc_replan.tost import score_cell, tost_label


def test_protocols_present():
    names = set(list_protocols())
    required = {
        "h4_matched",
        "appendix_a_h4_rematch",
        "appendix_c_dense_tau",
        "appendix_d_dense_tau",
        "et_ladder_holes",
        "sensitivity_perception",
        "sensitivity_horizon",
        "ablation_clearance",
        "tost_h4_equivalence",
        "qualitative_maps",
        "clearance_match_archive",
        "appendix_a_h4_rematch_archive",
    }
    assert required.issubset(names)


def test_load_h4_and_dense_protocols():
    h4 = load_protocol("h4_matched")
    assert h4.raw["kind"] == "matching"
    assert len(h4.raw["taus"]) == 6
    dense = load_protocol("appendix_d_dense_tau")
    assert dense.raw["analysis"]["h1prime_models"] is True


def test_tost_helpers():
    assert tost_label(-0.01, 0.01, 0.08) == "equivalent"
    assert tost_label(-0.2, 0.01, 0.08) == "not_equivalent"
    et_c = [0.0, 1.0, 0.0, 1.0] * 5
    per_c = [0.0, 1.0, 0.0, 0.0] * 5
    et_r = [10.0] * 20
    per_r = [10.0] * 20
    scored = score_cell(
        et_c,
        per_c,
        et_r,
        per_r,
        delta_c=0.08,
        delta_r=2.0,
        bootstrap_samples=200,
        bootstrap_seed=1,
    )
    assert scored["n"] == 20
    assert "collision_tost" in scored


def test_dense_summary_and_rule_b():
    import pandas as pd

    rows = []
    for tau, rate, replans in [
        (0.5, 0.59, 11.0),
        (0.8, 0.61, 13.0),
        (1.0, 0.60, 14.0),
        (2.0, 0.44, 23.0),
    ]:
        for seed in range(5):
            rows.append(
                {
                    "scenario": "corridor-hard",
                    "tau": tau,
                    "seed": seed,
                    "mode": "ET",
                    "collision": 1 if seed < rate * 5 else 0,
                    "n_replans": replans,
                    "sum_planning_time_ms": replans,
                }
            )
    frame = pd.DataFrame(rows)
    summary = summarize_vs_tau(frame)
    assert len(summary) == 4
    knee = marginal_return_knee(summary)
    assert knee["rule"] == "B"
    assert "tau_star" in knee


def test_qualitative_maps(tmp_path: Path):
    paths = render_maps(PAPER_SCENARIOS, out_dir=tmp_path, seed=0, formats=("png",))
    assert len(paths) == 3
    assert all(p.is_file() for p in paths)


@pytest.mark.parametrize(
    "module",
    [
        "ttc_replan.matching_protocol",
        "ttc_replan.dense_tau",
        "ttc_replan.sensitivity",
        "ttc_replan.tost",
        "ttc_replan.plot_scenarios",
    ],
)
def test_modules_importable(module: str):
    __import__(module)
