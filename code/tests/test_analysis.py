import json
import re

import pandas as pd

from ttc_replan.analysis import (
    BANNED_OUTCOME_SOURCES,
    OPTIONAL_SUMMARY_METRICS,
    PAIRED_METRICS,
    PRIMARY_METRICS,
    SUMMARY_METRICS,
    apply_multiplicity_adjustment,
    main,
)


def test_outcome_policy_keeps_v1_ttc_and_mean_latency_out_of_primary_load():
    sources = set(SUMMARY_METRICS.values()) | set(PAIRED_METRICS.values())
    assert sources.isdisjoint(BANNED_OUTCOME_SOURCES)
    assert "mean_planning_time_ms" not in sources
    assert SUMMARY_METRICS["mean_n_replans"] == "n_replans"
    assert SUMMARY_METRICS["mean_sum_planning_time_ms"] == "sum_planning_time_ms"
    assert (
        OPTIONAL_SUMMARY_METRICS["mean_per_call_latency_ms"] == "mean_planning_time_ms"
    )
    assert PRIMARY_METRICS == {"collision", "n_replans", "sum_planning_time_ms"}


def test_holm_families_do_not_mix_cohorts_or_exploratory_endpoints():
    paired = pd.DataFrame(
        {
            "metric": ["collision", "collision", "n_replans", "success", "success"],
            "heldout": [False, True, False, False, False],
            "p_value_two_sided": [0.01, 0.02, 0.03, 0.04, 0.01],
            "scenario": ["a", "heldout-x", "a", "a", "b"],
        }
    )
    adjusted = apply_multiplicity_adjustment(paired, "fdr_bh")
    assert adjusted.loc[0, "p_value_adjusted"] == 0.01
    assert adjusted.loc[1, "p_value_adjusted"] == 0.02
    assert adjusted.loc[0, "comparison_family"] == "primary:collision:development"
    assert adjusted.loc[1, "comparison_family"] == "primary:collision:heldout"
    assert adjusted.loc[2, "adjustment_method"] == "holm"
    assert list(adjusted.loc[[3, 4], "p_value_adjusted"]) == [0.04, 0.02]
    assert set(adjusted.loc[[3, 4], "adjustment_method"]) == {"fdr_bh"}


def _synthetic_episodes() -> pd.DataFrame:
    taus = [0.3, 0.6, 1.0, 1.5, 2.5, 4.0]
    replans = {0.3: 1, 0.6: 2, 1.0: 3, 1.5: 5, 2.5: 8, 4.0: 12}
    scenarios = {
        "open-crossing": 0.55,
        "maze-office": 0.35,
        "heldout-intersection-cut-in": 0.75,
    }
    rows = []
    for scenario, base_rate in scenarios.items():
        for seed in range(12):
            for tau in taus:
                for mode, extra_rate in (("ET", 0.0), ("PER", 0.12)):
                    rate = min(0.95, base_rate * (0.45 / tau) + extra_rate)
                    collision = int(seed / 12 < rate)
                    n_replans = replans[tau] + (1 if mode == "PER" else 0)
                    latency = 4.0 if mode == "ET" else 7.0
                    rows.append(
                        {
                            "scenario": scenario,
                            "tau": tau,
                            "mode": mode,
                            "seed": seed,
                            "success": 1 - collision,
                            "collision": collision,
                            "timeout": 0,
                            "n_replans": n_replans,
                            "sum_planning_time_ms": n_replans * latency,
                            "mean_planning_time_ms": latency if n_replans else 0.0,
                            "min_ttc": 0.0,
                            "min_ttc_pre_event": 0.25 + 0.1 * tau,
                            "min_positive_ttc": 0.25 + 0.1 * tau,
                            "frac_finite_ttc": 0.8,
                            "min_actual_clearance_m": 0.4,
                            "min_predicted_path_clearance_m": 0.9,
                            "clearance_violation": 0,
                            "expanded_nodes_mean": 10.0 + n_replans,
                            "expanded_nodes_sum": (10.0 + n_replans) * n_replans,
                        }
                    )
    return pd.DataFrame(rows)


def test_cli_analyzes_a_results_directory_without_a_canonical_run(tmp_path):
    run = tmp_path / "run"
    matching = run / "matching"
    matching.mkdir(parents=True)
    _synthetic_episodes().to_csv(run / "episodes.csv", index=False)
    quality = pd.DataFrame(
        {
            "phase": ["main"],
            "scenario": ["open-crossing"],
            "tau": [0.3],
            "accepted": [0],
        }
    )
    quality.to_csv(matching / "matching_quality_main.csv", index=False)
    quality.to_csv(run / "matching_quality_main.csv", index=False)
    (run / "invariant_report.json").write_text(
        json.dumps(
            {
                "ok": True,
                "n_episodes": 8,
                "errors": [],
                "warnings": [],
                "passed_checks": ["I1_UNIQUE_EPISODE_KEY"],
                "skipped_checks": [],
            }
        ),
        encoding="utf-8",
    )
    (run / "validation_gate.json").write_text(
        json.dumps(
            {
                "accepted": False,
                "required_for_main": True,
                "failed_pairs": [{"scenario": "open-crossing", "tau": 0.3}],
            }
        ),
        encoding="utf-8",
    )

    assert (
        main(
            [
                "--results-dir",
                str(run),
                "--bootstrap-resamples",
                "12",
                "--exploratory-adjustment",
                "fdr_bh",
            ]
        )
        == 0
    )

    summary = pd.read_csv(run / "tables" / "summary_by_condition.csv")
    banned = [
        column
        for column in summary.columns
        if re.fullmatch(r"(mean_)?min_ttc(_mean_ci|_ci_low|_ci_high)?", column)
    ]
    assert banned == []
    assert "mean_n_replans" in summary.columns
    assert "mean_sum_planning_time_ms" in summary.columns
    assert "mean_per_call_latency_ms" in summary.columns
    assert "mean_planning_time_ms" not in summary.columns
    assert "mean_expanded_nodes" in summary.columns
    development = pd.read_csv(run / "tables" / "summary_development.csv")
    heldout = pd.read_csv(run / "tables" / "summary_heldout.csv")
    assert development["scenario"].str.contains("heldout").sum() == 0
    assert heldout["scenario"].str.contains("heldout").all()

    paired = pd.read_csv(run / "tables" / "paired_et_vs_per.csv")
    primary = paired[paired["metric"].isin(PRIMARY_METRICS)]
    assert set(primary["adjustment_method"]) == {"holm"}
    families = set(
        paired.loc[paired["metric"] == "collision", "comparison_family"]
    )
    assert families == {
        "primary:collision:development",
        "primary:collision:heldout",
    }
    exploratory = paired[paired["metric"] == "min_ttc_pre_event"]
    assert set(exploratory["adjustment_method"]) == {"fdr_bh"}
    assert "heldout" in pd.read_csv(run / "tables" / "paired_heldout.csv")["scenario"].iloc[0]

    diagnostics = pd.read_csv(run / "tables" / "ttc_clearance_diagnostics.csv")
    assert not diagnostics["v1_min_ttc_used"].any()
    assert diagnostics["v1_min_ttc_present"].any()
    assert diagnostics["min_ttc_pre_event_mean"].min() > 0.25
    assert "min_ttc_mean" not in diagnostics.columns
    assert len(pd.read_csv(run / "tables" / "ttc_clearance_diagnostics_heldout.csv")) > 0

    compute = pd.read_csv(run / "tables" / "compute_by_condition.csv")
    assert {"mean_n_replans", "mean_sum_planning_time_ms", "mean_per_call_latency_ms"} <= set(
        compute.columns
    )
    decisions = pd.read_csv(run / "tables" / "tau_star_decision.csv")
    assert set(decisions["compute_metric"]) == {"n_replans", "sum_planning_time_ms"}
    assert decisions["scenario"].str.contains("heldout").any()
    decision_text = (run / "tables" / "tau_star_decision.md").read_text(encoding="utf-8")
    assert "устойчивое колено" in decision_text
    assert len(pd.read_csv(run / "tables" / "planning_time_log_sensitivity.csv")) > 0

    models = pd.read_csv(run / "tables" / "log_tau_models.csv")
    interaction = models[models["specification"] == "interaction"]
    assert not interaction["scenario"].str.contains("heldout").any()
    assert set(models.loc[models["heldout"], "specification"]) == {"stratified"}

    quality = pd.read_csv(run / "tables" / "matching_quality_summary.csv")
    assert len(quality) == 1
    assert quality.loc[0, "phase"] == "main"
    audit = pd.read_csv(run / "tables" / "invariant_audit_summary.csv")
    assert audit.loc[0, "invariant_status"] == "ok"
    assert audit.loc[0, "validation_gate_status"] == "rejected"
    assert audit.loc[0, "n_failed_matching_pairs"] == 1

    figures = {path.name for path in (run / "figures").glob("*.png")}
    for name in (
        "collision_rate_vs_tau.png",
        "collision_rate_vs_tau_heldout.png",
        "n_replans_vs_tau.png",
        "sum_planning_time_vs_tau.png",
        "pareto_collision_vs_compute.png",
        "pareto_collision_vs_compute_heldout.png",
        "paired_collision_risk_difference.png",
        "paired_collision_risk_difference_heldout.png",
        "timing_episode_load.png",
        "timing_per_call_latency.png",
        "timing_episode_load_heldout.png",
        "timing_per_call_latency_heldout.png",
        "tau_star_stability.png",
        "tau_star_stability_heldout.png",
    ):
        assert name in figures
        assert (run / "figures" / name).stat().st_size > 0
