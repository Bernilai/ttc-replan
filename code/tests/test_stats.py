import numpy as np
import pandas as pd
import pytest

from ttc_replan.stats import (
    benjamini_hochberg_adjust,
    bootstrap_knee_stability,
    choose_count_family,
    fit_log_tau_models,
    holm_adjust,
    mcnemar_exact,
    paired_bootstrap_mean_ci,
    paired_log1p_sensitivity,
    pareto_front,
    pearson_dispersion,
    seed_equal_operating_points,
    select_pareto_knee,
    stability_decision,
)


def test_holm_adjustment_preserves_original_order_and_monotonicity():
    adjusted = holm_adjust([0.03, 0.001, 0.02, np.nan])
    assert adjusted[:3] == pytest.approx([0.04, 0.003, 0.04])
    assert np.isnan(adjusted[3])


def test_benjamini_hochberg_known_values():
    adjusted = benjamini_hochberg_adjust([0.01, 0.04, 0.03, 0.002])
    assert adjusted == pytest.approx([0.02, 0.04, 0.04, 0.008])


def test_paired_bootstrap_uses_pair_differences():
    estimate, low, high = paired_bootstrap_mean_ci(
        [1.0, 2.0, 3.0, 4.0], n_resamples=2_000, seed=7
    )
    assert estimate == pytest.approx(2.5)
    assert low < estimate < high


def test_exact_mcnemar_counts_discordant_pairs():
    et_only, per_only, p_value = mcnemar_exact(
        [1, 1, 0, 0, 1], [0, 1, 1, 0, 0]
    )
    assert (et_only, per_only) == (2, 1)
    assert 0 <= p_value <= 1


def test_pareto_rule_removes_dominated_point_and_selects_chord_knee():
    points = pd.DataFrame(
        {
            "tau": [0.3, 0.6, 1.0, 1.5],
            "collision": [0.10, 0.20, 0.40, 0.30],
            "compute": [10.0, 4.0, 1.0, 11.0],
        }
    )
    front = pareto_front(points)
    assert set(front["tau"]) == {0.3, 0.6, 1.0}
    knee = select_pareto_knee(points)
    assert knee is not None
    assert knee["tau"] == pytest.approx(0.6)
    # Chord from (0, 1) to (1, 0); the interior point is (1/3, 1/3).
    assert knee["distance"] == pytest.approx(np.sqrt(2) / 6)


@pytest.mark.parametrize(
    "points",
    [
        pd.DataFrame(
            {"tau": [0.3, 0.6], "collision": [0.2, 0.1], "compute": [1, 2]}
        ),
        pd.DataFrame(
            {
                "tau": [0.3, 0.6, 1.0],
                "collision": [0.2, 0.2, 0.2],
                "compute": [1, 2, 3],
            }
        ),
    ],
)
def test_knee_is_undefined_when_registered_preconditions_fail(points):
    assert select_pareto_knee(points) is None


def test_knee_bootstrap_resamples_seed_blocks_and_reports_stability():
    rows = []
    for seed in range(8):
        for tau, collision, compute in (
            (0.3, 0.10, 10.0),
            (0.6, 0.20, 4.0),
            (1.0, 0.40, 1.0),
        ):
            rows.append(
                {
                    "scenario": "development",
                    "seed": seed,
                    "tau": tau,
                    "mode": "ET",
                    "collision": collision,
                    "n_replans": compute,
                }
            )
    result = bootstrap_knee_stability(
        pd.DataFrame(rows), n_resamples=100, seed=9
    )
    selected = result[result["tau"] == 0.6].iloc[0]
    assert selected["selection_frequency"] == pytest.approx(1.0)
    assert selected["tau_star"] == pytest.approx(0.6)
    assert selected["tau_star_selection_frequency"] == pytest.approx(1.0)
    assert selected["decision"] == "stable_knee"
    assert bool(selected["stable"])
    assert selected["undefined_frequency"] == pytest.approx(0.0)


def test_stability_uses_full_sample_tau_not_the_bootstrap_mode():
    assert stability_decision(0.6, 0.70, defined=True) == (True, "stable_knee")
    assert stability_decision(0.6, 0.699, defined=True) == (False, "unstable_knee")
    assert stability_decision(np.nan, 0.95, defined=False) == (False, "undefined_knee")


def test_undefined_knee_stays_in_the_bootstrap_denominator():
    rows = []
    for seed in range(6):
        for tau, compute in ((0.3, 1.0), (1.0, 2.0), (3.0, 4.0)):
            rows.append(
                {
                    "scenario": "flat",
                    "seed": seed,
                    "tau": tau,
                    "mode": "ET",
                    "collision": 0.2,
                    "n_replans": compute,
                }
            )
    result = bootstrap_knee_stability(pd.DataFrame(rows), n_resamples=30, seed=3)
    assert set(result["decision"]) == {"undefined_knee"}
    assert not bool(result["stable"].iloc[0])
    assert result["undefined_frequency"].iloc[0] == pytest.approx(1.0)
    assert result["selection_frequency"].sum() == pytest.approx(0.0)
    assert np.isnan(result["tau_star"].iloc[0])


def test_seed_equal_operating_points_do_not_weight_a_seed_by_row_count():
    points = seed_equal_operating_points(
        pd.DataFrame(
            [
                {"seed": 1, "tau": 0.3, "collision": 0.0, "n_replans": 1.0},
                {"seed": 1, "tau": 0.3, "collision": 1.0, "n_replans": 3.0},
                {"seed": 2, "tau": 0.3, "collision": 0.0, "n_replans": 1.0},
            ]
        ),
        "n_replans",
    )
    assert points.loc[0, "collision"] == pytest.approx(0.25)
    assert points.loc[0, "compute"] == pytest.approx(1.5)


def test_log1p_sensitivity_matches_paired_transform():
    et = np.array([0.0, 1.0, 3.0])
    per = np.array([0.0, 0.0, 1.0])
    expected = float(np.mean(np.log1p(et) - np.log1p(per)))
    summary = paired_log1p_sensitivity(et, per, n_resamples=200, seed=4)
    assert summary["log1p_mean_difference_et_minus_per"] == pytest.approx(expected)
    assert summary["log1p_ci_low"] < summary["log1p_mean_difference_et_minus_per"]
    assert summary["log1p_ci_high"] > summary["log1p_mean_difference_et_minus_per"]


def test_count_family_switches_only_above_the_preregistered_threshold():
    assert choose_count_family(1.5) == "poisson"
    assert choose_count_family(1.5001) == "negative_binomial"
    assert pearson_dispersion([1, 1, 1], [1, 1, 1], n_params=1) == pytest.approx(0.0)


def _panel(n_seeds, y_count, y_collision, scenario):
    taus = np.array([0.5, 1.0, 2.0, 4.0])
    return pd.DataFrame(
        {
            "scenario": scenario,
            "tau": np.tile(taus, n_seeds),
            "seed": np.repeat(np.arange(n_seeds), taus.size),
            "mode": "ET",
            "collision": y_collision,
            "n_replans": y_count,
        }
    )


def test_poisson_and_negative_binomial_follow_the_dispersion_rule():
    rng = np.random.default_rng(4)
    n_seeds = 80
    tau = np.tile([0.5, 1.0, 2.0, 4.0], n_seeds)
    mu = np.exp(0.1 + 0.3 * np.log(tau))
    poisson_y = rng.poisson(mu)
    poisson_collision = rng.binomial(1, 1 / (1 + np.exp(np.log(tau))))
    poisson_fit = fit_log_tau_models(
        _panel(n_seeds, poisson_y, poisson_collision, "lab"),
        n_resamples=15,
        seed=4,
    )
    poisson_row = poisson_fit[
        (poisson_fit["outcome"] == "n_replans")
        & (poisson_fit["specification"] == "stratified")
    ].iloc[0]
    assert poisson_row["model_family"] == "poisson"
    assert poisson_row["estimate"] > 0
    assert bool(poisson_row["converged"])

    spike = rng.random(tau.size) < 0.15
    overdispersed = rng.poisson(mu) + spike * rng.poisson(mu * 25)
    overdispersed_fit = fit_log_tau_models(
        _panel(n_seeds, overdispersed, poisson_collision, "lab"),
        n_resamples=10,
        seed=5,
    )
    overdispersed_row = overdispersed_fit[
        (overdispersed_fit["outcome"] == "n_replans")
        & (overdispersed_fit["specification"] == "stratified")
    ].iloc[0]
    assert overdispersed_row["pearson_dispersion"] > 1.5
    assert overdispersed_row["model_family"] == "negative_binomial"
    assert bool(overdispersed_row["converged"])


def test_log_tau_collision_slope_and_scenario_interaction():
    rng = np.random.default_rng(5)
    n_seeds = 70
    tau = np.tile([0.5, 1.0, 2.0, 4.0], n_seeds)
    log_tau = np.log(tau)

    def collision(slope, intercept=0.0):
        probability = 1 / (1 + np.exp(-(intercept + slope * log_tau)))
        return rng.binomial(1, probability)

    counts = rng.poisson(np.exp(0.2 + 0.2 * log_tau))
    alpha = _panel(n_seeds, counts, collision(-1.1), "alpha")
    beta = _panel(n_seeds, counts, collision(0.8), "beta")
    heldout = _panel(30, counts[:120], collision(-1.1)[:120], "heldout-cut")
    fitted = fit_log_tau_models(
        pd.concat([alpha, beta, heldout], ignore_index=True),
        n_resamples=20,
        seed=6,
    )
    stratified = fitted[
        (fitted["specification"] == "stratified")
        & (fitted["outcome"] == "collision")
        & (fitted["term"] == "log_tau")
    ].set_index("scenario")
    assert stratified.loc["alpha", "estimate"] < -0.4
    assert stratified.loc["beta", "estimate"] > 0.2
    interaction = fitted[
        (fitted["specification"] == "interaction") & (fitted["outcome"] == "collision")
    ]
    assert set(interaction["scenario"]) == {"alpha", "beta"}
    marginal = interaction[interaction["term"] == "log_tau"].set_index("scenario")
    contrast = interaction[interaction["term"] == "log_tau_interaction"].iloc[0]
    assert marginal.loc["alpha", "estimate"] < 0
    assert marginal.loc["beta", "estimate"] > 0
    assert contrast["estimate"] > 0.5
    assert contrast["reference_scenario"] == "alpha"
    assert set(fitted.loc[fitted["heldout"], "specification"]) == {"stratified"}


def test_separated_or_nonpositive_inputs_do_not_raise():
    separated = _panel(10, np.tile([1, 2, 3, 4], 10), np.zeros(40), "lab")
    separated_fit = fit_log_tau_models(separated, n_resamples=5, seed=1)
    collision = separated_fit[separated_fit["outcome"] == "collision"].iloc[0]
    assert not bool(collision["converged"])
    assert np.isnan(collision["estimate"])

    invalid = separated.copy()
    invalid["tau"] = 0.0
    invalid_fit = fit_log_tau_models(invalid, n_resamples=5, seed=1)
    assert set(invalid_fit["reason"]) == {"nonpositive_tau"}
