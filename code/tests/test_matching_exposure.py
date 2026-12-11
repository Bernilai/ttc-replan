"""Focused tests for shared-censored-exposure matching math."""

from __future__ import annotations

import math

from ttc_replan.matching_exposure import (
    ArmLog,
    MatchingSettings,
    calibrate_period,
    correct_period_s,
    in_band,
    initial_period_s,
    score_pair,
    shared_exposure_rho,
)


def _arm(seed: int, t_stop: float, times: list[float]) -> ArmLog:
    return ArmLog(
        seed=seed,
        t_stop_s=t_stop,
        replan_times_s=tuple(times),
        censor_code="admin_goal",
        n_replans_logged=len(times),
    )


def test_shared_exposure_rho_basic():
    et = [_arm(1, 10.0, [1.0, 3.0, 5.0]), _arm(2, 8.0, [2.0, 4.0])]
    per = [_arm(1, 9.0, [1.5, 4.5]), _arm(2, 8.0, [2.5, 6.0])]
    est = shared_exposure_rho(et, per)
    # seed1: t_exp=9 → ET counts 1,3,5 (3); PER counts 1.5,4.5 (2)
    # seed2: t_exp=8 → ET counts 2,4 (2); PER counts 2.5,6 (2)
    assert est.sum_n_et == 5
    assert est.sum_n_per == 4
    assert math.isclose(est.rho, 4 / 5)


def test_initial_period_and_correction():
    et = [_arm(1, 10.0, [1.0, 2.0, 3.0, 4.0, 5.0])]
    t0 = initial_period_s(et)
    assert t0 is not None and t0 > 0
    assert math.isclose(correct_period_s(2.0, 1.1), 2.2)


def test_calibrate_freezes_when_in_band():
    settings = MatchingSettings(bootstrap_samples=50, bootstrap_seed=1)
    et = [_arm(i, 10.0, [1.0, 3.0, 5.0, 7.0]) for i in range(5)]
    # PER with same timestamps → rho ≈ 1
    per = [_arm(i, 10.0, [1.0, 3.0, 5.0, 7.0]) for i in range(5)]
    fitted = calibrate_period(et, [per], settings)
    assert fitted["status"] == "frozen"
    assert fitted["T_A_s"] is not None
    assert fitted["in_band_at_freeze"] is True


def test_score_pair_in_band():
    settings = MatchingSettings(bootstrap_samples=20, bootstrap_seed=7)
    et_rows = [
        {
            "seed": i,
            "elapsed_s": 10.0,
            "collision": 0,
            "success": 1,
            "timeout": 0,
            "n_replans": 3,
            "replan_times_s": [1.0, 4.0, 7.0],
        }
        for i in range(8)
    ]
    per_rows = [
        {
            "seed": i,
            "elapsed_s": 10.0,
            "collision": 0,
            "success": 1,
            "timeout": 0,
            "n_replans": 3,
            "replan_times_s": [1.0, 4.0, 7.0],
        }
        for i in range(8)
    ]
    scored = score_pair(et_rows, per_rows, t_max_s=60.0, settings=settings)
    assert in_band(scored["rho"], settings)
    assert scored["in_band"] is True
