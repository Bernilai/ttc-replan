"""Shared-censored-exposure matching estimator (article H4).

Shared-censored-exposure estimator A for H4 matched-frequency comparisons.
``rho = sum N_PER / sum N_ET`` on shared exposure ``t_exp = min(t_stop_ET, t_stop_PER)``.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


ACCEPTANCE_MIN = 0.95
ACCEPTANCE_MAX = 1.05
MAX_CORRECTIONS = 2
NEAR_ZERO_RATE_HZ = 1.0e-9
BOOTSTRAP_SAMPLES = 2000

CENSOR_COLLISION = "event_collision"
CENSOR_GOAL = "admin_goal"
CENSOR_TMAX = "admin_tmax"


class EpisodeLogError(ValueError):
    """Episode log violates pairing or stop-code invariants."""


@dataclass(frozen=True)
class MatchingSettings:
    acceptance_min: float = ACCEPTANCE_MIN
    acceptance_max: float = ACCEPTANCE_MAX
    max_corrections: int = MAX_CORRECTIONS
    near_zero_rate_hz: float = NEAR_ZERO_RATE_HZ
    t_max_s: float = 60.0
    bootstrap_samples: int = BOOTSTRAP_SAMPLES
    bootstrap_seed: int = 0

    def validate(self) -> None:
        if self.acceptance_min >= self.acceptance_max:
            raise ValueError("acceptance band is empty")
        if self.max_corrections < 0:
            raise ValueError("max_corrections must be non-negative")
        if self.t_max_s <= 0.0:
            raise ValueError("t_max_s must be positive")


@dataclass(frozen=True)
class ArmLog:
    seed: int
    t_stop_s: float
    replan_times_s: tuple[float, ...]
    censor_code: str
    n_replans_logged: int


@dataclass(frozen=True)
class SeedContribution:
    seed: int
    n_et: int
    n_per: int
    t_exp_s: float


@dataclass(frozen=True)
class RhoEstimate:
    sum_n_et: int
    sum_n_per: int
    sum_t_exp_s: float
    r_et_hz: float
    r_per_hz: float
    rho: float
    degenerate: bool
    per_seed: tuple[SeedContribution, ...]


def bootstrap_seed_from_generator(name: str) -> int:
    digest = hashlib.sha256(name.encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _as_flag(value: Any) -> bool:
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes"}:
            return True
        if text in {"0", "false", "no", ""}:
            return False
        raise EpisodeLogError(f"Unrecognised flag value: {value!r}")
    return bool(value)


def _parse_times(row: Mapping[str, Any]) -> tuple[float, ...]:
    if row.get("replan_times_s") not in (None, ""):
        value = row["replan_times_s"]
        if isinstance(value, str):
            import json

            value = json.loads(value) if value.strip() else []
        return tuple(float(item) for item in value)
    if row.get("replan_logs") not in (None, ""):
        import json

        logs = row["replan_logs"]
        if isinstance(logs, str):
            logs = json.loads(logs) if logs.strip() else []
        times: list[float] = []
        for item in logs:
            if isinstance(item, Mapping):
                times.append(float(item["t"]))
            else:
                times.append(float(item))
        return tuple(times)
    raise EpisodeLogError("Estimator A needs replan timestamps")


def classify_stop(row: Mapping[str, Any], t_max_s: float) -> tuple[float, str]:
    elapsed = float(row["elapsed_s"])
    collision = _as_flag(row.get("collision", 0))
    success = _as_flag(row.get("success", 0))
    timeout = _as_flag(row.get("timeout", 0))
    if collision and not success:
        return elapsed, CENSOR_COLLISION
    if success and not collision:
        return elapsed, CENSOR_GOAL
    if timeout and not collision:
        return float(t_max_s), CENSOR_TMAX
    raise EpisodeLogError("flag combination is not collision, goal, or timeout")


def count_replans_before(times: Sequence[float], t_hi: float) -> int:
    return sum(1 for instant in times if 0.0 < float(instant) < t_hi)


def arm_from_row(row: Mapping[str, Any], t_max_s: float) -> ArmLog:
    t_stop, code = classify_stop(row, t_max_s)
    times = _parse_times(row)
    if row.get("n_replans") not in (None, ""):
        logged = int(float(row["n_replans"]))
    else:
        logged = sum(1 for instant in times if instant > 0.0)
    return ArmLog(
        seed=int(row["seed"]),
        t_stop_s=t_stop,
        replan_times_s=times,
        censor_code=code,
        n_replans_logged=logged,
    )


def _by_seed(arms: Sequence[ArmLog]) -> dict[int, ArmLog]:
    grouped: dict[int, ArmLog] = {}
    for arm in arms:
        if arm.seed in grouped:
            raise EpisodeLogError(f"duplicate seed {arm.seed}")
        grouped[arm.seed] = arm
    return grouped


def shared_exposure_rho(
    et_arms: Sequence[ArmLog], per_arms: Sequence[ArmLog]
) -> RhoEstimate:
    et_map = _by_seed(et_arms)
    per_map = _by_seed(per_arms)
    if not et_map or set(et_map) != set(per_map):
        raise EpisodeLogError("ET/PER seed sets differ")
    sum_n_et = 0
    sum_n_per = 0
    sum_t = 0.0
    contributions: list[SeedContribution] = []
    for seed in sorted(et_map):
        et_arm = et_map[seed]
        per_arm = per_map[seed]
        t_exp = min(et_arm.t_stop_s, per_arm.t_stop_s)
        n_et = count_replans_before(et_arm.replan_times_s, t_exp)
        n_per = count_replans_before(per_arm.replan_times_s, t_exp)
        sum_n_et += n_et
        sum_n_per += n_per
        sum_t += t_exp
        contributions.append(
            SeedContribution(seed=seed, n_et=n_et, n_per=n_per, t_exp_s=t_exp)
        )
    r_et = sum_n_et / sum_t if sum_t > 0.0 else math.nan
    r_per = sum_n_per / sum_t if sum_t > 0.0 else math.nan
    degenerate = sum_t <= 0.0 or (not math.isfinite(r_et)) or r_et <= NEAR_ZERO_RATE_HZ
    rho = math.nan if degenerate else sum_n_per / sum_n_et
    return RhoEstimate(
        sum_n_et=sum_n_et,
        sum_n_per=sum_n_per,
        sum_t_exp_s=sum_t,
        r_et_hz=r_et,
        r_per_hz=r_per,
        rho=rho,
        degenerate=degenerate,
        per_seed=tuple(contributions),
    )


def single_arm_rate(arms: Sequence[ArmLog]) -> tuple[float, bool]:
    _by_seed(arms)
    sum_n = 0
    sum_t = 0.0
    for arm in arms:
        sum_n += count_replans_before(arm.replan_times_s, arm.t_stop_s)
        sum_t += arm.t_stop_s
    rate = sum_n / sum_t if sum_t > 0.0 else math.nan
    degenerate = sum_t <= 0.0 or (not math.isfinite(rate)) or rate <= NEAR_ZERO_RATE_HZ
    return rate, degenerate


def initial_period_s(et_arms: Sequence[ArmLog]) -> float | None:
    rate, degenerate = single_arm_rate(et_arms)
    if degenerate:
        return None
    return 1.0 / rate


def correct_period_s(period_s: float, rho: float) -> float:
    if period_s <= 0.0 or not math.isfinite(period_s):
        raise EpisodeLogError("period must be positive finite")
    if rho <= 0.0 or not math.isfinite(rho):
        raise EpisodeLogError("rho must be positive finite")
    return period_s * rho


def in_band(rho: float, settings: MatchingSettings | None = None) -> bool:
    active = settings or MatchingSettings()
    return math.isfinite(rho) and active.acceptance_min <= rho <= active.acceptance_max


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def bootstrap_rho_interval(
    per_seed: Sequence[SeedContribution],
    *,
    samples: int,
    rng_seed: int,
) -> tuple[float, float]:
    items = list(per_seed)
    if not items or samples <= 0:
        return math.nan, math.nan
    rng = random.Random(rng_seed)
    ratios: list[float] = []
    width = len(items)
    for _ in range(samples):
        chosen = [items[rng.randrange(width)] for _ in items]
        sum_n_et = sum(item.n_et for item in chosen)
        sum_n_per = sum(item.n_per for item in chosen)
        sum_t = sum(item.t_exp_s for item in chosen)
        if sum_t <= 0.0 or sum_n_et <= 0:
            continue
        if (sum_n_et / sum_t) <= NEAR_ZERO_RATE_HZ:
            continue
        ratios.append(sum_n_per / sum_n_et)
    return _percentile(ratios, 0.025), _percentile(ratios, 0.975)


def score_pair(
    et_rows: Sequence[Mapping[str, Any]],
    per_rows: Sequence[Mapping[str, Any]],
    *,
    t_max_s: float,
    settings: MatchingSettings,
) -> dict[str, Any]:
    et_arms = [arm_from_row(row, t_max_s) for row in et_rows]
    per_arms = [arm_from_row(row, t_max_s) for row in per_rows]
    estimate = shared_exposure_rho(et_arms, per_arms)
    ci_low, ci_high = bootstrap_rho_interval(
        estimate.per_seed,
        samples=settings.bootstrap_samples,
        rng_seed=settings.bootstrap_seed,
    )
    return {
        "rho": estimate.rho,
        "r_et_hz": estimate.r_et_hz,
        "r_per_hz": estimate.r_per_hz,
        "sum_n_et": estimate.sum_n_et,
        "sum_n_per": estimate.sum_n_per,
        "sum_t_exp_s": estimate.sum_t_exp_s,
        "degenerate": estimate.degenerate,
        "in_band": in_band(estimate.rho, settings),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n": len(estimate.per_seed),
    }


def calibrate_period(
    et_arms: Sequence[ArmLog],
    per_runs: Sequence[Sequence[ArmLog]],
    settings: MatchingSettings,
) -> dict[str, Any]:
    """Freeze ``T_A`` from ET-only ``T_0`` with at most ``max_corrections`` updates."""

    settings.validate()
    rate, degenerate = single_arm_rate(et_arms)
    t0 = None if degenerate else 1.0 / rate
    record: dict[str, Any] = {
        "r_et_0_hz": rate,
        "T_0_s": t0,
        "T_A_s": None,
        "n_corrections": 0,
        "status": "degenerate" if t0 is None else "awaiting_per",
        "in_band_at_freeze": False,
        "checks": [],
    }
    if t0 is None:
        return record
    period = t0
    record["next_period_s"] = period
    for run in per_runs:
        estimate = shared_exposure_rho(et_arms, run)
        accepted = in_band(estimate.rho, settings)
        check: dict[str, Any] = {
            "check_index": len(record["checks"]),
            "period_s": period,
            "rho": estimate.rho,
            "in_band": accepted,
            "degenerate": estimate.degenerate,
        }
        if estimate.degenerate or not math.isfinite(estimate.rho) or estimate.rho <= 0.0:
            record["status"] = "degenerate"
            record["T_A_s"] = None
            record["next_period_s"] = None
            record["checks"].append(check)
            break
        if accepted:
            record["status"] = "frozen"
            record["T_A_s"] = period
            record["next_period_s"] = None
            record["in_band_at_freeze"] = True
            record["checks"].append(check)
            break
        if record["n_corrections"] >= settings.max_corrections:
            record["status"] = "frozen"
            record["T_A_s"] = period
            record["next_period_s"] = None
            record["checks"].append(check)
            break
        period = correct_period_s(period, estimate.rho)
        record["n_corrections"] += 1
        record["status"] = "awaiting_per"
        record["T_A_s"] = None
        record["next_period_s"] = period
        check["next_period_s"] = period
        record["checks"].append(check)
    return record
