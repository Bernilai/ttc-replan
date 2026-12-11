"""Pre-registered statistical helpers for the v2 TTC experiment.

The functions in this module operate on episode-level observations and keep
ET/PER seed pairs together during resampling.  They do not depend on the
experiment runner and are therefore usable on synthetic fixtures before the
canonical main run exists.
"""

from __future__ import annotations

from collections.abc import Iterable

import warnings

import numpy as np
import pandas as pd
from scipy.stats import binomtest, skew

# Pre-registered before any canonical main look: Pearson chi-square / df above
# this value selects NB2 instead of Poisson. Equality stays with Poisson.
COUNT_DISPERSION_THRESHOLD = 1.5
KNEE_STABILITY_THRESHOLD = 0.70


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    """Return Holm family-wise-error adjusted p-values."""
    values = np.asarray(list(p_values), dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(values))
    if finite.size == 0:
        return adjusted

    order = finite[np.argsort(values[finite], kind="stable")]
    ranked = values[order]
    raw = (len(order) - np.arange(len(order))) * ranked
    corrected = np.minimum(1.0, np.maximum.accumulate(raw))
    adjusted[order] = corrected
    return adjusted


def benjamini_hochberg_adjust(p_values: Iterable[float]) -> np.ndarray:
    """Return Benjamini-Hochberg FDR adjusted p-values."""
    values = np.asarray(list(p_values), dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(values))
    if finite.size == 0:
        return adjusted

    order = finite[np.argsort(values[finite], kind="stable")]
    ranked = values[order]
    raw = ranked * len(order) / np.arange(1, len(order) + 1)
    corrected = np.minimum(1.0, np.minimum.accumulate(raw[::-1])[::-1])
    adjusted[order] = corrected
    return adjusted


def adjust_pvalues(p_values: Iterable[float], method: str) -> np.ndarray:
    """Adjust p-values with ``holm``, ``fdr_bh``, or no correction."""
    normalized = method.lower().replace("-", "_")
    if normalized == "holm":
        return holm_adjust(p_values)
    if normalized in {"fdr", "fdr_bh", "bh"}:
        return benjamini_hochberg_adjust(p_values)
    if normalized in {"none", "raw"}:
        return np.asarray(list(p_values), dtype=float)
    raise ValueError(f"Unknown p-value adjustment method: {method}")


def paired_bootstrap_mean_ci(
    differences: Iterable[float],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 20_261_207,
) -> tuple[float, float, float]:
    """Mean paired difference and percentile bootstrap confidence interval."""
    values = np.asarray(list(differences), dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan, np.nan
    estimate = float(values.mean())
    if values.size == 1 or np.all(values == values[0]):
        return estimate, estimate, estimate
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0, 1).")

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(n_resamples, values.size))
    means = values[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return estimate, float(low), float(high)


def mcnemar_exact(
    et_collision: Iterable[int], per_collision: Iterable[int]
) -> tuple[int, int, float]:
    """Exact two-sided McNemar test for paired binary collision outcomes.

    Returns ``(ET=1/PER=0, ET=0/PER=1, p_value)``.
    """
    et = np.asarray(list(et_collision), dtype=int)
    per = np.asarray(list(per_collision), dtype=int)
    if et.shape != per.shape:
        raise ValueError("ET and PER arrays must have the same shape.")
    if not np.isin(et, [0, 1]).all() or not np.isin(per, [0, 1]).all():
        raise ValueError("McNemar inputs must be binary.")
    et_only = int(np.sum((et == 1) & (per == 0)))
    per_only = int(np.sum((et == 0) & (per == 1)))
    discordant = et_only + per_only
    p_value = (
        1.0
        if discordant == 0
        else float(binomtest(min(et_only, per_only), discordant, 0.5).pvalue)
    )
    return et_only, per_only, p_value


def pareto_front(
    points: pd.DataFrame,
    *,
    collision_col: str = "collision",
    compute_col: str = "compute",
) -> pd.DataFrame:
    """Remove points dominated when both collision and compute are minimized."""
    required = {"tau", collision_col, compute_col}
    missing = required.difference(points.columns)
    if missing:
        raise ValueError(f"Pareto input is missing: {', '.join(sorted(missing))}")
    clean = points.copy()
    for column in required:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    clean = clean.replace([np.inf, -np.inf], np.nan).dropna(subset=list(required))
    if clean.empty:
        return clean.reset_index(drop=True)

    values = clean[[collision_col, compute_col]].to_numpy(dtype=float)
    keep = np.ones(len(clean), dtype=bool)
    for index, value in enumerate(values):
        no_worse = np.all(values <= value, axis=1)
        strictly_better = np.any(values < value, axis=1)
        if np.any(no_worse & strictly_better):
            keep[index] = False
    return (
        clean.loc[keep]
        .sort_values([collision_col, compute_col, "tau"], kind="stable")
        .reset_index(drop=True)
    )


def select_pareto_knee(
    points: pd.DataFrame,
    *,
    collision_col: str = "collision",
    compute_col: str = "compute",
) -> dict[str, float] | None:
    """Apply the exact v2 §7.4 Pareto/chord knee rule.

    Axes are normalized after dominated points are removed.  No post-hoc
    minimum-curvature threshold is applied: whenever the registered
    preconditions hold, the point with maximum perpendicular chord distance
    is selected.  Ties are resolved by ascending tau for reproducibility.
    """
    front = pareto_front(
        points, collision_col=collision_col, compute_col=compute_col
    )
    if len(front) < 3:
        return None
    xy = front[[collision_col, compute_col]].to_numpy(dtype=float)
    ranges = np.ptp(xy, axis=0)
    if np.any(ranges <= np.finfo(float).eps):
        return None
    normalized = (xy - xy.min(axis=0)) / ranges
    chord = normalized[-1] - normalized[0]
    chord_norm = float(np.linalg.norm(chord))
    if chord_norm <= np.finfo(float).eps:
        return None
    offsets = normalized - normalized[0]
    distances = np.abs(
        chord[0] * offsets[:, 1] - chord[1] * offsets[:, 0]
    ) / chord_norm
    max_distance = float(distances.max())
    candidates = np.flatnonzero(np.isclose(distances, max_distance))
    chosen = min(candidates, key=lambda index: float(front.iloc[index]["tau"]))
    row = front.iloc[int(chosen)]
    return {
        "tau": float(row["tau"]),
        "collision": float(row[collision_col]),
        "compute": float(row[compute_col]),
        "distance": float(distances[int(chosen)]),
        "n_pareto": int(len(front)),
    }


def stability_decision(
    tau_star: float,
    selection_frequency: float,
    threshold: float = KNEE_STABILITY_THRESHOLD,
    *,
    defined: bool = True,
) -> tuple[bool, str]:
    """Map the §7.4 stability rule onto the full-sample knee.

    Stability is the bootstrap frequency of that knee, not the frequency of
    whichever other tau was selected most often.  Undefined resamples stay in
    the denominator before this function is called.
    """
    if (
        not defined
        or not np.isfinite(tau_star)
        or not np.isfinite(selection_frequency)
    ):
        return False, "undefined_knee"
    if float(selection_frequency) >= float(threshold):
        return True, "stable_knee"
    return False, "unstable_knee"


def seed_equal_operating_points(
    episodes: pd.DataFrame, compute_col: str
) -> pd.DataFrame:
    """Collision/compute means that give every seed the same weight.

    Rows are averaged inside ``(seed, tau)`` and those seed summaries are
    then averaged.  The knee bootstrap resamples this same estimand.
    """
    required = {"tau", "seed", "collision", compute_col}
    missing = required.difference(episodes.columns)
    if missing:
        raise ValueError(
            f"Operating-point input is missing: {', '.join(sorted(missing))}"
        )
    per_seed = episodes.groupby(["seed", "tau"], as_index=False, observed=True)[
        ["collision", compute_col]
    ].mean()
    return (
        per_seed.groupby("tau", as_index=False, observed=True)
        .agg(collision=("collision", "mean"), compute=(compute_col, "mean"))
        .sort_values("tau", kind="stable")
        .reset_index(drop=True)
    )


def _column_mean(matrix: np.ndarray, row_index: np.ndarray | None = None) -> np.ndarray:
    data = matrix if row_index is None else matrix[row_index]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(data, axis=0)


def _match_tau(counts: dict[float, int], tau: float) -> float | None:
    for key in counts:
        if np.isclose(key, tau, rtol=0.0, atol=1e-8):
            return key
    return None


def bootstrap_knee_stability(
    episodes: pd.DataFrame,
    *,
    compute_col: str = "n_replans",
    n_resamples: int = 2_000,
    seed: int = 20_261_207,
    stability_threshold: float = KNEE_STABILITY_THRESHOLD,
) -> pd.DataFrame:
    """Estimate scenario-specific tau-knee selection stability.

    Within each scenario, episodes are reduced to one summary per seed and
    tau, then seeds are resampled as blocks.  A draw that repeats a seed
    repeats every tau from that seed.  Undefined knees remain in the
    denominator.  ``stable`` refers to the full-sample tau*, not to the modal
    bootstrap tau when the two differ.
    """
    required = {"scenario", "tau", "seed", "mode", "collision", compute_col}
    missing = required.difference(episodes.columns)
    if missing:
        raise ValueError(
            f"Knee bootstrap input is missing: {', '.join(sorted(missing))}"
        )
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive.")
    if not 0 < stability_threshold <= 1:
        raise ValueError("stability_threshold must lie in (0, 1].")

    et = episodes[episodes["mode"].astype(str).str.upper() == "ET"].copy()
    rows: list[dict[str, object]] = []
    for scenario_index, (scenario, group) in enumerate(
        et.groupby("scenario", sort=True, observed=True)
    ):
        per_seed = group.groupby(["seed", "tau"], as_index=False, observed=True)[
            ["collision", compute_col]
        ].mean()
        if per_seed.empty:
            continue
        taus = np.asarray(sorted(float(value) for value in per_seed["tau"].unique()))
        seeds = np.asarray(sorted(int(value) for value in per_seed["seed"].unique()))
        tau_pos = {float(value): index for index, value in enumerate(taus)}
        seed_pos = {int(value): index for index, value in enumerate(seeds)}
        collision = np.full((len(seeds), len(taus)), np.nan)
        compute = np.full((len(seeds), len(taus)), np.nan)
        for seed_value, tau_value, collision_value, compute_value in per_seed[
            ["seed", "tau", "collision", compute_col]
        ].to_numpy():
            collision[seed_pos[int(seed_value)], tau_pos[float(tau_value)]] = float(
                collision_value
            )
            compute[seed_pos[int(seed_value)], tau_pos[float(tau_value)]] = float(
                compute_value
            )

        full_points = pd.DataFrame(
            {
                "tau": taus,
                "collision": _column_mean(collision),
                "compute": _column_mean(compute),
            }
        )
        full_knee = select_pareto_knee(full_points)
        rng = np.random.default_rng(seed + scenario_index)
        draws = rng.integers(0, len(seeds), size=(n_resamples, len(seeds)))
        counts = {float(value): 0 for value in taus}
        undefined = 0
        for draw in draws:
            knee = select_pareto_knee(
                pd.DataFrame(
                    {
                        "tau": taus,
                        "collision": _column_mean(collision, draw),
                        "compute": _column_mean(compute, draw),
                    }
                )
            )
            if knee is None:
                undefined += 1
                continue
            matched = _match_tau(counts, float(knee["tau"]))
            if matched is None:
                undefined += 1
            else:
                counts[matched] += 1

        positive = {tau: count for tau, count in counts.items() if count > 0}
        if positive:
            best_count = max(positive.values())
            best_tau = min(
                tau for tau, count in positive.items() if count == best_count
            )
            best_frequency = best_count / n_resamples
        else:
            best_tau = np.nan
            best_frequency = 0.0
        if full_knee is None:
            tau_star = np.nan
            tau_star_frequency = np.nan
            defined = False
        else:
            tau_star = float(full_knee["tau"])
            matched = _match_tau(counts, tau_star)
            tau_star_frequency = (
                0.0 if matched is None else counts[matched] / n_resamples
            )
            defined = True
        stable, decision = stability_decision(
            tau_star,
            tau_star_frequency,
            stability_threshold,
            defined=defined,
        )
        for tau in taus:
            rows.append(
                {
                    "scenario": str(scenario),
                    "compute_metric": compute_col,
                    "tau": float(tau),
                    "selection_count": int(counts[float(tau)]),
                    "selection_frequency": float(counts[float(tau)] / n_resamples),
                    "undefined_count": int(undefined),
                    "undefined_frequency": float(undefined / n_resamples),
                    "most_selected_tau": best_tau,
                    "max_selection_frequency": float(best_frequency),
                    "tau_star": tau_star,
                    "tau_star_selection_frequency": tau_star_frequency,
                    "knee_defined": bool(defined),
                    "stable": bool(stable),
                    "decision": decision,
                    "stability_threshold": float(stability_threshold),
                    "n_resamples": int(n_resamples),
                }
            )
    return pd.DataFrame(rows)


def paired_log1p_sensitivity(
    et_values: Iterable[float],
    per_values: Iterable[float],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 20_261_207,
) -> dict[str, float | int | bool]:
    """Paired log1p sensitivity for right-skewed episode planning time.

    The contrast is ``log1p(ET) - log1p(PER)`` on matched seeds.  It is always
    reported; skewness is a description, not a switch that hides the result.
    """
    et = np.asarray(list(et_values), dtype=float)
    per = np.asarray(list(per_values), dtype=float)
    if et.shape != per.shape:
        raise ValueError("ET and PER arrays must have the same shape.")
    finite = np.isfinite(et) & np.isfinite(per) & (et >= 0) & (per >= 0)
    et = et[finite]
    per = per[finite]
    estimate, low, high = paired_bootstrap_mean_ci(
        np.log1p(et) - np.log1p(per),
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )

    def _skew(values: np.ndarray) -> float:
        if values.size < 3 or np.all(values == values[0]):
            return np.nan
        return float(skew(values, bias=False))

    et_skew = _skew(et)
    per_skew = _skew(per)
    return {
        "n_pairs": int(et.size),
        "log1p_mean_difference_et_minus_per": estimate,
        "log1p_ci_low": low,
        "log1p_ci_high": high,
        "et_skewness": et_skew,
        "per_skewness": per_skew,
        "right_skewed": bool(
            (np.isfinite(et_skew) and et_skew > 1.0)
            or (np.isfinite(per_skew) and per_skew > 1.0)
        ),
    }


def _is_heldout_name(name: object) -> bool:
    return "heldout" in str(name).lower()


def planning_time_log_sensitivity_table(
    episodes: pd.DataFrame,
    *,
    n_resamples: int = 2_000,
    seed: int = 20_261_207,
) -> pd.DataFrame:
    """Scenario-by-tau log1p sensitivity of ``sum_planning_time_ms``."""
    required = {"scenario", "tau", "seed", "mode", "sum_planning_time_ms"}
    missing = required.difference(episodes.columns)
    if missing:
        raise ValueError(
            f"Log-sensitivity input is missing: {', '.join(sorted(missing))}"
        )
    selected = episodes[
        episodes["mode"].astype(str).str.upper().isin(["ET", "PER"])
    ].copy()
    selected["mode"] = selected["mode"].astype(str).str.upper()
    paired = selected.groupby(
        ["scenario", "tau", "seed", "mode"], as_index=False, observed=True
    )["sum_planning_time_ms"].mean()
    rows: list[dict[str, object]] = []
    cells = paired.groupby(["scenario", "tau"], sort=True, observed=True)
    for cell_index, ((scenario, tau), group) in enumerate(cells):
        pivot = group.pivot(index="seed", columns="mode", values="sum_planning_time_ms")
        if "ET" not in pivot.columns or "PER" not in pivot.columns:
            continue
        pivot = pivot[["ET", "PER"]].dropna()
        if pivot.empty:
            continue
        summary = paired_log1p_sensitivity(
            pivot["ET"],
            pivot["PER"],
            n_resamples=n_resamples,
            seed=seed + cell_index,
        )
        summary["scenario"] = str(scenario)
        summary["tau"] = float(tau)
        summary["heldout"] = _is_heldout_name(scenario)
        rows.append(summary)
    return pd.DataFrame(rows)


def choose_count_family(
    dispersion: float, threshold: float = COUNT_DISPERSION_THRESHOLD
) -> str:
    """Select Poisson unless Pearson dispersion is strictly above the threshold."""
    if not np.isfinite(dispersion) or float(dispersion) <= float(threshold):
        return "poisson"
    return "negative_binomial"


def pearson_dispersion(y: Iterable[float], mu: Iterable[float], n_params: int) -> float:
    """Pearson chi-square divided by residual degrees of freedom."""
    observed = np.asarray(list(y), dtype=float)
    fitted = np.asarray(list(mu), dtype=float)
    degrees = int(observed.size - n_params)
    if degrees <= 0:
        return np.nan
    return float(
        np.sum((observed - fitted) ** 2 / np.clip(fitted, 1e-8, None)) / degrees
    )


def _irls_coefficients(
    design: np.ndarray,
    y: np.ndarray,
    family: str,
    alpha: float = 0.0,
    max_iter: int = 80,
) -> np.ndarray | None:
    """Fit a saturated-enough GLM coefficient vector, or return None."""
    beta = np.zeros(design.shape[1], dtype=float)
    if family == "binomial":
        mean = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        beta[0] = np.log(mean / (1.0 - mean))
    elif family in {"poisson", "negative_binomial"}:
        mean = float(np.mean(y))
        if mean > 0:
            beta[0] = np.log(mean)
    else:
        raise ValueError(f"Unsupported GLM family: {family}")

    converged = False
    for _ in range(max_iter):
        eta = np.clip(design @ beta, -20.0, 20.0)
        if family == "binomial":
            mu = np.clip(1.0 / (1.0 + np.exp(-eta)), 1e-8, 1.0 - 1e-8)
            derivative = mu * (1.0 - mu)
            variance = derivative
        else:
            mu = np.exp(eta)
            derivative = mu
            if family == "poisson":
                variance = np.clip(mu, 1e-8, None)
            else:
                variance = np.clip(mu + alpha * mu**2, 1e-8, None)
        weight = derivative**2 / variance
        working = eta + (y - mu) / derivative
        weighted_design = design * weight[:, None]
        try:
            beta_new = np.linalg.solve(
                design.T @ weighted_design,
                design.T @ (weight * working),
            )
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(beta_new)) or float(np.max(np.abs(beta_new))) > 20:
            return None
        if float(np.max(np.abs(beta_new - beta))) < 1e-8:
            beta = beta_new
            converged = True
            break
        beta = beta_new
    if not converged:
        return None
    return beta


def _fit_count_beta(
    design: np.ndarray, y: np.ndarray, family: str
) -> tuple[np.ndarray | None, float]:
    if np.any(y < 0):
        raise ValueError("Counts must be non-negative.")
    if family == "poisson":
        return _irls_coefficients(design, y, "poisson"), 0.0
    if family != "negative_binomial":
        raise ValueError(f"Unsupported count family: {family}")

    beta = _irls_coefficients(design, y, "poisson")
    if beta is None:
        return None, np.nan
    alpha = 0.1
    for _ in range(40):
        mu = np.exp(np.clip(design @ beta, -20.0, 20.0))
        moment = float(
            np.sum((y - mu) ** 2 - mu) / np.sum(np.clip(mu, 1e-8, None) ** 2)
        )
        alpha = float(np.clip(moment, 1e-6, 100.0))
        beta_new = _irls_coefficients(
            design, y, "negative_binomial", alpha=alpha
        )
        if beta_new is None:
            return None, alpha
        if float(np.max(np.abs(beta_new - beta))) < 1e-7:
            return beta_new, alpha
        beta = beta_new
    return beta, alpha


def _interaction_design(log_tau: np.ndarray, scenario_index: np.ndarray, n_scenarios: int) -> np.ndarray:
    design = np.zeros((log_tau.size, 2 * n_scenarios), dtype=float)
    design[:, 0] = 1.0
    design[:, 1] = log_tau
    for level in range(1, n_scenarios):
        mask = scenario_index == level
        design[mask, 2 * level] = 1.0
        design[mask, 2 * level + 1] = log_tau[mask]
    return design


def _marginal_slopes(beta: np.ndarray, n_scenarios: int) -> np.ndarray:
    slopes = np.empty(n_scenarios, dtype=float)
    slopes[0] = beta[1]
    for level in range(1, n_scenarios):
        slopes[level] = beta[1] + beta[2 * level + 1]
    return slopes


def _percentile_ci(samples: np.ndarray) -> tuple[float, float, int]:
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        return np.nan, np.nan, 0
    low, high = np.quantile(finite, [0.025, 0.975])
    return float(low), float(high), int(finite.size)


def _model_row(**kwargs: object) -> dict[str, object]:
    return kwargs


def _cluster_indices(seed_ids: np.ndarray) -> list[np.ndarray]:
    return [
        np.flatnonzero(seed_ids == seed_value)
        for seed_value in pd.unique(seed_ids)
    ]


def _resample_nested(
    groups_by_scenario: list[list[np.ndarray]], rng: np.random.Generator
) -> np.ndarray:
    parts: list[np.ndarray] = []
    for groups in groups_by_scenario:
        chosen = rng.integers(0, len(groups), size=len(groups))
        parts.append(np.concatenate([groups[index] for index in chosen]))
    return np.concatenate(parts)


def fit_log_tau_models(
    episodes: pd.DataFrame,
    *,
    n_resamples: int = 1_000,
    seed: int = 20_261_207,
    dispersion_threshold: float = COUNT_DISPERSION_THRESHOLD,
) -> pd.DataFrame:
    """ET regressions of collision and n_replans on log(tau).

    The fixed part is scenario-specific and, on development scenarios, a joint
    ``scenario × log(tau)`` model.  Seed-block resampling within scenario is
    the dependence model for seeds nested in scenario.  ``f(tau) = log(tau)``
    is fixed before looking at a canonical main run.  Held-out scenarios are
    fit only in the stratified specification.
    """
    required = {"scenario", "tau", "seed", "mode", "collision", "n_replans"}
    missing = required.difference(episodes.columns)
    if missing:
        raise ValueError(f"Log-tau model input is missing: {', '.join(sorted(missing))}")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive.")

    et = episodes[episodes["mode"].astype(str).str.upper() == "ET"].copy()
    rows: list[dict[str, object]] = []
    development_parts: list[pd.DataFrame] = []
    for scenario_index, (scenario, group) in enumerate(
        et.groupby("scenario", sort=True, observed=True)
    ):
        heldout = _is_heldout_name(scenario)
        prepared = _scenario_arrays(group)
        if isinstance(prepared, str):
            for outcome in ("collision", "n_replans"):
                rows.append(
                    _empty_model_row(
                        scenario, heldout, outcome, "stratified", prepared
                    )
                )
            continue
        log_tau, y_collision, y_count, seed_ids = prepared
        rows.extend(
            _stratified_scenario_rows(
                scenario=str(scenario),
                heldout=heldout,
                log_tau=log_tau,
                y_collision=y_collision,
                y_count=y_count,
                seed_ids=seed_ids,
                n_resamples=n_resamples,
                rng=np.random.default_rng(seed + 1_000 + scenario_index),
                dispersion_threshold=dispersion_threshold,
            )
        )
        if not heldout:
            part = group.loc[:, ["scenario", "tau", "seed", "collision", "n_replans"]].copy()
            development_parts.append(part)

    if development_parts:
        rows.extend(
            _interaction_rows(
                pd.concat(development_parts, ignore_index=True),
                n_resamples=n_resamples,
                rng=np.random.default_rng(seed + 50_000),
                dispersion_threshold=dispersion_threshold,
            )
        )
    return pd.DataFrame(rows)


def _empty_model_row(
    scenario: object, heldout: bool, outcome: str, specification: str, reason: str
) -> dict[str, object]:
    return _model_row(
        scenario=str(scenario),
        heldout=bool(heldout),
        outcome=outcome,
        specification=specification,
        model_family="",
        term="log_tau",
        estimate=np.nan,
        ci_low=np.nan,
        ci_high=np.nan,
        n_episodes=0,
        n_seeds=0,
        pearson_dispersion=np.nan,
        dispersion_threshold=COUNT_DISPERSION_THRESHOLD,
        alpha=np.nan,
        converged=False,
        reason=reason,
        n_bootstrap_finite=0,
        n_resamples=0,
        reference_scenario="",
    )


def _scenario_arrays(
    group: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | str:
    tau = group["tau"].to_numpy(dtype=float)
    if tau.size == 0:
        return "insufficient_data"
    if np.any(~np.isfinite(tau) | (tau <= 0)):
        return "nonpositive_tau"
    log_tau = np.log(tau)
    if np.unique(np.round(log_tau, decimals=10)).size < 2:
        return "insufficient_data"
    seed_ids = group["seed"].to_numpy()
    if pd.unique(seed_ids).size < 2 or tau.size < 8:
        return "insufficient_data"
    return (
        log_tau,
        group["collision"].to_numpy(dtype=float),
        group["n_replans"].to_numpy(dtype=float),
        seed_ids,
    )


def _stratified_scenario_rows(
    *,
    scenario: str,
    heldout: bool,
    log_tau: np.ndarray,
    y_collision: np.ndarray,
    y_count: np.ndarray,
    seed_ids: np.ndarray,
    n_resamples: int,
    rng: np.random.Generator,
    dispersion_threshold: float,
) -> list[dict[str, object]]:
    design = np.column_stack([np.ones(log_tau.size), log_tau])
    groups = _cluster_indices(seed_ids)
    collision_row = _bootstrap_slope_row(
        scenario=scenario,
        heldout=heldout,
        outcome="collision",
        specification="stratified",
        family="binomial_logit",
        design=design,
        y=y_collision,
        groups=groups,
        n_seeds=len(groups),
        n_resamples=n_resamples,
        rng=rng,
        dispersion=np.nan,
        dispersion_threshold=dispersion_threshold,
        alpha=np.nan,
        fit=lambda sampled_design, sampled_y: _irls_coefficients(
            sampled_design, sampled_y, "binomial"
        ),
        reason="ok",
    )
    poisson_beta = _irls_coefficients(design, y_count, "poisson")
    if poisson_beta is None:
        count_row = _empty_model_row(
            scenario, heldout, "n_replans", "stratified", "separation_or_divergence"
        )
        count_row["n_episodes"] = int(y_count.size)
        count_row["n_seeds"] = int(len(groups))
        count_row["n_resamples"] = int(n_resamples)
        return [collision_row, count_row]

    mu = np.exp(np.clip(design @ poisson_beta, -20.0, 20.0))
    dispersion = pearson_dispersion(y_count, mu, design.shape[1])
    family = choose_count_family(dispersion, dispersion_threshold)
    beta, alpha = _fit_count_beta(design, y_count, family)
    if beta is None:
        count_row = _empty_model_row(
            scenario, heldout, "n_replans", "stratified", "separation_or_divergence"
        )
        count_row["model_family"] = family
        count_row["pearson_dispersion"] = dispersion
        count_row["n_episodes"] = int(y_count.size)
        count_row["n_seeds"] = int(len(groups))
        count_row["n_resamples"] = int(n_resamples)
        return [collision_row, count_row]
    count_row = _bootstrap_slope_row(
        scenario=scenario,
        heldout=heldout,
        outcome="n_replans",
        specification="stratified",
        family=family,
        design=design,
        y=y_count,
        groups=groups,
        n_seeds=len(groups),
        n_resamples=n_resamples,
        rng=rng,
        dispersion=dispersion,
        dispersion_threshold=dispersion_threshold,
        alpha=alpha,
        fit=lambda sampled_design, sampled_y, locked_family=family: _fit_count_beta(
            sampled_design, sampled_y, locked_family
        )[0],
        reason="ok",
        point_beta=beta,
    )
    return [collision_row, count_row]


def _bootstrap_slope_row(
    *,
    scenario: str,
    heldout: bool,
    outcome: str,
    specification: str,
    family: str,
    design: np.ndarray,
    y: np.ndarray,
    groups: list[np.ndarray],
    n_seeds: int,
    n_resamples: int,
    rng: np.random.Generator,
    dispersion: float,
    dispersion_threshold: float,
    alpha: float,
    fit,
    reason: str,
    point_beta: np.ndarray | None = None,
    term: str = "log_tau",
    reference_scenario: str = "",
    slope_index: int = 1,
) -> dict[str, object]:
    beta = fit(design, y) if point_beta is None else point_beta
    if beta is None:
        row = _empty_model_row(
            scenario, heldout, outcome, specification, "separation_or_divergence"
        )
        row["model_family"] = family
        row["n_episodes"] = int(y.size)
        row["n_seeds"] = int(n_seeds)
        row["n_resamples"] = int(n_resamples)
        row["pearson_dispersion"] = dispersion
        row["term"] = term
        row["reference_scenario"] = reference_scenario
        return row
    samples = np.empty(n_resamples, dtype=float)
    for replicate in range(n_resamples):
        chosen = rng.integers(0, len(groups), size=len(groups))
        index = np.concatenate([groups[item] for item in chosen])
        resampled = fit(design[index], y[index])
        samples[replicate] = (
            np.nan if resampled is None else float(resampled[slope_index])
        )
    low, high, n_finite = _percentile_ci(samples)
    return _model_row(
        scenario=scenario,
        heldout=bool(heldout),
        outcome=outcome,
        specification=specification,
        model_family=family,
        term=term,
        estimate=float(beta[slope_index]),
        ci_low=low,
        ci_high=high,
        n_episodes=int(y.size),
        n_seeds=int(n_seeds),
        pearson_dispersion=dispersion,
        dispersion_threshold=float(dispersion_threshold),
        alpha=alpha,
        converged=True,
        reason=reason,
        n_bootstrap_finite=n_finite,
        n_resamples=int(n_resamples),
        reference_scenario=reference_scenario,
    )


def _interaction_rows(
    episodes: pd.DataFrame,
    *,
    n_resamples: int,
    rng: np.random.Generator,
    dispersion_threshold: float,
) -> list[dict[str, object]]:
    scenarios = sorted(str(value) for value in episodes["scenario"].unique())
    if len(scenarios) < 2:
        return []
    frames = []
    for scenario in scenarios:
        group = episodes[episodes["scenario"].astype(str) == scenario]
        prepared = _scenario_arrays(group)
        if isinstance(prepared, str):
            return [
                _empty_model_row(
                    scenario, False, outcome, "interaction", prepared
                )
                for scenario in scenarios
                for outcome in ("collision", "n_replans")
            ]
        frames.append((scenario, group, prepared))

    log_parts = []
    collision_parts = []
    count_parts = []
    scenario_index_parts = []
    groups_by_scenario: list[list[np.ndarray]] = []
    offset = 0
    for level, (scenario, _group, prepared) in enumerate(frames):
        log_tau, y_collision, y_count, seed_ids = prepared
        log_parts.append(log_tau)
        collision_parts.append(y_collision)
        count_parts.append(y_count)
        scenario_index_parts.append(np.full(log_tau.size, level, dtype=int))
        local_groups = _cluster_indices(seed_ids)
        groups_by_scenario.append([index + offset for index in local_groups])
        offset += log_tau.size
    log_tau = np.concatenate(log_parts)
    y_collision = np.concatenate(collision_parts)
    y_count = np.concatenate(count_parts)
    scenario_index = np.concatenate(scenario_index_parts)
    design = _interaction_design(log_tau, scenario_index, len(scenarios))
    reference = scenarios[0]
    rows: list[dict[str, object]] = []

    collision_beta = _irls_coefficients(design, y_collision, "binomial")
    rows.extend(
        _interaction_outcome_rows(
            scenarios=scenarios,
            reference=reference,
            outcome="collision",
            family="binomial_logit",
            beta=collision_beta,
            design=design,
            y=y_collision,
            groups_by_scenario=groups_by_scenario,
            n_resamples=n_resamples,
            rng=rng,
            dispersion=np.nan,
            alpha=np.nan,
            dispersion_threshold=dispersion_threshold,
            fit=lambda sampled_design, sampled_y: _irls_coefficients(
                sampled_design, sampled_y, "binomial"
            ),
        )
    )

    poisson_beta = _irls_coefficients(design, y_count, "poisson")
    if poisson_beta is None:
        dispersion = np.nan
        family = "poisson"
        count_beta = None
        alpha = np.nan
    else:
        mu = np.exp(np.clip(design @ poisson_beta, -20.0, 20.0))
        dispersion = pearson_dispersion(y_count, mu, design.shape[1])
        family = choose_count_family(dispersion, dispersion_threshold)
        count_beta, alpha = _fit_count_beta(design, y_count, family)
    rows.extend(
        _interaction_outcome_rows(
            scenarios=scenarios,
            reference=reference,
            outcome="n_replans",
            family=family,
            beta=count_beta,
            design=design,
            y=y_count,
            groups_by_scenario=groups_by_scenario,
            n_resamples=n_resamples,
            rng=rng,
            dispersion=dispersion,
            alpha=alpha,
            dispersion_threshold=dispersion_threshold,
            fit=lambda sampled_design, sampled_y, locked_family=family: (
                _irls_coefficients(sampled_design, sampled_y, "binomial")
                if locked_family == "binomial_logit"
                else _fit_count_beta(sampled_design, sampled_y, locked_family)[0]
            ),
        )
    )
    return rows


def _interaction_outcome_rows(
    *,
    scenarios: list[str],
    reference: str,
    outcome: str,
    family: str,
    beta: np.ndarray | None,
    design: np.ndarray,
    y: np.ndarray,
    groups_by_scenario: list[list[np.ndarray]],
    n_resamples: int,
    rng: np.random.Generator,
    dispersion: float,
    alpha: float,
    dispersion_threshold: float,
    fit,
) -> list[dict[str, object]]:
    n_scenarios = len(scenarios)
    if beta is None:
        return [
            _failed_interaction_row(
                scenario,
                outcome,
                family,
                dispersion,
                dispersion_threshold,
                y.size,
                n_resamples,
                reference,
            )
            for scenario in scenarios
        ]

    marginal = _marginal_slopes(beta, n_scenarios)
    interaction = np.zeros(n_scenarios, dtype=float)
    for level in range(1, n_scenarios):
        interaction[level] = float(beta[2 * level + 1])
    marginal_samples = np.empty((n_resamples, n_scenarios), dtype=float)
    interaction_samples = np.empty((n_resamples, n_scenarios), dtype=float)
    for replicate in range(n_resamples):
        index = _resample_nested(groups_by_scenario, rng)
        resampled = fit(design[index], y[index])
        if resampled is None:
            marginal_samples[replicate] = np.nan
            interaction_samples[replicate] = np.nan
            continue
        marginal_samples[replicate] = _marginal_slopes(resampled, n_scenarios)
        interaction_samples[replicate, 0] = 0.0
        for level in range(1, n_scenarios):
            interaction_samples[replicate, level] = float(resampled[2 * level + 1])

    n_seeds = sum(len(groups) for groups in groups_by_scenario)
    rows: list[dict[str, object]] = []
    for level, scenario in enumerate(scenarios):
        low, high, n_finite = _percentile_ci(marginal_samples[:, level])
        rows.append(
            _model_row(
                scenario=scenario,
                heldout=False,
                outcome=outcome,
                specification="interaction",
                model_family=family,
                term="log_tau",
                estimate=float(marginal[level]),
                ci_low=low,
                ci_high=high,
                n_episodes=int(y.size),
                n_seeds=int(n_seeds),
                pearson_dispersion=dispersion,
                dispersion_threshold=float(dispersion_threshold),
                alpha=alpha,
                converged=True,
                reason="ok",
                n_bootstrap_finite=n_finite,
                n_resamples=int(n_resamples),
                reference_scenario=reference,
            )
        )
        if level == 0:
            continue
        low, high, n_finite = _percentile_ci(interaction_samples[:, level])
        rows.append(
            _model_row(
                scenario=scenario,
                heldout=False,
                outcome=outcome,
                specification="interaction",
                model_family=family,
                term="log_tau_interaction",
                estimate=float(interaction[level]),
                ci_low=low,
                ci_high=high,
                n_episodes=int(y.size),
                n_seeds=int(n_seeds),
                pearson_dispersion=dispersion,
                dispersion_threshold=float(dispersion_threshold),
                alpha=alpha,
                converged=True,
                reason="ok",
                n_bootstrap_finite=n_finite,
                n_resamples=int(n_resamples),
                reference_scenario=reference,
            )
        )
    return rows


def _failed_interaction_row(
    scenario: str,
    outcome: str,
    family: str,
    dispersion: float,
    dispersion_threshold: float,
    n_episodes: int,
    n_resamples: int,
    reference: str,
) -> dict[str, object]:
    row = _empty_model_row(
        scenario, False, outcome, "interaction", "separation_or_divergence"
    )
    row["model_family"] = family
    row["pearson_dispersion"] = dispersion
    row["dispersion_threshold"] = float(dispersion_threshold)
    row["n_episodes"] = int(n_episodes)
    row["n_resamples"] = int(n_resamples)
    row["reference_scenario"] = reference
    return row
