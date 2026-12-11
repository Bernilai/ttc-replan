"""Optional TTC observation faults for the §8.4 screening.

The nominal episode does not call these helpers. Obstacle motion stays on
the scenario seed. Noise uses a separate SeedSequence.
"""

from __future__ import annotations

import math

import numpy as np

# Fixed second stream id. It is not mixed into the scenario generator.
TTC_NOISE_STREAM = 824172


def noise_generator(episode_seed: int) -> np.random.Generator:
    """Return the per-episode noise generator, independent of obstacle motion."""

    return np.random.default_rng(
        np.random.SeedSequence([int(episode_seed) & 0x7FFFFFFF, TTC_NOISE_STREAM])
    )


def apply_ttc_noise(
    true_ttc_s: float,
    sigma_s: float,
    rng: np.random.Generator | None,
) -> float:
    """Add Gaussian noise and clip at 0.

    Non-finite TTC is unchanged, so a missing conflict is not turned into a
    finite trigger by the noise draw. ``sigma_s == 0`` does not draw.
    """

    sigma = float(sigma_s)
    if sigma < 0 or not math.isfinite(sigma):
        raise ValueError("ttc noise sigma must be finite and non-negative")
    if sigma == 0.0 or not math.isfinite(true_ttc_s):
        return float(true_ttc_s)
    if rng is None:
        raise ValueError("ttc noise requires its own random generator")
    return max(0.0, float(true_ttc_s) + float(rng.normal(0.0, sigma)))


class DelayedTTC:
    """Hold perception samples and return the one delayed by ``latency_s``.

    The stored value is the latest sample whose timestamp is at most
    ``t - latency_s``. Before that sample exists, the returned TTC is
    infinite, so the event trigger does not fire on a sample it has not
    received. Zero latency returns the value just observed.
    """

    def __init__(self, latency_s: float) -> None:
        latency = float(latency_s)
        if latency < 0 or not math.isfinite(latency):
            raise ValueError("sensing latency must be finite and non-negative")
        self.latency_s = latency
        self._samples: list[tuple[float, float]] = []

    def observe(self, t_s: float, ttc_s: float) -> float:
        self._samples.append((float(t_s), float(ttc_s)))
        if self.latency_s == 0.0:
            return float(ttc_s)
        target = float(t_s) - self.latency_s
        delayed = math.inf
        for time_s, value in self._samples:
            if time_s <= target + 1e-12:
                delayed = value
        return delayed
