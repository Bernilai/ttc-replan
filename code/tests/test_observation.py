"""Observation helpers used by the closed-loop simulator."""

from __future__ import annotations

import math
import unittest

from ttc_replan.observation import DelayedTTC, apply_ttc_noise, noise_generator


class ObservationTests(unittest.TestCase):
    def test_noise_is_reproducible_for_seed(self) -> None:
        gen_a = noise_generator(7)
        gen_b = noise_generator(7)
        samples_a = [float(gen_a.normal(0.0, 1.0)) for _ in range(5)]
        samples_b = [float(gen_b.normal(0.0, 1.0)) for _ in range(5)]
        self.assertEqual(samples_a, samples_b)

    def test_apply_ttc_noise_keeps_inf(self) -> None:
        rng = noise_generator(1)
        value = apply_ttc_noise(math.inf, sigma_s=0.2, rng=rng)
        self.assertTrue(math.isinf(value))

    def test_delayed_ttc_buffers_samples(self) -> None:
        delay = DelayedTTC(latency_s=0.2)
        self.assertTrue(math.isinf(delay.observe(0.0, 1.0)))
        self.assertTrue(math.isinf(delay.observe(0.1, 0.5)))
        delayed = delay.observe(0.2, 0.25)
        self.assertAlmostEqual(delayed, 1.0)


if __name__ == "__main__":
    unittest.main()
