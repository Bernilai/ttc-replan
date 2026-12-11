"""Tests for v2 TTC and predicted-path clearance diagnostics."""

from __future__ import annotations

import math
import unittest

from ttc_replan.metrics import instantaneous_actual_clearance
from ttc_replan.ttc import compute_ttc, summarize_ttc_samples


class TTCDiagnosticsTests(unittest.TestCase):
    def test_pre_event_positive_and_finite_diagnostics(self) -> None:
        diagnostics = summarize_ttc_samples(
            [math.inf, 3.0, 1.5, 0.0, 0.0, 2.0],
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        )

        self.assertEqual(diagnostics.min_ttc, 0.0)  # v1 field, non-outcome
        self.assertEqual(diagnostics.min_ttc_pre_event, 1.5)
        self.assertEqual(diagnostics.min_positive_ttc, 1.5)
        self.assertAlmostEqual(diagnostics.frac_finite_ttc, 5.0 / 6.0)
        self.assertEqual(diagnostics.time_to_first_zero_ttc_s, 0.3)

    def test_no_event_policy_uses_positive_infinity(self) -> None:
        diagnostics = summarize_ttc_samples([math.inf, math.nan], [0.0, 0.1])

        self.assertTrue(math.isinf(diagnostics.min_ttc))
        self.assertTrue(math.isinf(diagnostics.min_ttc_pre_event))
        self.assertTrue(math.isinf(diagnostics.min_positive_ttc))
        self.assertEqual(diagnostics.frac_finite_ttc, 0.0)
        self.assertTrue(math.isinf(diagnostics.time_to_first_zero_ttc_s))

    def test_actual_and_predicted_path_clearance_are_not_interchangeable(self) -> None:
        obstacle = {
            "position": (5.0, 1.0),
            "velocity": (0.0, 0.0),
            "radius_m": 0.25,
        }
        actual = instantaneous_actual_clearance((0.0, 0.0), 0.25, [obstacle])
        estimate = compute_ttc(
            path=[(0.0, 0.0), (10.0, 0.0)],
            agent_position=(0.0, 0.0),
            agent_speed_mps=1.0,
            agent_radius_m=0.25,
            obstacles=[obstacle],
            horizon_s=1.0,
        )

        self.assertAlmostEqual(estimate.min_clearance_m, 0.5)
        self.assertAlmostEqual(actual, math.sqrt(26.0) - 0.5)
        self.assertNotAlmostEqual(actual, estimate.min_clearance_m)


if __name__ == "__main__":
    unittest.main()

