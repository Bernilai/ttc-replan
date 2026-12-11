"""Tests for unambiguous v2 geometry and compute metrics."""

from __future__ import annotations

import math
import unittest

import numpy as np

from ttc_replan.metrics import (
    episode_summary,
    footprint_overlap,
    instantaneous_actual_clearance,
)
from ttc_replan.scenarios import ObstacleSpec, Scenario
from ttc_replan.simulator import SimulationMode, SimulatorConfig, run_episode


class _StraightLinePlanner:
    last_planning_stats = {"planning_time_ms": 0.0, "expanded_nodes": 0}

    def plan(self, start, goal, *args):
        return [start, goal]

    def update_and_replan(self, start, goal, dynamic_mask):
        return [start, goal]


class MetricsV2Tests(unittest.TestCase):
    def test_closed_footprints_collide_at_tangency(self) -> None:
        self.assertTrue(footprint_overlap((0.0, 0.0), 0.5, (1.0, 0.0), 0.5))
        self.assertFalse(
            footprint_overlap((0.0, 0.0), 0.5, (1.0001, 0.0), 0.5)
        )

    def test_actual_clearance_is_signed_footprint_distance(self) -> None:
        separated = [{"position": (2.0, 0.0), "radius_m": 0.5}]
        tangent = [{"position": (1.0, 0.0), "radius_m": 0.5}]
        overlapping = [{"position": (0.75, 0.0), "radius_m": 0.5}]

        self.assertAlmostEqual(
            instantaneous_actual_clearance((0.0, 0.0), 0.5, separated), 1.0
        )
        self.assertAlmostEqual(
            instantaneous_actual_clearance((0.0, 0.0), 0.5, tangent), 0.0
        )
        self.assertAlmostEqual(
            instantaneous_actual_clearance((0.0, 0.0), 0.5, overlapping), -0.25
        )
        self.assertTrue(
            math.isinf(instantaneous_actual_clearance((0.0, 0.0), 0.5, []))
        )

    def test_episode_tracks_finite_actual_clearance(self) -> None:
        scenario = Scenario(
            name="clearance-smoke",
            static_mask=np.zeros((5, 5), dtype=bool),
            start=(0.5, 0.5),
            goal=(3.5, 0.5),
            obstacles=[ObstacleSpec(initial_position=(2.0, 2.0), radius_m=0.25)],
        )
        config = SimulatorConfig(
            agent_speed_mps=0.5,
            agent_radius_m=0.25,
            perception_hz=10.0,
            t_max_s=0.2,
        )

        result = run_episode(
            scenario,
            _StraightLinePlanner(),
            config,
            SimulationMode.NO_REPLAN,
            seed=1,
        )

        self.assertTrue(math.isfinite(result.summary["min_actual_clearance_m"]))
        self.assertGreater(result.summary["min_actual_clearance_m"], 0.0)
        self.assertFalse(result.summary["clearance_violation"])

    def test_episode_actual_clearance_is_negative_on_overlap(self) -> None:
        scenario = Scenario(
            name="overlap-smoke",
            static_mask=np.zeros((5, 5), dtype=bool),
            start=(0.5, 0.5),
            goal=(3.5, 0.5),
            obstacles=[ObstacleSpec(initial_position=(0.5, 0.5), radius_m=0.25)],
        )

        result = run_episode(
            scenario,
            _StraightLinePlanner(),
            SimulatorConfig(agent_radius_m=0.25, t_max_s=0.2),
            SimulationMode.NO_REPLAN,
            seed=1,
        )

        self.assertLess(result.summary["min_actual_clearance_m"], 0.0)
        self.assertTrue(result.summary["clearance_violation"])
        self.assertTrue(result.collision)

    def test_initial_plan_is_excluded_from_replan_load(self) -> None:
        row = episode_summary(
            success=True,
            collision=False,
            timeout=False,
            n_replans=2,
            planning_times_ms=[2.0, 3.0],
            initial_planning_time_ms=100.0,
            path_length_final=5.0,
            min_clearance=0.4,
            min_actual_clearance_m=0.2,
            min_ttc=0.0,
            min_ttc_pre_event=1.0,
            min_positive_ttc=0.5,
            frac_finite_ttc=0.8,
            time_to_first_zero_ttc_s=4.0,
            clearance_violation=False,
            scenario="open",
            tau=1.0,
            mode="ET",
            seed=7,
        )

        self.assertEqual(row["schema_version"], "2.0")
        self.assertEqual(row["n_replans"], 2)
        self.assertEqual(row["sum_planning_time_ms"], 5.0)
        self.assertEqual(row["mean_planning_time_ms"], 2.5)
        self.assertEqual(row["initial_planning_time_ms"], 100.0)
        self.assertEqual(row["min_clearance"], 0.4)
        self.assertEqual(row["min_predicted_path_clearance_m"], 0.4)
        self.assertEqual(row["min_actual_clearance_m"], 0.2)

    def test_terminal_outcomes_must_be_exclusive_and_exhaustive(self) -> None:
        with self.assertRaises(ValueError):
            episode_summary(
                success=False,
                collision=False,
                timeout=False,
                n_replans=0,
                planning_times_ms=[],
                path_length_final=0.0,
                min_clearance=math.inf,
                min_ttc=math.inf,
                min_ttc_pre_event=math.inf,
                min_positive_ttc=math.inf,
                frac_finite_ttc=0.0,
                time_to_first_zero_ttc_s=math.inf,
                clearance_violation=False,
                scenario="open",
                tau=1.0,
                mode="ET",
                seed=1,
            )


if __name__ == "__main__":
    unittest.main()

