"""Δclearance trigger and ET_CLEARANCE wiring, without touching TTC ET/PER."""

from __future__ import annotations

import unittest

import numpy as np

from ttc_replan.scenarios import ObstacleSpec, Scenario
from ttc_replan.simulator import SimulationMode, SimulatorConfig, run_episode
from ttc_replan.triggers import ClearanceDeltaTrigger, EventTrigger, PeriodicTrigger


class _StraightLinePlanner:
    last_planning_stats = {"planning_time_ms": 0.0, "expanded_nodes": 0}

    def plan(self, start, goal, *args):
        return [start, goal]

    def update_and_replan(self, start, goal, dynamic_mask):
        return [start, goal]


def _open_scenario() -> Scenario:
    return Scenario(
        name="clearance-wire",
        static_mask=np.zeros((8, 8), dtype=bool),
        start=(0.5, 0.5),
        goal=(3.5, 0.5),
        obstacles=[ObstacleSpec(initial_position=(2.0, 2.0), radius_m=0.2)],
    )


class ClearanceTriggerTests(unittest.TestCase):
    def test_drop_fires_when_delta_is_met(self) -> None:
        trigger = ClearanceDeltaTrigger(0.25, c_min_m=0.0)
        trigger.reset()
        self.assertFalse(trigger.should_trigger(0.0, float("inf"), 1.0))
        self.assertTrue(trigger.should_trigger(0.1, float("inf"), 0.70))

    def test_smaller_drop_stays_quiet_above_the_floor(self) -> None:
        trigger = ClearanceDeltaTrigger(0.25, c_min_m=0.0)
        trigger.reset()
        self.assertFalse(trigger.should_trigger(0.0, float("inf"), 1.0))
        self.assertFalse(trigger.should_trigger(0.1, float("inf"), 0.80))

    def test_floor_fires_without_a_large_drop(self) -> None:
        trigger = ClearanceDeltaTrigger(1.0, c_min_m=0.0)
        trigger.reset()
        self.assertFalse(trigger.should_trigger(0.0, float("inf"), 0.05))
        self.assertTrue(trigger.should_trigger(0.1, float("inf"), -0.01))

    def test_floor_uses_a_strict_inequality(self) -> None:
        trigger = ClearanceDeltaTrigger(5.0, c_min_m=0.0)
        trigger.reset()
        self.assertFalse(trigger.should_trigger(0.1, float("inf"), 0.0))

    def test_non_finite_clearance_does_not_fire(self) -> None:
        trigger = ClearanceDeltaTrigger(0.1, c_min_m=0.0)
        trigger.reset()
        self.assertFalse(trigger.should_trigger(0.0, float("inf"), float("inf")))
        self.assertFalse(trigger.should_trigger(0.1, float("inf"), float("nan")))

    def test_ttc_modes_ignore_clearance_parameters(self) -> None:
        config = SimulatorConfig(agent_speed_mps=1.0, t_max_s=0.25, perception_hz=10)
        et = run_episode(
            _open_scenario(),
            _StraightLinePlanner(),
            config,
            SimulationMode.ET,
            seed=3,
            tau_s=0.0,
            delta_clearance_m=0.01,
            c_min_m=10.0,
        )
        per = run_episode(
            _open_scenario(),
            _StraightLinePlanner(),
            config,
            SimulationMode.PER,
            seed=3,
            tau_s=1.5,
            period_s=0.2,
            delta_clearance_m=0.01,
            c_min_m=10.0,
        )
        self.assertEqual(et.summary["mode"], "ET")
        self.assertEqual(et.summary["tau"], 0.0)
        self.assertNotIn("delta_clearance_m", et.summary)
        self.assertEqual(per.summary["mode"], "PER")
        self.assertEqual(per.summary["tau"], 1.5)
        self.assertNotIn("c_min_m", per.summary)
        self.assertGreaterEqual(per.summary["n_replans"], 1)

    def test_clearance_mode_records_delta_and_can_replan(self) -> None:
        result = run_episode(
            _open_scenario(),
            _StraightLinePlanner(),
            SimulatorConfig(t_max_s=0.35, perception_hz=10, agent_speed_mps=1.0),
            SimulationMode.ET_CLEARANCE,
            seed=4,
            delta_clearance_m=0.5,
            c_min_m=100.0,
        )
        self.assertEqual(result.summary["mode"], "ET_CLEARANCE")
        self.assertIsNone(result.summary["tau"])
        self.assertEqual(result.summary["delta_clearance_m"], 0.5)
        self.assertEqual(result.summary["c_min_m"], 100.0)
        self.assertEqual(result.summary["clearance_signal"], "predicted_path_clearance_m")
        # t = 0 is consumed by the initial plan; 0.1, 0.2, 0.3 remain.
        self.assertEqual(result.summary["n_replans"], 3)

    def test_clearance_mode_requires_both_parameters(self) -> None:
        with self.assertRaises(ValueError):
            run_episode(
                _open_scenario(),
                _StraightLinePlanner(),
                SimulatorConfig(t_max_s=0.1),
                SimulationMode.ET_CLEARANCE,
                seed=1,
                delta_clearance_m=0.1,
            )

    def test_trigger_classes_used_by_ttc_modes_are_unchanged(self) -> None:
        event = EventTrigger(1.5)
        self.assertTrue(event.should_trigger(0.0, 1.5, 10.0))
        self.assertFalse(event.should_trigger(0.0, 1.6, -1.0))
        periodic = PeriodicTrigger(0.5)
        periodic.reset(0.0)
        self.assertFalse(periodic.should_trigger(0.4, 0.0, 0.0))
        self.assertTrue(periodic.should_trigger(0.5, 99.0, 99.0))


if __name__ == "__main__":
    unittest.main()
