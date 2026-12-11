"""Unit tests for the grid D* Lite implementation."""

from __future__ import annotations

import math
import unittest

import numpy as np

from ttc_replan.dstar_lite import DStarLite


def assert_valid_path(
    testcase: unittest.TestCase,
    path: list[tuple[int, int]],
    blocked: set[tuple[int, int]],
) -> None:
    testcase.assertTrue(path)
    for cell in path:
        testcase.assertNotIn(cell, blocked)
    for first, second in zip(path, path[1:]):
        dx = abs(first[0] - second[0])
        dy = abs(first[1] - second[1])
        testcase.assertLessEqual(max(dx, dy), 1)
        testcase.assertNotEqual((dx, dy), (0, 0))


class DStarLiteTests(unittest.TestCase):
    def test_empty_map_finds_diagonal_path(self) -> None:
        planner = DStarLite(6, 6)

        path = planner.plan((0, 0), (5, 5))

        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (5, 5))
        self.assertEqual(len(path), 6)
        assert_valid_path(self, path, set())

    def test_fully_blocked_corridor_has_no_path(self) -> None:
        planner = DStarLite(5, 3, connectivity=4)
        mask = np.zeros((3, 5), dtype=bool)
        mask[:, 2] = True
        planner.set_obstacles_from_mask(mask)

        self.assertEqual(planner.plan((0, 1), (4, 1)), [])

    def test_static_obstacle_is_avoided(self) -> None:
        planner = DStarLite(7, 5)
        blocked = {(3, 1), (3, 2), (3, 3)}
        for x, y in blocked:
            planner.set_obstacle(x, y, True)

        path = planner.plan((0, 2), (6, 2))

        self.assertEqual(path[0], (0, 2))
        self.assertEqual(path[-1], (6, 2))
        assert_valid_path(self, path, blocked)

    def test_added_obstacle_triggers_incremental_detour(self) -> None:
        planner = DStarLite(8, 5)
        original = planner.plan((0, 2), (7, 2))
        newly_blocked = original[len(original) // 2]

        replanned = planner.update_and_replan(
            (0, 2), (7, 2), [(newly_blocked[0], newly_blocked[1], True)]
        )

        self.assertNotIn(newly_blocked, replanned)
        self.assertEqual(replanned[0], (0, 2))
        self.assertEqual(replanned[-1], (7, 2))
        assert_valid_path(self, replanned, {newly_blocked})

    def test_setter_change_is_used_by_replan(self) -> None:
        planner = DStarLite(5, 3, connectivity=4)
        original = planner.plan((0, 1), (4, 1))
        planner.set_obstacle(2, 1, True)

        replanned = planner.update_and_replan((0, 1), (4, 1))

        self.assertNotEqual(original, replanned)
        assert_valid_path(self, replanned, {(2, 1)})

    def test_timing_stats_are_populated(self) -> None:
        planner = DStarLite(10, 10)
        path = planner.plan((0, 0), (9, 9))

        stats = planner.last_planning_stats
        self.assertIsInstance(stats["planning_time_ms"], float)
        self.assertGreaterEqual(stats["planning_time_ms"], 0.0)
        self.assertIsInstance(stats["expanded_nodes"], int)
        self.assertGreater(stats["expanded_nodes"], 0)
        self.assertEqual(stats["path_length"], len(path))
        self.assertTrue(math.isfinite(stats["planning_time_ms"]))


if __name__ == "__main__":
    unittest.main()
