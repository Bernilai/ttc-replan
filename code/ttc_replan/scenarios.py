"""Deterministic map and dynamic-obstacle definitions for the TTC experiment.

Coordinates exposed by this module are in metres.  Grid arrays use ``(row,
column)`` indexing, with row increasing along the world y-axis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]


@dataclass(frozen=True)
class ObstacleSpec:
    """Initial state and motion rule for one circular dynamic obstacle."""

    initial_position: Point
    radius_m: float = 0.25
    velocity_mps: Point = (0.0, 0.0)
    waypoints: Tuple[Point, ...] = ()
    speed_mps: Optional[float] = None
    loop: bool = True
    name: str = "obstacle"


@dataclass
class Scenario:
    """Complete input of one closed-loop episode."""

    name: str
    static_mask: np.ndarray
    start: Point
    goal: Point
    obstacles: List[ObstacleSpec]
    metadata: Dict[str, Any] = field(default_factory=dict)


def _bounded_empty(height: int, width: int) -> np.ndarray:
    """Return an empty map with occupied outer boundary cells."""

    mask = np.zeros((height, width), dtype=bool)
    mask[[0, -1], :] = True
    mask[:, [0, -1]] = True
    return mask


def _cell_xy(col: int, row: int, cell_size_m: float) -> Point:
    """Convert a grid cell to its world-coordinate centre."""

    return ((col + 0.5) * cell_size_m, (row + 0.5) * cell_size_m)


def corridor_scenario(cell_size_m: float = 0.5, seed: int = 0) -> Scenario:
    """Build a narrow corridor with an obstacle crossing every route lane.

    The seed only perturbs obstacle speed; map geometry and endpoints remain
    fixed across all trigger conditions.
    """

    rng = np.random.default_rng(seed)
    height, width = 18, 44
    mask = np.ones((height, width), dtype=bool)
    mask[7:11, 1:-1] = False
    mask[:, [0, -1]] = True
    start = _cell_xy(2, 8, cell_size_m)
    goal = _cell_xy(41, 8, cell_size_m)
    # Pilot hardening v2: vary encounter phase and slow the patrol so the
    # diagnostic NO_REPLAN control has both safe and dangerous realizations.
    speed = float(rng.uniform(0.30, 0.70))
    low = _cell_xy(22, 7, cell_size_m)
    high = _cell_xy(22, 10, cell_size_m)
    phase_row = int(rng.integers(7, 11))
    initial = _cell_xy(22, phase_row, cell_size_m)
    obstacle = ObstacleSpec(
        initial_position=initial,
        radius_m=0.25,
        waypoints=(high, low),
        speed_mps=speed,
        loop=True,
        name="corridor_crossing",
    )
    return Scenario(
        name="corridor-hard",
        static_mask=mask,
        start=start,
        goal=goal,
        obstacles=[obstacle],
        metadata={
            "description": "Narrow passage with a full-width crossing patrol",
            "cell_size_m": cell_size_m,
            "difficulty": "hard",
            "scenario_version": "v2",
            "role": "development",
        },
    )


def open_scenario(cell_size_m: float = 0.5, seed: int = 0) -> Scenario:
    """Build open space with three local patrols crossing the direct route.

    The shorter patrol spans keep encounters close to the route instead of
    spending most of an episode near the map boundary.  Speed remains seeded,
    so encounter phase varies without depending on the TTC threshold.
    """

    rng = np.random.default_rng(seed)
    height, width = 30, 44
    mask = _bounded_empty(height, width)
    start = _cell_xy(2, 14, cell_size_m)
    goal = _cell_xy(41, 14, cell_size_m)
    obstacles: List[ObstacleSpec] = []
    crossing_columns = (13, 22, 31)
    for index, col in enumerate(crossing_columns):
        x = _cell_xy(col, 1, cell_size_m)[0]
        low = (x, _cell_xy(col, 8, cell_size_m)[1])
        high = (x, _cell_xy(col, 20, cell_size_m)[1])
        speed = float(np.clip(rng.uniform(0.55, 1.45), 0.5, 1.5))
        initial, target = (low, high) if index % 2 == 0 else (high, low)
        obstacles.append(
            ObstacleSpec(
                initial_position=initial,
                radius_m=0.24,
                waypoints=(target, initial),
                speed_mps=speed,
                loop=True,
                name=f"open_crossing_{index + 1}",
            )
        )
    return Scenario(
        name="open-crossing",
        static_mask=mask,
        start=start,
        goal=goal,
        obstacles=obstacles,
        metadata={
            "description": "Open space with three local route-crossing patrols",
            "cell_size_m": cell_size_m,
            "difficulty": "easy-medium",
            "scenario_version": "v2",
            "role": "development",
        },
    )


def maze_scenario(cell_size_m: float = 0.5, seed: int = 0) -> Scenario:
    """Build an office-like map with doorways and two moving obstacles."""

    rng = np.random.default_rng(seed)
    height, width = 32, 46
    mask = _bounded_empty(height, width)

    # Office partitions. Patrols below cross the route inside the two rooms
    # rather than moving in disconnected areas.
    mask[1:27, 14] = True
    mask[5:9, 14] = False
    mask[19:23, 14] = False
    mask[5:31, 29] = True
    mask[10:14, 29] = False
    mask[24:28, 29] = False
    mask[16, 1:15] = True
    mask[16, 8:12] = False
    mask[20, 29:45] = True
    mask[20, 36:40] = False

    start = _cell_xy(3, 27, cell_size_m)
    goal = _cell_xy(42, 3, cell_size_m)
    speed_1 = float(rng.uniform(0.65, 1.15))
    speed_2 = float(rng.uniform(0.7, 1.2))
    obstacles = [
        ObstacleSpec(
            initial_position=_cell_xy(8, 22, cell_size_m),
            radius_m=0.22,
            waypoints=(
                _cell_xy(8, 29, cell_size_m),
                _cell_xy(8, 22, cell_size_m),
            ),
            speed_mps=speed_1,
            name="maze_first_room_crossing",
        ),
        ObstacleSpec(
            initial_position=_cell_xy(23, 9, cell_size_m),
            radius_m=0.22,
            waypoints=(
                _cell_xy(23, 18, cell_size_m),
                _cell_xy(23, 9, cell_size_m),
            ),
            speed_mps=speed_2,
            name="maze_second_room_crossing",
        ),
    ]
    return Scenario(
        name="maze-office",
        static_mask=mask,
        start=start,
        goal=goal,
        obstacles=obstacles,
        metadata={
            "description": "Office partitions with two route-crossing patrols",
            "cell_size_m": cell_size_m,
            "difficulty": "medium",
            "scenario_version": "v2",
            "role": "development",
        },
    )


def heldout_intersection_cut_in_scenario(
    cell_size_m: float = 0.5, seed: int = 0
) -> Scenario:
    """Build the frozen v2 held-out intersection with a diagonal cut-in.

    Unlike the three v1-derived scenarios, the moving obstacle approaches from
    a side street and diagonally enters the agent's eastbound route.  The seed
    changes only speed and initial approach phase; geometry remains frozen.
    """

    rng = np.random.default_rng(seed)
    height, width = 32, 48
    mask = _bounded_empty(height, width)

    # Building blocks leave a horizontal road and a vertical side street.  The
    # central open box is the intersection where the cut-in crosses the route.
    mask[1:12, 1:19] = True
    mask[20:31, 1:19] = True
    mask[1:12, 29:47] = True
    mask[20:31, 29:47] = True
    start = _cell_xy(2, 15, cell_size_m)
    goal = _cell_xy(45, 15, cell_size_m)

    # Pilot hardening v2: the cut-in reaches the merge around the agent's
    # nominal arrival time instead of clearing the intersection beforehand.
    speed = float(rng.uniform(0.35, 0.65))
    phase_rows = (5, 6, 7, 8)
    approach_row = phase_rows[int(rng.integers(0, len(phase_rows)))]
    approach = _cell_xy(24, approach_row, cell_size_m)
    merge = _cell_xy(25, 15, cell_size_m)
    exit_point = _cell_xy(33, 15, cell_size_m)
    reset = _cell_xy(24, 7, cell_size_m)
    cut_in = ObstacleSpec(
        initial_position=approach,
        radius_m=0.25,
        waypoints=(merge, exit_point, reset),
        speed_mps=speed,
        loop=True,
        name="heldout_diagonal_cut_in",
    )
    return Scenario(
        name="heldout-intersection-cut-in",
        static_mask=mask,
        start=start,
        goal=goal,
        obstacles=[cut_in],
        metadata={
            "description": (
                "Four-way intersection with a side-street obstacle cutting "
                "diagonally into the agent route"
            ),
            "cell_size_m": cell_size_m,
            "difficulty": "held-out",
            "scenario_version": "v2",
            "role": "held-out",
        },
    )


SCENARIO_BUILDERS: Dict[str, Callable[[float, int], Scenario]] = {
    "open-crossing": open_scenario,
    "maze-office": maze_scenario,
    "corridor-hard": corridor_scenario,
    "heldout-intersection-cut-in": heldout_intersection_cut_in_scenario,
}

# V1 scenario names remain accepted for old scripts and manifests, but they
# are deliberately omitted from ``scenario_names()`` and the v2 frozen config.
SCENARIO_ALIASES = {
    "open": "open-crossing",
    "maze": "maze-office",
    "corridor": "corridor-hard",
}


def get_scenario(name: str, cell_size_m: float = 0.5, seed: int = 0) -> Scenario:
    """Return a named scenario, raising a useful error for unknown names."""

    normalized_name = name.lower()
    normalized_name = SCENARIO_ALIASES.get(normalized_name, normalized_name)
    try:
        builder = SCENARIO_BUILDERS[normalized_name]
    except KeyError as exc:
        choices = ", ".join(sorted(SCENARIO_BUILDERS))
        raise ValueError(f"Unknown scenario {name!r}; expected one of: {choices}") from exc
    return builder(cell_size_m, seed)


def scenario_names() -> Sequence[str]:
    """Return the stable list of scenario names used by the protocol."""

    return tuple(SCENARIO_BUILDERS)
