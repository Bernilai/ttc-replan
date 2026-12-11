"""Closed-loop 2-D simulator for TTC-triggered D* Lite replanning.

The simulator depends only on the :class:`Planner` protocol.  The included
``SimpleGreedyReplanner`` is a smoke-test fallback, not an experimental
planner or baseline.  Production sweeps must inject the project's D* Lite
adapter through the same protocol.
"""

from __future__ import annotations

import heapq
import json
import math
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np
import yaml

from .metrics import (
    collision_with_any,
    episode_summary,
    polyline_length,
    reached_goal,
    signed_clearance_to_any,
    success_outcome,
)
from .scenarios import ObstacleSpec, Scenario, get_scenario
from .triggers import (
    ClearanceDeltaTrigger,
    EventTrigger,
    NoReplanTrigger,
    PeriodicTrigger,
    ReplanTrigger,
)
from .observation import DelayedTTC, apply_ttc_noise, noise_generator
from .ttc import compute_ttc

Point = Tuple[float, float]


class SimulationMode(str, Enum):
    """Supported replanning conditions."""

    ET = "ET"
    PER = "PER"
    NO_REPLAN = "NO_REPLAN"
    ET_CLEARANCE = "ET_CLEARANCE"


@dataclass(frozen=True)
class PlanningStats:
    """Planner work reported after a plan or replan call."""

    planning_time_ms: float
    expanded_nodes: int


class Planner(Protocol):
    """Duck-typed adapter contract expected from the D* Lite implementation."""

    last_planning_stats: Any

    def plan(
        self,
        start: Point,
        goal: Point,
        static_mask: np.ndarray,
        dynamic_mask: np.ndarray,
        cell_size_m: float,
        connectivity: int,
    ) -> Sequence[Point]:
        """Create the initial path in world coordinates."""

    def update_and_replan(
        self, start: Point, goal: Point, dynamic_mask: np.ndarray
    ) -> Sequence[Point]:
        """Update changed occupancy and return a path in world coordinates."""


@dataclass(frozen=True)
class SimulatorConfig:
    """Validated scalar settings needed by one episode."""

    cell_size_m: float = 0.5
    connectivity: int = 8
    agent_speed_mps: float = 1.0
    agent_radius_m: float = 0.25
    goal_tolerance_m: float = 0.25
    perception_hz: float = 10.0
    prediction_horizon_s: float = 6.0
    prediction_dt_s: float = 0.1
    t_max_s: float = 60.0
    closing_speed_epsilon_mps: float = 1e-3

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> "SimulatorConfig":
        """Read the nested structure in ``configs/config.yaml``."""

        grid = config.get("grid", {})
        agent = config.get("agent", {})
        simulation = config.get("simulation", {})
        instance = cls(
            cell_size_m=float(grid.get("cell_size_m", 0.5)),
            connectivity=int(config.get("connectivity", grid.get("connectivity", 8))),
            agent_speed_mps=float(agent.get("speed_mps", 1.0)),
            agent_radius_m=float(agent.get("footprint_radius_m", 0.25)),
            goal_tolerance_m=float(agent.get("goal_tolerance_m", 0.25)),
            perception_hz=float(simulation.get("perception_hz", 10.0)),
            prediction_horizon_s=float(
                simulation.get("prediction_horizon_s", 6.0)
            ),
            prediction_dt_s=float(simulation.get("prediction_dt_s", 0.1)),
            t_max_s=float(simulation.get("t_max_s", 60.0)),
            closing_speed_epsilon_mps=float(
                simulation.get("closing_speed_epsilon_mps", 1e-3)
            ),
        )
        instance.validate()
        return instance

    def validate(self) -> None:
        """Raise on settings that would make time or geometry invalid."""

        if self.cell_size_m <= 0 or self.agent_speed_mps <= 0:
            raise ValueError("cell_size_m and agent_speed_mps must be positive")
        if self.agent_radius_m < 0 or self.goal_tolerance_m < 0:
            raise ValueError("radii and tolerances must be non-negative")
        if self.perception_hz <= 0 or self.t_max_s <= 0:
            raise ValueError("perception_hz and t_max_s must be positive")
        if self.connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")


@dataclass(frozen=True)
class TickLog:
    """State and decision recorded at one perception tick."""

    t: float
    pose_agent: Point
    poses_obs: Tuple[Point, ...]
    TTC_min: float
    clearance_min: float
    trigger_flag: bool
    replan_flag: bool


@dataclass(frozen=True)
class ReplanLog:
    """Compute and path-length record for one triggered replan."""

    t: float
    planning_time_ms: float
    expanded_nodes: int
    path_len: float


@dataclass
class EpisodeResult:
    """Full episode logs plus the stable aggregate summary row."""

    success: bool
    collision: bool
    timeout: bool
    elapsed_s: float
    tick_logs: List[TickLog]
    replan_logs: List[ReplanLog]
    initial_plan_stats: PlanningStats
    final_path: List[Point]
    summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable representation of all logs."""

        return {
            "success": self.success,
            "collision": self.collision,
            "timeout": self.timeout,
            "elapsed_s": self.elapsed_s,
            "tick_logs": [asdict(item) for item in self.tick_logs],
            "replan_logs": [asdict(item) for item in self.replan_logs],
            "initial_plan_stats": asdict(self.initial_plan_stats),
            "final_path": self.final_path,
            "summary": self.summary,
        }


class DynamicObstacle:
    """Runtime state for constant-velocity or waypoint obstacle motion."""

    def __init__(self, specification: ObstacleSpec):
        self.specification = specification
        self._position = np.asarray(specification.initial_position, dtype=float)
        self.radius_m = float(specification.radius_m)
        self._waypoint_index = 0

    @property
    def position(self) -> Point:
        """Current world position."""

        return (float(self._position[0]), float(self._position[1]))

    @property
    def velocity(self) -> Point:
        """Current world velocity, including waypoint direction."""

        vector = self._velocity_at(self._position, self._waypoint_index)
        return (float(vector[0]), float(vector[1]))

    def _velocity_at(self, position: np.ndarray, waypoint_index: int) -> np.ndarray:
        """Compute velocity for a supplied waypoint state."""

        waypoints = self.specification.waypoints
        if not waypoints:
            return np.asarray(self.specification.velocity_mps, dtype=float)
        if waypoint_index >= len(waypoints):
            return np.zeros(2, dtype=float)
        target = np.asarray(waypoints[waypoint_index], dtype=float)
        vector = target - position
        distance = float(np.linalg.norm(vector))
        if distance <= 1e-12:
            return np.zeros(2, dtype=float)
        speed = float(self.specification.speed_mps or 0.0)
        return vector / distance * speed

    def _advance(
        self, position: np.ndarray, waypoint_index: int, dt_s: float
    ) -> Tuple[np.ndarray, int]:
        """Advance a copied waypoint state, preserving leftover time."""

        waypoints = self.specification.waypoints
        if not waypoints:
            velocity = np.asarray(self.specification.velocity_mps, dtype=float)
            return position + velocity * dt_s, waypoint_index

        remaining = float(dt_s)
        result = position.copy()
        index = waypoint_index
        while remaining > 1e-12:
            if index >= len(waypoints):
                if self.specification.loop:
                    index = 0
                else:
                    break
            target = np.asarray(waypoints[index], dtype=float)
            vector = target - result
            distance = float(np.linalg.norm(vector))
            speed = float(self.specification.speed_mps or 0.0)
            if distance <= 1e-12:
                index += 1
                continue
            if speed <= 0:
                break
            travel = speed * remaining
            if travel < distance:
                result += vector / distance * travel
                remaining = 0.0
            else:
                result = target
                remaining -= distance / speed
                index += 1
        return result, index

    def step(self, dt_s: float) -> None:
        """Advance the actual obstacle state."""

        self._position, self._waypoint_index = self._advance(
            self._position, self._waypoint_index, dt_s
        )

    def predict_position(self, dt_s: float) -> Point:
        """Predict from current state without mutating it."""

        position, _ = self._advance(
            self._position.copy(), self._waypoint_index, dt_s
        )
        return (float(position[0]), float(position[1]))


class DStarLitePlannerAdapter:
    """Adapt a cell-based D* Lite instance to the simulator's world API.

    The backend is injected rather than imported, so this module remains
    runnable when an external or unfinished D* Lite module is absent.
    """

    def __init__(self, backend: Any):
        self.backend = backend
        self._static_mask: Optional[np.ndarray] = None
        self._cell_size_m = 0.5

    @property
    def last_planning_stats(self) -> Any:
        """Expose backend planning statistics unchanged."""

        return self.backend.last_planning_stats

    def _world_to_cell(self, point: Point) -> Tuple[int, int]:
        """Convert world ``(x, y)`` to backend cell ``(x, y)``."""

        return (
            int(math.floor(point[0] / self._cell_size_m)),
            int(math.floor(point[1] / self._cell_size_m)),
        )

    def _cell_to_world(self, cell: Tuple[int, int]) -> Point:
        """Convert backend cell ``(x, y)`` to its world centre."""

        return (
            (cell[0] + 0.5) * self._cell_size_m,
            (cell[1] + 0.5) * self._cell_size_m,
        )

    def _occupancy(
        self, dynamic_mask: np.ndarray, start: Point, goal: Point
    ) -> np.ndarray:
        """Combine static/dynamic masks while keeping endpoints traversable."""

        if self._static_mask is None:
            raise RuntimeError("plan() must be called before update_and_replan()")
        occupied = self._static_mask | np.asarray(dynamic_mask, dtype=bool)
        occupied = occupied.copy()
        start_x, start_y = self._world_to_cell(start)
        goal_x, goal_y = self._world_to_cell(goal)
        occupied[start_y, start_x] = False
        occupied[goal_y, goal_x] = False
        return occupied

    def _world_path(
        self, cells: Sequence[Tuple[int, int]], start: Point, goal: Point
    ) -> List[Point]:
        """Convert a backend path and preserve exact episode endpoints."""

        if not cells:
            return [start]
        path = [self._cell_to_world(cell) for cell in cells]
        path[0] = start
        path[-1] = goal
        return path

    def plan(
        self,
        start: Point,
        goal: Point,
        static_mask: np.ndarray,
        dynamic_mask: np.ndarray,
        cell_size_m: float,
        connectivity: int,
    ) -> Sequence[Point]:
        """Set initial occupancy and delegate the first D* Lite plan."""

        self._static_mask = np.asarray(static_mask, dtype=bool).copy()
        self._cell_size_m = float(cell_size_m)
        if getattr(self.backend, "connectivity", connectivity) != connectivity:
            raise ValueError("D* Lite backend connectivity differs from config")
        occupied = self._occupancy(dynamic_mask, start, goal)
        self.backend.set_obstacles_from_mask(occupied)
        cells = self.backend.plan(
            self._world_to_cell(start), self._world_to_cell(goal)
        )
        return self._world_path(cells, start, goal)

    def update_and_replan(
        self, start: Point, goal: Point, dynamic_mask: np.ndarray
    ) -> Sequence[Point]:
        """Push changed occupancy and request incremental D* Lite repair."""

        occupied = self._occupancy(dynamic_mask, start, goal)
        self.backend.set_obstacles_from_mask(occupied)
        cells = self.backend.update_and_replan(
            self._world_to_cell(start), self._world_to_cell(goal)
        )
        return self._world_path(cells, start, goal)


class SimpleGreedyReplanner:
    """Smoke-test-only grid replanner used when D* Lite is unavailable.

    This fallback performs a basic uniform-cost grid search at every call.  It
    is deliberately not an experimental comparator and must not be used to
    claim planner-performance results.
    """

    def __init__(self) -> None:
        self.last_planning_stats = PlanningStats(0.0, 0)
        self._static_mask: Optional[np.ndarray] = None
        self._dynamic_mask: Optional[np.ndarray] = None
        self._cell_size_m = 0.5
        self._connectivity = 8

    def _world_to_cell(self, point: Point) -> Tuple[int, int]:
        col = int(math.floor(point[0] / self._cell_size_m))
        row = int(math.floor(point[1] / self._cell_size_m))
        return row, col

    def _cell_to_world(self, cell: Tuple[int, int]) -> Point:
        row, col = cell
        return (
            (col + 0.5) * self._cell_size_m,
            (row + 0.5) * self._cell_size_m,
        )

    def plan(
        self,
        start: Point,
        goal: Point,
        static_mask: np.ndarray,
        dynamic_mask: np.ndarray,
        cell_size_m: float,
        connectivity: int,
    ) -> Sequence[Point]:
        """Cache map settings and compute an initial smoke-test path."""

        self._static_mask = np.asarray(static_mask, dtype=bool).copy()
        self._cell_size_m = float(cell_size_m)
        self._connectivity = int(connectivity)
        return self.update_and_replan(start, goal, dynamic_mask)

    def update_and_replan(
        self, start: Point, goal: Point, dynamic_mask: np.ndarray
    ) -> Sequence[Point]:
        """Recompute a path with a small uniform-cost search."""

        if self._static_mask is None:
            raise RuntimeError("plan() must be called before update_and_replan()")
        started = time.perf_counter()
        self._dynamic_mask = np.asarray(dynamic_mask, dtype=bool).copy()
        occupied = self._static_mask | self._dynamic_mask
        start_cell = self._world_to_cell(start)
        goal_cell = self._world_to_cell(goal)
        occupied[start_cell] = False
        occupied[goal_cell] = False
        path_cells, expanded = self._uniform_cost_path(
            occupied, start_cell, goal_cell
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.last_planning_stats = PlanningStats(elapsed_ms, expanded)
        if not path_cells:
            return [start]
        points = [self._cell_to_world(cell) for cell in path_cells]
        points[0] = start
        points[-1] = goal
        return points

    def _uniform_cost_path(
        self,
        occupied: np.ndarray,
        start: Tuple[int, int],
        goal: Tuple[int, int],
    ) -> Tuple[List[Tuple[int, int]], int]:
        """Find a shortest grid path without a heuristic."""

        height, width = occupied.shape
        cardinal = ((-1, 0), (1, 0), (0, -1), (0, 1))
        diagonal = ((-1, -1), (-1, 1), (1, -1), (1, 1))
        offsets = cardinal + diagonal if self._connectivity == 8 else cardinal
        queue: List[Tuple[float, Tuple[int, int]]] = [(0.0, start)]
        costs: Dict[Tuple[int, int], float] = {start: 0.0}
        parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
        expanded = 0
        while queue:
            cost, cell = heapq.heappop(queue)
            if cost != costs.get(cell):
                continue
            expanded += 1
            if cell == goal:
                break
            row, col = cell
            for d_row, d_col in offsets:
                neighbor = row + d_row, col + d_col
                n_row, n_col = neighbor
                if not (0 <= n_row < height and 0 <= n_col < width):
                    continue
                if occupied[neighbor]:
                    continue
                if d_row and d_col:
                    # Do not cut through the corner of two occupied cells.
                    if occupied[row + d_row, col] or occupied[row, col + d_col]:
                        continue
                    step_cost = math.sqrt(2.0)
                else:
                    step_cost = 1.0
                candidate = cost + step_cost
                if candidate < costs.get(neighbor, math.inf):
                    costs[neighbor] = candidate
                    parent[neighbor] = cell
                    heapq.heappush(queue, (candidate, neighbor))
        if goal not in costs:
            return [], expanded
        path = [goal]
        while path[-1] != start:
            path.append(parent[path[-1]])
        path.reverse()
        return path, expanded


def _planning_stats(planner: Planner, measured_ms: float) -> PlanningStats:
    """Normalise dict/object planner stats and retain measured-time fallback."""

    stats = getattr(planner, "last_planning_stats", None)
    if isinstance(stats, Mapping):
        return PlanningStats(
            float(stats.get("planning_time_ms", measured_ms)),
            int(stats.get("expanded_nodes", 0)),
        )
    if stats is not None:
        return PlanningStats(
            float(getattr(stats, "planning_time_ms", measured_ms)),
            int(getattr(stats, "expanded_nodes", 0)),
        )
    return PlanningStats(float(measured_ms), 0)


def _dynamic_mask(
    shape: Tuple[int, int],
    obstacles: Sequence[DynamicObstacle],
    cell_size_m: float,
    inflation_radius_m: float,
) -> np.ndarray:
    """Rasterise current obstacle footprints, inflated for the agent."""

    mask = np.zeros(shape, dtype=bool)
    height, width = shape
    for obstacle in obstacles:
        radius = obstacle.radius_m + inflation_radius_m
        x, y = obstacle.position
        min_col = max(0, int(math.floor((x - radius) / cell_size_m)))
        max_col = min(width - 1, int(math.floor((x + radius) / cell_size_m)))
        min_row = max(0, int(math.floor((y - radius) / cell_size_m)))
        max_row = min(height - 1, int(math.floor((y + radius) / cell_size_m)))
        for row in range(min_row, max_row + 1):
            for col in range(min_col, max_col + 1):
                centre = ((col + 0.5) * cell_size_m, (row + 0.5) * cell_size_m)
                if math.hypot(centre[0] - x, centre[1] - y) <= radius:
                    mask[row, col] = True
    return mask


def _normalise_route(path: Sequence[Point], current: Point) -> List[Point]:
    """Ensure a route begins exactly at the current agent position."""

    route = [(float(point[0]), float(point[1])) for point in path]
    if not route:
        return [current]
    nearest = min(
        range(len(route)),
        key=lambda index: math.hypot(
            route[index][0] - current[0], route[index][1] - current[1]
        ),
    )
    remainder = route[nearest:]
    if math.hypot(remainder[0][0] - current[0], remainder[0][1] - current[1]) > 1e-9:
        remainder.insert(0, current)
    else:
        remainder[0] = current
    return remainder


def _advance_agent(route: Sequence[Point], travel_m: float) -> Tuple[Point, List[Point]]:
    """Move along a polyline by a fixed distance and return remaining route."""

    remaining = list(route)
    if not remaining:
        raise ValueError("Agent route must contain at least one point")
    current = np.asarray(remaining[0], dtype=float)
    distance_left = float(travel_m)
    index = 1
    while index < len(remaining) and distance_left > 1e-12:
        target = np.asarray(remaining[index], dtype=float)
        vector = target - current
        distance = float(np.linalg.norm(vector))
        if distance <= 1e-12:
            current = target
            index += 1
            continue
        if distance_left < distance:
            current += vector / distance * distance_left
            distance_left = 0.0
        else:
            current = target
            distance_left -= distance
            index += 1
    point = (float(current[0]), float(current[1]))
    return point, [point] + remaining[index:]


def _make_trigger(
    mode: SimulationMode,
    tau_s: Optional[float],
    period_s: Optional[float],
    delta_clearance_m: Optional[float] = None,
    c_min_m: Optional[float] = None,
) -> ReplanTrigger:
    """Construct the trigger corresponding to an episode mode.

    TTC ``ET`` and ``PER`` ignore the clearance arguments. ``ET_CLEARANCE``
    ignores ``tau_s`` and ``period_s``.
    """

    if mode is SimulationMode.ET:
        if tau_s is None:
            raise ValueError("ET mode requires tau_s")
        return EventTrigger(float(tau_s))
    if mode is SimulationMode.PER:
        if period_s is None:
            raise ValueError("PER mode requires a calibrated period_s")
        return PeriodicTrigger(float(period_s))
    if mode is SimulationMode.NO_REPLAN:
        return NoReplanTrigger()
    if mode is SimulationMode.ET_CLEARANCE:
        if delta_clearance_m is None or c_min_m is None:
            raise ValueError("ET_CLEARANCE requires delta_clearance_m and c_min_m")
        return ClearanceDeltaTrigger(
            delta_clearance_m=float(delta_clearance_m),
            c_min_m=float(c_min_m),
        )
    raise ValueError(f"Unsupported simulation mode: {mode!r}")


def run_episode(
    scenario: Scenario,
    planner: Planner,
    config: SimulatorConfig,
    mode: SimulationMode | str,
    *,
    seed: int,
    tau_s: Optional[float] = None,
    period_s: Optional[float] = None,
    delta_clearance_m: Optional[float] = None,
    c_min_m: Optional[float] = None,
    ttc_noise_sigma_s: float = 0.0,
    sensing_latency_s: float = 0.0,
) -> EpisodeResult:
    """Run one fixed-rate, closed-loop episode.

    Replanning compute summaries exclude the mandatory initial plan.  Initial
    compute is retained separately in ``EpisodeResult.initial_plan_stats`` so
    PER rate matching uses only decisions made after episode start.
    """

    config.validate()
    mode = SimulationMode(mode)
    noise_sigma = float(ttc_noise_sigma_s)
    latency_s = float(sensing_latency_s)
    if noise_sigma < 0 or latency_s < 0:
        raise ValueError("TTC noise and sensing latency must be non-negative")
    noise_rng = noise_generator(seed) if noise_sigma > 0.0 else None
    delayed_ttc = DelayedTTC(latency_s) if latency_s > 0.0 else None
    n_false_triggers = 0
    n_missed_trigger_ticks = 0
    trigger = _make_trigger(
        mode, tau_s, period_s, delta_clearance_m, c_min_m
    )
    trigger.reset(0.0)
    obstacles = [DynamicObstacle(specification) for specification in scenario.obstacles]
    agent_position = scenario.start
    occupancy = _dynamic_mask(
        scenario.static_mask.shape,
        obstacles,
        config.cell_size_m,
        config.agent_radius_m,
    )

    started = time.perf_counter()
    initial_path = planner.plan(
        agent_position,
        scenario.goal,
        scenario.static_mask.copy(),
        occupancy,
        config.cell_size_m,
        config.connectivity,
    )
    initial_measured_ms = (time.perf_counter() - started) * 1000.0
    initial_stats = _planning_stats(planner, initial_measured_ms)
    route = _normalise_route(initial_path, agent_position)
    final_planned_path = list(route)

    tick_logs: List[TickLog] = []
    replan_logs: List[ReplanLog] = []
    observed_min_ttc = math.inf
    observed_min_ttc_pre_event = math.inf
    observed_min_positive_ttc = math.inf
    finite_ttc_ticks = 0
    first_zero_ttc_s = math.inf
    ttc_zero_seen = False
    observed_min_predicted_path_clearance = math.inf
    observed_min_actual_clearance = signed_clearance_to_any(
        agent_position, config.agent_radius_m, obstacles
    )
    actual_clearance_violation = observed_min_actual_clearance < 0.0
    collision = collision_with_any(
        agent_position, config.agent_radius_m, obstacles
    )
    reached = reached_goal(
        agent_position, scenario.goal, config.goal_tolerance_m
    )
    t_s = 0.0
    dt_s = 1.0 / config.perception_hz

    while not collision and not reached and t_s < config.t_max_s - 1e-12:
        estimate = compute_ttc(
            route,
            agent_position,
            config.agent_speed_mps,
            config.agent_radius_m,
            obstacles,
            config.prediction_horizon_s,
            config.prediction_dt_s,
            config.closing_speed_epsilon_mps,
            path_sample_spacing_m=min(0.1, config.cell_size_m / 4.0),
        )
        observed_min_ttc = min(observed_min_ttc, estimate.min_ttc_s)
        if math.isfinite(estimate.min_ttc_s):
            finite_ttc_ticks += 1
            if estimate.min_ttc_s > 0.0:
                observed_min_positive_ttc = min(
                    observed_min_positive_ttc, estimate.min_ttc_s
                )
                if not ttc_zero_seen:
                    observed_min_ttc_pre_event = min(
                        observed_min_ttc_pre_event, estimate.min_ttc_s
                    )
            elif not ttc_zero_seen:
                first_zero_ttc_s = t_s
                ttc_zero_seen = True
        observed_min_predicted_path_clearance = min(
            observed_min_predicted_path_clearance, estimate.min_clearance_m
        )
        decision_ttc = estimate.min_ttc_s
        if noise_sigma > 0.0:
            decision_ttc = apply_ttc_noise(decision_ttc, noise_sigma, noise_rng)
        if delayed_ttc is not None:
            decision_ttc = delayed_ttc.observe(t_s, decision_ttc)
        requested = trigger.should_trigger(
            t_s, decision_ttc, estimate.min_clearance_m
        )
        if (
            mode is SimulationMode.ET
            and tau_s is not None
            and t_s > 1e-12
            and (noise_sigma > 0.0 or latency_s > 0.0)
        ):
            true_hit = (
                math.isfinite(estimate.min_ttc_s) and estimate.min_ttc_s <= float(tau_s)
            )
            if requested and not true_hit:
                n_false_triggers += 1
            elif true_hit and not requested:
                n_missed_trigger_ticks += 1
        # The initial plan already incorporates the t=0 perception.
        trigger_flag = bool(requested and t_s > 1e-12)
        replan_flag = False

        if trigger_flag:
            occupancy = _dynamic_mask(
                scenario.static_mask.shape,
                obstacles,
                config.cell_size_m,
                config.agent_radius_m,
            )
            started = time.perf_counter()
            candidate = planner.update_and_replan(
                agent_position, scenario.goal, occupancy
            )
            measured_ms = (time.perf_counter() - started) * 1000.0
            stats = _planning_stats(planner, measured_ms)
            candidate_route = _normalise_route(candidate, agent_position)
            if len(candidate_route) > 1 or reached_goal(
                agent_position, scenario.goal, config.goal_tolerance_m
            ):
                route = candidate_route
                final_planned_path = list(candidate_route)
            replan_logs.append(
                ReplanLog(
                    t=t_s,
                    planning_time_ms=stats.planning_time_ms,
                    expanded_nodes=stats.expanded_nodes,
                    path_len=polyline_length(candidate_route),
                )
            )
            replan_flag = True

        tick_logs.append(
            TickLog(
                t=t_s,
                pose_agent=agent_position,
                poses_obs=tuple(obstacle.position for obstacle in obstacles),
                TTC_min=estimate.min_ttc_s,
                clearance_min=estimate.min_clearance_m,
                trigger_flag=trigger_flag,
                replan_flag=replan_flag,
            )
        )

        step_dt = min(dt_s, config.t_max_s - t_s)
        agent_position, route = _advance_agent(
            route, config.agent_speed_mps * step_dt
        )
        for obstacle in obstacles:
            obstacle.step(step_dt)
        t_s = min(config.t_max_s, t_s + step_dt)
        collision = collision_with_any(
            agent_position, config.agent_radius_m, obstacles
        )
        actual_clearance = signed_clearance_to_any(
            agent_position, config.agent_radius_m, obstacles
        )
        observed_min_actual_clearance = min(
            observed_min_actual_clearance, actual_clearance
        )
        actual_clearance_violation = actual_clearance_violation or (
            actual_clearance < 0.0
        )
        reached = reached_goal(
            agent_position, scenario.goal, config.goal_tolerance_m
        )

    success = success_outcome(reached, collision, t_s, config.t_max_s)
    timeout = bool(not success and not collision and t_s >= config.t_max_s - 1e-12)
    planning_times = [item.planning_time_ms for item in replan_logs]
    summary = episode_summary(
        success=success,
        collision=collision,
        timeout=timeout,
        n_replans=len(replan_logs),
        planning_times_ms=planning_times,
        path_length_final=polyline_length(final_planned_path),
        min_clearance=observed_min_predicted_path_clearance,
        min_actual_clearance_m=observed_min_actual_clearance,
        min_ttc=observed_min_ttc,
        min_ttc_pre_event=observed_min_ttc_pre_event,
        min_positive_ttc=observed_min_positive_ttc,
        frac_finite_ttc=(
            finite_ttc_ticks / len(tick_logs) if tick_logs else 0.0
        ),
        time_to_first_zero_ttc_s=first_zero_ttc_s,
        clearance_violation=actual_clearance_violation,
        scenario=scenario.name,
        # PER rows retain the ET threshold whose calibrated rate they match.
        # ET_CLEARANCE is not a TTC threshold, so tau stays empty there.
        tau=tau_s if mode in (SimulationMode.ET, SimulationMode.PER) else None,
        mode=mode.value,
        seed=seed,
    )
    if noise_sigma > 0.0 or latency_s > 0.0:
        summary["ttc_noise_sigma_s"] = noise_sigma
        summary["sensing_latency_s"] = latency_s
        summary["n_false_triggers"] = int(n_false_triggers)
        summary["n_missed_trigger_ticks"] = int(n_missed_trigger_ticks)
    if mode is SimulationMode.ET_CLEARANCE:
        if delta_clearance_m is None or c_min_m is None:
            raise ValueError("ET_CLEARANCE requires delta_clearance_m and c_min_m")
        summary["delta_clearance_m"] = float(delta_clearance_m)
        summary["c_min_m"] = float(c_min_m)
        summary["clearance_signal"] = "predicted_path_clearance_m"
    return EpisodeResult(
        success=success,
        collision=collision,
        timeout=timeout,
        elapsed_s=t_s,
        tick_logs=tick_logs,
        replan_logs=replan_logs,
        initial_plan_stats=initial_stats,
        final_path=final_planned_path,
        summary=summary,
    )


def load_config(path: Path | str) -> Tuple[Dict[str, Any], SimulatorConfig]:
    """Load YAML and return both raw experiment and simulator settings."""

    with Path(path).open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a mapping")
    return raw, SimulatorConfig.from_mapping(raw)


def main() -> None:
    """Run one short ET smoke episode, preferring available D* Lite."""

    root = Path(__file__).resolve().parents[1]
    raw, config = load_config(root / "configs" / "config.yaml")
    seed = int((root / "configs" / "seeds.txt").read_text(encoding="utf-8").split()[0])
    scenario = get_scenario("open", config.cell_size_m, seed)
    from .dstar_lite import DStarLite

    height, width = scenario.static_mask.shape
    planner: Planner = DStarLitePlannerAdapter(
        DStarLite(width, height, config.connectivity)
    )
    result = run_episode(
        scenario,
        planner,
        config,
        SimulationMode.ET,
        seed=seed,
        tau_s=float(raw["tau_levels"][2]),
    )
    print(json.dumps(result.summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
