"""Episode-level outcome and compute-load metrics."""

from __future__ import annotations

from math import hypot
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from .schema import EPISODE_SCHEMA_VERSION

Point = Tuple[float, float]


def footprint_overlap(
    agent_position: Point,
    agent_radius_m: float,
    obstacle_position: Point,
    obstacle_radius_m: float,
) -> bool:
    """Return whether two closed circular footprints overlap."""

    distance = hypot(
        agent_position[0] - obstacle_position[0],
        agent_position[1] - obstacle_position[1],
    )
    return distance <= agent_radius_m + obstacle_radius_m


def collision_with_any(
    agent_position: Point,
    agent_radius_m: float,
    obstacles: Iterable[Any],
) -> bool:
    """Return whether the agent overlaps any obstacle.

    Obstacles may expose ``position``/``radius_m`` as attributes or mapping
    keys, which keeps this helper independent from simulator classes.
    """

    for obstacle in obstacles:
        if isinstance(obstacle, Mapping):
            position = obstacle["position"]
            radius = float(obstacle["radius_m"])
        else:
            position = obstacle.position
            radius = float(obstacle.radius_m)
        if footprint_overlap(agent_position, agent_radius_m, position, radius):
            return True
    return False


def signed_clearance_to_any(
    agent_position: Point,
    agent_radius_m: float,
    obstacles: Iterable[Any],
) -> float:
    """Return minimum instantaneous footprint clearance to any obstacle."""

    minimum = float("inf")
    for obstacle in obstacles:
        if isinstance(obstacle, Mapping):
            position = obstacle["position"]
            radius = float(obstacle["radius_m"])
        else:
            position = obstacle.position
            radius = float(obstacle.radius_m)
        distance = hypot(
            agent_position[0] - position[0],
            agent_position[1] - position[1],
        )
        minimum = min(minimum, distance - agent_radius_m - radius)
    return minimum


def instantaneous_actual_clearance(
    agent_position: Point,
    agent_radius_m: float,
    obstacles: Iterable[Any],
) -> float:
    """Return actual tick-level footprint clearance.

    Positive values are separated footprints, zero is tangency/overlap under
    the closed-footprint collision definition, and negative values are
    penetration. With no obstacles the clearance is positive infinity.
    """

    return signed_clearance_to_any(agent_position, agent_radius_m, obstacles)


def reached_goal(
    position: Point, goal: Point, goal_tolerance_m: float
) -> bool:
    """Return whether ``position`` lies within goal tolerance."""

    return hypot(position[0] - goal[0], position[1] - goal[1]) <= goal_tolerance_m


def success_outcome(
    reached: bool, collision: bool, elapsed_s: float, t_max_s: float
) -> bool:
    """Apply the protocol success definition."""

    return bool(reached and not collision and elapsed_s <= t_max_s)


def polyline_length(path: Sequence[Point]) -> float:
    """Return Euclidean length of a path in metres."""

    return float(
        sum(
            hypot(end[0] - start[0], end[1] - start[1])
            for start, end in zip(path[:-1], path[1:])
        )
    )


def episode_summary(
    *,
    success: bool,
    collision: bool,
    timeout: bool,
    n_replans: int,
    planning_times_ms: Sequence[float],
    path_length_final: float,
    min_clearance: float,
    min_ttc: float,
    min_ttc_pre_event: float,
    min_positive_ttc: float,
    frac_finite_ttc: float,
    time_to_first_zero_ttc_s: float,
    clearance_violation: bool,
    scenario: str,
    tau: Optional[float],
    mode: str,
    seed: int,
    initial_planning_time_ms: float = 0.0,
    min_actual_clearance_m: float = float("nan"),
    schema_version: str = EPISODE_SCHEMA_VERSION,
) -> Dict[str, Any]:
    """Create a v2 summary while retaining v1-compatible field aliases.

    ``planning_times_ms`` contains post-initial calls only. Consequently,
    ``n_replans`` and both derived planning-time fields never include
    ``initial_planning_time_ms``.
    """

    outcomes = (bool(success), bool(collision), bool(timeout))
    if sum(outcomes) != 1:
        raise ValueError(
            "success, collision, and timeout must be mutually exclusive "
            "and exhaustive"
        )
    if n_replans != len(planning_times_ms):
        raise ValueError("n_replans must equal the number of post-initial calls")
    if initial_planning_time_ms < 0 or any(value < 0 for value in planning_times_ms):
        raise ValueError("planning times must be non-negative")

    total = float(sum(planning_times_ms))
    mean = total / len(planning_times_ms) if planning_times_ms else 0.0
    return {
        "schema_version": str(schema_version),
        "success": bool(success),
        "collision": bool(collision),
        "timeout": bool(timeout),
        "n_replans": int(n_replans),
        "sum_planning_time_ms": total,
        "mean_planning_time_ms": float(mean),
        "initial_planning_time_ms": float(initial_planning_time_ms),
        "path_length_final": float(path_length_final),
        # V1 compatibility: min_clearance was predicted path clearance.
        "min_clearance": float(min_clearance),
        "min_predicted_path_clearance_m": float(min_clearance),
        "min_actual_clearance_m": float(min_actual_clearance_m),
        "min_ttc": float(min_ttc),
        "min_ttc_pre_event": float(min_ttc_pre_event),
        "min_positive_ttc": float(min_positive_ttc),
        "frac_finite_ttc": float(frac_finite_ttc),
        "time_to_first_zero_ttc_s": float(time_to_first_zero_ttc_s),
        "clearance_violation": bool(clearance_violation),
        "scenario": str(scenario),
        "tau": None if tau is None else float(tau),
        "mode": str(mode),
        "seed": int(seed),
    }


def aggregate_episode_summary(result: Any) -> Dict[str, Any]:
    """Extract the required summary dictionary from an EpisodeResult-like object."""

    if hasattr(result, "summary"):
        return dict(result.summary)
    if isinstance(result, Mapping):
        required = {
            "success",
            "collision",
            "timeout",
            "n_replans",
            "sum_planning_time_ms",
            "mean_planning_time_ms",
            "path_length_final",
            "min_clearance",
            "min_ttc",
            "min_ttc_pre_event",
            "min_positive_ttc",
            "frac_finite_ttc",
            "time_to_first_zero_ttc_s",
            "clearance_violation",
            "scenario",
            "tau",
            "mode",
            "seed",
        }
        missing = required.difference(result)
        if missing:
            raise KeyError(f"Missing summary fields: {sorted(missing)}")
        summary = dict(result)
        summary.setdefault("schema_version", "1.x")
        summary.setdefault(
            "min_predicted_path_clearance_m", summary["min_clearance"]
        )
        summary.setdefault("min_actual_clearance_m", float("nan"))
        summary.setdefault("initial_planning_time_ms", 0.0)
        return summary
    raise TypeError("Expected an EpisodeResult-like object or summary mapping")
