"""Time-to-collision estimates for path-triggered replanning.

The implementation follows the experiment's operational definition:

``TTC_i = d_conflict_i / max(epsilon, v_closing_i)``.

``d_conflict`` is measured along the agent's remaining path to the first
intersection between the path tube and obstacle occupancy predicted over
``H``.  Infinite TTC means that no such intersection was found.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, inf, isfinite
from typing import Any, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]


class PredictableObstacle(Protocol):
    """Minimal obstacle view required by the TTC estimator."""

    position: Point
    velocity: Point
    radius_m: float

    def predict_position(self, dt_s: float) -> Point:
        """Return the obstacle position ``dt_s`` into the future."""


@dataclass(frozen=True)
class ObstacleTTC:
    """TTC details for one obstacle."""

    obstacle_index: int
    ttc_s: float
    conflict_distance_m: float
    closing_speed_mps: float
    clearance_m: float


@dataclass(frozen=True)
class TTCEstimate:
    """Aggregate and per-obstacle TTC/clearance estimates."""

    min_ttc_s: float
    min_clearance_m: float
    obstacles: Tuple[ObstacleTTC, ...]


@dataclass(frozen=True)
class TTCDiagnostics:
    """Episode diagnostics derived from one TTC value per perception tick."""

    min_ttc: float
    min_ttc_pre_event: float
    min_positive_ttc: float
    frac_finite_ttc: float
    time_to_first_zero_ttc_s: float


def summarize_ttc_samples(
    ttc_values_s: Sequence[float],
    sample_times_s: Optional[Sequence[float]] = None,
) -> TTCDiagnostics:
    """Summarize TTC samples using the v2 no-event policy.

    Positive infinity denotes that no qualifying event was observed. NaN and
    infinity are non-finite samples for ``frac_finite_ttc``. V1
    ``min_ttc`` is returned only for CSV compatibility and is not an outcome.
    """

    values = [float(value) for value in ttc_values_s]
    if sample_times_s is None:
        times = [float(index) for index in range(len(values))]
    else:
        times = [float(value) for value in sample_times_s]
    if len(values) != len(times):
        raise ValueError("ttc_values_s and sample_times_s must have equal length")
    if any(right < left for left, right in zip(times, times[1:])):
        raise ValueError("sample_times_s must be non-decreasing")
    if any(isfinite(value) and value < 0.0 for value in values):
        raise ValueError("finite TTC samples must be non-negative")

    finite_values = [value for value in values if isfinite(value)]
    positive_values = [value for value in finite_values if value > 0.0]
    first_zero_index = next(
        (index for index, value in enumerate(values) if value == 0.0),
        None,
    )
    pre_event = (
        [
            value
            for value in values[:first_zero_index]
            if isfinite(value) and value > 0.0
        ]
        if first_zero_index is not None
        else positive_values
    )
    return TTCDiagnostics(
        min_ttc=min(finite_values, default=inf),
        min_ttc_pre_event=min(pre_event, default=inf),
        min_positive_ttc=min(positive_values, default=inf),
        frac_finite_ttc=(
            len(finite_values) / len(values) if values else 0.0
        ),
        time_to_first_zero_ttc_s=(
            times[first_zero_index] if first_zero_index is not None else inf
        ),
    )


def _as_point(value: Any) -> np.ndarray:
    """Convert a point-like value to a two-dimensional float array."""

    array = np.asarray(value, dtype=float)
    if array.shape != (2,):
        raise ValueError(f"Expected a 2-D point, got shape {array.shape}")
    return array


def _get(obstacle: Any, name: str, default: Any = None) -> Any:
    """Read an obstacle attribute or mapping key."""

    if isinstance(obstacle, Mapping):
        return obstacle.get(name, default)
    return getattr(obstacle, name, default)


def _predict(obstacle: Any, dt_s: float) -> np.ndarray:
    """Predict an obstacle position with method or constant velocity."""

    predictor = _get(obstacle, "predict_position")
    if callable(predictor):
        return _as_point(predictor(dt_s))
    position = _as_point(_get(obstacle, "position"))
    velocity = _as_point(_get(obstacle, "velocity", (0.0, 0.0)))
    return position + velocity * dt_s


def _remaining_path(path: Sequence[Point], agent_position: Point) -> List[np.ndarray]:
    """Trim already traversed path vertices and prepend the current position."""

    agent = _as_point(agent_position)
    if not path:
        return [agent]
    points = [_as_point(point) for point in path]
    nearest = int(np.argmin([np.linalg.norm(point - agent) for point in points]))
    remaining = [agent]
    for point in points[nearest + 1 :]:
        if np.linalg.norm(point - remaining[-1]) > 1e-12:
            remaining.append(point)
    if len(remaining) == 1 and np.linalg.norm(points[-1] - agent) > 1e-12:
        remaining.append(points[-1])
    return remaining


def _sample_polyline(
    points: Sequence[np.ndarray], spacing_m: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample a polyline and return points with along-path distances."""

    if spacing_m <= 0:
        raise ValueError("spacing_m must be positive")
    samples: List[np.ndarray] = [np.asarray(points[0], dtype=float)]
    distances: List[float] = [0.0]
    cumulative = 0.0
    for start, end in zip(points[:-1], points[1:]):
        segment = end - start
        length = float(np.linalg.norm(segment))
        if length <= 1e-12:
            continue
        count = max(1, int(np.ceil(length / spacing_m)))
        for index in range(1, count + 1):
            alpha = index / count
            samples.append(start + alpha * segment)
            distances.append(cumulative + alpha * length)
        cumulative += length
    return np.vstack(samples), np.asarray(distances)


def _path_direction(points: Sequence[np.ndarray]) -> np.ndarray:
    """Return a unit vector along the first nonzero remaining segment."""

    for start, end in zip(points[:-1], points[1:]):
        vector = end - start
        norm = float(np.linalg.norm(vector))
        if norm > 1e-12:
            return vector / norm
    return np.zeros(2, dtype=float)


def _minimum_path_clearance(
    path_points: Sequence[np.ndarray],
    obstacle_position: np.ndarray,
    combined_radius_m: float,
) -> float:
    """Compute continuous polyline clearance to a current obstacle position."""

    minimum = inf
    for start, end in zip(path_points[:-1], path_points[1:]):
        segment = end - start
        squared_length = float(np.dot(segment, segment))
        if squared_length <= 1e-18:
            closest = start
        else:
            fraction = float(
                np.clip(
                    np.dot(obstacle_position - start, segment) / squared_length,
                    0.0,
                    1.0,
                )
            )
            closest = start + fraction * segment
        minimum = min(minimum, float(np.linalg.norm(obstacle_position - closest)))
    if not np.isfinite(minimum):
        minimum = float(np.linalg.norm(obstacle_position - path_points[0]))
    return minimum - combined_radius_m


def compute_ttc(
    path: Sequence[Point],
    agent_position: Point,
    agent_speed_mps: float,
    agent_radius_m: float,
    obstacles: Sequence[Any],
    horizon_s: float,
    prediction_dt_s: float = 0.1,
    closing_speed_epsilon_mps: float = 1e-3,
    path_sample_spacing_m: float = 0.1,
) -> TTCEstimate:
    """Estimate minimum TTC and path clearance for perceived obstacles.

    Predicted occupancy is the union of each circular obstacle's predicted
    footprints sampled over the horizon.  The path tube is the sampled
    centreline dilated by the agent radius.
    """

    if horizon_s < 0:
        raise ValueError("horizon_s must be non-negative")
    if prediction_dt_s <= 0:
        raise ValueError("prediction_dt_s must be positive")
    if closing_speed_epsilon_mps <= 0:
        raise ValueError("closing_speed_epsilon_mps must be positive")

    remaining = _remaining_path(path, agent_position)
    samples, along_distances = _sample_polyline(remaining, path_sample_spacing_m)
    direction = _path_direction(remaining)
    agent_velocity = direction * float(agent_speed_mps)
    agent = _as_point(agent_position)
    times = np.arange(0.0, horizon_s + prediction_dt_s * 0.5, prediction_dt_s)
    details: List[ObstacleTTC] = []

    for obstacle_index, obstacle in enumerate(obstacles):
        position = _as_point(_get(obstacle, "position"))
        velocity = _as_point(_get(obstacle, "velocity", (0.0, 0.0)))
        radius = float(_get(obstacle, "radius_m", 0.0))
        combined_radius = float(agent_radius_m) + radius
        clearance = _minimum_path_clearance(remaining, position, combined_radius)

        predicted = np.vstack([_predict(obstacle, float(t)) for t in times])
        # A path sample is conflicting if any predicted occupancy disk reaches it.
        # Half-step inflation prevents two sampled continuous curves from missing
        # a true tangential intersection between adjacent samples.
        pairwise = np.linalg.norm(
            samples[:, None, :] - predicted[None, :, :], axis=2
        )
        predicted_steps = np.linalg.norm(np.diff(predicted, axis=0), axis=1)
        prediction_margin = (
            0.5 * float(np.max(predicted_steps)) if predicted_steps.size else 0.0
        )
        sampling_margin = 0.5 * path_sample_spacing_m + prediction_margin
        conflict_indices = np.flatnonzero(
            np.any(pairwise <= combined_radius + sampling_margin + 1e-9, axis=1)
        )
        conflict_distance = (
            float(along_distances[conflict_indices[0]]) if conflict_indices.size else inf
        )

        relative_position = position - agent
        relative_norm = float(np.linalg.norm(relative_position))
        if relative_norm <= 1e-12:
            closing_speed = max(closing_speed_epsilon_mps, agent_speed_mps)
        else:
            line_of_sight = relative_position / relative_norm
            raw_closing = float(np.dot(agent_velocity - velocity, line_of_sight))
            closing_speed = max(closing_speed_epsilon_mps, raw_closing)
        ttc = (
            conflict_distance / closing_speed
            if np.isfinite(conflict_distance)
            else inf
        )
        details.append(
            ObstacleTTC(
                obstacle_index=obstacle_index,
                ttc_s=float(ttc),
                conflict_distance_m=conflict_distance,
                closing_speed_mps=closing_speed,
                clearance_m=clearance,
            )
        )

    min_ttc = min((item.ttc_s for item in details), default=inf)
    min_clearance = min((item.clearance_m for item in details), default=inf)
    return TTCEstimate(
        min_ttc_s=float(min_ttc),
        min_clearance_m=float(min_clearance),
        obstacles=tuple(details),
    )
