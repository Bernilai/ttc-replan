"""Replanning trigger policies used by the closed-loop simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Optional, Protocol


class ReplanTrigger(Protocol):
    """Common stateful trigger interface."""

    def reset(self, start_time_s: float = 0.0) -> None:
        """Reset trigger state at the beginning of an episode."""

    def should_trigger(
        self, t_s: float, min_ttc_s: float, min_clearance_m: float
    ) -> bool:
        """Return whether a replan is requested at this perception update."""


@dataclass
class EventTrigger:
    """Trigger whenever the minimum predicted TTC is at most ``tau_s``."""

    tau_s: float

    def __post_init__(self) -> None:
        if self.tau_s < 0:
            raise ValueError("tau_s must be non-negative")

    def reset(self, start_time_s: float = 0.0) -> None:
        """Reset state (the event trigger itself is stateless)."""

    def should_trigger(
        self, t_s: float, min_ttc_s: float, min_clearance_m: float
    ) -> bool:
        """Return ``True`` exactly when ``min_ttc_s <= tau_s``."""

        return min_ttc_s <= self.tau_s

    def __call__(
        self, t_s: float, min_ttc_s: float, min_clearance_m: float
    ) -> bool:
        """Delegate callable use to :meth:`should_trigger`."""

        return self.should_trigger(t_s, min_ttc_s, min_clearance_m)


@dataclass
class PeriodicTrigger:
    """Trigger at a fixed period, excluding the episode's initial plan."""

    period_s: float
    _next_fire_s: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        if self.period_s <= 0:
            raise ValueError("period_s must be positive")
        self.reset()

    def reset(self, start_time_s: float = 0.0) -> None:
        """Schedule the first replan one full period after start."""

        self._next_fire_s = float(start_time_s) + self.period_s

    def should_trigger(
        self, t_s: float, min_ttc_s: float, min_clearance_m: float
    ) -> bool:
        """Return ``True`` once for every elapsed periodic deadline."""

        if t_s + 1e-12 < self._next_fire_s:
            return False
        missed = int((t_s - self._next_fire_s) // self.period_s)
        self._next_fire_s += (missed + 1) * self.period_s
        return True

    def __call__(
        self, t_s: float, min_ttc_s: float, min_clearance_m: float
    ) -> bool:
        """Delegate callable use to :meth:`should_trigger`."""

        return self.should_trigger(t_s, min_ttc_s, min_clearance_m)


@dataclass
class NoReplanTrigger:
    """Never trigger after the mandatory initial plan."""

    def reset(self, start_time_s: float = 0.0) -> None:
        """Reset state (there is no state)."""

    def should_trigger(
        self, t_s: float, min_ttc_s: float, min_clearance_m: float
    ) -> bool:
        """Always return ``False``."""

        return False

    def __call__(
        self, t_s: float, min_ttc_s: float, min_clearance_m: float
    ) -> bool:
        """Delegate callable use to :meth:`should_trigger`."""

        return False


@dataclass
class ClearanceDeltaTrigger:
    """Ablation trigger on predicted-path clearance.

    ``min_clearance_m`` is the current predicted-path clearance ``c_now``.
    A perception tick requests a replan when either clause holds:

    - ``c_prev - c_now >= delta_clearance_m`` for two consecutive finite samples;
    - ``c_min_m`` is set and ``c_now`` is finite and ``c_now < c_min_m``.

    ``c_prev`` is the previous perception sample, including a sample that did
    not replan. The floor clause is level-triggered: it stays true on every
    later tick while clearance remains below ``c_min_m``. Non-finite samples
    do not fire either clause. The first sample has no ``c_prev``, so only
    the floor can fire then.
    """

    delta_clearance_m: float
    c_min_m: Optional[float] = None
    _previous_clearance_m: Optional[float] = field(init=False, default=None)

    def __post_init__(self) -> None:
        if (
            not isfinite(self.delta_clearance_m)
            or self.delta_clearance_m < 0
        ):
            raise ValueError("delta_clearance_m must be finite and non-negative")
        if self.c_min_m is not None and not isfinite(self.c_min_m):
            raise ValueError("c_min_m must be finite when set")

    def reset(self, start_time_s: float = 0.0) -> None:
        """Forget the prior clearance observation."""

        self._previous_clearance_m = None

    def should_trigger(
        self, t_s: float, min_ttc_s: float, min_clearance_m: float
    ) -> bool:
        """Apply the drop clause and the optional absolute floor."""

        previous = self._previous_clearance_m
        self._previous_clearance_m = min_clearance_m
        current_finite = isfinite(min_clearance_m)
        below_floor = (
            self.c_min_m is not None
            and current_finite
            and min_clearance_m < self.c_min_m
        )
        drop = (
            previous is not None
            and isfinite(previous)
            and current_finite
            and previous - min_clearance_m >= self.delta_clearance_m
        )
        return below_floor or drop

    def __call__(
        self, t_s: float, min_ttc_s: float, min_clearance_m: float
    ) -> bool:
        """Delegate callable use to :meth:`should_trigger`."""

        return self.should_trigger(t_s, min_ttc_s, min_clearance_m)
