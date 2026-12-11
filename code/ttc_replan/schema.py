"""Versioned episode-log schema for the v2 experiment protocol."""

from __future__ import annotations

EPISODE_SCHEMA_VERSION = "2.0"

# V1 names remain readable, but new writers use the explicit v2 names too.
FIELD_ALIASES_V1 = {
    "min_clearance": "min_predicted_path_clearance_m",
}

PRIMARY_OUTCOMES = (
    "collision",
    "n_replans",
    "sum_planning_time_ms",
)

TTC_DIAGNOSTIC_FIELDS = (
    "min_ttc_pre_event",
    "min_positive_ttc",
    "frac_finite_ttc",
    "time_to_first_zero_ttc_s",
)

CLEARANCE_FIELDS = (
    "min_actual_clearance_m",
    "min_predicted_path_clearance_m",
)

# Missing events use +inf. NaN is reserved for a value that was not logged by
# an older producer, and must not silently be interpreted as "no event".
NO_EVENT_VALUE = float("inf")

