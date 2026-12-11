"""Slim TTC replan-threshold experiment package.

Core closed-loop stack
    experiment, simulator, scenarios, triggers, ttc, dstar_lite,
    observation, metrics, schema, invariants, matching, reproducibility

Article protocols
    matching_protocol (H4), dense_tau (App. C/D + ladder), sensitivity,
    tost, plot_scenarios

Analysis
    analysis, plotting, stats
"""

from __future__ import annotations

__all__: list[str] = [
    "simulator",
    "dstar_lite",
    "ttc",
    "triggers",
    "scenarios",
    "metrics",
    "schema",
    "invariants",
    "experiment",
    "matching",
    "matching_protocol",
    "dense_tau",
    "sensitivity",
    "tost",
    "plot_scenarios",
    "analysis",
    "plotting",
    "stats",
    "protocol",
    "batch",
]

__version__ = "0.2.0"
