"""TOST equivalence helpers for matched ET−PER cells (article diagnostic).

Does not resimulate. Reads paired episode CSVs from an H4 matching run
and applies CI-TOST with locked margins.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .protocol import (
    ROOT,
    ProtocolSpec,
    load_protocol,
    new_run_dir,
    write_json,
)
from .stats import holm_adjust, paired_bootstrap_mean_ci


def _is_true(value: Any) -> bool:
    text = str(value).strip().lower()
    return text in {"1", "true", "yes"}


def load_paired_episodes(
    path: Path,
    *,
    scenario: str | None = None,
    tau: float | None = None,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Return (et_collision, per_collision, et_replans, per_replans) aligned by seed.

    Optional ``scenario`` / ``tau`` filter a run-level aggregated ``episodes.csv``
    down to one matched cell (batch M / main only).
    """

    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    for row in rows:
        if scenario is not None and str(row.get("scenario") or "") != str(scenario):
            continue
        if tau is not None:
            try:
                if abs(float(row.get("tau") or "nan") - float(tau)) > 1e-9:
                    continue
            except (TypeError, ValueError):
                continue
        batch = str(row.get("batch") or "M")
        if batch not in {"M", "main", ""}:
            continue
        mode = str(row.get("mode") or "")
        if mode.upper().startswith("PER"):
            arm = "PER"
        elif mode.upper().startswith("ET"):
            arm = "ET"
        else:
            continue
        seed = int(row["seed"])
        by_seed.setdefault(seed, {})[arm] = row
    et_c: list[float] = []
    per_c: list[float] = []
    et_r: list[float] = []
    per_r: list[float] = []
    for seed in sorted(by_seed):
        pair = by_seed[seed]
        if "ET" not in pair or "PER" not in pair:
            continue
        et_c.append(1.0 if _is_true(pair["ET"].get("collision")) else 0.0)
        per_c.append(1.0 if _is_true(pair["PER"].get("collision")) else 0.0)
        et_r.append(float(pair["ET"]["n_replans"]))
        per_r.append(float(pair["PER"]["n_replans"]))
    if not et_c:
        detail = f"scenario={scenario!r} tau={tau!r} " if scenario is not None or tau is not None else ""
        raise ValueError(f"No paired ET/PER seeds in {path} ({detail}batch M)")
    return et_c, per_c, et_r, per_r


def tost_label(low: float, high: float, delta: float) -> str:
    if low > -delta and high < delta:
        return "equivalent"
    return "not_equivalent"


def score_cell(
    et_c: Sequence[float],
    per_c: Sequence[float],
    et_r: Sequence[float],
    per_r: Sequence[float],
    *,
    delta_c: float,
    delta_r: float,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    d_c = [a - b for a, b in zip(et_c, per_c)]
    d_r = [a - b for a, b in zip(et_r, per_r)]
    c_point, c_low, c_high = paired_bootstrap_mean_ci(
        d_c, n_resamples=bootstrap_samples, seed=bootstrap_seed
    )
    r_point, r_low, r_high = paired_bootstrap_mean_ci(
        d_r, n_resamples=bootstrap_samples, seed=bootstrap_seed
    )
    return {
        "n": len(d_c),
        "collision_diff": c_point,
        "collision_ci_low": c_low,
        "collision_ci_high": c_high,
        "collision_tost": tost_label(c_low, c_high, delta_c),
        "replans_diff": r_point,
        "replans_ci_low": r_low,
        "replans_ci_high": r_high,
        "replans_tost": tost_label(r_low, r_high, delta_r),
    }


def _one_sided_score(point: float, low: float, high: float, delta: float, side: str) -> float:
    if side == "upper":
        gap = delta - high
    else:
        gap = low - (-delta)
    if gap > 0:
        return max(1e-12, math.exp(-20.0 * gap))
    return min(1.0, 0.5 + min(0.5, -gap * 5.0))


def run_tost(
    cells: Sequence[tuple[str, float, Path]],
    *,
    delta_c: float,
    delta_r: float,
    bootstrap_samples: int,
    bootstrap_seed: int,
    out_dir: Path,
) -> dict[str, Any]:
    tables = out_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    rows_out: list[dict[str, Any]] = []
    coll_scores: list[float] = []
    for scenario, tau, path in cells:
        et_c, per_c, et_r, per_r = load_paired_episodes(
            path, scenario=scenario, tau=tau
        )
        scored = score_cell(
            et_c,
            per_c,
            et_r,
            per_r,
            delta_c=delta_c,
            delta_r=delta_r,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
        )
        score = max(
            _one_sided_score(
                scored["collision_diff"],
                scored["collision_ci_low"],
                scored["collision_ci_high"],
                delta_c,
                "upper",
            ),
            _one_sided_score(
                scored["collision_diff"],
                scored["collision_ci_low"],
                scored["collision_ci_high"],
                delta_c,
                "lower",
            ),
        )
        coll_scores.append(score)
        rows_out.append({"scenario": scenario, "tau": tau, "source": str(path), **scored})

    adjusted = list(holm_adjust(coll_scores)) if coll_scores else []
    for row, adj in zip(rows_out, adjusted):
        row["collision_holm_score"] = float(adj)

    # Write CSV
    if rows_out:
        import csv as _csv

        columns = list(rows_out[0].keys())
        with (tables / "tost_t1.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = _csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows_out)

    n_eq = sum(1 for r in rows_out if r["collision_tost"] == "equivalent")
    summary = {
        "n_cells": len(rows_out),
        "collision_equivalent": n_eq,
        "delta_c": delta_c,
        "delta_r": delta_r,
        "ladder_wide_equivalence_authorized": False,
    }
    write_json(out_dir / "summary.json", summary)
    write_json(out_dir / "tost_rows.json", {"rows": rows_out})
    status = [
        "# TOST matched T1",
        "",
        f"Cells: {summary['n_cells']}",
        f"Collision equivalent: **{n_eq}/{summary['n_cells']}**",
        f"Margins: δ_c={delta_c}, δ_r={delta_r}",
        "",
        "Ladder-wide equivalence sentence: **not authorized**.",
        "",
    ]
    (out_dir / "STATUS.md").write_text("\n".join(status), encoding="utf-8")
    return summary


def _cells_from_matched_list(
    run_dir: Path, matched_cells: Sequence[Mapping[str, Any]]
) -> list[tuple[str, float, Path]]:
    """Resolve matched cells from protocol list + episodes.csv (or per-cell CSVs)."""

    agg = run_dir / "episodes.csv"
    found: list[tuple[str, float, Path]] = []
    for cell in matched_cells:
        scenario = str(cell["scenario"])
        tau = float(cell["tau"])
        # Prefer run-level aggregate; else cells/<slug>/episodes(_M).csv only.
        if agg.is_file():
            found.append((scenario, tau, agg))
            continue
        # tau 0.3 → tau03, 1.0 → tau10, 2.5 → tau25, 4.0 → tau40
        tau_tag = f"{tau:.1f}".replace(".", "")
        slug = f"{scenario.replace('-', '_')}_tau{tau_tag}"
        cell_dir = run_dir / "cells" / slug
        path = cell_dir / "episodes_M.csv"
        if not path.is_file():
            path = cell_dir / "episodes.csv"
        if path.is_file():
            found.append((scenario, tau, path))
    return found


def _discover_cells_from_matching_run(
    run_dir: Path,
    *,
    matched_cells: Sequence[Mapping[str, Any]] | None = None,
) -> list[tuple[str, float, Path]]:
    """Find episode sources for TOST without requiring manifests/tables.

    Preference order:
    1. Protocol ``matched_cells`` + run-level ``episodes.csv`` (recompute bundle).
    2. Protocol ``matched_cells`` + ``cells/*/episodes.csv`` only.
    3. Legacy ``run_manifest.json`` ``matched_claim`` + ``m_dir`` CSVs.
    """

    run_dir = Path(run_dir)
    if matched_cells:
        found = _cells_from_matched_list(run_dir, matched_cells)
        if found:
            return found

    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        return []
    manifest = json_load(manifest_path)
    found = []
    for cell in manifest.get("cells", []):
        if not cell.get("matched_claim"):
            continue
        m_dir = cell.get("m_dir")
        if not m_dir:
            continue
        path = ROOT / m_dir / "episodes_M.csv"
        if not path.is_file():
            path = ROOT / m_dir / "episodes.csv"
        if path.is_file():
            found.append((str(cell["scenario"]), float(cell["tau"]), path))
    return found


def json_load(path: Path) -> dict[str, Any]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def run_protocol(
    spec: ProtocolSpec,
    *,
    matching_run: Path | None = None,
    out: Path | None = None,
) -> Path:
    delta_c = float(spec.raw.get("delta_c", 0.08))
    delta_r = float(spec.raw.get("delta_r", 2.0))
    bootstrap_samples = int(spec.raw.get("bootstrap_samples", 10000))
    bootstrap_seed = int(spec.raw.get("bootstrap_seed", 20261209))

    matched_cells = list(spec.raw.get("matched_cells") or [])
    cells: list[tuple[str, float, Path]] = []
    if matching_run is not None:
        cells = _discover_cells_from_matching_run(
            Path(matching_run), matched_cells=matched_cells
        )
    else:
        raise SystemExit(
            "TOST needs --matching-run <h4_matched output dir>"
        )

    if not cells:
        raise SystemExit(
            "No matched cells with episode CSVs found for TOST "
            "(need episodes.csv or cells/*/episodes.csv under --matching-run)"
        )

    if out is not None:
        out_dir = Path(out)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = new_run_dir(str(spec.raw.get("output_prefix", "tost_h4_equivalence")))
    summary = run_tost(
        cells,
        delta_c=delta_c,
        delta_r=delta_r,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        out_dir=out_dir,
    )
    write_json(
        out_dir / "run_manifest.json",
        {
            "protocol": spec.name,
            "phase": spec.phase,
            "summary": summary,
            "n_sources": len(cells),
            "matching_run": str(Path(matching_run).resolve()),
            "out": str(out_dir.resolve()),
        },
    )
    (ROOT / "results" / "LATEST_RUN.txt").write_text(str(out_dir) + "\n", encoding="utf-8")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default="tost_h4_equivalence")
    parser.add_argument("--matching-run", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output directory for tables/summary/manifest "
            "(default: new results/tost_h4_equivalence_<stamp>/). "
            "Pass the matching-run dir to write in-place."
        ),
    )
    args = parser.parse_args(argv)
    run_protocol(
        load_protocol(args.protocol),
        matching_run=args.matching_run,
        out=args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
