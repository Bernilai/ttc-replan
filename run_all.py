#!/usr/bin/env python
"""Single entry point: reproduce the article results.

Default (no ``--block``): run the full scored pipeline in order
main_confirmatory → h4_matched → tost → dense C/D → et_ladder →
perception → horizon → clearance → qualitative.

``--recompute`` skips the simulator and rebuilds tables from ``episodes.csv``
only under ``code/results/`` (confirmatory → ``ttc_replan.analysis``;
H4 → ``ttc_replan.tost`` from the H4 aggregate CSV + protocol matched cells;
App. C/D → ``ttc_replan.dense_tau --from-episodes``). Freeze run IDs of
2026-12-13 are the defaults when those directories exist.

Examples::

    python run_all.py
    python run_all.py --smoke --workers 2
    python run_all.py --list
    python run_all.py --block h4_matched --workers 8
    python run_all.py --recompute
    python run_all.py --recompute --results-dir code/results/run_main_confirmatory_20261213_154913
    python run_all.py --recompute --matching-run code/results/h4_matched_20261213T124346Z
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
CODE_ROOT = REPO_ROOT / "code"
LATEST_RUN = CODE_ROOT / "results" / "LATEST_RUN.txt"
RESULTS_ROOT = CODE_ROOT / "results"

# Freeze 2026-12-13 production run IDs (tables 4–10, App. C/D).
FREEZE_CONFIRMATORY_ID = "run_main_confirmatory_20261213_154913"
FREEZE_H4_ID = "h4_matched_20261213T124346Z"
FREEZE_APPENDIX_C_ID = "appendix_c_dense_tau_20261213T131103Z"
FREEZE_APPENDIX_D_ID = "appendix_d_dense_tau_20261213T131123Z"

# Full article order (scored blocks). appendix_a_h4_rematch is optional via --block.
FULL_ORDER: list[str] = [
    "main_confirmatory",
    "h4_matched",
    "tost_h4_equivalence",
    "appendix_c_dense_tau",
    "appendix_d_dense_tau",
    "et_ladder_holes",
    "sensitivity_perception",
    "sensitivity_horizon",
    "ablation_clearance",
    "qualitative_maps",
]

BLOCKS: list[dict[str, object]] = [
    {
        "id": "main_confirmatory",
        "title": "H1–H3 main confirmatory grid (14 cells)",
        "commands": [
            [
                sys.executable,
                "-m",
                "ttc_replan.experiment",
                "--full",
                "--phase",
                "main",
                "--matching-cycle",
                "3",
                "--main-confirmatory",
                "--workers",
                "{workers}",
            ]
        ],
        "notes": (
            "Frozen periods in freeze/main_confirmatory/. "
            "Requires --full --phase main (guard in experiment.py)."
        ),
    },
    {
        "id": "h4_matched",
        "title": "H4 matched cells (shared-exposure, 11 matched_claim)",
        "commands": [
            [
                sys.executable,
                "-m",
                "ttc_replan.matching_protocol",
                "--protocol",
                "h4_matched",
                "--workers",
                "{workers}",
            ]
        ],
        "notes": "YAML: configs/protocols/h4_matched.yaml. Sets LATEST_RUN for TOST.",
    },
    {
        "id": "tost_h4_equivalence",
        "title": "TOST equivalence diagnostic on H4 matched cells",
        "commands": [
            [
                sys.executable,
                "-m",
                "ttc_replan.tost",
                "--protocol",
                "tost_h4_equivalence",
                "--matching-run",
                "{matching_run}",
            ]
        ],
        "notes": "Uses --matching-run or auto path from prior h4_matched in this pipeline.",
    },
    {
        "id": "appendix_c_dense_tau",
        "title": "Appendix C — exploratory dense-τ",
        "commands": [
            [
                sys.executable,
                "-m",
                "ttc_replan.dense_tau",
                "--protocol",
                "appendix_c_dense_tau",
                "--workers",
                "{workers}",
            ]
        ],
        "notes": "900 ET episodes on seeds_h4_main; Rule A/B knee scoring.",
    },
    {
        "id": "appendix_d_dense_tau",
        "title": "Appendix D — H1′ confirmatory dense-τ",
        "commands": [
            [
                sys.executable,
                "-m",
                "ttc_replan.dense_tau",
                "--protocol",
                "appendix_d_dense_tau",
                "--workers",
                "{workers}",
            ]
        ],
        "notes": "900 ET episodes on seeds_main; stratified logit / count models.",
    },
    {
        "id": "et_ladder_holes",
        "title": "ET ladder holes (descriptive cells outside H4)",
        "commands": [
            [
                sys.executable,
                "-m",
                "ttc_replan.dense_tau",
                "--protocol",
                "et_ladder_holes",
                "--workers",
                "{workers}",
            ]
        ],
        "notes": "400 ET episodes; exploratory / not H4.",
    },
    {
        "id": "sensitivity_perception",
        "title": "§4.6 perception-rate sensitivity",
        "commands": [
            [
                sys.executable,
                "-m",
                "ttc_replan.sensitivity",
                "--protocol",
                "sensitivity_perception",
                "--workers",
                "{workers}",
            ]
        ],
        "notes": "ET-only means over τ at 5/10/20 Hz.",
    },
    {
        "id": "sensitivity_horizon",
        "title": "Appendix B — prediction-horizon sensitivity",
        "commands": [
            [
                sys.executable,
                "-m",
                "ttc_replan.sensitivity",
                "--protocol",
                "sensitivity_horizon",
                "--workers",
                "{workers}",
            ]
        ],
        "notes": "ET only, H∈{3,6,9}, seeds_h4_main.",
    },
    {
        "id": "ablation_clearance",
        "title": "§4.7 Δclearance ablation",
        "commands": [
            [
                sys.executable,
                "-m",
                "ttc_replan.sensitivity",
                "--protocol",
                "ablation_clearance",
                "--workers",
                "{workers}",
            ]
        ],
        "notes": "50-seed prefix of seeds_main; no PER match.",
    },
    {
        "id": "qualitative_maps",
        "title": "Figure 1 qualitative scenario maps",
        "commands": [
            [sys.executable, "-m", "ttc_replan.plot_scenarios", "--protocol", "qualitative_maps"]
        ],
        "notes": "PNG+PDF + 1×3 collage under results/figures_qualitative/.",
    },
    {
        "id": "appendix_a_h4_rematch",
        "title": "Appendix A — seven-cell H4 rematch (optional)",
        "commands": [
            [
                sys.executable,
                "-m",
                "ttc_replan.matching_protocol",
                "--protocol",
                "appendix_a_h4_rematch",
                "--workers",
                "{workers}",
            ]
        ],
        "notes": "Not in default full pipeline; run with --block appendix_a_h4_rematch.",
    },
]


def _fmt(cmd: list[str], workers: int, matching_run: str) -> list[str]:
    return [
        part.format(workers=str(workers), matching_run=matching_run) for part in cmd
    ]


def _read_latest_run() -> str:
    if not LATEST_RUN.is_file():
        return ""
    text = LATEST_RUN.read_text(encoding="utf-8").strip()
    return text


def _apply_smoke(rendered: list[str], workers: int) -> list[str]:
    if "-m" not in rendered:
        return rendered
    module = rendered[rendered.index("-m") + 1]
    if module == "ttc_replan.experiment":
        return [
            sys.executable,
            "-m",
            "ttc_replan.experiment",
            "--quick",
            "--phase",
            "all",
            "--force-main",
            "--workers",
            str(workers),
        ]
    if module.startswith("ttc_replan.") and module not in {
        "ttc_replan.tost",
        "ttc_replan.plot_scenarios",
    }:
        return [*rendered, "--smoke"]
    return rendered


def list_blocks() -> None:
    print("Article reproduce blocks (default order marked *)\n")
    full_set = set(FULL_ORDER)
    by_id = {b["id"]: b for b in BLOCKS}
    for i, block_id in enumerate(FULL_ORDER, start=1):
        block = by_id[block_id]
        print(f"* {i}. {block['id']}")
        print(f"    {block['title']}")
        print(f"    note: {block['notes']}")
        print()
    extras = [b for b in BLOCKS if b["id"] not in full_set]
    if extras:
        print("Optional (not in default full pipeline):\n")
        for block in extras:
            print(f"  {block['id']}")
            print(f"    {block['title']}")
            print(f"    note: {block['notes']}")
            print()


def run_one(
    block_id: str,
    *,
    workers: int,
    matching_run: str,
    smoke: bool,
) -> tuple[int, str]:
    """Run a single block. Returns (exit_code, updated_matching_run)."""
    found = next((b for b in BLOCKS if b["id"] == block_id), None)
    if found is None:
        print(f"Unknown block: {block_id}", file=sys.stderr)
        return 2, matching_run

    for cmd in found["commands"]:  # type: ignore[union-attr]
        rendered = _fmt(cmd, workers, matching_run or "<h4_run_dir>")
        if smoke:
            rendered = _apply_smoke(rendered, workers)
        if block_id == "tost_h4_equivalence" and (
            not matching_run or matching_run == "<h4_run_dir>"
        ):
            auto = _read_latest_run()
            if not auto:
                print(
                    "tost_h4_equivalence needs a matching-run path "
                    "(run h4_matched first, or pass --matching-run)",
                    file=sys.stderr,
                )
                return 2, matching_run
            rendered = _fmt(cmd, workers, auto)
            matching_run = auto
            print(f"# auto --matching-run {matching_run}", flush=True)

        print("+", " ".join(rendered), flush=True)
        completed = subprocess.run(rendered, cwd=CODE_ROOT)
        if completed.returncode != 0:
            return int(completed.returncode), matching_run

    if block_id == "h4_matched":
        auto = _read_latest_run()
        if auto:
            matching_run = auto
            print(f"# captured matching-run {matching_run}", flush=True)

    return 0, matching_run


def resolve_user_path(raw: str) -> Path:
    """Resolve a CLI path against cwd, repo root, ``code/``, or ``code/results/``."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("empty path")
    path = Path(text)
    candidates: list[Path] = [path]
    if not path.is_absolute():
        candidates.extend(
            [
                Path.cwd() / path,
                REPO_ROOT / path,
                CODE_ROOT / path,
                RESULTS_ROOT / path,
            ]
        )
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists():
            return candidate.resolve()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def _newest_run(prefix: str) -> Path | None:
    if not RESULTS_ROOT.is_dir():
        return None
    matches = [
        path
        for path in RESULTS_ROOT.iterdir()
        if path.is_dir() and path.name.startswith(prefix)
    ]
    if not matches:
        return None
    return max(matches, key=lambda path: path.name)


def default_confirmatory_dir() -> Path | None:
    freeze = RESULTS_ROOT / FREEZE_CONFIRMATORY_ID
    if freeze.is_dir() and (freeze / "episodes.csv").is_file():
        return freeze
    return _newest_run("run_main_confirmatory_")


def default_matching_dir() -> Path | None:
    freeze = RESULTS_ROOT / FREEZE_H4_ID
    if freeze.is_dir() and (freeze / "episodes.csv").is_file():
        return freeze
    latest = _read_latest_run()
    if latest:
        latest_path = Path(latest)
        if (
            latest_path.is_dir()
            and latest_path.name.startswith("h4_matched_")
            and (latest_path / "episodes.csv").is_file()
        ):
            return latest_path
    newest = _newest_run("h4_matched_")
    if newest is not None and (newest / "episodes.csv").is_file():
        return newest
    return newest


def default_appendix_dir(run_id: str, prefix: str) -> Path | None:
    freeze = RESULTS_ROOT / run_id
    if freeze.is_dir() and (freeze / "episodes.csv").is_file():
        return freeze
    return _newest_run(prefix)


def _run_module(rendered: list[str]) -> int:
    print("+", " ".join(rendered), flush=True)
    completed = subprocess.run(rendered, cwd=CODE_ROOT)
    return int(completed.returncode)


def run_recompute(
    *,
    episodes: str,
    results_dir: str,
    matching_run: str,
    out: str,
    appendix: bool,
) -> int:
    """Rebuild article tables from saved CSVs. Does not call the simulator."""
    user_set_analysis = bool(episodes or results_dir)
    user_set_tost = bool(matching_run)
    run_all_defaults = not user_set_analysis and not user_set_tost

    confirmatory_dir: Path | None = None
    episode_path: Path | None = None
    if episodes:
        episode_path = resolve_user_path(episodes)
        if not episode_path.is_file():
            print(f"episodes file not found: {episode_path}", file=sys.stderr)
            return 2
        confirmatory_dir = episode_path.parent
    elif results_dir:
        confirmatory_dir = resolve_user_path(results_dir)
        episode_path = confirmatory_dir / "episodes.csv"
        if not episode_path.is_file():
            print(f"episodes.csv not found under {confirmatory_dir}", file=sys.stderr)
            return 2
    elif run_all_defaults:
        confirmatory_dir = default_confirmatory_dir()
        if confirmatory_dir is not None:
            episode_path = confirmatory_dir / "episodes.csv"

    matching_path: Path | None = None
    if matching_run:
        matching_path = resolve_user_path(matching_run)
        if not matching_path.is_dir():
            print(f"matching-run directory not found: {matching_path}", file=sys.stderr)
            return 2
    elif run_all_defaults:
        matching_path = default_matching_dir()

    out_dir: Path | None = None
    if out:
        out_dir = Path(out)
        if not out_dir.is_absolute():
            out_dir = (REPO_ROOT / out_dir).resolve()

    ran_any = False

    if episode_path is not None:
        analysis_out = out_dir or confirmatory_dir or episode_path.parent
        analysis_out.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "ttc_replan.analysis",
            "--episodes",
            str(episode_path),
            "--out",
            str(analysis_out),
        ]
        if confirmatory_dir is not None:
            cmd.extend(["--results-dir", str(confirmatory_dir)])
        print("# confirmatory → ttc_replan.analysis (no simulator)", flush=True)
        code = _run_module(cmd)
        if code != 0:
            return code
        ran_any = True
    elif user_set_analysis:
        return 2

    if matching_path is not None:
        # Write TOST tables into the H4 matching-run dir (same as episodes source).
        print("# H4 → ttc_replan.tost (no simulator, in-place)", flush=True)
        code = _run_module(
            [
                sys.executable,
                "-m",
                "ttc_replan.tost",
                "--protocol",
                "tost_h4_equivalence",
                "--matching-run",
                str(matching_path),
                "--out",
                str(matching_path),
            ]
        )
        if code != 0:
            return code
        ran_any = True

    # App. C/D: always try on full-default --recompute; also with --appendix.
    if run_all_defaults or appendix:
        for label, run_id, prefix in (
            ("appendix C", FREEZE_APPENDIX_C_ID, "appendix_c_dense_tau_"),
            ("appendix D", FREEZE_APPENDIX_D_ID, "appendix_d_dense_tau_"),
        ):
            dense_dir = default_appendix_dir(run_id, prefix)
            if dense_dir is None:
                print(f"# skip {label}: no episodes under code/results/{prefix}*", flush=True)
                continue
            print(f"# {label} → ttc_replan.dense_tau --from-episodes (no simulator)", flush=True)
            code = _run_module(
                [
                    sys.executable,
                    "-m",
                    "ttc_replan.dense_tau",
                    "--from-episodes",
                    str(dense_dir),
                ]
            )
            if code != 0:
                return code
            ran_any = True

    if not ran_any:
        print(
            "No episode CSVs found. Unzip ttc-replan-recompute-bundle.zip at the "
            "repo root (episodes.csv only under code/results/<run_id>/), or pass "
            f"--episodes / --results-dir / --matching-run. Freeze IDs: "
            f"{FREEZE_CONFIRMATORY_ID}, {FREEZE_H4_ID}.",
            file=sys.stderr,
        )
        return 2
    return 0


def run_pipeline(*, workers: int, matching_run: str, smoke: bool, order: list[str]) -> int:
    current = matching_run
    for block_id in order:
        code, current = run_one(
            block_id, workers=workers, matching_run=current, smoke=smoke
        )
        if code != 0:
            return code
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce article results (single entry point)."
    )
    parser.add_argument("--list", action="store_true", help="List blocks and exit")
    parser.add_argument(
        "--block",
        default=None,
        help="Run one block id (default: full pipeline)",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--matching-run",
        default="",
        help="Path to h4_matched run dir (TOST; auto-filled in full pipeline / --recompute)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Short check: --smoke / --quick where supported",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help=(
            "Rebuild tables from saved episodes.csv only (no simulator, no "
            "admission/manifests required). Confirmatory → ttc_replan.analysis; "
            "H4 → ttc_replan.tost (matched cells from protocol YAML); "
            "App. C/D → ttc_replan.dense_tau --from-episodes when those CSVs "
            "exist. Defaults: freeze 2026-12-13 run IDs under code/results/."
        ),
    )
    parser.add_argument(
        "--episodes",
        default="",
        help="With --recompute: confirmatory episodes.csv (overrides --results-dir)",
    )
    parser.add_argument(
        "--results-dir",
        default="",
        help="With --recompute: confirmatory run directory containing episodes.csv",
    )
    parser.add_argument(
        "--out",
        default="",
        help="With --recompute: analysis output directory (default: the confirmatory run dir)",
    )
    parser.add_argument(
        "--appendix",
        action="store_true",
        help=(
            "With --recompute: also rewrite App. C/D when using explicit "
            "--episodes/--results-dir/--matching-run (full-default --recompute "
            "already includes App. C/D if their episodes.csv exist)"
        ),
    )
    args = parser.parse_args(argv)

    if args.list:
        list_blocks()
        return 0

    if args.recompute:
        return run_recompute(
            episodes=str(args.episodes or ""),
            results_dir=str(args.results_dir or ""),
            matching_run=str(args.matching_run or ""),
            out=str(args.out or ""),
            appendix=bool(args.appendix),
        )

    workers = max(1, int(args.workers))
    matching_run = str(args.matching_run or "")

    if args.block:
        code, _ = run_one(
            args.block,
            workers=workers,
            matching_run=matching_run,
            smoke=bool(args.smoke),
        )
        return code

    return run_pipeline(
        workers=workers,
        matching_run=matching_run,
        smoke=bool(args.smoke),
        order=list(FULL_ORDER),
    )


if __name__ == "__main__":
    raise SystemExit(main())
