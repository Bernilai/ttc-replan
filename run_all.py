#!/usr/bin/env python
"""Single entry point: reproduce the article results.

Default (no ``--block``): run the full scored pipeline in order
main_confirmatory → h4_matched → tost → dense C/D → et_ladder →
perception → horizon → clearance → qualitative.

Examples::

    python run_all.py
    python run_all.py --smoke --workers 2
    python run_all.py --list
    python run_all.py --block h4_matched --workers 8
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
CODE_ROOT = REPO_ROOT / "code"
LATEST_RUN = CODE_ROOT / "results" / "LATEST_RUN.txt"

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
            "Frozen periods in configs/frozen/main_confirmatory/. "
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
        help="Path to h4_matched run dir (for tost; auto-filled in full pipeline)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Short check: --smoke / --quick where supported",
    )
    args = parser.parse_args(argv)

    if args.list:
        list_blocks()
        return 0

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
