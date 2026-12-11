"""Qualitative scenario maps (schematic fig. 1 / fig. 8).

Geometry comes from ``scenarios.get_scenario`` (seed=0 schematic),
not episode replay.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Patch

from .protocol import ROOT, load_protocol, new_run_dir
from .scenarios import SCENARIO_BUILDERS, get_scenario


PAPER_SCENARIOS: tuple[str, ...] = (
    "open-crossing",
    "maze-office",
    "corridor-hard",
)

SCENARIO_TITLE_RU: dict[str, str] = {
    "open-crossing": "открытое пространство с локальными пересечениями маршрута",
    "maze-office": "офисные перегородки и пересекающие патрули",
    "corridor-hard": "узкий проход с поперечным патрулём на всю ширину",
    "heldout-intersection-cut-in": "отложенный hold-out: пересечение с врезкой на диагонали",
}

FIG8_STEMS: dict[str, str] = {
    "open-crossing": "fig8a_qualitative_open_crossing_seed0",
    "maze-office": "fig8b_qualitative_maze_office_seed0",
    "corridor-hard": "fig8c_qualitative_corridor_hard_seed0",
}


def _agent_label(index: int, obstacle_name: str) -> str:
    del obstacle_name
    return f"траектория агента {index + 1}"


def plot_scenario(
    name: str,
    *,
    seed: int = 0,
    cell_size_m: float = 0.5,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    scenario = get_scenario(name, cell_size_m=cell_size_m, seed=seed)
    mask = np.asarray(scenario.static_mask, dtype=bool)
    height, width = mask.shape
    if ax is None:
        _, ax = plt.subplots(figsize=(max(6.0, width * 0.18), max(3.5, height * 0.18)))

    ax.imshow(
        mask.astype(float),
        origin="lower",
        cmap="Greys",
        vmin=0.0,
        vmax=1.0,
        extent=(0.0, width * cell_size_m, 0.0, height * cell_size_m),
        interpolation="nearest",
        zorder=1,
    )
    sx, sy = scenario.start
    gx, gy = scenario.goal
    ax.plot([sx, gx], [sy, gy], color="#4a6fa5", linestyle="--", linewidth=1.2, zorder=2, label="ось старт–цель")
    ax.scatter([sx], [sy], s=70, c="#2a9d8f", marker="o", zorder=4, label="Старт")
    ax.scatter([gx], [gy], s=90, c="#e76f51", marker="*", zorder=4, label="Цель")

    for index, obstacle in enumerate(scenario.obstacles):
        waypoints = list(obstacle.waypoints)
        if not waypoints:
            continue
        path = [obstacle.initial_position, *waypoints]
        if obstacle.loop and path[-1] != path[0]:
            path = [*path, path[0]]
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        color = plt.cm.Dark2(index % 8)
        ax.plot(xs, ys, color=color, linewidth=1.8, zorder=3, label=_agent_label(index, obstacle.name))
        ax.scatter([xs[0]], [ys[0]], s=36, color=color, zorder=4)
        ax.add_patch(
            Circle(
                (xs[0], ys[0]),
                radius=float(obstacle.radius_m),
                fill=False,
                edgecolor=color,
                linewidth=1.0,
                linestyle=":",
                zorder=3,
            )
        )

    ax.set_aspect("equal")
    ax.set_xlim(0.0, width * cell_size_m)
    ax.set_ylim(0.0, height * cell_size_m)
    ax.set_xlabel("x (м)")
    ax.set_ylabel("y (м)")
    title_ru = SCENARIO_TITLE_RU.get(name, name)
    ax.set_title(f"{name}\n{title_ru}")
    handles, labels = ax.get_legend_handles_labels()
    static_handle = Patch(facecolor="#4d4d4d", edgecolor="#333333", label="статические препятствия")
    handles = [static_handle, *handles]
    labels = ["статические препятствия", *labels]
    seen: set[str] = set()
    uniq_h: list = []
    uniq_l: list[str] = []
    for handle, label in zip(handles, labels):
        if label in seen:
            continue
        seen.add(label)
        uniq_h.append(handle)
        uniq_l.append(label)
    ax.legend(uniq_h, uniq_l, loc="upper right", fontsize=7, framealpha=0.9)
    ax.grid(False)
    return ax


def render_maps(
    scenarios: Sequence[str] = PAPER_SCENARIOS,
    *,
    out_dir: Path,
    seed: int = 0,
    formats: Iterable[str] = ("png", "pdf"),
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    known = set(SCENARIO_BUILDERS)
    for name in scenarios:
        if name not in known:
            raise ValueError(f"Unknown scenario {name!r}; known: {sorted(known)}")
        fig, ax = plt.subplots(figsize=(8.0, 5.2) if "corridor" not in name else (8.0, 3.6))
        plot_scenario(name, seed=seed, ax=ax)
        ax.add_patch(
            FancyBboxPatch(
                (0.0, 0.0),
                ax.get_xlim()[1],
                ax.get_ylim()[1],
                boxstyle="square,pad=0",
                fill=False,
                edgecolor="#333333",
                linewidth=0.6,
                zorder=5,
            )
        )
        fig.tight_layout()
        stem = out_dir / f"qualitative_{name.replace('-', '_')}_seed{seed}"
        for fmt in formats:
            path = Path(f"{stem}.{fmt}")
            fig.savefig(path, dpi=160, bbox_inches="tight")
            written.append(path)
        plt.close(fig)
    return written


def make_collage(
    scenarios: Sequence[str],
    *,
    out_path: Path,
    seed: int = 0,
) -> Path:
    n = len(scenarios)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.8))
    if n == 1:
        axes = [axes]
    for ax, name in zip(axes, scenarios):
        plot_scenario(name, seed=seed, ax=ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_protocol(protocol_name: str = "qualitative_maps", *, out: Path | None = None) -> Path:
    spec = load_protocol(protocol_name)
    scenarios = [str(s) for s in spec.raw.get("scenarios", PAPER_SCENARIOS)]
    seed = int(spec.raw.get("seed", 0))
    if out is None:
        out_dir = ROOT / "results" / str(spec.raw.get("output_prefix", "figures_qualitative"))
    else:
        out_dir = out
    paths = render_maps(scenarios, out_dir=out_dir, seed=seed)
    collage = out_dir / "fig8_qualitative_scenario_maps.png"
    make_collage(scenarios, out_path=collage, seed=seed)
    readme = out_dir / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# Qualitative scenario maps",
                "",
                "Generated by `python -m ttc_replan.plot_scenarios`.",
                f"Scenarios: {', '.join(scenarios)}; seed={seed}.",
                "",
                *[f"- `{p.name}`" for p in paths if p.suffix == ".png"],
                f"- `{collage.name}`",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default="qualitative_maps")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--scenarios", nargs="+", default=None)
    args = parser.parse_args(argv)
    if args.scenarios or args.seed is not None or args.out is not None:
        scenarios = args.scenarios or list(PAPER_SCENARIOS)
        seed = 0 if args.seed is None else int(args.seed)
        out = args.out or (ROOT / "results" / "figures_qualitative")
        if not out.is_absolute():
            out = ROOT / out
        render_maps(scenarios, out_dir=out, seed=seed)
        make_collage(scenarios, out_path=out / "fig8_qualitative_scenario_maps.png", seed=seed)
        return 0
    run_protocol(args.protocol, out=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
