"""Config-driven experiment protocols for the PHASE_MAX article stack.

Protocols live under ``configs/protocols/*.yaml``. Each file declares a
named layer (H1–H3 main confirmatory, H4 matched, dense-τ, sensitivity, …).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROTOCOLS_DIR = ROOT / "configs" / "protocols"


@dataclass(frozen=True)
class ProtocolSpec:
    """Loaded protocol document plus resolved filesystem paths."""

    name: str
    raw: dict[str, Any]
    path: Path

    @property
    def label(self) -> str:
        return str(self.raw.get("label", self.name))

    @property
    def phase(self) -> str:
        return str(self.raw.get("phase", self.name))

    def resolve(self, relative: str | Path) -> Path:
        path = Path(relative)
        return path if path.is_absolute() else (ROOT / path)


def package_root() -> Path:
    """Return the ``ttc_replan/`` package root (configs, results, scripts)."""

    return ROOT


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_protocol(name_or_path: str | Path) -> ProtocolSpec:
    """Load a protocol by stem (``h4_matched``) or explicit YAML path."""

    candidate = Path(name_or_path)
    if candidate.suffix.lower() in {".yaml", ".yml"}:
        path = candidate if candidate.is_absolute() else (ROOT / candidate)
    else:
        path = PROTOCOLS_DIR / f"{candidate}.yaml"
        if not path.is_file():
            path = PROTOCOLS_DIR / f"{candidate}.yml"
    if not path.is_file():
        raise FileNotFoundError(f"Protocol not found: {name_or_path} ({path})")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Protocol must be a mapping: {path}")
    name = str(raw.get("name") or path.stem)
    return ProtocolSpec(name=name, raw=raw, path=path.resolve())


def list_protocols() -> list[str]:
    if not PROTOCOLS_DIR.is_dir():
        return []
    return sorted(path.stem for path in PROTOCOLS_DIR.glob("*.yaml"))


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(payload), indent=2, ensure_ascii=False, allow_nan=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(dict(row), ensure_ascii=False, allow_nan=True))
            stream.write("\n")


def new_run_dir(results_subdir: str, *, stamp: str | None = None) -> Path:
    token = stamp or utc_stamp()
    run_dir = ROOT / "results" / f"{results_subdir}_{token}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def resolve_seed_file(spec: ProtocolSpec, key: str = "seeds") -> Path:
    block = spec.raw.get(key, {})
    if isinstance(block, str):
        return spec.resolve(block)
    if isinstance(block, Mapping) and "file" in block:
        return spec.resolve(str(block["file"]))
    raise KeyError(f"Protocol {spec.name} has no seed file under '{key}'")


def seed_take(spec: ProtocolSpec, seeds: Sequence[int], key: str = "seeds") -> list[int]:
    block = spec.raw.get(key, {})
    if not isinstance(block, Mapping):
        return list(seeds)
    take = block.get("take")
    n = block.get("n") or block.get("n_seeds")
    if take == "prefix" and n is not None:
        return list(seeds[: int(n)])
    if n is not None:
        return list(seeds[: int(n)])
    return list(seeds)
