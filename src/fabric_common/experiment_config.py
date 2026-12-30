"""Configuration-driven experiment loading.

The legacy notebooks still work, but new runs should select a named profile
from ``configs/experiments.yaml`` and override only what is intentional.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from .config import CONFIG_DIR, SEEDS


@dataclass(frozen=True)
class Experiment:
    name: str
    model: str
    seed: int = 42
    init: str = "pretrained"
    data_version: str = "v1"
    mode: str = "full"
    n_gpu: int | None = None
    batch_ladder: tuple[int, ...] = (32, 16, 8, 4)
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_profiles(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load named experiment profiles from YAML."""
    p = Path(path) if path else CONFIG_DIR / "experiments.yaml"
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    profiles = raw.get("experiments", raw)
    if not isinstance(profiles, dict):
        raise ValueError(f"Expected a mapping of experiments in {p}")
    return profiles


def resolve(name: str, path: str | Path | None = None, **overrides: Any) -> Experiment:
    """Resolve one profile and apply explicit CLI overrides."""
    profiles = load_profiles(path)
    if name not in profiles:
        raise KeyError(f"Unknown experiment {name!r}; available: {', '.join(sorted(profiles))}")
    values = dict(profiles[name] or {})
    values.update({k: v for k, v in overrides.items() if v is not None})
    values.setdefault("seed", SEEDS["main"])
    values["name"] = name
    ladder = values.get("batch_ladder", (32, 16, 8, 4))
    values["batch_ladder"] = tuple(int(x) for x in ladder)
    values["seed"] = int(values["seed"])
    if values.get("n_gpu") is not None:
        values["n_gpu"] = int(values["n_gpu"])
    return Experiment(**values)
