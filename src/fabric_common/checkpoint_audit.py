"""Checkpoint provenance helpers used by ``scripts/audit_checkpoints.py``."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_run_card(path: Path) -> dict[str, Any]:
    for candidate in (path.with_name("run_card.json"), path.parent / "run_card.json"):
        if candidate.exists():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                return {"run_card_error": str(candidate)}
    return {}


def inspect_checkpoint(path: str | Path) -> dict[str, Any]:
    """Return file hash and best-effort architecture metadata."""
    p = Path(path)
    row: dict[str, Any] = {"path": str(p), "exists": p.exists()}
    if not p.exists():
        return row
    row.update(size_bytes=p.stat().st_size, sha256=sha256(p), run_card=_read_run_card(p))
    try:
        import torch

        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        model = (ckpt.get("ema") or ckpt.get("model")) if isinstance(ckpt, dict) else ckpt
        yaml_cfg = getattr(model, "yaml", None) if model is not None else None
        if isinstance(yaml_cfg, dict):
            row["yaml_dac"] = yaml_cfg.get("dac")
            row["yaml_file"] = yaml_cfg.get("yaml_file")
        row["checkpoint_keys"] = sorted(ckpt.keys()) if isinstance(ckpt, dict) else None
        row["load_status"] = "ok"
    except Exception as exc:  # pragma: no cover - depends on checkpoint/runtime
        row["load_status"] = "unavailable"
        row["load_error"] = repr(exc)
    return row


def scan_checkpoints(root: str | Path) -> list[dict[str, Any]]:
    root = Path(root)
    return [inspect_checkpoint(p) for p in sorted(root.rglob("*.pt"))] if root.exists() else []
