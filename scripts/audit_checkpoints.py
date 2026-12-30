"""Audit checkpoint hashes and architecture metadata for provenance."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fabric_common.checkpoint_audit import scan_checkpoints  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "artifacts")
    p.add_argument("--out", type=Path, default=ROOT / "audit" / "checkpoint_audit.json")
    args = p.parse_args(argv)
    rows = scan_checkpoints(args.root)
    payload = {
        "audit_date": str(date.today()),
        "root": str(args.root),
        "status": "CHECKPOINTS_FOUND" if rows else "NO_CHECKPOINTS_FOUND",
        "canonical_source": {
            "package": "fabric_common",
            "version": "1.1.0",
            "dac_branch": "ADown+C2fCIB+CGDF",
        },
        "paper_source": {
            "module": "fabric_paper_models.py",
            "revision": "fabric-paper-reimpl-v3-fd-dtm",
            "models": ["FD-YOLO-reimpl", "DTM-YOLO-reimpl"],
        },
        "checkpoints": rows,
        "warnings": (["No .pt files were present under the audit root; checkpoint-to-source association remains unresolved."]
                     if not rows else []),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if rows else 2


if __name__ == "__main__":
    raise SystemExit(main())
