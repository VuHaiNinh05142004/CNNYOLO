"""Evaluate a saved checkpoint with the frozen project protocol."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fabric_common.evaluate import run_val  # noqa: E402
from fabric_common.config import EVAL  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path, help="data.yaml")
    p.add_argument("--arch", choices=["yolo", "rtdetr"], default="yolo")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "tables")
    p.add_argument("--name", default="evaluation")
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    result = run_val(args.checkpoint, args.arch, args.data, args.split, args.out, args.name, batch=args.batch)
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
