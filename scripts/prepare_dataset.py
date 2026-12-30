"""Prepare the frozen YOLO dataset from attached source datasets.

Source data is intentionally not committed. Attach/download it locally, set
``FABRIC_INPUT`` (or use Kaggle's ``/kaggle/input``), then run this command.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from fabric_common import curate, formats, prepare  # noqa: E402
from fabric_common.config import CONFIG_DIR, DATASET_DIRNAME, KAGGLE_INPUT, SOURCES, WORK  # noqa: E402


def find_dir(slug: str, max_depth: int = 6) -> Path | None:
    name = slug.split("/")[-1].lower()
    if not KAGGLE_INPUT.exists():
        return None
    for dp, dirs, _ in os.walk(KAGGLE_INPUT):
        current = Path(dp)
        if len(current.relative_to(KAGGLE_INPUT).parts) >= max_depth:
            dirs[:] = []
        for d in dirs:
            if d.lower() == name:
                return current / d
    return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--class-map", type=Path, default=CONFIG_DIR / "class_map_v1.yaml")
    p.add_argument("--out", type=Path, default=WORK / DATASET_DIRNAME)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k-cap", type=int, default=900)
    p.add_argument("--ratio", type=float, default=1.5)
    p.add_argument("--source-cap", type=float, default=0.6)
    p.add_argument("--background-fraction", type=float, default=0.10)
    p.add_argument("--phash-distance", type=int, default=8)
    p.add_argument("--include-reserve", action="store_true")
    args = p.parse_args(argv)

    keys = [k for k, s in SOURCES.items() if s["role"] == "main" or (args.include_reserve and s["role"] == "reserve")]
    paths = prepare.locate_sources(find_dir, keys=keys)
    missing = [SOURCES[k]["name"] for k in keys if k not in paths]
    if missing:
        raise FileNotFoundError("Sources not attached: " + ", ".join(missing))

    records, problems = prepare.scan_many(paths)
    args.out.mkdir(parents=True, exist_ok=True)
    if len(problems):
        problems.to_csv(args.out / "scan_problems.csv", index=False)
    inv = formats.raw_class_inventory(records)
    inv.to_csv(args.out / "raw_class_inventory.csv", index=False)
    cm = curate.load_class_map(path=args.class_map)
    rep = prepare.build_v1(records, cm, args.out, strict=True, k_cap=args.k_cap, ratio=args.ratio,
                           src_cap=args.source_cap, bg_frac=args.background_fraction, seed=args.seed,
                           phash_dist=args.phash_distance)
    if rep.get("stopped"):
        raise RuntimeError("Class mapping is incomplete; inspect unresolved entries in the output.")
    (args.out / "class_map_used.yaml").write_text(yaml.safe_dump(cm, allow_unicode=True), encoding="utf-8")
    print(f"dataset={args.out}")
    print(f"dataset_hash={rep['hash']}")
    print(f"images={len(rep['manifest'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
