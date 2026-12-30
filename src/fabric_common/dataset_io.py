"""Write / locate / read the frozen YOLO dataset (fabric-defect-v1)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import CLASSES, DATASET_DIRNAME, KAGGLE_INPUT, WORK


def _safe(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:120]


def write_yolo_dataset(records, split_of, out_root, names=CLASSES, oversample=None, log=print):
    """records: list with image/width/height/objects/source/group; split_of: image -> split.
    oversample: dict image -> extra copies in train.txt (train only)."""
    out_root = Path(out_root)
    for sp in ("train", "val", "test"):
        (out_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / sp).mkdir(parents=True, exist_ok=True)
    used, rows, lists = set(), [], {"train": [], "val": [], "test": []}
    for r in records:
        sp = split_of[r["image"]]
        src = Path(r["image"])
        uid = f"{r['source']}__{_safe(src.stem)}"
        if uid in used:
            uid = f"{uid}__{r.get('md5', hashlib.md5(r['image'].encode()).hexdigest())[:6]}"
        used.add(uid)
        dst = out_root / "images" / sp / f"{uid}{src.suffix.lower()}"
        shutil.copy2(src, dst)
        W, H = r["width"], r["height"]
        lines = []
        for c, x1, y1, x2, y2 in r["objects"]:
            cx, cy, w, h = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H
            lines.append(f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        (out_root / "labels" / sp / f"{uid}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        rel = f"./images/{sp}/{dst.name}"
        lists[sp].append(rel)
        if sp == "train" and oversample and oversample.get(r["image"], 0) > 0:
            lists[sp] += [rel] * int(oversample[r["image"]])
        cnt = {f"n_{c}": sum(1 for o in r["objects"] if o[0] == i) for i, c in enumerate(names)}
        rows.append(dict(uid=uid, file=rel, split=sp, source=r["source"], group=r.get("group"),
                         orig_path=r["image"], width=W, height=H, is_bg=len(r["objects"]) == 0,
                         md5=r.get("md5"), **cnt))
    for sp, lst in lists.items():
        (out_root / f"{sp}.txt").write_text("\n".join(lst) + "\n")
    data = dict(path=str(out_root), train="train.txt", val="val.txt", test="test.txt",
                nc=len(names), names={i: n for i, n in enumerate(names)})
    (out_root / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    man = pd.DataFrame(rows)
    man.to_csv(out_root / "manifest.csv", index=False)
    (out_root / "class_map.json").write_text(json.dumps({i: n for i, n in enumerate(names)}, indent=2))
    h = dataset_hash(out_root)
    (out_root / "dataset_hash.txt").write_text(h + "\n")
    log(f"wrote {len(man)} images to {out_root} (hash {h[:12]})")
    return man, h


def dataset_hash(root):
    root = Path(root)
    h = hashlib.sha256()
    for sub in ("images", "labels"):
        for p in sorted((root / sub).rglob("*")):
            if p.is_file():
                h.update(str(p.relative_to(root)).encode())
                h.update(hashlib.md5(p.read_bytes()).hexdigest().encode())
    for f in ("train.txt", "val.txt", "test.txt"):
        if (root / f).exists():
            h.update((root / f).read_bytes())
    return h.hexdigest()


def find_dataset(name=DATASET_DIRNAME, sub=None, max_depth=5):
    """Locate the dataset folder: /kaggle/working first, then attached inputs."""
    cands = [WORK / name]
    for dp, dirs, _ in os.walk(KAGGLE_INPUT):
        depth = len(Path(dp).relative_to(KAGGLE_INPUT).parts)
        if depth >= max_depth:
            dirs[:] = []
            continue
        if Path(dp).name == name:
            cands.append(Path(dp))
            dirs[:] = []
        dirs[:] = [d for d in dirs if d not in {"images", "labels", "weights"}]
    for c in cands:
        p = c / sub if sub else c
        if (p / "data.yaml").exists():
            return p
    return None


def runtime_yaml(ds_dir, tag="v1"):
    """data.yaml with the real mount path (Kaggle input paths differ between sessions)."""
    ds_dir = Path(ds_dir)
    d = yaml.safe_load((ds_dir / "data.yaml").read_text())
    d["path"] = str(ds_dir)
    out = WORK / "data_runtime" / f"{tag}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(d, sort_keys=False))
    return out


def names_of(ds_dir):
    d = yaml.safe_load((Path(ds_dir) / "data.yaml").read_text())
    n = d["names"]
    return [n[k] for k in sorted(n, key=int)] if isinstance(n, dict) else list(n)


def read_hash(ds_dir):
    p = Path(ds_dir) / "dataset_hash.txt"
    return p.read_text().strip() if p.exists() else None


def load_manifest(ds_dir):
    return pd.read_csv(Path(ds_dir) / "manifest.csv")


def load_split_gt(ds_dir, split="test"):
    """dict uid -> dict(cls ndarray, xyxy ndarray in native pixels, width, height, source, file)."""
    ds_dir = Path(ds_dir)
    man = load_manifest(ds_dir)
    man = man[man.split == split]
    out = {}
    for r in man.itertuples():
        lp = ds_dir / "labels" / split / f"{r.uid}.txt"
        arr = np.loadtxt(lp, ndmin=2) if lp.exists() and lp.stat().st_size > 0 else np.zeros((0, 5))
        W, H = r.width, r.height
        xyxy = np.stack([(arr[:, 1] - arr[:, 3] / 2) * W, (arr[:, 2] - arr[:, 4] / 2) * H,
                         (arr[:, 1] + arr[:, 3] / 2) * W, (arr[:, 2] + arr[:, 4] / 2) * H], 1) if len(arr) \
            else np.zeros((0, 4))
        out[r.uid] = dict(cls=arr[:, 0].astype(int), xyxy=xyxy, width=W, height=H, source=r.source,
                          file=str(ds_dir / r.file.lstrip("./")))
    return out
