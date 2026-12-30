"""Dataset statistics, hard-case tags (small / elongated / low contrast) and the fixed 12 test images."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .dataset_io import load_manifest, load_split_gt, names_of


def table1(ds_dir):
    man = load_manifest(ds_dir)
    CLASSES = names_of(ds_dir)
    rows = []
    for (src, sp), sub in man.groupby(["source", "split"]):
        rows.append(dict(source=src, split=sp, images=len(sub), background=int(sub.is_bg.sum()),
                         **{f"boxes_{c}": int(sub[f"n_{c}"].sum()) for c in CLASSES},
                         **{f"images_{c}": int((sub[f"n_{c}"] > 0).sum()) for c in CLASSES},
                         img_w_median=int(sub.width.median()), img_h_median=int(sub.height.median())))
    t = pd.DataFrame(rows)
    tot = t.drop(columns=["source", "split", "img_w_median", "img_h_median"]).sum()
    t.loc[len(t)] = dict(source="ALL", split="all", **tot.to_dict(),
                         img_w_median=int(man.width.median()), img_h_median=int(man.height.median()))
    return t


def box_table(ds_dir, splits=("train", "val", "test")):
    CLASSES = names_of(ds_dir)
    rows = []
    for sp in splits:
        gts = load_split_gt(ds_dir, sp)
        for uid, g in gts.items():
            s = 640 / max(g["width"], g["height"])
            for k, (c, b) in enumerate(zip(g["cls"], g["xyxy"])):
                w, h = b[2] - b[0], b[3] - b[1]
                rows.append(dict(split=sp, uid=uid, k=k, source=g["source"], cls=CLASSES[c],
                                 w=w, h=h, area_ratio=w * h / (g["width"] * g["height"]),
                                 area640=w * h * s * s, aspect=max(w, h) / max(min(w, h), 1e-6),
                                 cx=(b[0] + b[2]) / 2 / g["width"], cy=(b[1] + b[3]) / 2 / g["height"]))
    return pd.DataFrame(rows)


def box_contrast(img_gray, b, ring=0.5):
    H, W = img_gray.shape
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, max(x1 + 1, x2)), min(H, max(y1 + 1, y2))
    dw, dh = int((x2 - x1) * ring) + 2, int((y2 - y1) * ring) + 2
    X1, Y1, X2, Y2 = max(0, x1 - dw), max(0, y1 - dh), min(W, x2 + dw), min(H, y2 + dh)
    outer = img_gray[Y1:Y2, X1:X2].astype(np.float32)
    m = np.ones_like(outer, dtype=bool)
    m[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
    inner = img_gray[y1:y2, x1:x2].astype(np.float32)
    if m.sum() < 4 or inner.size == 0:
        return np.nan
    r = outer[m]
    return abs(inner.mean() - r.mean()) / (r.std() + 1e-6)


def hard_case_tags(ds_dir, split="test", elongated=4.0, low_contrast_q=0.25):
    """One row per GT box: size bucket (COCO areas at 640), elongated flag, low-contrast flag."""
    gts = load_split_gt(ds_dir, split)
    CLASSES = names_of(ds_dir)
    rows = []
    for uid, g in gts.items():
        if not len(g["cls"]):
            continue
        img = cv2.imread(g["file"], cv2.IMREAD_GRAYSCALE)
        s = 640 / max(g["width"], g["height"])
        for k, (c, b) in enumerate(zip(g["cls"], g["xyxy"])):
            w, h = b[2] - b[0], b[3] - b[1]
            a = w * h * s * s
            rows.append(dict(uid=uid, k=k, cls=CLASSES[c], source=g["source"],
                             size="small" if a < 32 ** 2 else "medium" if a < 96 ** 2 else "large",
                             aspect=max(w, h) / max(min(w, h), 1e-6),
                             contrast=box_contrast(img, b) if img is not None else np.nan))
    df = pd.DataFrame(rows)
    if len(df):
        thr = float(np.nanquantile(df.contrast, low_contrast_q))
        df["elongated"] = df.aspect >= elongated
        df["low_contrast"] = df.contrast <= thr
        df.attrs["contrast_threshold"] = thr
    return df


def fixed_vis_ids(ds_dir, n=12, seed=42):
    """Deterministic list of test images shared by all notebooks (same picture for every model)."""
    tags = hard_case_tags(ds_dir, "test")
    man = load_manifest(ds_dir)
    CLASSES = names_of(ds_dir)
    test = man[man.split == "test"].sort_values("uid")
    rng = np.random.default_rng(seed)
    chosen = []

    def take(pool, k):
        pool = [u for u in pool if u not in chosen]
        if pool:
            chosen.extend(str(x) for x in rng.choice(pool, min(k, len(pool)), replace=False))

    for c in CLASSES:
        take(sorted(test[test[f"n_{c}"] > 0].uid), 1)
    nbox = test[[f"n_{c}" for c in CLASSES]].sum(1)
    take(sorted(test[nbox >= 2].uid), 2)
    if len(tags):
        take(sorted(tags[tags["size"] == "small"].uid.unique()), 2)
        take(sorted(tags[tags.low_contrast].uid.unique()), 2)
        take(sorted(tags[tags.elongated].uid.unique()), 1)
    take(sorted(test[test.is_bg].uid), 1)
    take(sorted(test.uid), n - len(chosen))
    return chosen[:n]
