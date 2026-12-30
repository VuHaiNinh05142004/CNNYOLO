"""High-level steps used by 01_prepare_dataset."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASSES, SOURCES
from .curate import (apply_class_map, clean_boxes, dedup_and_group, group_split, pool_stats, records_table,
                     select_balanced)
from .dataset_io import write_yolo_dataset
from .formats import scan_source


def locate_sources(find_dir, keys=None, log=print):
    """find_dir(slug) -> Path|None. Returns dict key -> Path for attached sources."""
    found = {}
    for k, s in SOURCES.items():
        if keys and k not in keys:
            continue
        if not s.get("slug"):
            log(f"[{k}] no slug configured - skipped")
            continue
        p = find_dir(s["slug"])
        log(f"[{k}] {s['name']}: {'FOUND ' + str(p) if p else 'NOT ATTACHED'}")
        if p:
            found[k] = p
    return found


def scan_many(paths, exclude_dirs=(), log=print, **kw):
    allrecs, probs = [], []
    for k, p in paths.items():
        recs, pr = scan_source(p, k, log=log, **kw)
        if exclude_dirs:
            recs = [r for r in recs if not any(part.lower() in exclude_dirs for part in Path(r["image"]).parts)]
        allrecs += recs
        probs += pr
    return allrecs, pd.DataFrame(probs)


def oversample_plan(df_train, ratio=1.5):
    """Extra copies (train list only) so that max/min images per class <= ratio."""
    counts = {c: int((df_train[f"n_{c}"] > 0).sum()) for c in CLASSES}
    present = {c: n for c, n in counts.items() if n}
    if not present:
        return {}, counts
    mx = max(present.values())
    extra = {}
    for c, n in present.items():
        need = int(np.ceil(mx / ratio)) - n
        if need <= 0:
            continue
        imgs = df_train[df_train[f"n_{c}"] > 0].image.tolist()
        for k in range(need):
            extra[imgs[k % len(imgs)]] = extra.get(imgs[k % len(imgs)], 0) + 1
    return extra, counts


def build_v1(records, class_map, out_dir, strict=True, k_cap=900, ratio=1.5, src_cap=0.6, bg_frac=0.10,
             seed=42, phash_dist=8, log=print):
    """Map -> clean -> dedup/group -> select -> split -> oversample train -> write. Returns report dict."""
    kept, decisions, unresolved = apply_class_map(records, class_map, strict=strict)
    if strict and len(unresolved):
        return dict(stopped=True, unresolved=unresolved, decisions=decisions)
    kept, box_log = clean_boxes(kept)
    kept, removed, pairs = dedup_and_group(kept, phash_dist, source_priority=list(SOURCES), log=log)
    df = records_table(kept)
    pool = pool_stats(df)
    sel, quota, sel_log = select_balanced(df, k_cap, ratio, src_cap, bg_frac, seed=seed)
    split, split_rep = group_split(sel, seed=seed)
    sel["split"] = split.values
    extra, counts_before = oversample_plan(sel[sel.split == "train"], ratio)
    by_img = {r["image"]: r for r in kept}
    chosen = [by_img[i] for i in sel.image]
    split_of = dict(zip(sel.image, sel.split))
    man, h = write_yolo_dataset(chosen, split_of, out_dir, oversample=extra, log=log)
    out_dir = Path(out_dir)
    decisions.to_csv(out_dir / "mapping_decisions.csv", index=False)
    box_log.to_csv(out_dir / "cleaning_log.csv", index=False)
    removed.to_csv(out_dir / "exact_duplicates_removed.csv", index=False)
    pairs.to_csv(out_dir / "near_duplicate_pairs.csv", index=False)
    pool.to_csv(out_dir / "pool_stats.csv", index=False)
    quota.to_csv(out_dir / "selection_quota.csv", index=False)
    sel_log.to_csv(out_dir / "selection_log.csv", index=False)
    split_rep.to_csv(out_dir / "split_report.csv", index=False)
    pd.DataFrame([dict(image=k, extra_copies=v) for k, v in extra.items()]).to_csv(out_dir / "train_oversample.csv",
                                                                                   index=False)
    return dict(stopped=False, decisions=decisions, box_log=box_log, removed=removed, pairs=pairs, pool=pool,
                quota=quota, kmax=quota.attrs.get("kmax"), selection_log=sel_log, split_report=split_rep,
                oversample=extra, manifest=man, hash=h, selected=sel)


def build_aux(records, out_dir, class_name, all_test=True, seed=42, background_names=("good", "nodefect",
              "nodefect images", "defect free", "normal", "ok"), log=print):
    """Single-class dataset (cross-domain test or the second dataset). Every box -> class 0."""
    from .formats import norm_name
    kept = []
    for r in records:
        if r["objects"] is None:
            if norm_name(r["folder_label"]) in background_names:
                kept.append({**r, "objects": [], "is_bg": True})
            continue
        objs = [(0, *o[1:]) for o in r["objects"]]
        kept.append({**r, "objects": objs, "is_bg": len(objs) == 0})
    kept, _ = clean_boxes(kept)
    kept, _, _ = dedup_and_group(kept, 8, log=log)
    df = records_table_single(kept)
    if all_test:
        split_of = {r["image"]: "test" for r in kept}
    else:
        tmp = df.rename(columns={"n_obj": f"n_{CLASSES[0]}"})
        for c in CLASSES[1:]:
            tmp[f"n_{c}"] = 0
        s, _ = group_split(tmp, seed=seed, min_test_per_class=0)
        split_of = dict(zip(df.image, s.values))
    man, h = write_yolo_dataset(kept, split_of, out_dir, names=[class_name], log=log)
    return dict(manifest=man, hash=h, counts=Counter(split_of.values()))


def records_table_single(records):
    return pd.DataFrame([dict(image=r["image"], source=r["source"], group=r["group"], is_bg=r["is_bg"],
                              n_obj=len(r["objects"])) for r in records])
