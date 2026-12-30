"""Class mapping, de-duplication, balanced selection and group-aware split (plan 5.2-5.4)."""
from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from .config import CLASSES, CONFIG_DIR
from .formats import norm_name

VALID_TARGETS = set(CLASSES) | {"background", "drop_image", "ignore_object", "REVIEW"}


# ----------------------------------------------------------------------------- class map
def load_class_map(path=None, overrides=None):
    cm = yaml.safe_load(Path(path or CONFIG_DIR / "class_map_v1.yaml").read_text())
    cm = {"default": {norm_name(k): v for k, v in (cm.get("default") or {}).items()},
          "per_source": {s: {norm_name(k): v for k, v in (d or {}).items()}
                         for s, d in (cm.get("per_source") or {}).items()}}
    for key, val in (overrides or {}).items():  # key "raw" or "source:raw"
        if ":" in key:
            s, raw = key.split(":", 1)
            cm["per_source"].setdefault(s, {})[norm_name(raw)] = val
        else:
            cm["default"][norm_name(key)] = val
    bad = {v for d in [cm["default"], *cm["per_source"].values()] for v in d.values()} - VALID_TARGETS
    if bad:
        raise ValueError(f"Invalid class-map targets: {bad}. Allowed: {sorted(VALID_TARGETS)}")
    return cm


def resolve(cm, source, raw):
    n = norm_name(str(raw).replace("[folder] ", ""))
    return cm["per_source"].get(source, {}).get(n, cm["default"].get(n))


def apply_class_map(records, cm, strict=True, allow_background_sources=None):
    """Returns (kept, decisions_df, unresolved_df). kept records get objects=[(cls_idx, x1,y1,x2,y2)]."""
    kept, decisions, unresolved = [], [], Counter()
    cidx = {c: i for i, c in enumerate(CLASSES)}
    for r in records:
        src = r["source"]
        if r["objects"] is None:  # classification-style image
            tgt = resolve(cm, src, r["folder_label"])
            if tgt == "background":
                kept.append({**r, "objects": [], "is_bg": True})
                decisions.append((src, r["image"], "background_folder"))
            else:
                if tgt is None or tgt == "REVIEW":
                    unresolved[(src, f"[folder] {r['folder_label']}")] += 1
                decisions.append((src, r["image"], f"classification_only:{r['folder_label']}"))
            continue
        out, drop, unres = [], None, []
        for name, x1, y1, x2, y2 in r["objects"]:
            tgt = resolve(cm, src, name)
            if tgt in cidx:
                out.append((cidx[tgt], x1, y1, x2, y2))
            elif tgt in ("background", "ignore_object"):
                continue
            elif tgt == "drop_image":
                drop = name
            else:
                unres.append(name)
        if unres:
            for n in set(unres):
                unresolved[(src, n)] += 1
            decisions.append((src, r["image"], f"unresolved:{'|'.join(sorted(set(unres)))}"))
            continue
        if drop is not None:
            decisions.append((src, r["image"], f"drop_image:{drop}"))
            continue
        if not out and r["objects"]:
            decisions.append((src, r["image"], "all_boxes_ignored->background"))
        kept.append({**r, "objects": out, "is_bg": len(out) == 0})
        decisions.append((src, r["image"], "kept" if out else "background_empty_label"))
    dec = pd.DataFrame(decisions, columns=["source", "image", "decision"])
    unr = pd.DataFrame([dict(source=s, raw_name=n, images=c) for (s, n), c in unresolved.items()])
    if strict and len(unr):
        unr = unr.sort_values("images", ascending=False)
    return kept, dec, unr


# ----------------------------------------------------------------------------- box hygiene
def clean_boxes(records, min_side=2.0, dup_iou=0.9):
    """Clip to image, drop tiny boxes and same-class near-identical duplicates. Returns log df."""
    log = []
    for r in records:
        W, H = r["width"], r["height"]
        good = []
        for c, x1, y1, x2, y2 in r["objects"]:
            x1, x2 = sorted((max(0.0, min(W, x1)), max(0.0, min(W, x2))))
            y1, y2 = sorted((max(0.0, min(H, y1)), max(0.0, min(H, y2))))
            if (x2 - x1) < min_side or (y2 - y1) < min_side:
                log.append((r["image"], "tiny_or_degenerate_box", c))
                continue
            dup = False
            for g in good:
                if g[0] == c and _iou((x1, y1, x2, y2), g[1:]) > dup_iou:
                    dup = True
                    break
            if dup:
                log.append((r["image"], "duplicate_box", c))
                continue
            good.append((c, x1, y1, x2, y2))
        if r["objects"] and not good:
            log.append((r["image"], "all_boxes_removed->dropped", -1))
            r["_drop"] = True
        r["objects"] = good
    kept = [r for r in records if not r.pop("_drop", False)]
    return kept, pd.DataFrame(log, columns=["image", "problem", "cls"])


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


# ----------------------------------------------------------------------------- dedup
def file_md5(p, chunk=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def phash(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(small)[:8, :8]
    flat = d.ravel()
    bits = flat > np.median(flat[1:])
    return int(np.packbits(bits.astype(np.uint8)).view(">u8")[0])


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount64(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.int32)
    return _POP8[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1).astype(np.int32)


def near_duplicate_pairs(hashes, max_dist=8, chunk=2048):
    h = np.asarray(hashes, dtype=np.uint64)
    pairs = []
    for i0 in range(0, len(h), chunk):
        blk = h[i0:i0 + chunk]
        d = _popcount64(blk[:, None] ^ h[None, :])
        ii, jj = np.nonzero(d <= max_dist)
        for i, j in zip(ii + i0, jj):
            if j > i:
                pairs.append((int(i), int(j), int(d[i - i0, j])))
    return pairs


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def dedup_and_group(records, max_dist=8, source_priority=None, log=print):
    """Exact duplicates (md5) are removed; near duplicates (pHash) and Roboflow copies are grouped."""
    order = {s: i for i, s in enumerate(source_priority or [])}
    recs = sorted(records, key=lambda r: (order.get(r["source"], 99), r["image"]))
    by_md5, keep = {}, []
    removed = []
    for r in recs:
        m = file_md5(r["image"])
        r["md5"] = m
        if m in by_md5:
            removed.append(dict(image=r["image"], duplicate_of=by_md5[m]["image"], reason="md5"))
            continue
        by_md5[m] = r
        keep.append(r)
    log(f"exact duplicates removed: {len(removed)}")
    hashes = []
    for r in keep:
        ph = phash(r["image"])
        r["phash"] = ph if ph is not None else 0
        hashes.append(r["phash"])
    pairs = near_duplicate_pairs(hashes, max_dist)
    uf = _UF(len(keep))
    for i, j, _ in pairs:
        uf.union(i, j)
    first_by_key = {}
    for i, r in enumerate(keep):
        k = r["group_key"]
        if k in first_by_key:
            uf.union(first_by_key[k], i)
        else:
            first_by_key[k] = i
    for i, r in enumerate(keep):
        r["group"] = f"g{uf.find(i):06d}"
    sizes = Counter(r["group"] for r in keep)
    big = {g: n for g, n in sizes.items() if n > 50}
    if big:
        log(f"WARNING: {len(big)} near-duplicate groups larger than 50 images (repeating textures?). "
            f"Inspect pairs; consider lowering max_dist.")
    pair_df = pd.DataFrame([dict(a=keep[i]["image"], b=keep[j]["image"], hamming=d) for i, j, d in pairs])
    log(f"near-duplicate pairs: {len(pairs)}, groups: {len(sizes)} (images: {len(keep)})")
    return keep, pd.DataFrame(removed), pair_df


# ----------------------------------------------------------------------------- selection
def records_table(records):
    rows = []
    for r in records:
        cnt = Counter(o[0] for o in r["objects"])
        rows.append(dict(image=r["image"], source=r["source"], group=r["group"], is_bg=r["is_bg"],
                         classes=tuple(sorted(cnt)), **{f"n_{c}": cnt.get(i, 0) for i, c in enumerate(CLASSES)}))
    return pd.DataFrame(rows)


def pool_stats(df):
    rows = []
    for i, c in enumerate(CLASSES):
        sub = df[df[f"n_{c}"] > 0]
        rows.append(dict(cls=c, images=len(sub), boxes=int(sub[f"n_{c}"].sum()),
                         **{f"src_{s}": int((sub.source == s).sum()) for s in sorted(df.source.unique())}))
    rows.append(dict(cls="background", images=int(df.is_bg.sum()), boxes=0,
                     **{f"src_{s}": int(((df.source == s) & df.is_bg).sum()) for s in sorted(df.source.unique())}))
    return pd.DataFrame(rows)


def select_balanced(df, k_cap=900, ratio=1.5, src_cap=0.6, bg_frac=0.10, overshoot=1.1, seed=42):
    """Formula of plan 5.4. Works on whole near-duplicate groups. Returns (selected_df, quota, log_df)."""
    rng = np.random.default_rng(seed)
    pool = {c: int((df[f"n_{c}"] > 0).sum()) for c in CLASSES}
    present = {c: n for c, n in pool.items() if n > 0}
    if not present:
        raise ValueError("No defect images after mapping.")
    kmax = min(k_cap, math.floor(ratio * min(present.values())))
    quota = {c: min(pool[c], kmax) for c in CLASSES}
    groups = {g: sub for g, sub in df[~df.is_bg].groupby("group")}
    gcls = {g: {c: int((sub[f"n_{c}"] > 0).sum()) for c in CLASSES} for g, sub in groups.items()}
    gsrc = {g: sub.source.iloc[0] for g, sub in groups.items()}
    count = {c: 0 for c in CLASSES}
    count_src = defaultdict(int)
    chosen, log = set(), []
    for c in sorted(present, key=lambda x: present[x]):  # rarest first
        cand = [g for g in groups if gcls[g][c] > 0 and g not in chosen]
        by_src = defaultdict(list)
        for g in cand:
            by_src[gsrc[g]].append(g)
        for s in by_src:
            rng.shuffle(by_src[s])
        n_src = len(by_src)
        while count[c] < quota[c] and any(by_src.values()):
            # source with the lowest share for this class that still has candidates
            s = min((s for s in by_src if by_src[s]), key=lambda s: count_src[(c, s)])
            g = by_src[s].pop()
            add = gcls[g]
            share_ok = n_src < 2 or (count_src[(c, s)] + add[c]) <= src_cap * quota[c] or \
                all(not v for k, v in by_src.items() if k != s)
            over = any(count[d] + add[d] > overshoot * quota[d] for d in CLASSES if d != c and add[d] > 0)
            if not share_ok or over:
                log.append(dict(group=g, cls=c, decision="skip", reason="source_cap" if not share_ok else "overshoot"))
                continue
            chosen.add(g)
            for d in CLASSES:
                count[d] += add[d]
                if add[d]:
                    count_src[(d, s)] += add[d]
            log.append(dict(group=g, cls=c, decision="select", reason=""))
    sel = df[df.group.isin(chosen)].copy()
    n_def = len(sel)
    n_bg = int(round(bg_frac / (1 - bg_frac) * n_def))
    bg_groups = {g: sub for g, sub in df[df.is_bg].groupby("group") if g not in chosen}
    bsrc = defaultdict(list)
    for g, sub in bg_groups.items():
        bsrc[sub.source.iloc[0]].append(g)
    for s in bsrc:
        rng.shuffle(bsrc[s])
    bg_sel, nb = [], 0
    while nb < n_bg and any(bsrc.values()):
        for s in sorted(bsrc):
            if bsrc[s] and nb < n_bg:
                g = bsrc[s].pop()
                bg_sel.append(g)
                nb += len(bg_groups[g])
    sel = pd.concat([sel, df[df.group.isin(bg_sel)]], ignore_index=True)
    for g in bg_sel:
        log.append(dict(group=g, cls="background", decision="select", reason=""))
    q = pd.DataFrame([dict(cls=c, pool=pool[c], quota=quota[c], selected_images=count[c]) for c in CLASSES])
    q.attrs["kmax"] = kmax
    return sel.reset_index(drop=True), q, pd.DataFrame(log)


# ----------------------------------------------------------------------------- split
def group_split(df, ratios=(0.7, 0.2, 0.1), seed=42, trials=100, min_test_per_class=30):
    """Iterative stratification on groups by class presence + source. Returns (split Series, report)."""
    names = ["train", "val", "test"]
    labels = [f"c:{c}" for c in CLASSES] + [f"s:{s}" for s in sorted(df.source.unique())] + ["bg", "all"]

    def glabels(sub):
        v = Counter()
        for c in CLASSES:
            v[f"c:{c}"] += int((sub[f"n_{c}"] > 0).sum())
        v[f"s:{sub.source.iloc[0]}"] += len(sub)
        v["bg"] += int(sub.is_bg.sum())
        v["all"] += len(sub)
        return v

    groups = {g: glabels(sub) for g, sub in df.groupby("group")}
    total = Counter()
    for v in groups.values():
        total.update(v)
    target = {n: {l: total[l] * r for l in labels} for n, r in zip(names, ratios)}
    rarity = {l: total[l] for l in labels}
    best, best_score = None, float("inf")
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        keys = list(groups)
        rng.shuffle(keys)
        keys.sort(key=lambda g: min((rarity[l] for l in groups[g] if l.startswith("c:")), default=1e9))
        cur = {n: Counter() for n in names}
        assign = {}
        for g in keys:
            v = groups[g]
            need = [sum((target[n][l] - cur[n][l]) / max(target[n][l], 1e-9) * v[l] for l in v) for n in names]
            n = names[int(np.argmax(need))]
            assign[g] = n
            cur[n].update(v)
        score = sum(abs(cur[n][l] - target[n][l]) / max(total[l], 1) for n in names for l in labels)
        test_ok = all(cur["test"][f"c:{c}"] >= min(min_test_per_class, total[f"c:{c}"] * ratios[2] * 0.8)
                      for c in CLASSES if total[f"c:{c}"] > 0)
        score += 0 if test_ok else 10
        if score < best_score:
            best, best_score = (assign, cur), score
    assign, cur = best
    rep = pd.DataFrame([{**{"split": n}, **{l: cur[n][l] for l in labels}} for n in names])
    return df.group.map(assign), rep
