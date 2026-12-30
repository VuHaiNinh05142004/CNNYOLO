"""Detection metrics computed from saved predictions (one code path for every model).

Matching and AP follow Ultralytics DetValidator / ap_per_class (101-point interpolated AP,
P and R at the confidence that maximises the smoothed mean F1), so numbers agree with
`model.val()` on the same predictions. Ground truth comes from the frozen dataset labels.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

IOUV = np.linspace(0.5, 0.95, 10)


# ----------------------------------------------------------------------------- io
def load_ultra_predictions(json_path, nc, valid_ids=None):
    """Ultralytics predictions.json -> dict uid -> (cls, conf, xyxy). Handles 0- or 1-based category ids."""
    d = json.loads(Path(json_path).read_text())
    if not d:
        return {}
    cats = np.array([p["category_id"] for p in d])
    offset = 1 if (cats.min() >= 1 and cats.max() == nc) else 0
    out = {}
    for p in d:
        uid = str(p["image_id"])
        x, y, w, h = p["bbox"]
        out.setdefault(uid, []).append((p["category_id"] - offset, p["score"], x, y, x + w, y + h))
    res = {}
    for uid, rows in out.items():
        a = np.array(rows, dtype=float)
        res[uid] = (a[:, 0].astype(int), a[:, 1], a[:, 2:6])
    if valid_ids is not None:
        missing = set(res) - set(valid_ids)
        if missing:
            raise ValueError(f"{len(missing)} prediction image ids not in GT, e.g. {list(missing)[:3]}")
    return res


# ----------------------------------------------------------------------------- core
def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).clip(0).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).clip(0).prod(1)
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-9)


def match_predictions(pred_cls, true_cls, iou):
    """Ultralytics BaseValidator.match_predictions (non-scipy). iou: (n_gt, n_pred)."""
    correct = np.zeros((len(pred_cls), len(IOUV)), dtype=bool)
    if len(pred_cls) == 0 or len(true_cls) == 0:
        return correct
    iou = iou * (true_cls[:, None] == pred_cls[None, :])
    for i, t in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= t)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct


def per_image_stats(preds, gts, class_agnostic=False):
    """Precompute (tp, conf, pred_cls, target_cls) per image for fast bootstrap."""
    stats = {}
    for uid, g in gts.items():
        pc, cf, pb = preds.get(uid, (np.zeros(0, int), np.zeros(0), np.zeros((0, 4))))
        tc = g["cls"]
        if class_agnostic:
            pc, tc = np.zeros_like(pc), np.zeros_like(tc)
        tp = match_predictions(pc, tc, box_iou(g["xyxy"], pb))
        stats[uid] = (tp, cf, pc, tc)
    return stats


def _smooth(y, f=0.05):
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")


def _trapz(y, x):
    return np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x)


def compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return _trapz(np.interp(x, mrec, mpre), x)


def ap_per_class(tp, conf, pred_cls, target_cls, eps=1e-16):
    i = np.argsort(-conf, kind="stable")
    tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]
    uc, nt = np.unique(target_cls, return_counts=True)
    x = np.linspace(0, 1, 1000)
    ap = np.zeros((len(uc), tp.shape[1]))
    p_curve, r_curve = np.zeros((len(uc), 1000)), np.zeros((len(uc), 1000))
    for ci, c in enumerate(uc):
        m = pred_cls == c
        n_l, n_p = nt[ci], m.sum()
        if n_p == 0 or n_l == 0:
            continue
        fpc = (1 - tp[m]).cumsum(0)
        tpc = tp[m].cumsum(0)
        recall = tpc / (n_l + eps)
        r_curve[ci] = np.interp(-x, -conf[m], recall[:, 0], left=0)
        precision = tpc / (tpc + fpc)
        p_curve[ci] = np.interp(-x, -conf[m], precision[:, 0], left=1)
        for j in range(tp.shape[1]):
            ap[ci, j] = compute_ap(recall[:, j], precision[:, j])
    f1 = 2 * p_curve * r_curve / (p_curve + r_curve + eps)
    k = _smooth(f1.mean(0), 0.1).argmax() if len(uc) else 0
    return dict(p=p_curve[:, k], r=r_curve[:, k], ap=ap, classes=uc.astype(int), conf_at_f1=float(x[k]),
                p_curve=p_curve, r_curve=r_curve, x=x)


def summarize(stats, names, image_ids=None):
    ids = list(stats) if image_ids is None else list(image_ids)
    if not ids:
        return None
    tp = np.concatenate([stats[u][0] for u in ids], 0)
    cf = np.concatenate([stats[u][1] for u in ids])
    pc = np.concatenate([stats[u][2] for u in ids])
    tc = np.concatenate([stats[u][3] for u in ids])
    if len(tc) == 0:
        return None
    r = ap_per_class(tp, cf, pc, tc)
    per = {}
    for k, c in enumerate(r["classes"]):
        per[names[c]] = dict(P=float(r["p"][k]), R=float(r["r"][k]), AP50=float(r["ap"][k, 0]),
                             AP5095=float(r["ap"][k].mean()), n_gt=int((tc == c).sum()))
    return dict(P=float(r["p"].mean()), R=float(r["r"].mean()), mAP50=float(r["ap"][:, 0].mean()),
                mAP5095=float(r["ap"].mean()), n_classes=len(r["classes"]), per_class=per,
                conf_at_max_f1=r["conf_at_f1"], n_images=len(ids))


def bootstrap_delta(stats_a, stats_b, names, n=1000, seed=0, key="mAP5095"):
    """Paired bootstrap over test images: CI of metric(b) - metric(a)."""
    ids = sorted(set(stats_a) & set(stats_b))
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n):
        s = rng.choice(len(ids), len(ids), replace=True)
        samp = [ids[i] for i in s]
        ra, rb = summarize(stats_a, names, samp), summarize(stats_b, names, samp)
        if ra and rb:
            deltas.append(rb[key] - ra[key])
    d = np.array(deltas)
    full = summarize(stats_b, names)[key] - summarize(stats_a, names)[key]
    return dict(delta=float(full), ci_low=float(np.percentile(d, 2.5)), ci_high=float(np.percentile(d, 97.5)),
                n_boot=len(d), metric=key)


# ----------------------------------------------------------------------------- extras
def image_level_roc(preds, gts, names):
    from sklearn.metrics import roc_auc_score, roc_curve
    ids = list(gts)
    out, curves = {}, {}
    for c, name in enumerate(names):
        y = np.array([int((gts[u]["cls"] == c).any()) for u in ids])
        s = np.array([float(preds[u][1][preds[u][0] == c].max()) if u in preds and (preds[u][0] == c).any()
                      else 0.0 for u in ids])
        if y.min() == y.max():
            out[name] = None
            continue
        out[name] = float(roc_auc_score(y, s))
        fpr, tpr, _ = roc_curve(y, s)
        curves[name] = (fpr, tpr)
    vals = [v for v in out.values() if v is not None]
    out["macro"] = float(np.mean(vals)) if vals else None
    return out, curves


def gt_recall(preds, gts, mask_fn, conf=0.25, iou_thr=0.5):
    """Recall on the GT boxes selected by mask_fn(uid, gt_index) at a fixed confidence."""
    hit = tot = 0
    for uid, g in gts.items():
        idx = [k for k in range(len(g["cls"])) if mask_fn(uid, k)]
        if not idx:
            continue
        pc, cf, pb = preds.get(uid, (np.zeros(0, int), np.zeros(0), np.zeros((0, 4))))
        keep = cf >= conf
        pc, pb, cf = pc[keep], pb[keep], cf[keep]
        order = np.argsort(-cf)
        pc, pb = pc[order], pb[order]
        iou = box_iou(g["xyxy"], pb)
        used = set()
        matched = set()
        for j in range(len(pc)):
            cand = [(iou[k, j], k) for k in range(len(g["cls"])) if g["cls"][k] == pc[j] and k not in used
                    and iou[k, j] >= iou_thr]
            if cand:
                _, k = max(cand)
                used.add(k)
                matched.add(k)
        hit += sum(1 for k in idx if k in matched)
        tot += len(idx)
    return dict(recall=hit / tot if tot else None, n_gt=tot)


def false_positives_per_bg_image(preds, gts, conf=0.25):
    bg = [u for u, g in gts.items() if len(g["cls"]) == 0]
    if not bg:
        return dict(fp_per_bg_image=None, n_bg=0)
    n = sum(int((preds[u][1] >= conf).sum()) if u in preds else 0 for u in bg)
    return dict(fp_per_bg_image=n / len(bg), n_bg=len(bg))


def coco_size_ap(preds, gts, names, imgsz=640):
    """AP_S/M/L (COCO areas) with boxes rescaled as if the long side were imgsz. Needs pycocotools."""
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        return dict(AP_S=None, AP_M=None, AP_L=None, note="pycocotools missing")
    import contextlib
    import io
    images, anns, dets = [], [], []
    ids = {u: i + 1 for i, u in enumerate(gts)}
    aid = 1
    for u, g in gts.items():
        s = imgsz / max(g["width"], g["height"])
        images.append(dict(id=ids[u], width=g["width"] * s, height=g["height"] * s, file_name=u))
        for c, b in zip(g["cls"], g["xyxy"] * s):
            w, h = b[2] - b[0], b[3] - b[1]
            anns.append(dict(id=aid, image_id=ids[u], category_id=int(c) + 1, bbox=[b[0], b[1], w, h],
                             area=float(w * h), iscrowd=0))
            aid += 1
        if u in preds:
            pc, cf, pb = preds[u]
            for c, sc, b in zip(pc, cf, pb * s):
                dets.append(dict(image_id=ids[u], category_id=int(c) + 1,
                                 bbox=[b[0], b[1], b[2] - b[0], b[3] - b[1]], score=float(sc)))
    if not dets or not anns:
        return dict(AP_S=None, AP_M=None, AP_L=None, note="no detections or GT")
    gt = COCO()
    gt.dataset = dict(images=images, annotations=anns,
                      categories=[dict(id=i + 1, name=n) for i, n in enumerate(names)])
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.maxDets = [1, 10, 300]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    st = ev.stats
    f = lambda v: None if v < 0 else float(v)
    return dict(AP_S=f(st[3]), AP_M=f(st[4]), AP_L=f(st[5]))
