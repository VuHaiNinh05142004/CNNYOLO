"""Ultralytics-side evaluation helpers: val/test runs, speed, Params/GFLOPs, EigenCAM, drawings."""
from __future__ import annotations

import shutil
import statistics
import time
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from .config import CLASSES, EVAL, FPS
from .dataset_io import load_split_gt
from .metrics import image_level_roc, load_ultra_predictions, per_image_stats, summarize


def load_model(weights, arch="yolo"):
    from ultralytics import RTDETR, YOLO
    model = (RTDETR if arch == "rtdetr" else YOLO)(str(weights))
    cfg = getattr(getattr(model, "model", None), "yaml", {}) or {}
    if (cfg.get("dac") or {}).get("paper_variant") in ("FD", "DTM"):
        model.overrides["channels_last"] = False
    return model


def _precision_kw(half):
    """Precision argument for model.val()/predict().

    Newer Ultralytics replaced `half` with `quantize` (16 = FP16, None = FP32) and warns on `half`;
    older versions don't know `quantize`. Pick whichever the installed version supports.
    """
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16 if half else None}
    except Exception:  # noqa: BLE001
        pass
    return {"half": bool(half)}


def run_val(weights, arch, data_yaml, split, out_dir, name, batch=16, plots=True):
    """model.val with the common protocol; copies predictions.json; returns Ultralytics numbers."""
    m = load_model(weights, arch)
    r = m.val(data=str(data_yaml), split=split, imgsz=EVAL["imgsz"], conf=EVAL["conf"], iou=EVAL["iou"],
              max_det=EVAL["max_det"], batch=batch, save_json=True, plots=plots, project=str(out_dir), name=name,
              exist_ok=True, verbose=False, device=0, **_precision_kw(False))
    box = r.box
    names = m.names if isinstance(m.names, dict) else dict(enumerate(m.names))
    per = {}
    for k, c in enumerate(getattr(r, "ap_class_index", [])):
        per[names[int(c)]] = dict(AP50=float(box.ap50[k]), AP5095=float(box.ap[k]),
                                  P=float(box.p[k]) if len(box.p) > k else None,
                                  R=float(box.r[k]) if len(box.r) > k else None)
    save_dir = Path(getattr(r, "save_dir", None) or Path(out_dir) / name)
    pj = save_dir / "predictions.json"
    return dict(P=float(box.mp), R=float(box.mr), mAP50=float(box.map50), mAP5095=float(box.map),
                per_class=per, speed_ms=dict(r.speed), save_dir=str(save_dir),
                predictions=str(pj) if pj.exists() else None)


def recompute(pred_json, ds_dir, split, names=CLASSES):
    """Own evaluator on saved predictions (used for tables, per-source, bootstrap)."""
    gts = load_split_gt(ds_dir, split)
    preds = load_ultra_predictions(pred_json, len(names), valid_ids=gts.keys())
    stats = per_image_stats(preds, gts)
    return dict(summary=summarize(stats, names), preds=preds, gts=gts, stats=stats)


def roc_for(preds, gts, names=CLASSES):
    return image_level_roc(preds, gts, names)


# ----------------------------------------------------------------------------- complexity & speed
def complexity(weights, arch="yolo", imgsz=640):
    import torch
    from ultralytics.utils.torch_utils import get_flops, get_num_params
    m = load_model(weights, arch).model
    m = deepcopy(m).float().eval()
    try:
        m = m.fuse(verbose=False)
    except TypeError:
        m = m.fuse()
    out = dict(params=int(get_num_params(m)), params_M=round(get_num_params(m) / 1e6, 3),
               gflops=round(float(get_flops(m, imgsz)), 2))
    try:
        from torch.utils.flop_counter import FlopCounterMode
        x = torch.zeros(1, 3, imgsz, imgsz)
        with FlopCounterMode(display=False) as fc:
            m(x)
        out["gflops_torch_counter"] = round(fc.get_total_flops() / 1e9, 2)
        g = out["gflops"]
        out["gflops_mismatch_pct"] = round(abs(out["gflops_torch_counter"] - g) / g * 100, 1) if g else None
    except Exception as e:  # noqa: BLE001
        out["gflops_torch_counter"] = None
        out["gflops_counter_error"] = str(e)[:200]
    return out


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def latency_inference(weights, arch="yolo", imgsz=FPS["imgsz"], half=FPS["half"], warmup=FPS["warmup"],
                      iters=FPS["iters"], device=0):
    """Forward pass only on a fixed 1x3xHxW tensor (fused model)."""
    import torch
    m = load_model(weights, arch).model
    m = deepcopy(m).float().eval()
    try:
        m = m.fuse(verbose=False)
    except TypeError:
        m = m.fuse()
    dev = torch.device(f"cuda:{device}")
    m = m.to(dev)
    x = torch.randn(1, 3, imgsz, imgsz, device=dev)
    if half:
        m, x = m.half(), x.half()
    times = []
    with torch.inference_mode():
        for _ in range(warmup):
            m(x)
        _sync()
        for _ in range(iters):
            t = time.perf_counter()
            m(x)
            _sync()
            times.append((time.perf_counter() - t) * 1000)
    del m
    torch.cuda.empty_cache()
    return times


def latency_end2end(weights, arch, images, imgsz=FPS["imgsz"], half=FPS["half"], warmup=FPS["warmup"],
                    iters=FPS["iters"], device=0):
    """predict(): preprocess + forward + the architecture's own postprocess (NMS only where it applies)."""
    m = load_model(weights, arch)
    arrays = [cv2.imread(str(p)) for p in images]
    arrays = [a for a in arrays if a is not None]
    kw = dict(imgsz=imgsz, **_precision_kw(half), conf=EVAL["vis_conf"], iou=EVAL["iou"], verbose=False, device=device)
    for i in range(warmup):
        m.predict(arrays[i % len(arrays)], **kw)
    times = []
    for i in range(iters):
        _sync()
        t = time.perf_counter()
        m.predict(arrays[i % len(arrays)], **kw)
        _sync()
        times.append((time.perf_counter() - t) * 1000)
    return times


def speed_summary(times):
    med = statistics.median(times)
    return dict(latency_ms_median=round(med, 3), latency_ms_mean=round(statistics.fmean(times), 3),
                latency_ms_p90=round(float(np.percentile(times, 90)), 3), fps=round(1000 / med, 1), n=len(times))


# ----------------------------------------------------------------------------- drawing
PALETTE = [(0, 200, 0), (0, 120, 255), (255, 60, 60), (200, 0, 200)]


def draw(img_path, gt=None, pred=None, conf=EVAL["vis_conf"], names=CLASSES, title=None):
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    t = max(1, int(round(max(img.shape[:2]) / 400)))
    if gt is not None:
        for c, b in zip(gt["cls"], gt["xyxy"]):
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), t)
            cv2.putText(img, f"GT {names[c]}", (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, (0, 255, 0), t)
    if pred is not None:
        pc, cf, pb = pred
        for c, s, b in zip(pc, cf, pb):
            if s < conf:
                continue
            x1, y1, x2, y2 = map(int, b)
            col = PALETTE[int(c) % len(PALETTE)]
            cv2.rectangle(img, (x1, y1), (x2, y2), col, t)
            cv2.putText(img, f"{names[c]} {s:.2f}", (x1, min(img.shape[0] - 3, y2 + 12 * t)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, col, t)
    if title:
        cv2.putText(img, title, (5, 15 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, (255, 255, 255), t)
    return img[:, :, ::-1]


def error_examples(preds, gts, conf, k=4):
    """Pick images with most missed GT (FN) and most unmatched predictions (FP) at `conf`."""
    from .metrics import box_iou
    fn, fp = [], []
    for u, g in gts.items():
        pc, cf, pb = preds.get(u, (np.zeros(0, int), np.zeros(0), np.zeros((0, 4))))
        keep = cf >= conf
        pc, pb = pc[keep], pb[keep]
        iou = box_iou(g["xyxy"], pb)
        same = (g["cls"][:, None] == pc[None, :]) if len(pc) and len(g["cls"]) else np.zeros((len(g["cls"]), len(pc)), bool)
        good = (iou >= 0.5) & same
        fn.append((int((~good.any(1)).sum()) if len(g["cls"]) else 0, u))
        fp.append((int((~good.any(0)).sum()) if len(pc) else 0, u))
    fn = [u for n, u in sorted(fn, reverse=True) if n > 0][:k]
    fp = [u for n, u in sorted(fp, reverse=True) if n > 0][:k]
    return fn, fp


# ----------------------------------------------------------------------------- EigenCAM
def eigencam(weights, arch, img_path, imgsz=640, device=0):
    """EigenCAM averaged over the feature maps that feed the detection head. Returns HxW map in [0,1]."""
    import torch
    from ultralytics.data.augment import LetterBox
    m = load_model(weights, arch).model
    m = deepcopy(m).float().eval().to(f"cuda:{device}")
    head = m.model[-1]
    idx = head.f if isinstance(head.f, (list, tuple)) else [head.f]
    feats = {}
    hooks = [m.model[i].register_forward_hook(lambda mod, inp, out, i=i: feats.__setitem__(i, out)) for i in idx]
    img0 = cv2.imread(str(img_path))
    lb = LetterBox((imgsz, imgsz), auto=False)
    img = lb(image=img0)
    x = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).unsqueeze(0).to(f"cuda:{device}")
    with torch.no_grad():
        m(x)
    for h in hooks:
        h.remove()
    cams = []
    for i in idx:
        a = feats[i][0].float()                      # C,h,w
        C, h, w = a.shape
        flat = a.reshape(C, -1).T                    # hw, C
        flat = flat - flat.mean(0, keepdim=True)
        _, _, vt = torch.linalg.svd(flat, full_matrices=False)
        proj = (flat @ vt[0]).reshape(h, w)
        if (proj * a.mean(0)).sum() < 0:
            proj = -proj
        proj = proj.clamp(min=0)
        proj = proj / (proj.max() + 1e-9)
        cams.append(cv2.resize(proj.cpu().numpy(), (imgsz, imgsz)))
    cam = np.mean(cams, 0)
    # undo letterbox
    H0, W0 = img0.shape[:2]
    r = min(imgsz / H0, imgsz / W0)
    nh, nw = int(round(H0 * r)), int(round(W0 * r))
    top, left = (imgsz - nh) // 2, (imgsz - nw) // 2
    cam = cam[top:top + nh, left:left + nw]
    return cv2.resize(cam, (W0, H0)), img0[:, :, ::-1]


def overlay(rgb, cam, alpha=0.45):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    return (rgb * (1 - alpha) + heat * alpha).astype(np.uint8)


def copy_file(src, dst):
    if src and Path(src).exists():
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return str(dst)
    return None
