"""Notebook 09: collect runs, automatic checks, official re-evaluation, FPS, Tables 1-8."""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import ABLATION_MODELS, BASELINES, CONFIG_DIR, CONFIG_VERSION, EVAL, FPS, TABLE3_MODELS
from .dataset_io import load_split_gt, names_of, read_hash
from .metrics import (bootstrap_delta, coco_size_ap, false_positives_per_bg_image, gt_recall, image_level_roc,
                      load_ultra_predictions, per_image_stats, summarize)
from .runs import discover_runs, read_json, results_rows

NOT_RUN, NOT_DONE = "Chưa chạy", "Chưa hoàn thành"


def collect_runs(roots=None):
    rows = []
    for d in discover_runs(roots):
        card = read_json(d / "run_card.json", {}) or {}
        st = read_json(d / "run_status.json", {}) or {}
        sm = read_json(d / "summary.json", {}) or {}
        args = yaml.safe_load((d / "args.yaml").read_text()) if (d / "args.yaml").exists() else {}
        rows.append(dict(dir=str(d), model=card.get("model"), arch=card.get("arch"), kind=card.get("kind"),
                         variant=card.get("variant"), seed=card.get("seed"), init=card.get("init"),
                         data_version=card.get("data_version"), config_version=card.get("config_version"),
                         dataset_hash=card.get("dataset_hash"), run_id=card.get("run_id"),
                         status=st.get("status"), epochs_done=results_rows(d), epochs_target=args.get("epochs"),
                         has_best=(d / "weights" / "best.pt").exists(), has_last=(d / "weights" / "last.pt").exists(),
                         has_summary=bool(sm), gpus_with_load=st.get("gpus_with_load"),
                         gpu_mode=sm.get("gpu_mode"), ultralytics=card.get("ultralytics"),
                         mtime=(d / "run_card.json").stat().st_mtime))
    return pd.DataFrame(rows)


def automatic_checks(runs, ds_dir, names, expected_csv=None):
    """Plan 12.2. Returns (checks_df, runs_with_flags)."""
    ref_hash = read_hash(ds_dir)
    exp = pd.read_csv(expected_csv or CONFIG_DIR / "expected_runs.csv")
    train_v1 = yaml.safe_load((CONFIG_DIR / "train_v1.yaml").read_text())
    out = []
    runs = runs.copy()
    runs["flags"] = [[] for _ in range(len(runs))]
    for i, r in runs.iterrows():
        f = runs.at[i, "flags"]
        d = Path(r.dir)
        if not r.has_best or not r.has_last:
            f.append("missing checkpoint")
        if r.data_version == "v1" and r.dataset_hash != ref_hash:
            f.append("dataset hash differs from v1")
        sm = read_json(d / "summary.json", {}) or {}
        if sm and sm.get("class_names") and r.data_version == "v1" and list(sm["class_names"]) != list(names):
            f.append("class names differ")
        if r.config_version != CONFIG_VERSION:
            f.append("config version differs")
        args = yaml.safe_load((d / "args.yaml").read_text()) if (d / "args.yaml").exists() else {}
        allowed = set((BASELINES.get(r.model, {}).get("overrides") or {}).keys()) | {"batch", "seed", "pretrained"}
        for k in ("epochs", "imgsz", "optimizer", "lr0", "momentum", "warmup_epochs", "close_mosaic", "nbs"):
            if k in args and k not in allowed and args[k] != train_v1.get(k):
                f.append(f"{k}={args[k]} differs from train_v1")

        st = read_json(d / "run_status.json", {}) or {}
        if r.epochs_target and r.epochs_done < r.epochs_target and not st.get("early_stopped"):
            f.append(f"only {r.epochs_done}/{r.epochs_target} epochs")
        if r.status != "completed":
            f.append(f"status={r.status}")
        if sm:
            t = sm.get("test") or {}
            if t.get("split") != "test":
                f.append("summary test metrics not from split=test")
            vals = [t.get(k) for k in ("P", "R", "mAP50", "mAP5095")]
            if any(v is None or (isinstance(v, float) and not np.isfinite(v)) for v in vals):
                f.append("NaN/missing test metric")
        if r.gpu_mode == "2xT4" and r.gpus_with_load is not None and len(r.gpus_with_load) < 2:
            f.append("declared 2xT4 but gpu_log shows load on <2 GPUs")
        match = exp[(exp.model == r.model) & (exp.seed == r.seed) & (exp.init == r.init) &
                    (exp.data_version == r.data_version)]
        if match.empty:
            f.append("not in expected_runs.csv")
    dup = runs.groupby(["model", "seed", "init", "data_version"]).dir.transform("count") > 1
    for i in runs[dup].index:
        runs.at[i, "flags"].append("duplicate run (latest completed is used)")
    for r in runs.itertuples():
        out.append(dict(model=r.model, seed=r.seed, init=r.init, data_version=r.data_version, run_id=r.run_id,
                        status=r.status, result="PASS" if not r.flags else "FLAG", flags="; ".join(r.flags)))
    missing = []
    for e in exp.itertuples():
        if runs[(runs.model == e.model) & (runs.seed == e.seed) & (runs.init == e.init) &
                (runs.data_version == e.data_version)].empty:
            missing.append(dict(model=e.model, seed=e.seed, init=e.init, data_version=e.data_version, run_id=None,
                                status="missing", result="MISSING", flags=f"tier {e.tier} not found"))
    return pd.DataFrame(out + missing), runs


def pick_primary(runs, model, seed=42, data_version="v1", init=None):
    init = init or ("scratch" if model in BASELINES and not BASELINES[model].get("weights") else "pretrained")
    sub = runs[(runs.model == model) & (runs.seed == seed) & (runs.data_version == data_version) &
               (runs.init == init) & runs.has_best]
    if sub.empty:
        return None
    done = sub[sub.status == "completed"]
    return (done if len(done) else sub).sort_values("mtime").iloc[-1]


# ----------------------------------------------------------------------------- re-evaluation
def evaluate_run(run, ds_dir, data_yaml, names, out_root):
    """Fresh test evaluation in this session (same evaluator for every model)."""
    from .evaluate import run_val
    out = Path(out_root) / f"{run.model}_{run.run_id}"
    r = run_val(Path(run.dir) / "weights" / "best.pt", run.arch, data_yaml, "test", out, "test", plots=False)
    gts = load_split_gt(ds_dir, "test")
    preds = load_ultra_predictions(r["predictions"], len(names), valid_ids=gts.keys())
    stats = per_image_stats(preds, gts)
    s = summarize(stats, names)
    return dict(ultra=r, preds=preds, gts=gts, stats=stats, summary=s)


def rq3_metrics(ev, names, tags):
    el = set(zip(tags[tags.elongated].uid, tags[tags.elongated].k)) if len(tags) else set()
    lc = set(zip(tags[tags.low_contrast].uid, tags[tags.low_contrast].k)) if len(tags) else set()
    size = coco_size_ap(ev["preds"], ev["gts"], names)
    # A COCO size bucket with 0 GT cannot be scored: report it as "n/a (0 GT)", not as a silent NaN.
    ap = {k: (size.get(k) if size.get(f"n_GT_{k[-1]}", 1) else "n/a (0 GT)") for k in ("AP_S", "AP_M", "AP_L")}
    return dict(**ap, n_GT_S=size.get("n_GT_S"), n_GT_M=size.get("n_GT_M"), n_GT_L=size.get("n_GT_L"),
                recall_elongated=gt_recall(ev["preds"], ev["gts"], lambda u, k: (u, k) in el, EVAL["recall_conf"])["recall"],
                recall_low_contrast=gt_recall(ev["preds"], ev["gts"], lambda u, k: (u, k) in lc, EVAL["recall_conf"])["recall"],
                fp_per_bg_image=false_positives_per_bg_image(ev["preds"], ev["gts"], EVAL["recall_conf"])["fp_per_bg_image"])


def per_source(ev, names):
    rows = []
    for src in sorted({g["source"] for g in ev["gts"].values()}):
        ids = [u for u, g in ev["gts"].items() if g["source"] == src]
        s = summarize(ev["stats"], names, ids)
        if s:
            rows.append(dict(source=src, images=len(ids), mAP50=s["mAP50"], mAP5095=s["mAP5095"]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- FPS (official)
def official_fps(runs_sel, ds_dir, rounds=FPS["rounds"], iters=FPS["iters"], seed=0, log=print):
    """All models, one session, GPU 0, FP16, batch 1, 640. Random order per round."""
    import torch
    from .evaluate import latency_end2end, latency_inference
    gts = load_split_gt(ds_dir, "test")
    imgs = [g["file"] for g in list(gts.values())[:50]]
    rng = random.Random(seed)
    res = {r.model: dict(inf=[], e2e=[]) for r in runs_sel}
    order_log = []
    for k in range(rounds):
        order = list(runs_sel)
        rng.shuffle(order)
        order_log.append([r.model for r in order])
        for r in order:
            w = Path(r.dir) / "weights" / "best.pt"
            t = latency_inference(w, r.arch, iters=iters)
            res[r.model]["inf"].append(float(np.median(t)))
            t2 = latency_end2end(w, r.arch, imgs, iters=max(100, iters // 2))
            res[r.model]["e2e"].append(float(np.median(t2)))
            log(f"round {k + 1} {r.model}: {np.median(t):.2f} ms / e2e {np.median(t2):.2f} ms")
    rows = []
    for m, v in res.items():
        rows.append(dict(model=m, latency_inf_ms=np.median(v["inf"]), latency_inf_std=np.std(v["inf"]),
                         fps_inference=1000 / np.median(v["inf"]), latency_e2e_ms=np.median(v["e2e"]),
                         latency_e2e_std=np.std(v["e2e"]), fps_end2end=1000 / np.median(v["e2e"])))
    meta = dict(gpu=torch.cuda.get_device_name(0), precision="FP16" if FPS["half"] else "FP32", backend="PyTorch",
                batch=1, imgsz=FPS["imgsz"], warmup=FPS["warmup"], iters=iters, rounds=rounds, orders=order_log,
                session=time.strftime("%Y-%m-%d %H:%M:%S"))
    return pd.DataFrame(rows), meta


# ----------------------------------------------------------------------------- tables
def fmt_pct(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(100 * x, 1)


def table2(runs):
    rows = []
    for r in runs.itertuples():
        d = Path(r.dir)
        a = yaml.safe_load((d / "args.yaml").read_text()) if (d / "args.yaml").exists() else {}
        sm = read_json(d / "summary.json", {}) or {}
        info = read_json(d / "model_info.json", {}) or {}
        rows.append(dict(model=r.model, seed=r.seed, init=r.init, data=r.data_version,
                         framework=f"ultralytics {r.ultralytics}", pretrained=info.get("weights_source"),
                         transfer=(info.get("transfer") or {}).get("ratio"), epochs=r.epochs_done, imgsz=a.get("imgsz"),
                         batch=a.get("batch"), effective_batch=sm.get("effective_batch"), optimizer=a.get("optimizer"),
                         lr0=a.get("lr0"), momentum=a.get("momentum"), warmup=a.get("warmup_epochs"),
                         gpu=sm.get("gpu_mode"), amp=sm.get("amp_actual", a.get("amp")), status=r.status))
    return pd.DataFrame(rows)


def table3(evals, cx, fps, models=TABLE3_MODELS):
    rows = []
    for m in models:
        ev = evals.get(m)
        if ev is None:
            rows.append(dict(Model=m, P=NOT_RUN, R=NOT_RUN, **{"mAP@0.5": NOT_RUN, "mAP@0.5:0.95": NOT_RUN,
                                                               "Params (M)": "N/A", "GFLOPs": "N/A", "FPS": "N/A"}))
            continue
        s = ev["summary"]
        f = fps.set_index("model").fps_inference.get(m) if fps is not None and len(fps) else None
        tag = "" if ev.get("status") == "completed" else f" ({NOT_DONE})"
        rows.append(dict(Model=m + tag, P=fmt_pct(s["P"]), R=fmt_pct(s["R"]), **{
            "mAP@0.5": fmt_pct(s["mAP50"]), "mAP@0.5:0.95": fmt_pct(s["mAP5095"]),
            "Params (M)": cx.get(m, {}).get("params_M", "N/A"), "GFLOPs": cx.get(m, {}).get("gflops", "N/A"),
            "FPS": round(f) if f else "N/A"}))
    return pd.DataFrame(rows)


def table4(evals, names, key="AP50", models=TABLE3_MODELS):
    data = {}
    for m in models:
        ev = evals.get(m)
        col = {}
        for c in names:
            pc = (ev["summary"]["per_class"].get(c) if ev else None)
            col[c] = fmt_pct(pc[key]) if pc else ("N/A" if ev else NOT_RUN)
        col["mAP"] = fmt_pct(ev["summary"]["mAP50" if key == "AP50" else "mAP5095"]) if ev else NOT_RUN
        data[m] = col
    return pd.DataFrame(data)


def check_t3_t4(evals, names):
    bad = []
    for m, ev in evals.items():
        s = ev["summary"]
        for key, mk in (("AP50", "mAP50"), ("AP5095", "mAP5095")):
            vals = [v[key] for v in s["per_class"].values()]
            if vals and abs(np.mean(vals) - s[mk]) > 1e-6:
                bad.append((m, key))
    return bad


def table5(evals, cx, fps, rq3):
    from .dac_build import VARIANTS
    base = evals.get("YOLO11n")
    rows, skipped = [], []
    for m in ABLATION_MODELS:
        v = m.replace("-YOLO", "")
        spec = VARIANTS.get(v, dict(adown=[], c2fcib=[], cgdf=[]))
        ev = evals.get(m)
        row = dict(Model=m, ADown="✓" if spec["adown"] else "", C2fCIB="✓" if spec["c2fcib"] else "",
                   CGDF="✓" if spec["cgdf"] else "")
        if ev is None:
            skipped.append(m)       # not trained -> left out of the table (listed in df.attrs["not_trained"])
            continue
        s = ev["summary"]
        f = fps.set_index("model").fps_inference.get(m) if fps is not None and len(fps) else None
        row.update(P=fmt_pct(s["P"]), R=fmt_pct(s["R"]), mAP50=fmt_pct(s["mAP50"]), mAP5095=fmt_pct(s["mAP5095"]),
                   Params_M=cx.get(m, {}).get("params_M"), GFLOPs=cx.get(m, {}).get("gflops"),
                   FPS=round(f) if f else None, **{k: _rq3_cell(k, x) for k, x in (rq3.get(m) or {}).items()})
        if base is not None:
            b = base["summary"]
            row.update(**{f"Δ{k}": round(100 * (s[k] - b[k]), 2) for k in ("P", "R", "mAP50", "mAP5095")})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.attrs["not_trained"] = skipped
    if skipped:
        print("Bỏ khỏi bảng 5 (chưa train):", ", ".join(skipped))
    return df


def _rq3_cell(key, x):
    if isinstance(x, str):                       # e.g. "n/a (0 GT)"
        return x
    if key.startswith("n_GT"):
        return None if x is None else int(x)
    if key == "fp_per_bg_image":
        return None if x is None else round(x, 3)
    return fmt_pct(x)


def table6(t3_raw):
    """t3_raw: DataFrame with model, mAP5095, params_M, gflops, fps_inference, fps_end2end (numeric)."""
    df = t3_raw.dropna(subset=["mAP5095"]).copy()
    base = df[df.model == "YOLO11n"]
    b = base.iloc[0] if len(base) else None
    out = {}
    for name, cols, asc in (("accuracy", ["mAP5095"], [False]), ("lightness", ["params_M", "gflops"], [True, True]),
                            ("speed", ["fps_inference"], [False])):
        r = df.sort_values(cols, ascending=asc).reset_index(drop=True)
        r.insert(0, "rank", range(1, len(r) + 1))
        if b is not None:
            for c in ("mAP5095", "params_M", "gflops", "fps_inference"):
                r[f"Δ{c}_vs_YOLO11n"] = r[c] - b[c]
        out[name] = r
    return out


def table7(evals_by_seed, names):
    rows = []
    for m, d in evals_by_seed.items():
        for seed, ev in sorted(d.items()):
            s = ev["summary"]
            rows.append(dict(model=m, seed=seed, P=s["P"], R=s["R"], mAP50=s["mAP50"], mAP5095=s["mAP5095"]))
    df = pd.DataFrame(rows)
    if df.empty:
        return df, df
    agg = df.groupby("model")[["P", "R", "mAP50", "mAP5095"]].agg(["mean", "std", "min", "max", "count"])
    return df, agg


def welch(a, b):
    try:
        from scipy.stats import ttest_ind
        t = ttest_ind(a, b, equal_var=False)
        return dict(t=float(t.statistic), p=float(t.pvalue), n_a=len(a), n_b=len(b),
                    note="descriptive only: n is very small")
    except Exception as e:  # noqa: BLE001
        return dict(error=str(e))


def xdomain_eval(weights, arch, ds_dir, names_model):
    """Class-agnostic AP@0.5 and image-level AUC defect/non-defect on a cross-domain test set."""
    from sklearn.metrics import roc_auc_score
    from .evaluate import load_model
    gts = load_split_gt(ds_dir, "test")
    m = load_model(weights, arch)
    preds = {}
    for u, g in gts.items():
        r = m.predict(g["file"], conf=EVAL["conf"], iou=EVAL["iou"], imgsz=EVAL["imgsz"], max_det=EVAL["max_det"],
                      verbose=False, device=0)[0]
        b = r.boxes
        if b is None or len(b) == 0:
            continue
        preds[u] = (np.zeros(len(b), int), b.conf.cpu().numpy(), b.xyxy.cpu().numpy())
    gts0 = {u: dict(g, cls=np.zeros_like(g["cls"])) for u, g in gts.items()}
    stats = per_image_stats(preds, gts0, class_agnostic=True)
    s = summarize(stats, ["defect"])
    y = np.array([int(len(g["cls"]) > 0) for g in gts.values()])
    sc = np.array([float(preds[u][1].max()) if u in preds else 0.0 for u in gts])
    auc = float(roc_auc_score(y, sc)) if y.min() != y.max() else None
    return dict(AP50_class_agnostic=s["mAP50"] if s else None, AP5095_class_agnostic=s["mAP5095"] if s else None,
                image_auc=auc, n_images=len(gts), n_defect_images=int(y.sum()))
