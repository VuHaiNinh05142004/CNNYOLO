"""Parts A-I of every training notebook (plan section 8). Notebooks call these one per cell."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pandas as pd

from . import __version__ as FC_VERSION
from . import env as envm
from .config import CONFIG_VERSION, DATASET_DIRNAME, EVAL, WORK
from .dataset_io import dataset_hash, find_dataset, load_split_gt, names_of, read_hash, runtime_yaml
from .evaluate import (complexity, copy_file, draw, error_examples, latency_end2end, latency_inference,
                       recompute, run_val, speed_summary)
from .metrics import coco_size_ap, false_positives_per_bg_image, gt_recall, image_level_roc
from .plots import image_grid, learning_curves, roc_plot, show_png
from .runs import discover_runs, new_run_id, read_json, results_rows, run_dir, set_status, write_json
from .train import (actual_train_args, amp_status_from_log, full_train, model_entry, precheck, prepare_source,
                    resume_test, resume_train, smoke_test)

DEFAULT_LADDER = [32, 16, 8, 4]


def show(x):
    try:
        from IPython.display import display
        display(x)
    except Exception:
        print(x)


class Ctx(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


def _ultra_settings():
    try:
        from ultralytics import settings
        for k in ("wandb", "mlflow", "comet", "clearml", "neptune", "dvc", "raytune", "hub", "tensorboard"):
            try:
                settings.update({k: False})
            except Exception:
                pass
    except Exception:
        pass


def _locate_resume(model, seed, init, data_version, resume_from):
    if resume_from:
        p = Path(resume_from)
        cards = [p] if (p / "run_card.json").exists() else [c.parent for c in p.rglob("run_card.json")]
        cards = [c for c in cards if (read_json(c / "run_card.json", {}) or {}).get("model") == model]
        if not cards:
            raise FileNotFoundError(f"No run_card.json for {model} under {resume_from}")
        return sorted(cards, key=lambda c: c.stat().st_mtime)[-1]
    cands = []
    for d in discover_runs():
        card = read_json(d / "run_card.json", {}) or {}
        st = (read_json(d / "run_status.json", {}) or {}).get("status")
        if (card.get("model") == model and int(card.get("seed", -1)) == int(seed) and card.get("init") == init
                and card.get("data_version") == data_version and st != "completed"
                and (d / "weights" / "last.pt").exists()):
            cands.append(d)
    if not cands:
        raise FileNotFoundError("MODE='resume' but no interrupted run with weights/last.pt was found in inputs. "
                                "Attach the previous notebook version output or set RESUME_FROM.")
    return sorted(cands, key=lambda c: (c / "weights" / "last.pt").stat().st_mtime)[-1]


# ----------------------------------------------------------------------------- Part A
def setup(model, seed=42, init="pretrained", data_version="v1", mode="full", resume_from=None, n_gpu=None,
          batch_ladder=None, notes=""):
    assert mode in ("smoke", "full", "resume"), mode
    v = envm.ensure_ultralytics()
    _ultra_settings()
    envm.setup_assets()
    try:
        envm.resolve_weights("yolo11n.pt")  # Ultralytics' AMP check loads it from the job cwd
    except FileNotFoundError as e:
        print("WARNING:", e)
    import torch
    entry = model_entry(model)
    root = find_dataset(DATASET_DIRNAME)
    if root is None:
        raise FileNotFoundError(f"Attach the output of 01_prepare_dataset (folder '{DATASET_DIRNAME}').")
    ds_dir = root if data_version == "v1" else root / data_version
    if not (ds_dir / "data.yaml").exists():
        raise FileNotFoundError(f"{ds_dir}/data.yaml missing (data_version={data_version})")
    data_yaml = runtime_yaml(ds_dir, data_version)
    avail = torch.cuda.device_count()
    n_gpu = n_gpu or min(2, max(avail, 1))
    ladder = list(batch_ladder or entry.get("batch_ladder") or DEFAULT_LADDER)
    if mode == "resume":
        prev = _locate_resume(model, seed, init, data_version, resume_from)
        card = read_json(prev / "run_card.json")
        rdir = Path(card["run_dir"])
        if prev.resolve() != rdir.resolve():
            shutil.copytree(prev, rdir, dirs_exist_ok=True)
        run_id = card["run_id"]
        print(f"resuming {rdir} (copied from {prev})")
    else:
        run_id = new_run_id()
        rdir = run_dir(model, data_version, seed, init, run_id)
    card = dict(model=model, display_name=entry.get("display", model), arch=entry["arch"], kind=entry["kind"],
                variant=entry.get("variant"), seed=int(seed), init=init, data_version=data_version,
                dataset_hash=read_hash(ds_dir), config_version=CONFIG_VERSION, run_id=run_id, run_dir=str(rdir),
                n_gpu_planned=n_gpu, gpus_available=avail, batch_ladder=ladder, ultralytics=v,
                fabric_common=FC_VERSION, mode=mode, nms_free=bool(entry.get("nms_free")),
                entry_note=entry.get("note", ""), notes=notes,
                arch_overrides=entry.get("overrides") or {}, created=time.strftime("%Y-%m-%d %H:%M:%S"))
    if not (rdir / "run_card.json").exists():
        write_json(rdir / "run_card.json", card)
    else:
        old = read_json(rdir / "run_card.json")
        old.setdefault("sessions", []).append(dict(mode=mode, time=card["created"], n_gpu=n_gpu))
        write_json(rdir / "run_card.json", old)
        card = old
    if not (rdir / "run_status.json").exists():
        set_status(rdir, "planned")
    ctx = Ctx(model=model, entry=entry, seed=int(seed), init=init, data_version=data_version, mode=mode,
              ds_dir=ds_dir, data_yaml=data_yaml, rdir=rdir, n_gpu=n_gpu, ladder=ladder, card=card,
              names=names_of(ds_dir), arch=entry["arch"])
    show(pd.DataFrame([{k: card[k] for k in ("model", "display_name", "arch", "kind", "variant", "seed", "init",
                                              "data_version", "config_version", "run_id", "n_gpu_planned",
                                              "batch_ladder", "ultralytics")}]).T.rename(columns={0: "value"}))
    return ctx


# ----------------------------------------------------------------------------- Part B
def part_b_environment(ctx, verify_hash=True):
    info = envm.collect_env()
    info["dataset_dir"] = str(ctx.ds_dir)
    info["dataset_hash_file"] = read_hash(ctx.ds_dir)
    if verify_hash:
        h = dataset_hash(ctx.ds_dir)
        info["dataset_hash_recomputed"] = h
        info["dataset_hash_ok"] = h == info["dataset_hash_file"]
    write_json(ctx.rdir / "env.json", info)
    rows = {k: v for k, v in info.items() if k != "gpus"}
    show(pd.DataFrame([rows]).T.rename(columns={0: "value"}))
    if info.get("gpus"):
        show(pd.DataFrame(info["gpus"]))
    problems = []
    if not info.get("gpu_count"):
        problems.append("no GPU visible - choose Accelerator: GPU T4 x2")
    elif info["gpu_count"] < 2:
        problems.append(f"only {info['gpu_count']} GPU visible; the run will be recorded as 1xT4")
    if verify_hash and not info["dataset_hash_ok"]:
        problems.append("dataset hash mismatch - the attached dataset is not the frozen v1")
    for p in problems:
        print("WARNING:", p)
    return info


# ----------------------------------------------------------------------------- Part C
def part_c_model(ctx, force=False):
    ctx.src = prepare_source(ctx.entry, ctx.init, ctx.rdir / "cfg")
    rep = precheck(ctx.entry, ctx.src, ctx.data_yaml, ctx.rdir)
    rep.update(model_src=ctx.src["model_src"], weights_source=ctx.src["weights_source"],
               weights_sha256=ctx.src["weights_sha256"])
    write_json(ctx.rdir / "model_info.json", rep)
    show(pd.DataFrame([{k: v for k, v in rep.items() if k not in ("names", "loss_items")}]).T.rename(columns={0: "value"}))
    if not rep["ok"] and not force:
        raise RuntimeError("Pre-check failed (see table). Fix before training or call with force=True.")
    return rep


# ----------------------------------------------------------------------------- Part D
def part_d_checks(ctx, run_smoke=True, run_resume_test=True):
    checks = dict(precheck=read_json(ctx.rdir / "model_info.json"))
    if ctx.mode == "resume":
        print("MODE=resume: smoke/resume tests skipped (they ran in the first session).")
        return checks
    if run_smoke:
        logger = envm.GPULogger(ctx.rdir / "gpu_log_smoke.csv", interval=5).start()
        for b in ctx.ladder:
            rep = smoke_test(ctx.entry, ctx.src, ctx.data_yaml, ctx.rdir, ctx.seed, ctx.n_gpu, b)
            if rep["ok"] or not rep["oom"]:
                break
            print(f"smoke OOM at batch={b}, trying the next size")
        logger.stop()
        rep["gpu_util"] = (logger.summary().to_dict("records") if logger.summary() is not None else None)
        checks["smoke"] = rep
        ctx.ladder = [b for b in ctx.ladder if b <= rep["batch"]]
        if rep.get("t_epoch_full_s"):
            gh = rep["t_epoch_full_s"] * 100 * 1.1 / 3600
            checks["budget"] = dict(t_epoch_s=round(rep["t_epoch_full_s"], 1), gpu_hours_100ep=round(gh, 2),
                                    needs_multi_session=gh > 11)
    if run_resume_test:
        checks["resume_test"] = resume_test(ctx.entry, ctx.src, ctx.data_yaml, ctx.rdir, ctx.seed,
                                            batch=min(8, ctx.ladder[0]))
    write_json(ctx.rdir / "checks.json", checks)
    flat = {f"smoke.{k}": v for k, v in (checks.get("smoke") or {}).items() if k != "gpu_util"}
    flat.update({f"resume_test.{k}": v for k, v in (checks.get("resume_test") or {}).items()})
    flat.update({f"budget.{k}": v for k, v in (checks.get("budget") or {}).items()})
    show(pd.DataFrame([flat]).T.rename(columns={0: "value"}))
    if checks.get("smoke", {}).get("gpu_util"):
        show(pd.DataFrame(checks["smoke"]["gpu_util"]))
    return checks


def part_d_train(ctx):
    if ctx.mode == "smoke":
        print("MODE=smoke: full training skipped.")
        return read_json(ctx.rdir / "run_status.json")
    logger = envm.GPULogger(ctx.rdir / f"gpu_log_{time.strftime('%Y%m%d-%H%M')}.csv", interval=60).start()
    try:
        if ctx.mode == "resume":
            st = resume_train(ctx.entry, ctx.src, ctx.data_yaml, ctx.rdir, ctx.seed, ctx.n_gpu, ctx.ladder[0])
        else:
            st = full_train(ctx.entry, ctx.src, ctx.data_yaml, ctx.rdir, ctx.seed, ctx.n_gpu, ctx.ladder)
    finally:
        logger.stop()
    util = logger.summary()
    if util is not None:
        show(util)
        used = set(util[util["mean"] > 5]["index"].tolist())
        st["gpus_with_load"] = sorted(int(i) for i in used)
        write_json(ctx.rdir / "run_status.json", st)
    print("status:", st["status"], "| epochs:", st.get("epochs_done"), "/", st.get("epochs_target"))
    if (ctx.rdir / "results.csv").exists():
        learning_curves(ctx.rdir / "results.csv", ctx.rdir / "plots" / "learning_curves.png", ctx.model)
    return st


# ----------------------------------------------------------------------------- Part E / F
def ready(ctx):
    """True when a best.pt exists (completed or interrupted run) - Parts E-I are skipped otherwise."""
    ok = (ctx.rdir / "weights" / "best.pt").exists()
    if not ok:
        print(f"No weights/best.pt in {ctx.rdir} (MODE={ctx.mode}) - evaluation parts skipped.")
    return ok


def _best(ctx):
    b = ctx.rdir / "weights" / "best.pt"
    if not b.exists():
        raise FileNotFoundError(f"{b} not found - training not finished")
    return b


def part_e_validation(ctx):
    best = _best(ctx)
    r = run_val(best, ctx.arch, ctx.data_yaml, "val", ctx.rdir, "val")
    own = recompute(r["predictions"], ctx.ds_dir, "val", ctx.names) if r["predictions"] else None
    ctx.vis_conf = own["summary"]["conf_at_max_f1"] if own else EVAL["vis_conf"]
    out = dict(ultralytics={k: v for k, v in r.items() if k not in ("predictions",)},
               own=own["summary"] if own else None, conf_at_max_f1_val=ctx.vis_conf)
    write_json(ctx.rdir / "val_metrics.json", out)
    show(pd.DataFrame(r["per_class"]).T)
    for f in ("results.png",):
        show_png(ctx.rdir / f)
    for f in ("PR_curve.png", "BoxPR_curve.png", "F1_curve.png", "BoxF1_curve.png", "confusion_matrix.png",
              "confusion_matrix_normalized.png"):
        show_png(Path(r["save_dir"]) / f, width=700)
    print(f"confidence at max mean-F1 on validation = {ctx.vis_conf:.3f} (used for pictures)")
    return out


def part_f_test(ctx):
    best = _best(ctx)
    r = run_val(best, ctx.arch, ctx.data_yaml, "test", ctx.rdir, "test")
    pj = copy_file(r["predictions"], ctx.rdir / "predictions_test.json")
    own = recompute(pj, ctx.ds_dir, "test", ctx.names)
    s = own["summary"]
    aucs, curves = image_level_roc(own["preds"], own["gts"], ctx.names)
    extra = dict(roc_auc_image_level=aucs,
                 size_ap=coco_size_ap(own["preds"], own["gts"], ctx.names),
                 fp_per_bg_image=false_positives_per_bg_image(own["preds"], own["gts"], EVAL["recall_conf"]))
    if ctx.data_version == "v1":
        from .analysis import hard_case_tags
        tags = hard_case_tags(ctx.ds_dir, "test")
        if len(tags):
            el = set(zip(tags[tags.elongated].uid, tags[tags.elongated].k))
            lc = set(zip(tags[tags.low_contrast].uid, tags[tags.low_contrast].k))
            extra["recall_elongated"] = gt_recall(own["preds"], own["gts"], lambda u, k: (u, k) in el, EVAL["recall_conf"])
            extra["recall_low_contrast"] = gt_recall(own["preds"], own["gts"], lambda u, k: (u, k) in lc, EVAL["recall_conf"])
    diff = {k: round(s[k] - r[k], 5) for k in ("P", "R", "mAP50", "mAP5095")}
    out = dict(split="test", ultralytics={k: v for k, v in r.items() if k != "predictions"}, own=s,
               own_minus_ultralytics=diff, **extra)
    write_json(ctx.rdir / "test_metrics.json", out)
    pc = pd.DataFrame(s["per_class"]).T
    pc.to_csv(ctx.rdir / "test_per_class.csv")
    show(pd.DataFrame([dict(source="own evaluator", **{k: s[k] for k in ("P", "R", "mAP50", "mAP5095")}),
                       dict(source="ultralytics val", **{k: r[k] for k in ("P", "R", "mAP50", "mAP5095")})]))
    show(pc)
    show(pd.DataFrame([aucs]).T.rename(columns={0: "image-level ROC-AUC"}))
    if curves:
        roc_plot(curves, aucs, ctx.rdir / "plots" / "roc_test.png", f"{ctx.model} - image-level ROC (test)")
    for f in ("PR_curve.png", "BoxPR_curve.png", "confusion_matrix.png"):
        show_png(Path(r["save_dir"]) / f, width=700)
    if max(abs(v) for v in diff.values()) > 0.001:
        print("NOTE: own evaluator differs from Ultralytics by >0.001 on some metric:", diff)
    ctx.test = own
    return out


# ----------------------------------------------------------------------------- Part G
def part_g_performance(ctx, iters=200):
    best = _best(ctx)
    cx = complexity(best, ctx.arch)
    t_inf = speed_summary(latency_inference(best, ctx.arch, iters=iters))
    gts = ctx.test["gts"] if ctx.test else load_split_gt(ctx.ds_dir, "test")
    imgs = [g["file"] for g in list(gts.values())[:50]]
    t_e2e = speed_summary(latency_end2end(best, ctx.arch, imgs, iters=max(100, iters // 2)))
    out = dict(reference_only=True, note="Official FPS is measured again in 09 in one session on one T4",
               **cx, inference_fp16=t_inf, end2end_fp16=t_e2e)
    write_json(ctx.rdir / "perf_local.json", out)
    show(pd.DataFrame([dict(**cx, fps_inference=t_inf["fps"], fps_end2end=t_e2e["fps"])]).T.rename(columns={0: "value"}))
    return out


# ----------------------------------------------------------------------------- Part H
def part_h_visuals(ctx, n_err=4):
    from .analysis import fixed_vis_ids
    own = ctx.test
    if own is None:
        raise RuntimeError("run part_f_test first")
    conf = ctx.vis_conf or EVAL["vis_conf"]
    ids = fixed_vis_ids(ctx.ds_dir)
    (ctx.rdir / "plots" / "examples").mkdir(parents=True, exist_ok=True)
    write_json(ctx.rdir / "plots" / "examples" / "vis_ids.json", ids)
    ims = [draw(own["gts"][u]["file"], own["gts"][u], own["preds"].get(u), conf, ctx.names) for u in ids]
    image_grid(ims, ids, 4, ctx.rdir / "plots" / "examples" / "fixed12.png")
    fn, fp = error_examples(own["preds"], own["gts"], conf, n_err)
    for tag, lst in (("missed", fn), ("false_alarm", fp)):
        if lst:
            ims = [draw(own["gts"][u]["file"], own["gts"][u], own["preds"].get(u), conf, ctx.names) for u in lst]
            print(f"{tag}: {lst}")
            image_grid(ims, lst, 4, ctx.rdir / "plots" / "examples" / f"{tag}.png")
    return dict(fixed=ids, missed=fn, false_alarm=fp, conf=conf)


# ----------------------------------------------------------------------------- Part I
def part_i_export(ctx):
    rd = ctx.rdir
    st = read_json(rd / "run_status.json", {})
    args = actual_train_args(rd)
    test = read_json(rd / "test_metrics.json", {}) or {}
    val = read_json(rd / "val_metrics.json", {}) or {}
    perf = read_json(rd / "perf_local.json", {}) or {}
    info = read_json(rd / "model_info.json", {}) or {}
    attempts = read_json(rd / "attempts.json", []) or []
    last_log = attempts[-1]["log"] if attempts else None
    acc = None
    if args.get("batch") and args.get("nbs"):
        acc = max(round(args["nbs"] / args["batch"]), 1)
    card = ctx.card
    summary = dict(model=ctx.model, display_name=card.get("display_name"), arch=ctx.arch, kind=card.get("kind"),
                   variant=card.get("variant"), arch_version=f"ultralytics {card.get('ultralytics')}",
                   config_version=card.get("config_version"), data_version=ctx.data_version,
                   dataset_hash=card.get("dataset_hash"), seed=ctx.seed, init=ctx.init, run_id=card.get("run_id"),
                   status=st.get("status"), epochs_done=results_rows(rd), epochs_target=args.get("epochs"),
                   gpu_mode=f"{st.get('n_gpu', card.get('n_gpu_planned'))}xT4",
                   gpus_with_load=st.get("gpus_with_load"), batch=args.get("batch"), nbs=args.get("nbs"),
                   accumulate=acc, effective_batch=(args.get("batch") or 0) * (acc or 1),
                   optimizer=args.get("optimizer"), lr0=args.get("lr0"), momentum=args.get("momentum"),
                   warmup_epochs=args.get("warmup_epochs"), amp_config=args.get("amp"),
                   amp_actual=amp_status_from_log(last_log) if last_log else None,
                   weights_source=info.get("weights_source"), transfer=info.get("transfer"),
                   class_names=ctx.names, val=(val.get("own") or {}),
                   test=dict(split="test", **{k: (test.get("own") or {}).get(k) for k in ("P", "R", "mAP50", "mAP5095")},
                             per_class=(test.get("own") or {}).get("per_class")),
                   params=perf.get("params"), gflops=perf.get("gflops"),
                   fps_reference=(perf.get("inference_fp16") or {}).get("fps"),
                   written=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(rd / "summary.json", summary)
    show(pd.DataFrame([{k: v for k, v in summary.items() if k not in ("test", "val", "class_names", "transfer")}]).T)
    files = sorted(str(p.relative_to(rd)) for p in rd.rglob("*") if p.is_file() and "_jobs" not in p.parts)
    print(f"{len(files)} files in {rd}")
    return summary
