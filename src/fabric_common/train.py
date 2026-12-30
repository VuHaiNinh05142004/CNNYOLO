"""Training orchestration: pre-checks, smoke test, resume test, full DDP run with OOM ladder.

Training always runs in a child process started from the notebook:
    1 GPU : python train_job.py spec.json
    2 GPUs: python -m torch.distributed.run --nproc_per_node 2 train_job.py spec.json
so custom modules are importable in every DDP rank and the log streams into the notebook cell.
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml

from .config import BASELINES, CONFIG_DIR, PKG_DIR, WORK
from .runs import results_rows, set_status, write_json

PROGRESS_RE = re.compile(r"\d+%\|")


# ----------------------------------------------------------------------------- protocol
def protocol_overrides(extra=None):
    ov = {}
    for f in ("train_v1.yaml", "aug_v1.yaml"):
        ov.update(yaml.safe_load((CONFIG_DIR / f).read_text()))
    ov.update(extra or {})
    return ov


def model_entry(model_name):
    """Registry entry for a baseline name or a DAC variant name (e.g. 'DAC-YOLO')."""
    if model_name in BASELINES:
        e = dict(BASELINES[model_name])
        e.update(name=model_name, kind="baseline", variant=None)
        return e
    from .dac_build import MODEL_NAME
    inv = {v: k for k, v in MODEL_NAME.items()}
    if model_name in inv:
        return dict(name=model_name, kind="dac", variant=inv[model_name], arch="yolo", weights="yolo11n.pt",
                    yaml=None, overrides={})
    from .paper_build import MODEL_NAME as PAPER_MODEL_NAME
    paper_inv = {v: k for k, v in PAPER_MODEL_NAME.items()}
    if model_name in paper_inv:
        return dict(name=model_name, kind="paper", variant=paper_inv[model_name], arch="yolo", weights="yolo11n.pt",
                    yaml=None, overrides={})
    raise KeyError(model_name)


def prepare_source(entry, init, cfg_dir, log=print):
    """Decide what Ultralytics loads. Returns dict(model_src, pretrained, weights_source, weights_sha256)."""
    from .env import resolve_weights, sha256
    if entry["kind"] in ("dac", "paper"):
        from .dac_build import variant_yaml
        if entry["kind"] == "paper":
            from .paper_build import variant_yaml
        y = variant_yaml(entry["variant"], cfg_dir)
        if init == "pretrained":
            w, how = resolve_weights("yolo11n.pt", log)
            return dict(model_src=str(y), pretrained=w, weights_source=f"yolo11n.pt ({how}) partial transfer",
                        weights_sha256=sha256(w) if Path(w).exists() else None)
        return dict(model_src=str(y), pretrained=False, weights_source="scratch", weights_sha256=None)
    if init == "pretrained" and entry.get("weights"):
        w, how = resolve_weights(entry["weights"], log)
        return dict(model_src=w, pretrained=True, weights_source=f"{entry['weights']} ({how})",
                    weights_sha256=sha256(w) if Path(w).exists() else None)
    if init == "pretrained" and not entry.get("weights"):
        log(f"{entry['name']}: no official checkpoint -> training from scratch ({entry.get('note', '')})")
    return dict(model_src=entry["yaml"], pretrained=False, weights_source="scratch", weights_sha256=None)


def make_spec(entry, src, data_yaml, project, name, seed, n_gpu, batch, extra=None, resume_ckpt=None,
              interrupt_after=None):
    ov = protocol_overrides(entry.get("overrides"))
    ov.update(data=str(data_yaml), project=str(project), name=name, seed=int(seed), batch=int(batch),
              device=",".join(str(i) for i in range(n_gpu)) if n_gpu > 1 else "0",
              pretrained=src["pretrained"])
    ov.update(extra or {})
    return dict(arch=entry["arch"], kind=entry["kind"], variant=entry.get("variant"),
                paper_variant=entry.get("variant") if entry.get("kind") == "paper" else None,
                model_src=src["model_src"], overrides=ov,
                resume_ckpt=str(resume_ckpt) if resume_ckpt else None, interrupt_after=interrupt_after)


# ----------------------------------------------------------------------------- child process
def train_entry(spec):
    """Runs inside the child process (every DDP rank)."""
    os.environ.setdefault("WANDB_MODE", "disabled")
    from ultralytics import RTDETR, YOLO
    Model = RTDETR if spec["arch"] == "rtdetr" else YOLO
    trainer = None
    if spec.get("variant"):
        if spec.get("kind") == "paper" or spec.get("paper_variant"):
            from fabric_common.paper_build import PaperTrainer
            trainer = PaperTrainer
        else:
            from fabric_common.dac_build import DACTrainer
            trainer = DACTrainer
    ov = dict(spec["overrides"])
    if spec.get("kind") == "paper" or spec.get("paper_variant"):
        # The custom paper graphs are not safe with Ultralytics' automatic NHWC
        # conversion on the T4 protocol used by the source notebook.
        ov["channels_last"] = False

    def interrupt(tr):
        if spec.get("interrupt_after") and tr.epoch + 1 >= int(spec["interrupt_after"]):
            raise RuntimeError("INTENTIONAL_INTERRUPT (resume test)")

    if spec.get("resume_ckpt"):
        m = Model(spec["resume_ckpt"])
        kw = {k: ov[k] for k in ("device", "batch", "workers", "channels_last") if k in ov}
        m.train(trainer=trainer, resume=True, **kw)
    else:
        m = Model(spec["model_src"])
        if spec.get("interrupt_after"):
            m.add_callback("on_fit_epoch_end", interrupt)
        m.train(trainer=trainer, **ov)


JOB_TEMPLATE = """import json, sys
sys.path.insert(0, {pkg_parent!r})
from fabric_common.train import train_entry
train_entry(json.load(open(sys.argv[1])))
"""


def launch(spec, n_gpu, job_dir, tag, echo=True, log=print):
    """Start the child process, stream filtered output, return (returncode, log_path, tail)."""
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    spec_path = job_dir / f"{tag}.json"
    spec_path.write_text(json.dumps(spec, indent=2, default=str))
    script = job_dir / "train_job.py"
    script.write_text(JOB_TEMPLATE.format(pkg_parent=str(PKG_DIR.parent)))
    if n_gpu > 1:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(n_gpu),
               "--master_port", str(random.randint(20000, 40000)), str(script), str(spec_path)]
    else:
        cmd = [sys.executable, str(script), str(spec_path)]
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", WANDB_MODE="disabled")
    # Ultralytics' select_device() in the notebook process may have narrowed CUDA_VISIBLE_DEVICES; reset it.
    env["CUDA_VISIBLE_DEVICES"] = (env.get("FABRIC_SINGLE_GPU", "0") if n_gpu == 1
                                   else ",".join(str(i) for i in range(n_gpu)))
    wdir = WORK / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    log_path = job_dir / f"{tag}.log"
    tail = []
    t0 = time.time()
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                env=env, cwd=str(wdir))
        for line in proc.stdout:
            lf.write(line if line.endswith("\n") else line + "\n")
            s = line.rstrip()
            tail = (tail + [s])[-200:]
            if echo and s and (not PROGRESS_RE.search(s) or "100%|" in s):
                print(s[-300:], flush=True)
        rc = proc.wait()
    log(f"[{tag}] exit code {rc} after {(time.time() - t0) / 60:.1f} min - log: {log_path}")
    return rc, log_path, tail


def is_oom(tail):
    return any("out of memory" in s.lower() or "outofmemoryerror" in s.lower() for s in tail)


# ----------------------------------------------------------------------------- notebook-side steps
def trainer_class(entry):
    if entry["kind"] == "dac":
        from .dac_build import DACTrainer
        return DACTrainer
    if entry["kind"] == "paper":
        from .paper_build import PaperTrainer
        return PaperTrainer
    if entry["arch"] == "rtdetr":
        from ultralytics.models.rtdetr.train import RTDETRTrainer
        return RTDETRTrainer
    from ultralytics.models.yolo.detect import DetectionTrainer
    return DetectionTrainer

def _loss_items_to_list(items):
    """loss items -> list[float]; handles tensor / dict / list (ultralytics 8.4 returns a dict)."""
    if items is None:
        return []
    if isinstance(items, dict):
        items = list(items.values())
    if torch.is_tensor(items):
        return [float(x) for x in items.detach().flatten().cpu()]
    out = []
    for v in items:
        if torch.is_tensor(v):
            out.extend(float(x) for x in v.detach().flatten().cpu())
        else:
            out.append(float(v))
    return out

def precheck(entry, src, data_yaml, rdir, batch=4, log=print):
    """Checks 1-4 of plan 7.4 on GPU 0: build, nc, forward, loss, backward, finite values."""
    import torch
    from ultralytics import RTDETR, YOLO
    from ultralytics.utils.torch_utils import get_flops, get_num_params
    rep = dict(ok=False)
    Trainer = trainer_class(entry)
    ov = protocol_overrides(entry.get("overrides"))
    ov.update(model=src["model_src"], data=str(data_yaml), device=0, batch=batch, epochs=1, workers=0,
              project=str(rdir), name="precheck", exist_ok=True, plots=False, pretrained=src["pretrained"],
              amp=False)
    tr = Trainer(overrides=ov)
    M = RTDETR if entry["arch"] == "rtdetr" else YOLO
    m = M(src["model_src"])
    weights = m.model if getattr(m, "ckpt", None) else None
    model = tr.get_model(cfg=m.model.yaml, weights=weights, verbose=False)
    tr.model = model
    tr.set_model_attributes()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rep["nc_head"] = int(getattr(model.model[-1], "nc", -1))
    rep["nc_data"] = int(tr.data["nc"])
    rep["names"] = tr.data["names"]
    rep["params"] = int(get_num_params(model))
    rep["gflops_640"] = float(get_flops(model, 640))
    if weights is not None:
        own, sd = model.state_dict(), weights.float().state_dict()
        n = sum(1 for k, v in sd.items() if k in own and own[k].shape == v.shape)
        rep["transfer"] = dict(transferred=n, total=len(own), ratio=round(n / max(len(own), 1), 4))
    elif (Path(rdir) / "precheck" / "transfer.json").exists():
        rep["transfer"] = json.loads((Path(rdir) / "precheck" / "transfer.json").read_text())
    model = model.to(dev).train()
    for p in model.parameters():
        p.requires_grad_(True)
    train_path = tr.data["train"] if isinstance(tr.data, dict) and "train" in tr.data else tr.trainset
    ds = tr.build_dataset(train_path, mode="train", batch=batch)
    b = ds.collate_fn([ds[i] for i in range(min(batch, len(ds)))])
    tr.device = dev
    b = tr.preprocess_batch(b)
    for k in ("cls", "bboxes", "batch_idx"):
        if k in b and torch.is_tensor(b[k]):
            b[k] = b[k].to(dev)
    out = model.loss(b)
    loss = out[0] if isinstance(out, (tuple, list)) else out
    loss = loss.sum() if loss.ndim else loss
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    rep["loss"] = float(loss.detach())
    rep["loss_items"] = _loss_items_to_list(out[1] if isinstance(out, (tuple, list)) and len(out) > 1 else None)
    rep["loss_finite"] = bool(torch.isfinite(loss).item())
    rep["grads_finite"] = bool(all(torch.isfinite(g).all().item() for g in grads))
    rep["n_params_with_grad"] = len(grads)
    model.eval()
    with torch.no_grad():
        y = model(b["img"][:1])
    rep["forward_eval_ok"] = y is not None
    rep["ok"] = rep["loss_finite"] and rep["grads_finite"] and rep["nc_head"] == rep["nc_data"]
    del model, m, tr
    torch.cuda.empty_cache()
    return rep


def epoch_time_from(results_csv, fraction=1.0):
    import pandas as pd
    try:
        df = pd.read_csv(results_csv)
        df.columns = [c.strip() for c in df.columns]
        if "time" in df.columns and len(df) >= 2:
            return float(df["time"].diff().iloc[1:].mean()) / fraction
    except Exception:
        pass
    return None


def smoke_test(entry, src, data_yaml, rdir, seed, n_gpu, batch, fraction=0.1, epochs=2, log=print):
    """Check 5-7: short DDP run, validation, checkpoint reload. Returns report dict."""
    sdir = Path(rdir) / "smoke"
    shutil.rmtree(sdir, ignore_errors=True)
    spec = make_spec(entry, src, data_yaml, rdir, "smoke", seed, n_gpu, batch,
                     extra=dict(epochs=epochs, fraction=fraction, plots=False, close_mosaic=0))
    t0 = time.time()
    rc, lp, tail = launch(spec, n_gpu, Path(rdir) / "_jobs", "smoke", log=log)
    rep = dict(returncode=rc, wall_min=round((time.time() - t0) / 60, 2), n_gpu=n_gpu, batch=batch,
               oom=is_oom(tail), log=str(lp))
    rep["epochs_done"] = results_rows(sdir)
    rep["t_epoch_full_s"] = epoch_time_from(sdir / "results.csv", fraction)
    best = sdir / "weights" / "best.pt"
    rep["best_exists"] = best.exists()
    if best.exists():
        rep["reload_identical"] = reload_check(best, entry["arch"], data_yaml)
    rep["ok"] = rc == 0 and rep["epochs_done"] == epochs and rep["best_exists"]
    return rep


def reload_check(weights, arch, data_yaml):
    """Predict the same image twice from a freshly loaded checkpoint; outputs must match."""
    import numpy as np
    from ultralytics import RTDETR, YOLO
    d = yaml.safe_load(Path(data_yaml).read_text())
    first = (Path(d["path"]) / Path(d["val"])).read_text().split()[0]
    img = str(Path(d["path"]) / first.lstrip("./"))
    M = RTDETR if arch == "rtdetr" else YOLO
    outs = []
    for _ in range(2):
        r = M(str(weights)).predict(img, conf=0.001, verbose=False, device=0)[0]
        outs.append(r.boxes.data.cpu().numpy() if r.boxes is not None else np.zeros((0, 6)))
    return bool(outs[0].shape == outs[1].shape and np.allclose(outs[0], outs[1], atol=1e-3))


def resume_test(entry, src, data_yaml, rdir, seed, batch=8, log=print):
    """Check 8: single GPU, 3 epochs, forced stop after epoch 1, resume, expect 3 result rows."""
    tdir = Path(rdir) / "resume_test"
    shutil.rmtree(tdir, ignore_errors=True)
    extra = dict(epochs=3, fraction=0.05, plots=False, close_mosaic=0, val=True)
    spec = make_spec(entry, src, data_yaml, rdir, "resume_test", seed, 1, batch, extra=extra, interrupt_after=1)
    rc1, _, tail1 = launch(spec, 1, Path(rdir) / "_jobs", "resume_test_part1", echo=False, log=log)
    interrupted = any("INTENTIONAL_INTERRUPT" in s for s in tail1)
    last = tdir / "weights" / "last.pt"
    rep = dict(part1_rc=rc1, interrupted=interrupted, last_exists=last.exists(), rows_after_part1=results_rows(tdir))
    if last.exists():
        spec2 = make_spec(entry, src, data_yaml, rdir, "resume_test", seed, 1, batch, extra=extra, resume_ckpt=last)
        rc2, _, _ = launch(spec2, 1, Path(rdir) / "_jobs", "resume_test_part2", echo=False, log=log)
        rep.update(part2_rc=rc2, rows_after_resume=results_rows(tdir))
    rep["ok"] = bool(interrupted and rep.get("part2_rc") == 0 and rep.get("rows_after_resume") == 3)
    return rep


def full_train(entry, src, data_yaml, rdir, seed, n_gpu, batches, log=print):
    """Plan 7.5 + 4.5: run up to 300 epochs (EarlyStopping patience 30), retry with the next micro-batch on CUDA OOM."""
    rdir = Path(rdir)
    attempts = []
    for k, b in enumerate(batches):
        for f in ("results.csv",):
            (rdir / f).unlink(missing_ok=True)
        shutil.rmtree(rdir / "weights", ignore_errors=True)
        set_status(rdir, "running", batch=b, n_gpu=n_gpu, attempt=k)
        spec = make_spec(entry, src, data_yaml, rdir.parent, rdir.name, seed, n_gpu, b)
        rc, lp, tail = launch(spec, n_gpu, rdir / "_jobs", f"train_attempt{k}", log=log)
        attempts.append(dict(batch=b, n_gpu=n_gpu, returncode=rc, oom=is_oom(tail), log=str(lp)))
        if rc == 0:
            break
        if not is_oom(tail):
            break
        log(f"CUDA OOM with batch={b}; retrying with next batch size")
    return finalize_status(rdir, spec["overrides"]["epochs"], attempts)


def resume_train(entry, src, data_yaml, rdir, seed, n_gpu, batch, log=print):
    rdir = Path(rdir)
    last = rdir / "weights" / "last.pt"
    if not last.exists():
        raise FileNotFoundError(f"{last} missing - cannot resume")
    set_status(rdir, "resumed", batch=batch, n_gpu=n_gpu, from_rows=results_rows(rdir))
    spec = make_spec(entry, src, data_yaml, rdir.parent, rdir.name, seed, n_gpu, batch, resume_ckpt=last)
    rc, lp, tail = launch(spec, n_gpu, rdir / "_jobs", f"resume_{int(time.time())}", log=log)
    return finalize_status(rdir, spec["overrides"]["epochs"],
                           [dict(batch=batch, n_gpu=n_gpu, returncode=rc, oom=is_oom(tail), log=str(lp), resume=True)])


def finalize_status(rdir, epochs, attempts):
    rows = results_rows(rdir)
    best = (Path(rdir) / "weights" / "best.pt").exists()
    ok_exit = bool(attempts) and attempts[-1]["returncode"] == 0
    # exit code 0 with fewer rows than planned = Ultralytics EarlyStopping (a crash or time limit gives a non-zero code)
    early = ok_exit and rows < epochs
    if ok_exit and best:
        status = "completed"
    else:
        status = "interrupted" if (Path(rdir) / "weights" / "last.pt").exists() else "failed"
    st = set_status(rdir, status, epochs_done=rows, epochs_target=epochs, early_stopped=early, attempts=attempts)
    write_json(Path(rdir) / "attempts.json", attempts)
    return st


def actual_train_args(rdir):
    p = Path(rdir) / "args.yaml"
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def amp_status_from_log(log_path):
    try:
        txt = Path(log_path).read_text(errors="ignore")
    except Exception:
        return None
    if "AMP: checks passed" in txt:
        return True
    if "AMP: checks failed" in txt or "Setting 'amp=False'" in txt:
        return False
    return None
