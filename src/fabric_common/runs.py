"""Run identity, folders, status and summary.json (plan section 12)."""
from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path

from .config import CONFIG_VERSION, DATA_VERSION, KAGGLE_INPUT, RESULTS_DIRNAME, WORK

STATUSES = ("planned", "running", "completed", "interrupted", "failed", "resumed")


def new_run_id():
    return time.strftime("%Y%m%d-%H%M") + "-" + secrets.token_hex(2)


def run_folder_name(data_version, seed, init, run_id):
    return f"{data_version}_s{seed}_{init}_{run_id}"


def run_dir(model, data_version, seed, init, run_id, root=None):
    d = Path(root or WORK / RESULTS_DIRNAME) / model / run_folder_name(data_version, seed, init, run_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default


def set_status(rdir, status, **extra):
    assert status in STATUSES, status
    p = Path(rdir) / "run_status.json"
    st = read_json(p, {}) or {}
    st.setdefault("history", []).append(dict(status=status, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                                             session=os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "local"), **extra))
    st.update(status=status, **extra)
    write_json(p, st)
    return st


def results_rows(rdir):
    p = Path(rdir) / "results.csv"
    if not p.exists():
        return 0
    return max(0, len([ln for ln in p.read_text().splitlines() if ln.strip()]) - 1)


def discover_runs(roots=None, max_depth=8):
    """All run folders (those holding run_card.json) under the given roots."""
    roots = roots or [WORK / RESULTS_DIRNAME, KAGGLE_INPUT]
    found = []
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for dp, dirs, files in os.walk(root):
            depth = len(Path(dp).relative_to(root).parts)
            if depth >= max_depth:
                dirs[:] = []
            dirs[:] = [d for d in dirs if d not in {"images", "labels", "weights", "val", "test", "smoke",
                                                    "resume_test", "precheck", "examples", "plots"}]
            if "run_card.json" in files:
                found.append(Path(dp))
                dirs[:] = []
    return found


def find_completed(model, seed, init, data_version=DATA_VERSION, config_version=CONFIG_VERSION):
    out = []
    for d in discover_runs():
        card = read_json(d / "run_card.json", {}) or {}
        st = read_json(d / "run_status.json", {}) or {}
        if (card.get("model") == model and int(card.get("seed", -1)) == int(seed) and card.get("init") == init
                and card.get("data_version") == data_version and card.get("config_version") == config_version
                and st.get("status") == "completed" and (d / "weights" / "best.pt").exists()):
            out.append(d)
    return sorted(out)
