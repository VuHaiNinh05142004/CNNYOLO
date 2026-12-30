"""Environment checks, Ultralytics install, offline assets, GPU logging (plan section 4)."""
from __future__ import annotations

import importlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path

from .config import KAGGLE_INPUT, ULTRALYTICS_MIN, ULTRALYTICS_PIN, WORK


def internet_ok(host="pypi.org", port=443, timeout=3):
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False


def find_in_inputs(filename, max_depth=6):
    """First file with this name under /kaggle/input (weights, fonts, wheels)."""
    for dp, dirs, files in os.walk(KAGGLE_INPUT):
        if len(Path(dp).relative_to(KAGGLE_INPUT).parts) >= max_depth:
            dirs[:] = []
        dirs[:] = [d for d in dirs if d not in {"images", "labels"}]
        if filename in files:
            return Path(dp) / filename
    return None


def _version_tuple(v):
    out = []
    for x in v.split(".")[:3]:
        num = "".join(ch for ch in x if ch.isdigit())
        out.append(int(num or 0))
    return tuple(out)


def ensure_ultralytics(log=print):
    """Install the pinned Ultralytics (offline wheel first, then pip)."""
    spec = f"ultralytics=={ULTRALYTICS_PIN}" if ULTRALYTICS_PIN else f"ultralytics>={ULTRALYTICS_MIN}"
    try:
        import ultralytics
        v = ultralytics.__version__
        ok = (v == ULTRALYTICS_PIN) if ULTRALYTICS_PIN else _version_tuple(v) >= _version_tuple(ULTRALYTICS_MIN)
        if ok:
            log(f"ultralytics {v} already installed")
            return v
    except ImportError:
        pass
    wheel_dirs = sorted({p.parent for p in KAGGLE_INPUT.glob("*/wheels/ultralytics-*.whl")} |
                        {p.parent for p in KAGGLE_INPUT.glob("*/*/wheels/ultralytics-*.whl")})
    cmd = [sys.executable, "-m", "pip", "install", "-q", spec]
    if wheel_dirs:
        cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-index",
               *sum([["--find-links", str(d)] for d in wheel_dirs], []), spec]
    elif not internet_ok():
        raise RuntimeError("No Internet and no ultralytics wheel in inputs. Turn Internet on or attach wheels.")
    log("installing:", " ".join(cmd[4:]))
    subprocess.run(cmd, check=True)
    for m in [m for m in list(sys.modules) if m.startswith("ultralytics")]:
        del sys.modules[m]
    import ultralytics
    importlib.reload(ultralytics)
    log(f"ultralytics {ultralytics.__version__} installed")
    return ultralytics.__version__


def setup_assets(log=print):
    """Copy Arial.ttf (plot font) into the Ultralytics config dir so plotting never downloads."""
    try:
        from ultralytics.utils import USER_CONFIG_DIR
    except Exception:
        return
    for font in ("Arial.ttf", "Arial.Unicode.ttf"):
        dst = Path(USER_CONFIG_DIR) / font
        if not dst.exists():
            src = find_in_inputs(font)
            if src:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                log(f"font {font} copied from inputs")


def resolve_weights(name, log=print):
    """Path of a checkpoint: /kaggle/working, then inputs, else the bare name (Ultralytics downloads it)."""
    if name is None:
        return None, "scratch"
    local = WORK / "weights" / name
    if local.exists():
        return str(local), "working"
    src = find_in_inputs(name)
    if src:
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, local)
        return str(local), f"input:{src}"
    if not internet_ok():
        raise FileNotFoundError(f"{name} not found in inputs and no Internet. Attach it (e.g. in fabric-common/weights).")
    log(f"{name} will be downloaded by Ultralytics (Internet on)")
    try:
        from ultralytics.utils.downloads import attempt_download_asset
        p = attempt_download_asset(name)
        local.parent.mkdir(parents=True, exist_ok=True)
        if Path(p).resolve() != local.resolve():
            shutil.copy2(p, local)
        return str(local), "downloaded:ultralytics-assets"
    except Exception as e:  # noqa: BLE001
        log(f"download helper failed ({e}); passing bare name to Ultralytics")
        return name, "ultralytics-auto"


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def collect_env():
    info = dict(python=sys.version.split()[0], platform=platform.platform(),
                kaggle_run_type=os.environ.get("KAGGLE_KERNEL_RUN_TYPE"), internet=internet_ok())
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
                    gpu_count=torch.cuda.device_count(),
                    gpus=[dict(index=i, name=torch.cuda.get_device_name(i),
                               vram_gb=round(torch.cuda.get_device_properties(i).total_memory / 1e9, 2))
                          for i in range(torch.cuda.device_count())])
    except ImportError:
        info["torch"] = None
    for mod in ("ultralytics", "albumentations", "pycocotools", "sklearn", "cv2", "numpy", "pandas"):
        try:
            m = importlib.import_module(mod)
            info[mod] = getattr(m, "__version__", "installed")
        except ImportError:
            info[mod] = None
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        info["ram_gb"] = None
    du = shutil.disk_usage(str(WORK) if WORK.exists() else "/")
    info["disk_free_gb"] = round(du.free / 1e9, 1)
    try:
        from . import __version__
        info["fabric_common"] = __version__
    except Exception:
        pass
    return info


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str))


class GPULogger:
    """nvidia-smi sampled every `interval` s into a CSV (proof that both GPUs were used)."""

    def __init__(self, path, interval=60):
        self.path, self.interval, self.proc = Path(path), interval, None

    def start(self):
        if shutil.which("nvidia-smi") is None:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total",
             "--format=csv", "-l", str(self.interval), "-f", str(self.path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return self

    def stop(self):
        if self.proc:
            self.proc.terminate()
            self.proc = None

    def summary(self):
        import pandas as pd
        if not self.path.exists():
            return None
        try:
            df = pd.read_csv(self.path, skipinitialspace=True)
        except Exception:
            return None
        df.columns = [c.split(" [")[0].strip() for c in df.columns]
        util = df["utilization.gpu"].astype(str).str.replace("%", "").str.strip().astype(float)
        df["util"] = util
        return df.groupby("index")["util"].agg(["mean", "max", "count"]).reset_index()
