"""Run repository-level checks without starting a real training job."""
from __future__ import annotations

import argparse
import compileall
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fabric_common import __version__  # noqa: E402
from fabric_common.config import CONFIG_DIR, CONFIG_VERSION  # noqa: E402
from fabric_common.experiment_config import load_profiles, resolve  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--with-ultralytics", action="store_true", help="Also import Ultralytics and inspect registries")
    args = p.parse_args(argv)
    required = ["experiments.yaml", "project.yaml", "class_map_v1.yaml", "train_v1.yaml", "aug_v1.yaml"]
    missing = [name for name in required if not (CONFIG_DIR / name).exists()]
    compile_ok = compileall.compile_dir(str(ROOT / "src"), quiet=1)
    profiles = load_profiles()
    resolved = {name: resolve(name).as_dict() for name in profiles}
    report = {
        "package_version": __version__,
        "config_version": CONFIG_VERSION,
        "required_config_missing": missing,
        "python_compile_ok": compile_ok,
        "profiles": resolved,
    }
    if args.with_ultralytics:
        try:
            import ultralytics
            from fabric_common.train import model_entry
            report["ultralytics"] = ultralytics.__version__
            report["registries"] = {name: model_entry(name)["kind"] for name in
                                    ["YOLO11n", "DAC-YOLO", "FD-YOLO-reimpl", "DTM-YOLO-reimpl"]}
        except Exception as exc:  # pragma: no cover - runtime-specific
            report["ultralytics_error"] = repr(exc)
    print(json.dumps(report, indent=2, default=str))
    return 0 if compile_ok and not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
