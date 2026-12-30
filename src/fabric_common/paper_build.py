"""Package integration for the paper-guided FD-YOLO/DTM-YOLO models.

The original notebook patched ``dac_build.py`` at runtime. This module makes
that extension explicit and importable by training, resume, and evaluation
processes, while leaving the canonical DAC-YOLO implementation untouched.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import fabric_paper_models as FPM
from .dac_build import transfer_weights

MODEL_NAME = dict(FPM.VARIANT_NAMES)


def variant_yaml(variant: str, out_dir: str | Path) -> Path:
    return FPM.variant_yaml(variant, out_dir)


try:
    from ultralytics.models.yolo.detect import DetectionTrainer
except Exception:  # pragma: no cover - permits config-only imports
    DetectionTrainer = object


class PaperTrainer(DetectionTrainer):
    """DetectionTrainer that applies the saved FD/DTM surgery in every process."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        from ultralytics.nn.tasks import DetectionModel, yaml_model_load
        from ultralytics.utils import RANK

        cfg_d = dict(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
        spec = cfg_d.get("dac") or {}
        model = DetectionModel(cfg_d, nc=self.data["nc"], ch=self.data.get("channels", 3),
                               verbose=verbose and RANK == -1)
        FPM.surgery(model, spec, verbose=verbose and RANK in (-1, 0))
        src = weights
        if src is None and isinstance(self.args.pretrained, (str, Path)) and str(self.args.pretrained).endswith(".pt"):
            src = str(self.args.pretrained)
        if src is not None:
            tr = transfer_weights(model, src)
            if RANK in (-1, 0):
                print(f"PaperTrainer: transferred {tr['transferred']}/{tr['total']} tensors", flush=True)
                try:
                    Path(self.save_dir).mkdir(parents=True, exist_ok=True)
                    (Path(self.save_dir) / "transfer.json").write_text(json.dumps(tr), encoding="utf-8")
                except Exception:
                    pass
        return model
