"""Build A/D/C/DA/DC/AC/DAC-YOLO (A=ADown, D=C2fCIB, C=CGDF) by replacing layers of a YOLO11n DetectionModel in place.

Why surgery instead of a custom YAML: Ultralytics' parse_model only infers channels for modules
it knows. Replacing modules after the standard YOLO11n graph is built keeps every layer index,
every `from` link and every pretrained tensor of the untouched layers, on any Ultralytics version.

The variant spec travels inside the model YAML under the key `dac`, so DACTrainer rebuilds the
same network in every DDP process and when resuming from last.pt.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import yaml

from .dac_modules import CGDF

# Layer indices in ultralytics/cfg/models/11/yolo11.yaml (verify with print_layer_table()).
#   1,3,5,7: Conv stride 2 (backbone)   17,20: Conv stride 2 (PAN neck)
#   2,4,6,8: C3k2 (backbone)            12,15,18,21: Concat (neck)
# A -> ultralytics ADown (YOLOv9)      replaces the stride-2 Convs (stem conv, layer 0, is kept)
# D -> ultralytics C2fCIB (YOLOv10)    replaces the backbone C3k2 (same c1, c2, n, hidden width)
# C -> CGDF (fabric_common.dac_modules) replaces the neck Concat
ADOWN_IDX = [1, 3, 5, 7, 17, 20]
C2FCIB_IDX = [2, 4, 6, 8]
CGDF_IDX = [12, 15, 18, 21]
# C2fCIB options: lk=True uses the large-kernel RepVGGDW inside CIB (YOLOv10 uses it only in the last stage).
C2FCIB_KW = dict(shortcut=True, lk=False)

VARIANTS = {
    "A": dict(adown=ADOWN_IDX, c2fcib=[], cgdf=[]),
    "D": dict(adown=[], c2fcib=C2FCIB_IDX, cgdf=[]),
    "C": dict(adown=[], c2fcib=[], cgdf=CGDF_IDX),
    "DA": dict(adown=ADOWN_IDX, c2fcib=C2FCIB_IDX, cgdf=[]),
    "DC": dict(adown=[], c2fcib=C2FCIB_IDX, cgdf=CGDF_IDX),
    "AC": dict(adown=ADOWN_IDX, c2fcib=[], cgdf=CGDF_IDX),
    "DAC": dict(adown=ADOWN_IDX, c2fcib=C2FCIB_IDX, cgdf=CGDF_IDX),
}
MODEL_NAME = {k: f"{k}-YOLO" for k in VARIANTS}


def variant_yaml(variant: str, out_dir) -> Path:
    """Write yolo11n.yaml + `dac` spec. File name keeps 'yolo11n' so Ultralytics picks scale n."""
    from ultralytics.nn.tasks import yaml_model_load
    base = yaml_model_load("yolo11n.yaml")
    base = {k: v for k, v in base.items() if k not in ("yaml_file",)}
    base["scale"] = "n"
    base["dac"] = dict(variant=variant, **VARIANTS[variant])
    out = Path(out_dir) / f"yolo11n-dac-{variant}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(base, sort_keys=False))
    return out


def _probe_channels(model):
    outs = {}
    hooks = [m.register_forward_hook(lambda mod, inp, out, i=i: outs.__setitem__(i, out.shape[1]
                                                                              if torch.is_tensor(out) else None))
             for i, m in enumerate(model.model)]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        p = next(model.parameters())
        model(torch.zeros(1, 3, 64, 64, device=p.device, dtype=p.dtype))
    for h in hooks:
        h.remove()
    model.train(was_training)
    return outs


def apply_surgery(model, spec: dict, verbose=True):
    """Replace layers of a YOLO11n DetectionModel according to spec (dict with adown/c2fcib/cgdf lists)."""
    if not spec or not any(spec.get(k) for k in ("adown", "c2fcib", "cgdf")):
        return []
    from ultralytics.nn.modules import ADown, C2fCIB
    from ultralytics.utils.torch_utils import initialize_weights
    layers = model.model
    ch = _probe_channels(model)
    changes = []
    # Device/dtype come from the whole model, not from the replaced layer: Concat has no parameters,
    # so taking them from `old` left CGDF on the CPU while the rest of the network was on the GPU.
    ref = next(model.parameters())

    def put(i, new, old):
        new.i, new.f, new.type = old.i, old.f, f"{type(new).__module__}.{type(new).__name__}"
        new.np = sum(x.numel() for x in new.parameters())
        initialize_weights(new)
        new.to(device=ref.device, dtype=ref.dtype)
        new.train(old.training)
        layers[i] = new
        changes.append(dict(index=i, old=type(old).__name__, new=type(new).__name__,
                            params_old=sum(x.numel() for x in old.parameters()), params_new=new.np))

    for i in spec.get("adown", []):
        old = layers[i]
        assert type(old).__name__ == "Conv" and tuple(old.conv.stride) == (2, 2), f"layer {i} is not Conv s=2"
        assert old.conv.in_channels % 2 == 0, f"ADown needs even c1 (layer {i}: {old.conv.in_channels})"
        put(i, ADown(old.conv.in_channels, old.conv.out_channels), old)
    for i in spec.get("c2fcib", []):
        old = layers[i]
        assert type(old).__name__ in ("C3k2", "C2f"), f"layer {i} is {type(old).__name__}, expected C3k2"
        c1, c2 = old.cv1.conv.in_channels, old.cv2.conv.out_channels
        put(i, C2fCIB(c1, c2, n=len(old.m), e=old.c / c2, **C2FCIB_KW), old)
    for i in spec.get("cgdf", []):
        old = layers[i]
        assert type(old).__name__ == "Concat", f"layer {i} is {type(old).__name__}, expected Concat"
        put(i, CGDF(ch[i], dimension=old.d), old)
    if isinstance(getattr(model, "yaml", None), dict):
        model.yaml["dac"] = dict(spec)
    if verbose:
        for c in changes:
            print(f"  layer {c['index']:>2}: {c['old']:>6} -> {c['new']:<8} params {c['params_old']:>8,} -> {c['params_new']:>8,}")
    return changes


def _load_ckpt_model(path):
    """Load a .pt checkpoint -> nn.Module, robust to ultralytics API changes."""
    try:  # ultralytics <= 8.3
        from ultralytics.nn.tasks import attempt_load_one_weight
        m, _ = attempt_load_one_weight(str(path))
        return m
    except ImportError:
        pass
    try:  # newer ultralytics
        from ultralytics.nn.tasks import load_checkpoint
        m, _ = load_checkpoint(str(path))
        return m
    except (ImportError, TypeError):
        pass
    # last resort: read the checkpoint directly (torch>=2.6 needs weights_only=False)
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    m = ckpt.get("ema")
    if m is None:
        m = ckpt["model"]
    return m.float()


def transfer_weights(model, src):
    """Load every tensor whose name and shape match (src: .pt path, nn.Module or state dict)."""
    if isinstance(src, (str, Path)):
        src = _load_ckpt_model(src)
    sd = src.float().state_dict() if hasattr(src, "state_dict") else src
    own = model.state_dict()
    ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(ok, strict=False)
    return dict(transferred=len(ok), total=len(own), ratio=round(len(ok) / max(len(own), 1), 4))


def build_variant_model(variant, nc, pretrained=None, verbose=False):
    from ultralytics.nn.tasks import DetectionModel, yaml_model_load
    cfg = yaml_model_load("yolo11n.yaml")
    model = DetectionModel(cfg, nc=nc, verbose=verbose)
    changes = apply_surgery(model, dict(VARIANTS[variant]), verbose=verbose)
    tr = transfer_weights(model, pretrained) if pretrained else None
    return model, changes, tr


def print_layer_table(model):
    rows = []
    for i, m in enumerate(model.model):
        rows.append(dict(i=i, type=type(m).__name__, f=getattr(m, "f", None),
                         params=sum(p.numel() for p in m.parameters())))
    return rows


# ----------------------------------------------------------------------------- trainer
try:
    from ultralytics.models.yolo.detect import DetectionTrainer
except Exception:  # pragma: no cover - lets the module import without ultralytics
    DetectionTrainer = object


class DACTrainer(DetectionTrainer):
    """DetectionTrainer that applies the `dac` surgery found in the model YAML."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        from ultralytics.nn.tasks import DetectionModel, yaml_model_load
        from ultralytics.utils import RANK
        cfg_d = dict(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
        spec = cfg_d.get("dac") or {}
        model = DetectionModel(cfg_d, nc=self.data["nc"], ch=self.data.get("channels", 3),
                               verbose=verbose and RANK == -1)
        apply_surgery(model, spec, verbose=verbose and RANK in (-1, 0))
        src = weights
        if src is None and isinstance(self.args.pretrained, (str, Path)) and str(self.args.pretrained).endswith(".pt"):
            src = str(self.args.pretrained)
        if src is not None:
            tr = transfer_weights(model, src)
            if RANK in (-1, 0):
                print(f"DACTrainer: transferred {tr['transferred']}/{tr['total']} tensors from "
                      f"{src if isinstance(src, (str, Path)) else 'checkpoint'}")
                try:
                    Path(self.save_dir).mkdir(parents=True, exist_ok=True)
                    (Path(self.save_dir) / "transfer.json").write_text(json.dumps(tr))
                except Exception:
                    pass
        return model
