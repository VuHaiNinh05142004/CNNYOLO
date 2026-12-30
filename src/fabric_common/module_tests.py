"""Unit tests for the DAC modules inside a real YOLO11n graph (notebooks 05-08, MODULES.md tables)."""
from __future__ import annotations

import pandas as pd
import torch

from .dac_build import VARIANTS, apply_surgery


def _collect_tensors(o):
    """Flatten arbitrarily nested tensor / list / tuple / dict outputs into a list of tensors."""
    if torch.is_tensor(o):
        return [o]
    if isinstance(o, dict):
        return [t for v in o.values() for t in _collect_tensors(v)]
    if isinstance(o, (list, tuple)):
        return [t for v in o for t in _collect_tensors(v)]
    return []


def _io_shapes(model, idx, x):
    shapes = {}

    def hook(i):
        def f(mod, inp, out):
            ins = inp[0] if len(inp) == 1 else inp
            ins = [tuple(t.shape) for t in (ins if isinstance(ins, (list, tuple)) else [ins])]
            shapes[i] = dict(input=ins, output=tuple(out.shape) if torch.is_tensor(out) else None)
        return f

    hs = [model.model[i].register_forward_hook(hook(i)) for i in idx]
    with torch.no_grad():
        model(x)
    for h in hs:
        h.remove()
    return shapes


def run(variant, nc=4, imgsz=640, device=None, out_json=None):
    from ultralytics.nn.tasks import DetectionModel, yaml_model_load
    from ultralytics.utils.torch_utils import get_flops, get_num_params
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    spec = VARIANTS[variant]
    idx = sorted(set(spec["adown"] + spec["c2fcib"] + spec["cgdf"]))
    base = DetectionModel(yaml_model_load("yolo11n.yaml"), nc=nc, verbose=False).to(device)
    new = DetectionModel(yaml_model_load("yolo11n.yaml"), nc=nc, verbose=False).to(device)
    changes = apply_surgery(new, dict(spec), verbose=False)
    new.to(device)
    x = torch.randn(2, 3, imgsz, imgsz, device=device)
    sb, sn = _io_shapes(base.eval(), idx, x), _io_shapes(new.eval(), idx, x)
    rows = []
    for c in changes:
        i = c["index"]
        rows.append(dict(layer=i, old=c["old"], new=c["new"], input=sn[i]["input"], output=sn[i]["output"],
                         output_same_as_yolo11n=sn[i]["output"] == sb[i]["output"],
                         params_old=c["params_old"], params_new=c["params_new"]))
    df = pd.DataFrame(rows)

    # whole-network checks: backward pass
    new.train()
    new.zero_grad(set_to_none=True)
    for p in new.parameters():
        p.requires_grad_(True)
    y = new(x)  # train mode: list of feature maps (older ultralytics) or dict (newer)
    feats = [f for f in _collect_tensors(y) if f.requires_grad]
    assert feats, f"No output tensor requires grad (type(y)={type(y)}); graph is detached?"
    loss = torch.stack([f.float().mean() for f in feats]).sum()
    loss.backward()
    grads_ok = all(torch.isfinite(p.grad).all().item() for p in new.parameters() if p.grad is not None)
    no_grad = [n for n, p in new.named_parameters() if p.grad is None]

    # whole-network checks: fp16 forward
    fp16_ok = None
    if device.startswith("cuda"):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            out = new.eval()(x)
            outs = _collect_tensors(out)
            fp16_ok = bool(outs) and all(bool(torch.isfinite(o.float()).all().item()) for o in outs)

    summary = dict(variant=variant, params_yolo11n=int(get_num_params(base)), params_variant=int(get_num_params(new)),
                   gflops_yolo11n=round(float(get_flops(base, imgsz)), 2), gflops_variant=round(float(get_flops(new, imgsz)), 2),
                   grads_finite=grads_ok, params_without_grad=len(no_grad), fp16_finite=fp16_ok,
                   all_outputs_match=bool(df.output_same_as_yolo11n.all()) if len(df) else True)
    summary["params_change_pct"] = round(100 * (summary["params_variant"] / summary["params_yolo11n"] - 1), 2)
    if out_json:
        from .runs import write_json
        write_json(out_json, dict(summary=summary, layers=df.to_dict("records")))
    return summary, df