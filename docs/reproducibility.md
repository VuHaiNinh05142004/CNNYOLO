# Reproducibility protocol

## Frozen protocol

- Dataset tag: `v1`
- Image size: 640
- Epochs: 300
- Main seed: 42
- Optimizer: SGD
- Global batch: 32, with the configured OOM ladder `[32, 16, 8, 4]`
- Deterministic training: enabled in `configs/train_v1.yaml`
- Ultralytics: `8.4.226`
- Source package: `fabric_common` v1.1.0

The protocol is stored in version-controlled YAML rather than repeated notebook cells. A run should not be considered comparable if it changes the dataset hash, framework version, model initialization, class map or protocol config.

## Required evidence per run

Each run should retain:

1. `run_card.json` with model, variant, seed, init, data version and framework version;
2. `env.json` with Python, Torch, CUDA and GPU information;
3. `dataset_hash.txt` from the prepared dataset;
4. `model_info.json` with parameter/transfer information;
5. `checks.json` with precheck, smoke and resume diagnostics;
6. `weights/best.pt` and `weights/last.pt` outside Git, referenced by SHA-256;
7. final evaluation tables under `results/tables/`.

## Smoke and resume gates

`scripts/train.py` runs the repository pipeline, which performs environment capture, model precheck, smoke test, optional resume test and only then formal training. Use `--mode smoke` for a cheap graph check. Use `--mode resume` only with a previous run output attached.
