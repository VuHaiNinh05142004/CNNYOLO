# Source and checkpoint audit

## Finding

The local `DL2026` archive contains no `.pt`, `.pth`, `.onnx` or `.ckpt` files. Therefore no local checkpoint can be paired with an exact source hash yet. The repository includes `scripts/audit_checkpoints.py` to complete that association when a Kaggle output directory is attached.

## Canonical source decision

The primary package is `fabric_common` version `1.1.0`. Its `dac_build.py` defines:

- ADown replacement indices: `ADOWN_IDX`;
- C2fCIB replacement indices: `C2FCIB_IDX`;
- CGDF replacement indices: `CGDF_IDX`.

The notebook names `05-train-adown.ipynb`, `06-train-c2fcib.ipynb` and `07-train-cgdf.ipynb` agree with this branch. The sibling `fabric_common_copy` is not merged because it defines a different architecture (AMDown + C2f-DMSA + CGDF) and has version `1.0.0`.

## Framework versions observed in notebook outputs

| Source | Observed Ultralytics | Decision |
|---|---:|---|
| Baseline notebooks | 8.4.226 | canonical |
| DAC ablation notebooks | 8.4.226, except the older CGDF notebook | canonical protocol uses 8.4.226 |
| `07-train-cgdf.ipynb` | 8.4.216 | retained as historical evidence; not mixed into final protocol |
| `08b-fd-yolo-dtm-yolo (3).ipynb` | 8.4.226 | canonical FD/DTM protocol |
| `09-evaluate-compare (4).ipynb` | 8.4.226 | canonical evaluation protocol |

The exact checkpoint hash and embedded architecture marker must be added before claiming a binary-level source match.

## Audit command

```bash
python scripts/audit_checkpoints.py --root /path/to/kaggle-output
```

For each checkpoint the command records SHA-256, size, adjacent `run_card.json` metadata and the embedded `model.yaml['dac']` field when deserialization succeeds.
