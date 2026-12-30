# CNNYOLO — Fabric Defect Detection

This repository is the cleaned, modular release of the CNNYOLO fabric-surface defect experiments. It contains the shared training/evaluation code for YOLO baselines, DAC-YOLO ablations, and paper-guided FD-YOLO/DTM-YOLO reimplementations.

The original `DL2026` folder is kept outside this repository as the experiment archive. Large datasets, Kaggle outputs and model checkpoints are intentionally not committed.

## What is canonical

- `src/fabric_common/dac_build.py` is the canonical DAC branch: ADown + C2fCIB + CGDF on a YOLO11n graph.
- `src/fabric_common/fabric_paper_models.py` contains the extracted FD/DTM paper-guided source from the original `DL2026` experiment archive.
- `src/fabric_common/paper_build.py` integrates those models without runtime notebook patching.
- The final evaluation and FD/DTM runs recorded Ultralytics `8.4.226`. One older CGDF run recorded `8.4.216`; this is documented rather than silently mixed into the canonical protocol.

These FD/DTM implementations are independent reimplementations guided by the cited papers, not the authors' original source code.

## Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

For CUDA, install the PyTorch build matching the machine before installing the remaining requirements. The source Kaggle run recorded Python 3.13.16, Torch 2.11.0+cu130 and two Tesla T4 GPUs.

## Data and paths

Data is not redistributed here. Put attached source datasets under the path in `FABRIC_INPUT`, and use `FABRIC_WORK` for generated datasets and run artefacts:

```powershell
$env:FABRIC_INPUT = "D:\data\kaggle_input"
$env:FABRIC_WORK = "D:\data\cnnyolo_artifacts"
```

On Kaggle, the defaults remain `/kaggle/input` and `/kaggle/working`.

Prepare the frozen YOLO dataset:

```bash
python scripts/prepare_dataset.py
```

The class map and common protocol are in `configs/class_map_v1.yaml`, `configs/train_v1.yaml` and `configs/aug_v1.yaml`.

## Dữ liệu và kết quả so sánh

### Dữ liệu

Thí nghiệm chính sử dụng bộ dữ liệu đã đóng băng `fabric-defect-v1` cho bài toán phát hiện lỗi bề mặt vải. Bộ test gồm **65 ảnh** và **87 đối tượng được gán nhãn**, với 4 lớp:

- `hole`
- `stain`
- `yarn_missing`
- `needle_mark`

Dữ liệu ảnh và nhãn không được phân phối trong repository. Dataset được chuẩn hóa về định dạng YOLO, sử dụng cùng class map, seed `42`, giao thức train/evaluate và phiên bản Ultralytics `8.4.226` cho các thí nghiệm chính. Các số liệu dưới đây là kết quả đo trên test split, không phải số liệu trích từ bài báo.

### So sánh các mô hình

| Mô hình | Precision (%) | Recall (%) | mAP50 (%) | mAP50-95 (%) | Params (M) | GFLOPs | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 72.2 | 64.0 | 66.6 | 36.2 | 2.598 | 6.44 | 116 |
| ADown-YOLO (A-YOLO) | 79.6 | 67.2 | 72.4 | 38.4 | 2.100 | 5.18 | 106 |
| DAC-YOLO | 61.4 | 58.8 | 65.1 | 33.7 | 2.011 | 4.93 | 95 |
| FD-YOLO (tái hiện) | 50.9 | 34.3 | 41.0 | 17.2 | 2.958 | 7.86 | 47 |
| DTM-YOLO (tái hiện) | 75.6 | 57.8 | 65.0 | 28.7 | 4.270 | 8.72 | 20 |

Trong đó, **DAC-YOLO** là biến thể YOLO11n kết hợp ADown, C2fCIB và CGDF. **FD-YOLO** và **DTM-YOLO** là hai mô hình được nhóm **tái hiện độc lập dựa trên mô tả trong các bài báo liên quan**, không phải mã nguồn chính thức của tác giả. Vì vậy, kết quả của hai mô hình này chỉ nên được dùng cho mục đích so sánh trong cùng giao thức thực nghiệm.

Kết quả đầy đủ, bao gồm các ablation A/D/C, các phiên bản YOLO tham chiếu và RT-DETR-L, nằm tại [`results/tables/evaluation_results.md`](results/tables/evaluation_results.md). Một số run có cảnh báo về loss history; chi tiết được ghi trong bảng kết quả và file CSV đi kèm.

## Configuration-driven training

Choose a named profile from `configs/experiments.yaml`:

```bash
python scripts/train.py --profile yolo11n_main --dry-run
python scripts/train.py --profile dac_yolo_main
python scripts/train.py --profile fd_yolo_main
python scripts/train.py --profile dtm_yolo_main
```

CLI values override the profile for a single run:

```bash
python scripts/train.py --profile dac_yolo_main --seed 123 --mode smoke
python scripts/train.py --profile yolo11n_main --init scratch --train-only
```

Every run writes a `run_card.json`, `run_status.json`, environment record, dataset hash and checkpoint metadata under `FABRIC_WORK/results/`.

## Evaluation and validation

```bash
python scripts/evaluate.py --checkpoint path/to/best.pt --data path/to/data.yaml --split test
python scripts/evaluate_variants.py --root path/to/report-extended --out results/tables
python scripts/validate_repo.py
python scripts/validate_repo.py --with-ultralytics
python scripts/collect_env.py
```

The committed evaluation snapshot is in `results/tables/evaluation_results.csv` and `results/tables/evaluation_results.md`. It includes YOLO11n, all seven A/D/C/DA/DC/AC/DAC combinations, FD-YOLO, DTM-YOLO and the reference baselines. `WARNING_LOSS_LOG` rows contain test metrics but require a loss-history note in the report.

Audit downloaded Kaggle checkpoints before publishing results:

```bash
python scripts/audit_checkpoints.py --root path/to/kaggle-output
```

The audit records SHA-256, run-card metadata and the checkpoint's embedded `dac` architecture marker when it can be loaded. It exits with code 2 when no checkpoint is present so an incomplete provenance audit cannot be mistaken for a successful one.

## Repository layout

```text
configs/                 YAML experiment and dataset protocols
src/fabric_common/      modular data, model, training and evaluation code
scripts/                command-line entry points
tests/                  repository and provenance checks
docs/                   source audit, datasets and reproducibility notes
audit/                  source and validation audit records
results/                evaluation tables and figures only; raw runs are ignored
```

## Citation and licensing

See `CITATION.cff`, `LICENSE`, `docs/datasets.md` and `docs/model-card.md`. The repository license applies to original project code only; dataset licenses, Ultralytics assets and third-party paper requirements remain separate.
