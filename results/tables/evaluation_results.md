# Evaluation results

Snapshot exported from `09-evaluate-compare (4).ipynb` using the saved evaluation artifacts. The primary test split contains 65 images and 87 annotated instances from `fabric-defect-v1`.

The table below reports the values measured by the notebook; it does not use paper-reported values. `WARNING_LOSS_LOG` means that test evaluation completed, but the corresponding training loss history contained one flagged value and should not be described as a clean-loss run. `C-YOLO` has a protocol warning because its run used Ultralytics 8.4.216 instead of 8.4.226.

| Model | Status | P (%) | R (%) | mAP50 (%) | mAP50-95 (%) | Params (M) | GFLOPs | FPS | Source status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| YOLO11n | OK | 72.2 | 64.0 | 66.6 | 36.2 | 2.598 | 6.44 | 116 | NOT_APPLICABLE |
| A-YOLO | WARNING_LOSS_LOG | 79.6 | 67.2 | 72.4 | 38.4 | 2.100 | 5.18 | 106 | NOT_APPLICABLE |
| D-YOLO | WARNING_LOSS_LOG | 60.1 | 57.4 | 60.0 | 31.0 | 2.443 | 6.12 | 121 | NOT_APPLICABLE |
| C-YOLO | OK | 71.1 | 61.3 | 65.9 | 33.3 | 2.634 | 6.38 | 102 | NOT_APPLICABLE |
| DA-YOLO | WARNING_LOSS_LOG | 66.0 | 60.3 | 65.0 | 31.3 | 1.960 | 4.92 | 109 | NOT_APPLICABLE |
| DC-YOLO | OK | 72.2 | 59.9 | 63.0 | 31.1 | 2.494 | 6.12 | 104 | NOT_APPLICABLE |
| AC-YOLO | OK | 77.3 | 66.6 | 70.6 | 33.6 | 2.152 | 5.19 | 93 | NOT_APPLICABLE |
| DAC-YOLO | OK | 61.4 | 58.8 | 65.1 | 33.7 | 2.011 | 4.93 | 95 | NOT_APPLICABLE |
| DAC-YOLO-paper | WARNING_LOSS_LOG | 74.4 | 70.0 | 71.8 | 33.3 | 2.090 | 5.13 | 91 | NOT_APPLICABLE |
| FD-YOLO-reimpl | OK | 50.9 | 34.3 | 41.0 | 17.2 | 2.958 | 7.86 | 47 | CARD_SHA_VERIFIED |
| DTM-YOLO-reimpl | OK | 75.6 | 57.8 | 65.0 | 28.7 | 4.270 | 8.72 | 20 | CARD_SHA_VERIFIED |
| YOLOv5nu | OK | 62.6 | 59.5 | 60.4 | 31.2 | 2.631 | 7.62 | 146 | NOT_APPLICABLE |
| YOLOv6n | OK | 63.6 | 55.0 | 57.9 | 26.5 | 4.234 | 11.70 | 178 | NOT_APPLICABLE |
| YOLOv8n | OK | 67.3 | 51.1 | 56.7 | 27.7 | 3.133 | 8.64 | 159 | NOT_APPLICABLE |
| YOLOv9t | OK | 80.0 | 66.7 | 69.3 | 35.2 | 2.076 | 8.13 | 60 | NOT_APPLICABLE |
| YOLOv10n | OK | 66.8 | 57.1 | 59.1 | 29.4 | 2.281 | 6.66 | 127 | NOT_APPLICABLE |
| YOLOv12n | OK | 82.7 | 61.8 | 68.9 | 37.3 | 2.572 | 7.37 | 76 | NOT_APPLICABLE |
| YOLOv8s | OK | 65.5 | 54.9 | 57.1 | 32.0 | 11.127 | 28.44 | 157 | NOT_APPLICABLE |
| YOLO11s | OK | 68.4 | 55.9 | 65.0 | 35.8 | 9.414 | 21.43 | 108 | NOT_APPLICABLE |
| RT-DETR-L | OK | 83.4 | 64.1 | 71.9 | 41.3 | 31.992 | 105.35 | 25 | NOT_APPLICABLE |

## Rebuild the summary from run artifacts

```bash
python scripts/evaluate_variants.py \
  --root /kaggle/working/report-extended \
  --out results/tables
```

The script writes a machine-readable CSV, this kind of Markdown table, and an audit JSON. It keeps every expected model in the output and uses `NOT_FOUND` when a checkpoint or result artifact is absent; it never converts missing metrics to zero.
