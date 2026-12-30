"""Project-wide constants with Kaggle and repository-local path defaults."""
from __future__ import annotations

import os
from pathlib import Path

# ----------------------------------------------------------------------------- classes
CLASSES = ["hole", "stain", "yarn_missing", "needle_mark"]
DATA_VERSION = "v1"
CONFIG_VERSION = "train_v1"
SEEDS = {"main": 42, "tier2": [123, 2026], "tier3": [7, 99]}

# ----------------------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_KAGGLE_INPUT = Path("/kaggle/input")
_KAGGLE_WORK = Path("/kaggle/working")
_DEFAULT_INPUT = _KAGGLE_INPUT if _KAGGLE_INPUT.exists() else PROJECT_ROOT / "data" / "kaggle_input"
_DEFAULT_WORK = _KAGGLE_WORK if _KAGGLE_WORK.exists() else PROJECT_ROOT / "artifacts"
KAGGLE_INPUT = Path(os.environ.get("FABRIC_INPUT", str(_DEFAULT_INPUT))).expanduser()
WORK = Path(os.environ.get("FABRIC_WORK", str(_DEFAULT_WORK))).expanduser()
PKG_DIR = Path(__file__).resolve().parent
_REPOSITORY_CONFIG_DIR = PROJECT_ROOT / "configs"
CONFIG_DIR = _REPOSITORY_CONFIG_DIR if _REPOSITORY_CONFIG_DIR.exists() else PKG_DIR / "configs"
DATASET_DIRNAME = "fabric-defect-v1"     # folder written by 01 (and searched for by every notebook)
RESULTS_DIRNAME = "results"              # /kaggle/working/results/<MODEL>/<run_folder>/

# Final evaluation and FD/DTM notebooks logged this exact version. The older
# CGDF notebook logged 8.4.216; see docs/source-audit.md.
ULTRALYTICS_PIN: str | None = "8.4.226"
ULTRALYTICS_MIN = "8.3.78"               # first release with YOLO12

# ----------------------------------------------------------------------------- data sources
# role: main -> merged into v1 | xdomain -> cross-domain test only | second -> Table 8 retrain
#       reserve -> only used if USE_RESERVE=True in 01
SOURCES = {
    "fabrid": dict(slug="vhininh/fabridfabric-defect-detection-dataset", role="main",
                   name="FabriD", license="CC BY 4.0"),
    "tilda": dict(slug="muhammadharisabid/tildadefectntu1", role="main", name="TILDA V2", license="check"),
    "chenab": dict(slug="muhammadharisabid/fabricdefectntu", role="main", name="CHENAB Textile", license="check"),
    "dpfd": dict(slug="muhammadharisabid/fdntu3rdds", role="main", name="DPFD-DET", license="check"),
    "zju": dict(slug="muhammadharisabid/zju-leaperntu", role="main", name="ZJU-Leaper detection", license="check"),
    "aitex": dict(slug="vhininh/aitex-fabric-image-database", role="xdomain", name="AITEX AFID", license="check"),
    "carpet": dict(slug="vhininh/mvtec-ad-carpet", role="xdomain", name="MVTec AD Carpet", license="CC BY-NC-SA 4.0"),
    "fabricstain": dict(slug="priemshpathirana/fabric-stain-dataset", role="reserve", name="Fabric Stain",
                        license="check"),
    # FabricSpotDefect (Kaggle: https://www.kaggle.com/datasets/elvindavis2162023/fabricspotdefect; original release on
    # Mendeley Data doi:10.17632/6574nhzm8x.1, Islam et al., Data in Brief 2024). Attach it to 01 with "+ Add Input";
    # the notebook finds it by the LAST part of the slug, i.e. the input folder must be named "fabricspotdefect".
    # "Hole-EnBF" boxes are not spots -> dropped (drop_classes); the "augmented" folder is skipped by 01.
    "fabricspot": dict(slug="elvindavis2162023/fabricspotdefect", role="second", name="FabricSpotDefect", license="check",
                       drop_classes=("hole-enbf", "hole enbf", "hole_enbf")),
}

# ----------------------------------------------------------------------------- baselines
# weights: official Ultralytics checkpoint (None -> train from scratch). yaml: config for scratch runs.
BASELINES = {
    "YOLOv5nu": dict(weights="yolov5nu.pt", yaml="yolov5n.yaml", arch="yolo"),
    "YOLOv6n": dict(weights=None, yaml="yolov6n.yaml", arch="yolo",
                    note="Ultralytics ships no YOLOv6 checkpoint -> trained from scratch (declared exception)"),
    "YOLOv8n": dict(weights="yolov8n.pt", yaml="yolov8n.yaml", arch="yolo"),
    "YOLOv9t": dict(weights="yolov9t.pt", yaml="yolov9t.yaml", arch="yolo"),
    "YOLOv10n": dict(weights="yolov10n.pt", yaml="yolov10n.yaml", arch="yolo", nms_free=True),
    "YOLO11n": dict(weights="yolo11n.pt", yaml="yolo11n.yaml", arch="yolo"),
    "YOLOv12n": dict(weights="yolo12n.pt", yaml="yolo12n.yaml", arch="yolo", display="YOLO12n",
                     note="Notebook keeps the team name YOLOv12n; architecture/checkpoint is YOLO12n"),
    "YOLOv8s": dict(weights="yolov8s.pt", yaml="yolov8s.yaml", arch="yolo"),
    "YOLO11s": dict(weights="yolo11s.pt", yaml="yolo11s.yaml", arch="yolo"),
    "RT-DETR-L": dict(weights="rtdetr-l.pt", yaml="rtdetr-l.yaml", arch="rtdetr", nms_free=True,
                      overrides=dict(optimizer="AdamW", lr0=1e-4, weight_decay=1e-4),
                      batch_ladder=[16, 8, 4],
                      note="AdamW lr0=1e-4 (SGD 0.01 is unstable for DETR-style models)"),
}

# Models whose rows must appear in Table 3 (10 baselines + DAC-YOLO)
TABLE3_MODELS = list(BASELINES) + ["DAC-YOLO"]
# Ablation rows (Table 5) -> variant key in dac_build.VARIANTS
ABLATION_MODELS = ["YOLO11n", "A-YOLO", "D-YOLO", "C-YOLO", "DA-YOLO", "DC-YOLO", "AC-YOLO", "DAC-YOLO"]

# Evaluation constants (section 10 of the plan)
EVAL = dict(conf=0.001, iou=0.7, imgsz=640, max_det=300, vis_conf=0.25, recall_conf=0.25)
FPS = dict(warmup=50, iters=300, rounds=3, half=True, imgsz=640)
