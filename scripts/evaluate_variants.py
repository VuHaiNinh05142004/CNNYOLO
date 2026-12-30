#!/usr/bin/env python3
"""Collect and publish evaluation results for every CNN-YOLO variant.

The evaluator is deliberately artifact-driven: it only reports values that are
present in run cards, JSON summaries, or CSV files under ``--root``.  Missing
models are kept in the output with ``NOT_FOUND`` instead of being silently
dropped or replaced with zero.  This is important for the A/D/C/DA/DC/AC/DAC
ablation table.

Typical use
-----------
    python scripts/evaluate_variants.py \
        --root /kaggle/working/results \
        --out results/tables

The command writes ``evaluation_summary.csv``, ``evaluation_summary.md`` and
``evaluation_audit.json`` to the output directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping


EXPECTED_MODELS = (
    "YOLO11n",
    "A-YOLO",
    "D-YOLO",
    "C-YOLO",
    "DA-YOLO",
    "DC-YOLO",
    "AC-YOLO",
    "DAC-YOLO",
    "DAC-YOLO-paper",
    "FD-YOLO-reimpl",
    "DTM-YOLO-reimpl",
    "YOLOv5nu",
    "YOLOv6n",
    "YOLOv8n",
    "YOLOv9t",
    "YOLOv10n",
    "YOLOv12n",
    "YOLOv8s",
    "YOLO11s",
    "RT-DETR-L",
)

VARIANT_BY_MODEL = {
    "YOLO11n": "baseline",
    "A-YOLO": "A",
    "D-YOLO": "D",
    "C-YOLO": "C",
    "DA-YOLO": "DA",
    "DC-YOLO": "DC",
    "AC-YOLO": "AC",
    "DAC-YOLO": "DAC",
    "DAC-YOLO-paper": "DAC-paper",
    "FD-YOLO-reimpl": "FD",
    "DTM-YOLO-reimpl": "DTM",
    "YOLOv5nu": "reference",
    "YOLOv6n": "reference",
    "YOLOv8n": "reference",
    "YOLOv9t": "reference",
    "YOLOv10n": "reference",
    "YOLOv12n": "reference",
    "YOLOv8s": "reference",
    "YOLO11s": "reference",
    "RT-DETR-L": "reference",
}

METRIC_FIELDS = (
    "mAP50",
    "mAP5095",
    "precision",
    "recall",
    "params_M",
    "gflops",
    "fps_inference",
    "fps_end2end",
)

METRIC_ALIASES = {
    "mAP50": {
        "map50",
        "map05",
        "map050",
        "map50b",
        "metricsmap50",
        "metricsmap50b",
        "ap50",
    },
    "mAP5095": {
        "map5095",
        "map05095",
        "map5095b",
        "map50to95",
        "map50to95b",
        "metricsmap5095",
        "metricsmap5095b",
        "metricsmap50to95",
        "metricsmap50to95b",
        "ap5095",
    },
    "precision": {
        "precision",
        "precisionb",
        "metricsprecision",
        "metricsprecisionb",
        "p",
    },
    "recall": {
        "recall",
        "recallb",
        "metricsrecall",
        "metricsrecallb",
        "r",
    },
    "params_M": {
        "params",
        "paramsm",
        "parameters",
        "parametersm",
        "paramm",
        "nparams",
    },
    "gflops": {"gflops", "gflop", "flopsg", "computegflops"},
    "fps_inference": {
        "fps",
        "fpsinference",
        "inferencefps",
        "throughputfps",
    },
    "fps_end2end": {
        "fpsend2end",
        "end2endfps",
        "endtoendfps",
        "e2efps",
    },
}

KNOWN_SUMMARY_NAMES = {
    "run_card.json",
    "run_status.json",
    "summary.json",
    "evaluation_summary.json",
    "test_summary.json",
    "metrics.json",
    "val_metrics.json",
    "results.json",
    "model_availability.json",
    "done.json",
}


def norm(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        text = value.strip().replace(",", "")
        if not text:
            return None
        try:
            result = float(text)
        except ValueError:
            return None
    else:
        return None
    return result if math.isfinite(result) else None


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def first_value(obj: Any, aliases: set[str]) -> float | None:
    """Find the first finite numeric value whose key matches an alias."""
    if isinstance(obj, Mapping):
        # First inspect keys at this level.  This avoids accidentally choosing
        # a nested training value when a summary has a direct test metric.
        for key, value in obj.items():
            if norm(key) in aliases:
                number = finite_number(value)
                if number is not None:
                    return number
        for value in obj.values():
            found = first_value(value, aliases)
            if found is not None:
                return found
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            found = first_value(value, aliases)
            if found is not None:
                return found
    return None


def extract_metrics(obj: Any) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for field_name, aliases in METRIC_ALIASES.items():
        value = first_value(obj, aliases)
        if value is not None:
            metrics[field_name] = value
    return metrics


def find_field(obj: Any, names: Iterable[str]) -> Any:
    wanted = {norm(name) for name in names}
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if norm(key) in wanted:
                return value
        for value in obj.values():
            found = find_field(value, names)
            if found is not None:
                return found
    return None


def status_from(obj: Any) -> str | None:
    value = find_field(obj, ("status", "run_status", "state"))
    return str(value).strip() if value is not None else None


def model_from_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    compact = norm(text)
    aliases = {
        "yolo11n": "YOLO11n",
        "baseline": "YOLO11n",
        "ayolo": "A-YOLO",
        "dyolo": "D-YOLO",
        "cyolo": "C-YOLO",
        "dayolo": "DA-YOLO",
        "dcyolo": "DC-YOLO",
        "acyolo": "AC-YOLO",
        "dacyolo": "DAC-YOLO",
        "fdyolo": "FD-YOLO-reimpl",
        "fdyoloreimpl": "FD-YOLO-reimpl",
        "dtmyolo": "DTM-YOLO-reimpl",
        "dtmyoloreimpl": "DTM-YOLO-reimpl",
    }
    if compact in aliases:
        return aliases[compact]
    # Match a model token embedded in a run name such as
    # ``DAC-YOLO_seed42_pretrained``.
    for candidate in sorted(EXPECTED_MODELS, key=len, reverse=True):
        if norm(candidate) in compact:
            return candidate
    return None


def model_from_obj(obj: Any) -> str | None:
    if not isinstance(obj, Mapping):
        return None
    for key in (
        "model",
        "model_name",
        "model_id",
        "variant",
        "architecture",
        "name",
    ):
        value = find_field(obj, (key,))
        model = model_from_value(value)
        if model:
            return model
    return None


def infer_model_from_path(path: Path) -> str | None:
    # Use the longest names first so DAC-YOLO is not mistaken for D-YOLO.
    for candidate in sorted(EXPECTED_MODELS, key=len, reverse=True):
        if norm(candidate) in norm(str(path)):
            return candidate
    return None


def text_field(obj: Any, names: Iterable[str]) -> str | None:
    value = find_field(obj, names)
    if value is None or isinstance(value, (dict, list, tuple)):
        return None
    text = str(value).strip()
    return text or None


@dataclass
class Candidate:
    model: str
    source: Path
    metrics: dict[str, float] = field(default_factory=dict)
    status: str | None = None
    run_id: str | None = None
    seed: str | None = None
    init: str | None = None
    data_version: str | None = None
    weight_exists: bool = False
    note: str = ""

    def rank(self) -> tuple[int, int, int, int, int, int]:
        status = norm(self.status or "")
        completed = int(status in {"completed", "success", "passed", "ok", "done"})
        has_metrics = int(bool(self.metrics))
        return (
            completed,
            has_metrics,
            int(self.weight_exists),
            int(norm(self.data_version or "") in {"v1", "version1", "current"}),
            int(str(self.seed or "") in {"42", "2026"}),
            len(self.metrics),
        )


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    except (OSError, csv.Error, UnicodeDecodeError):
        return []


def row_value(row: Mapping[str, Any], names: Iterable[str]) -> Any:
    """Get a CSV field without depending on header capitalization."""
    wanted = {norm(name) for name in names}
    for key, value in row.items():
        if norm(key) in wanted:
            return value
    return None


def is_epoch_csv(path: Path) -> bool:
    return norm(path.name) == "resultscsv"


def candidate_from_json(path: Path, obj: Any) -> Candidate | None:
    model = model_from_obj(obj) or infer_model_from_path(path)
    if not model:
        return None
    metrics = extract_metrics(obj)
    status = status_from(obj)
    weight_value = find_field(obj, ("weights", "best_weights", "checkpoint"))
    weight_exists = False
    if weight_value:
        weight_path = Path(str(weight_value))
        weight_exists = weight_path.exists() or (path.parent / weight_path).exists()
    weight_exists = weight_exists or any(
        p.is_file() for p in (path.parent / "weights").glob("best*.pt")
    ) if (path.parent / "weights").exists() else weight_exists
    return Candidate(
        model=model,
        source=path,
        metrics=metrics,
        status=status,
        run_id=text_field(obj, ("run_id", "id", "run")),
        seed=text_field(obj, ("seed",)),
        init=text_field(obj, ("init", "initialization", "pretrained")),
        data_version=text_field(obj, ("data_version", "dataset_version", "version")),
        weight_exists=weight_exists,
    )


def candidate_from_csv(path: Path, row: Mapping[str, Any], row_number: int) -> Candidate | None:
    model = None
    for key in ("model", "model_name", "model_id", "variant", "architecture", "name", "run"):
        model = model_from_value(row_value(row, (key,)))
        if model:
            break
    model = model or (infer_model_from_path(path) if is_epoch_csv(path) else None)
    if not model:
        return None
    metrics = extract_metrics(row)
    raw_status = row_value(row, ("evidence", "status", "result"))
    parsed_status = str(raw_status).strip() if raw_status not in (None, "") else None
    # Ultralytics results.csv contains one row per epoch.  Select the last row
    # with metrics; the caller later compares it with summary artifacts.
    return Candidate(
        model=model,
        source=path,
        metrics=metrics,
        status=parsed_status or ("COMPLETED" if metrics else "FOUND_NO_METRICS"),
        run_id=f"{path.stem}:row{row_number}",
        seed=text_field(row, ("seed",)),
        init=text_field(row, ("init", "initialization", "pretrained")),
        data_version=text_field(row, ("data_version", "dataset_version")),
        weight_exists=any(path.parent.glob("weights/best*.pt")),
        note=(parsed_status + "; " if parsed_status else "")
        + ("last CSV row" if is_epoch_csv(path) else "CSV summary row"),
    )


def collect_candidates(root: Path) -> tuple[list[Candidate], list[str]]:
    candidates: list[Candidate] = []
    warnings: list[str] = []

    json_paths = sorted(
        p for p in root.rglob("*.json") if p.name.lower() in KNOWN_SUMMARY_NAMES
    )
    for path in json_paths:
        obj = load_json(path)
        candidate = candidate_from_json(path, obj)
        if candidate:
            candidates.append(candidate)

    csv_paths = sorted(root.rglob("*.csv"))
    for path in csv_paths:
        name = norm(path.name)
        relevant = (
            is_epoch_csv(path)
            or "comparison" in name
            or "evaluation" in name
            or "summary" in name
            or "availability" in name
            or "metric" in name
            or name.startswith("table")
            or name == "permodelresultscsv"
        )
        if not relevant:
            continue
        rows = read_csv_rows(path)
        for index, row in enumerate(rows, start=2):
            candidate = candidate_from_csv(path, row, index)
            if candidate:
                candidates.append(candidate)

    if not candidates:
        warnings.append(f"No recognizable run artifacts found under {root}")
    return candidates, warnings


def merge_candidates(candidates: list[Candidate]) -> dict[str, Candidate]:
    selected: dict[str, Candidate] = {}
    for model in EXPECTED_MODELS:
        matching = [candidate for candidate in candidates if candidate.model == model]
        if not matching:
            continue
        # Prefer a summary with the most metrics, then a completed run and an
        # actual checkpoint.  Stable source ordering makes ties reproducible.
        matching.sort(key=lambda item: (item.rank(), str(item.source)), reverse=True)
        best = matching[0]
        # A run card can contain identity fields while its sibling results.csv
        # contains the metrics.  Merge sibling candidates from the same folder.
        siblings = [
            item
            for item in matching
            if item.source.parent == best.source.parent and item.metrics
        ]
        merged_metrics = dict(best.metrics)
        for item in sorted(siblings, key=lambda value: value.rank(), reverse=True):
            for key, value in item.metrics.items():
                merged_metrics.setdefault(key, value)
        best.metrics = merged_metrics
        selected[model] = best
    return selected


def display_value(value: Any) -> str:
    number = finite_number(value)
    if number is None:
        return ""
    return f"{number:.6g}"


def build_rows(selected: dict[str, Candidate], root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for model in EXPECTED_MODELS:
        candidate = selected.get(model)
        if candidate is None:
            row = {
                "model": model,
                "variant": VARIANT_BY_MODEL[model],
                "status": "NOT_FOUND",
                "evidence_path": "",
                "run_id": "",
                "seed": "",
                "init": "",
                "data_version": "",
                "note": "No matching artifact found; no value was fabricated.",
            }
            row.update({field_name: "" for field_name in METRIC_FIELDS})
        else:
            status = norm(candidate.status or "")
            if status in {"warninglosslog", "warning"}:
                display_status = "WARNING_LOSS_LOG"
            elif candidate.metrics and status not in {"failed", "error", "aborted"}:
                display_status = "COMPLETED"
            elif status in {"failed", "error", "aborted"}:
                display_status = "FAILED"
            else:
                display_status = "FOUND_NO_METRICS"
            row = {
                "model": model,
                "variant": VARIANT_BY_MODEL[model],
                "status": display_status,
                "evidence_path": str(candidate.source.relative_to(root))
                if candidate.source.is_relative_to(root)
                else str(candidate.source),
                "run_id": candidate.run_id or "",
                "seed": candidate.seed or "",
                "init": candidate.init or "",
                "data_version": candidate.data_version or "",
                "note": candidate.note,
            }
            row.update(
                {
                    field_name: display_value(candidate.metrics.get(field_name))
                    for field_name in METRIC_FIELDS
                }
            )
        rows.append(row)
    return rows


CSV_FIELDS = (
    "model",
    "variant",
    "status",
    "mAP50",
    "mAP5095",
    "precision",
    "recall",
    "params_M",
    "gflops",
    "fps_inference",
    "fps_end2end",
    "seed",
    "init",
    "data_version",
    "run_id",
    "evidence_path",
    "note",
)


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def markdown_cell(value: str) -> str:
    return value.replace("|", "\\|") if value else "—"


def write_markdown(path: Path, rows: list[dict[str, str]], root: Path) -> None:
    headers = (
        "Model",
        "Variant",
        "Status",
        "mAP50",
        "mAP50-95",
        "Precision",
        "Recall",
        "Params (M)",
        "Evidence",
    )
    lines = [
        "# Evaluation summary",
        "",
        f"Source root: `{root}`",
        "",
        "The table contains only values read from saved run artifacts. A blank cell means that the artifact did not provide that metric; `NOT_FOUND` means no artifact for that model was found.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                markdown_cell(row[key])
                for key in (
                    "model",
                    "variant",
                    "status",
                    "mAP50",
                    "mAP5095",
                    "precision",
                    "recall",
                    "params_M",
                    "evidence_path",
                )
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_audit(
    path: Path,
    root: Path,
    candidates: list[Candidate],
    selected: dict[str, Candidate],
    warnings: list[str],
) -> None:
    payload = {
        "root": str(root),
        "expected_models": list(EXPECTED_MODELS),
        "selected_models": sorted(selected),
        "missing_models": [model for model in EXPECTED_MODELS if model not in selected],
        "warnings": warnings,
        "candidates": [
            {
                "model": item.model,
                "source": str(item.source),
                "status": item.status,
                "metrics": item.metrics,
                "run_id": item.run_id,
                "seed": item.seed,
                "init": item.init,
                "data_version": item.data_version,
                "weight_exists": item.weight_exists,
                "note": item.note,
            }
            for item in candidates
        ],
        "selection_rule": "completed > metrics > checkpoint > data_version v1 > seed 42/2026 > metric count",
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory containing Kaggle/results artifacts.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/tables"),
        help="Output directory for CSV, Markdown, and audit JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.expanduser().resolve()
    if not root.exists():
        raise SystemExit(f"Root does not exist: {root}")
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    candidates, warnings = collect_candidates(root)
    selected = merge_candidates(candidates)
    rows = build_rows(selected, root)

    csv_path = out / "evaluation_summary.csv"
    md_path = out / "evaluation_summary.md"
    audit_path = out / "evaluation_audit.json"
    write_csv(csv_path, rows)
    write_markdown(md_path, rows, root)
    write_audit(audit_path, root, candidates, selected, warnings)

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {audit_path}")
    print(f"Found artifacts for {len(selected)}/{len(EXPECTED_MODELS)} expected models.")
    missing = [model for model in EXPECTED_MODELS if model not in selected]
    if missing:
        print("Missing: " + ", ".join(missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
