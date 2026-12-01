"""Verify existing plant identifier artifacts and expose their real metrics.

This is an integrity check only. It does not load the CNN, run inference, or
modify the source checkpoint or evaluation artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "data/datasets/agri_vision_20k/plant_identification/model_artifacts/run_20261129_195943"
DATASET = ROOT / "data/datasets/agri_vision_20k/plant_identification"
VALIDATION = ROOT / "mlops/verification/plant_identification_dataset_validation.json"
REPORT = ROOT / "mlops/verification/plant_identification_artifact_validation.json"
METRICS = ROOT / "mlops/verification/plant_identification_metrics.json"


def _json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_artifacts(run_dir: Path = RUN, dataset_dir: Path = DATASET,
                     validation_path: Path = VALIDATION) -> tuple[dict[str, Any], dict[str, float]]:
    """Validate existing evidence; return a report and copied genuine metrics."""
    run_dir = run_dir.resolve()
    validation = _json(validation_path)
    if validation.get("status") != "passed":
        raise ValueError("Dataset validation must pass before artifact verification")
    required = (
        "best_model.pt", "evaluation.json", "training_config.json",
        "class_mapping.json", "training_log.csv", "confusion_matrix.csv",
    )
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing existing model artifacts: {', '.join(missing)}")

    evaluation = _json(run_dir / "evaluation.json")
    training = _json(run_dir / "training_config.json")
    model_mapping = _json(run_dir / "class_mapping.json")
    dataset_mapping = _json(dataset_dir / "class_mapping.json")
    if evaluation.get("report_type") != "genuine_model_evaluation" or evaluation.get("data_origin") != "real_dataset":
        raise ValueError("Evaluation artifact lacks genuine real-dataset provenance")
    if model_mapping != dataset_mapping:
        raise ValueError("Model class mapping differs from the plant identification dataset mapping")
    classes = [item.get("plant_id") for item in model_mapping.get("classes", [])]
    per_class = evaluation.get("per_class", {})
    if len(classes) != 14 or set(per_class) != set(classes):
        raise ValueError("Evaluation class mapping is incomplete or incompatible")

    metric_values: dict[str, float] = {}
    for source, target in (
        ("accuracy", "test_accuracy"),
        ("macro_precision", "test_macro_precision"),
        ("macro_recall", "test_macro_recall"),
        ("macro_f1", "test_macro_f1"),
    ):
        value = evaluation.get(source)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid recorded evaluation metric: {source}")
        metric_values[target] = float(value)
    if evaluation.get("evaluated_images") != validation.get("split_counts", {}).get("test"):
        raise ValueError("Evaluation image count does not match the validated test split")

    matrix = evaluation.get("confusion_matrix")
    if not isinstance(matrix, list) or len(matrix) != len(classes):
        raise ValueError("Evaluation confusion matrix has an invalid row count")
    for index, plant_id in enumerate(classes):
        row = matrix[index]
        support = per_class[plant_id].get("support")
        if len(row) != len(classes) or sum(row) != support:
            raise ValueError(f"Confusion matrix support does not match class {plant_id}")
        for metric_name in ("precision", "recall", "f1"):
            value = per_class[plant_id].get(metric_name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {metric_name} for class {plant_id}")
            safe_id = "".join(ch if ch.isalnum() else "_" for ch in plant_id)
            metric_values[f"per_class_{safe_id}_{metric_name}"] = float(value)

    cm_path = run_dir / "confusion_matrix.csv"
    with cm_path.open("r", encoding="utf-8-sig", newline="") as stream:
        cm_rows = list(csv.reader(stream))
    if len(cm_rows) != len(classes) + 1 or any(len(row) != len(classes) + 1 for row in cm_rows):
        raise ValueError("Confusion matrix CSV shape does not match the 14-class mapping")

    checkpoint = run_dir / "best_model.pt"
    expected_checkpoint = evaluation.get("checkpoint", "").replace("\\", "/")
    actual_checkpoint = checkpoint.relative_to(ROOT).as_posix()
    if expected_checkpoint != actual_checkpoint:
        raise ValueError("Evaluation checkpoint reference does not point at the existing run checkpoint")
    if training.get("pretrained_weights") is not False:
        raise ValueError("Training configuration does not verify from-scratch initialization")

    report = {
        "report_type": "plant_identification_artifact_integrity",
        "status": "passed",
        "metrics_origin": evaluation["report_type"],
        "data_origin": evaluation["data_origin"],
        "model_name": evaluation.get("model_name"),
        "model_version": evaluation.get("model_version"),
        "checkpoint_reference": actual_checkpoint,
        "checkpoint_sha256": _sha256(checkpoint),
        "dataset": evaluation.get("dataset"),
        "evaluated_at_utc": evaluation.get("evaluated_at_utc"),
        "evaluated_images": evaluation.get("evaluated_images"),
        "class_count": len(classes),
        "model_was_loaded_or_evaluated_by_this_stage": False,
        "checkpoint_modified": False,
    }
    return report, metric_values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET)
    parser.add_argument("--validation", type=Path, default=VALIDATION)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--metrics", type=Path, default=METRICS)
    args = parser.parse_args()
    report, metrics = verify_artifacts(args.run_dir, args.dataset_dir, args.validation)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.metrics.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
