"""Import completed plant identifier artifacts into local MLflow.

This script never imports or calls the training code. It validates and logs the
existing completed run directory only; the source checkpoint is read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from mlops.config.mlflow_config import ROOT, get_tracker

RUN_DIRECTORY = (
    ROOT
    / "data/datasets/agri_vision_20k/plant_identification/model_artifacts"
    / "run_20261129_195943"
)
REQUIRED_ARTIFACTS = (
    "best_model.pt",
    "evaluation.json",
    "training_config.json",
    "class_mapping.json",
    "training_log.csv",
    "confusion_matrix.csv",
)
EXPERIMENT_NAME = "AgriVision_AI_Plant_Identification"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def import_existing_run(run_directory: Path = RUN_DIRECTORY) -> str:
    """Log existing evidence and return the MLflow run ID; never trains."""
    run_directory = run_directory.resolve()
    missing = [name for name in REQUIRED_ARTIFACTS if not (run_directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Completed run is incomplete at {run_directory}; missing: {', '.join(missing)}"
        )

    evaluation = _read_json(run_directory / "evaluation.json")
    training = _read_json(run_directory / "training_config.json")
    mapping = _read_json(run_directory / "class_mapping.json")
    if evaluation.get("report_type") != "genuine_model_evaluation":
        raise ValueError("Refusing to log metrics without genuine_model_evaluation provenance")
    if evaluation.get("data_origin") != "real_dataset":
        raise ValueError("Refusing to log metrics not marked as real_dataset")
    if evaluation.get("model_version") != "candidate-1":
        raise ValueError("Unexpected model version in the existing evaluation report")
    if len(mapping.get("classes", [])) != 14 or len(mapping.get("class_to_index", {})) != 14:
        raise ValueError("The existing class mapping must contain exactly 14 classes")
    if evaluation.get("evaluated_images", 0) <= 0:
        raise ValueError("Evaluation report has no evaluated images")

    required_metrics = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
    metrics: dict[str, float] = {}
    for key in required_metrics:
        value = evaluation.get(key)
        if not isinstance(value, (int, float)):
            raise ValueError(f"Evaluation report is missing numeric metric {key!r}")
        metrics[f"test_{key}"] = float(value)
    if isinstance(evaluation.get("test_loss"), (int, float)):
        metrics["test_loss"] = float(evaluation["test_loss"])
    for plant_id, values in evaluation.get("per_class", {}).items():
        safe_id = "".join(ch if ch.isalnum() else "_" for ch in plant_id)
        for metric_name in ("precision", "recall", "f1"):
            value = values.get(metric_name)
            if isinstance(value, (int, float)):
                metrics[f"per_class_{safe_id}_{metric_name}"] = float(value)

    checkpoint = run_directory / "best_model.pt"
    checkpoint_sha256 = _sha256(checkpoint)
    params = {
        "model_name": evaluation.get("model_name", "AgriVisionSmallCNN-v1 plant identifier"),
        "model_version": evaluation["model_version"],
        "architecture": training.get("architecture", "unavailable"),
        "initialization": training.get("initialization", "unavailable"),
        "pretrained_weights": str(training.get("pretrained_weights", "unavailable")),
        "dataset": evaluation.get("dataset", training.get("dataset", "unavailable")),
        "taxonomy_version": evaluation.get("taxonomy_version", "unavailable"),
        "seed": training.get("seed", "unavailable"),
        "input_size": json.dumps(training.get("input_size", "unavailable")),
        "batch_size": training.get("batch_size", "unavailable"),
        "max_epochs": training.get("max_epochs", "unavailable"),
        "optimizer": training.get("optimizer", "unavailable"),
        "learning_rate": training.get("learning_rate", "unavailable"),
        "loss": training.get("loss", "unavailable"),
        "device": training.get("device", "unavailable"),
        "training_count": training.get("training_count", "unavailable"),
        "validation_count": training.get("validation_count", "unavailable"),
        "test_count": training.get("test_count", "unavailable"),
        "evaluated_images": evaluation["evaluated_images"],
        "checkpoint_reference": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": checkpoint_sha256,
        "source_run_directory": run_directory.name,
    }

    # Keep the shared/default experiment configured for existing disease
    # workflows; this import belongs in its own dedicated experiment.
    os.environ["MLFLOW_EXPERIMENT_NAME"] = EXPERIMENT_NAME
    tracker = get_tracker()
    mlflow = tracker._mlflow
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(f"MLflow experiment {EXPERIMENT_NAME!r} was not created")
    source_tag = run_directory.name
    existing = mlflow.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.source_artifact_run = '{source_tag}'",
    )
    if not existing.empty:
        row = existing.sort_values("start_time", ascending=False).iloc[0]
        if row["status"] == "FINISHED":
            return str(row["run_id"])
        raise RuntimeError(
            f"A prior import for {source_tag} exists with status {row['status']}; inspect it before retrying"
        )

    tags = {
        "model_type": "CNN",
        "task": "plant_identification",
        "classes": "14",
        "dataset": "PlantVillage",
        "status": "candidate",
        "training_method": "from_scratch",
        "source_artifact_run": source_tag,
        "data_origin": "real_dataset",
        "evaluation_report_type": evaluation["report_type"],
    }
    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name="plant_identifier_candidate_1_existing_run_import",
        tags=tags,
    ) as active_run:
        mlflow.log_params({key: str(value)[:500] for key, value in params.items()})
        mlflow.log_metrics(metrics)
        for filename, artifact_path in (
            ("best_model.pt", "model"),
            ("evaluation.json", "evaluation"),
            ("training_config.json", "training"),
            ("class_mapping.json", "mapping"),
            ("training_log.csv", "training"),
            ("confusion_matrix.csv", "evaluation"),
        ):
            mlflow.log_artifact(str(run_directory / filename), artifact_path)
        return active_run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIRECTORY)
    args = parser.parse_args()
    run_id = import_existing_run(args.run_dir)
    print(json.dumps({"experiment": EXPERIMENT_NAME, "run_id": run_id, "source": str(args.run_dir)}))


if __name__ == "__main__":
    main()
