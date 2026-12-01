"""Read-only verification for the selected plant and unified disease candidates."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

import model_registry  # noqa: E402

PLANT_ID = "shared.plant.identifier.plantvillage14"
PLANT_VERSION = "candidate-2"
DISEASE_ID = "shared.disease.unified.plantvillage9"
DISEASE_VERSION = "candidate-20261129T233923Z"
EXPECTED_SHA256 = {
    (PLANT_ID, PLANT_VERSION): "b8e33607870ed277a79583c78c4c1ef0490377c70b13e23c6628510777d59a4c",
    (DISEASE_ID, DISEASE_VERSION): "0cef28cad387aefcbd2455de26ed78a439b9da59efd2c2f5700265ec6ed2c787",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mlflow_status(run_id: str) -> dict[str, Any]:
    """Read local MLflow status if configured storage exists; never create a run."""
    from mlops.config.mlflow_config import _resolve_tracking_uri
    import mlflow

    mlflow.set_tracking_uri(_resolve_tracking_uri("sqlite:///mlflow.db"))
    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)
    artifacts: list[str] = []

    def collect(folder: str = "") -> None:
        for artifact in client.list_artifacts(run_id, folder):
            if artifact.is_dir:
                collect(artifact.path)
            else:
                artifacts.append(artifact.path)

    collect()
    return {"run_id": run.info.run_id, "status": run.info.status,
            "experiment_id": run.info.experiment_id, "run_name": run.info.run_name,
            "tags": dict(run.data.tags), "params": dict(run.data.params),
            "metrics": dict(run.data.metrics), "artifacts": sorted(artifacts)}


def verify() -> dict[str, Any]:
    records = model_registry.list_contract_models()
    output: list[dict[str, Any]] = []
    metrics: dict[str, float] = {}
    for model_id, version in ((PLANT_ID, PLANT_VERSION), (DISEASE_ID, DISEASE_VERSION)):
        record = next((item for item in records if item.get("model_id") == model_id and
                       item.get("model_version") == version), None)
        if record is None:
            raise ValueError(f"Missing registered model version {model_id}:{version}")
        model_registry.validate_model_record(record)
        model_registry._verify_evaluation(record.get("metrics"), record)
        model_registry._verify_model_artifact(record)
        checkpoint = model_registry._resolve_checkpoint_path(record["checkpoint_location"])
        digest = _sha256(checkpoint)
        if digest != EXPECTED_SHA256[(model_id, version)] or digest != record["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint digest mismatch for {model_id}:{version}")
        run = _mlflow_status(record["mlflow_run_id"])
        if run["status"] != "FINISHED":
            raise ValueError(f"MLflow run is not FINISHED for {model_id}:{version}")
        expected_task_tag = ("plant_identification" if record["task_type"] == "plant_identification"
                             else "unified_disease_classification")
        task_tag = run["tags"].get("task", run["tags"].get("task_type"))
        if task_tag != expected_task_tag or run["tags"].get("model_status") != "candidate":
            raise ValueError(f"MLflow task/status tags do not match registry record {model_id}:{version}")
        if model_id == PLANT_ID and run["tags"].get("model_version") != version:
            raise ValueError("Plant Candidate-2 MLflow version tag does not match the registry")
        if model_id == DISEASE_ID and version not in run["run_name"]:
            raise ValueError("Unified disease MLflow run name does not identify the registry version")
        expected_artifacts = (
            {"candidate2/best_model.pt", "candidate2/class_mapping.json",
             "candidate2/training_config.json", "candidate2/evaluation_report.json"}
            if model_id == PLANT_ID else
            {"candidate/model.safetensors", "candidate/class_mapping.json",
             "candidate/training_config.yaml", "candidate/evaluation_report.json"}
        )
        if not expected_artifacts <= set(run["artifacts"]):
            raise ValueError(f"MLflow run is missing candidate artifacts for {model_id}:{version}")
        for metric_name in ("accuracy", "macro_f1"):
            mlflow_metric = run["metrics"].get(f"test_{metric_name}")
            if mlflow_metric is None or abs(float(mlflow_metric) - float(record["metrics"][metric_name])) > 1e-12:
                raise ValueError(f"MLflow test {metric_name} does not match registry evidence")
        if record.get("approval_status") != "candidate":
            raise ValueError(f"Expected unapproved candidate status for {model_id}:{version}")
        metric_key = "plant" if record["task_type"] == "plant_identification" else "disease"
        metrics[f"{metric_key}_test_accuracy"] = float(record["metrics"]["accuracy"])
        metrics[f"{metric_key}_test_macro_f1"] = float(record["metrics"]["macro_f1"])
        if record["task_type"] == "plant_identification":
            training = json.loads((checkpoint.parent / "training_config.json").read_text(encoding="utf-8"))
            if training.get("training", {}).get("image_size") != 128:
                raise ValueError("Plant Candidate-2 preprocessing resolution differs from its training metadata")
            preprocessing = {"resize": [128, 128], "color": "RGB", "resample": "bilinear",
                             "scale": "1/255", "normalize": "ImageNet", "tensor": "NCHW float32"}
        else:
            bundle = model_registry._resolve_checkpoint_path(record["model_bundle_location"])
            processor = json.loads((bundle / "preprocessor_config.json").read_text(encoding="utf-8"))
            if (processor.get("size") != {"height": 128, "width": 128} or
                    processor.get("do_normalize") is not True or processor.get("do_rescale") is not True or
                    processor.get("image_mean") != [0.485, 0.456, 0.406] or
                    processor.get("image_std") != [0.229, 0.224, 0.225]):
                raise ValueError("Unified disease processor configuration does not match its trained preprocessing")
            preprocessing = {"config": str(Path(record["model_bundle_location"]) / "preprocessor_config.json"),
                             "resize": [128, 128], "color": "RGB", "normalization": "ImageNet verified"}
        output.append({
            "model_id": model_id,
            "model_version": version,
            "task_type": record["task_type"],
            "approval_status": record["approval_status"],
            "checkpoint": record["checkpoint_location"],
            "checkpoint_sha256": digest,
            "class_count": len(record["plant_classes"] or record["disease_classes"]),
            "class_mapping_digest": record["class_mapping_digest"],
            "taxonomy_version": record["taxonomy_version"],
            "evaluation_report": record["metrics"]["evaluation_report"],
            "evaluation_images": record["metrics"]["number_of_evaluated_images"],
            "preprocessing": preprocessing,
            "mlflow": run,
            "currently_routable": model_registry.is_routable(record),
        })
    return {
        "report_type": "selected_model_lifecycle_integrity",
        "status": "passed",
        "registry_transitions_performed": False,
        "training_performed": False,
        "models": output,
        "metrics": metrics,
    }


def main() -> None:
    report = verify()
    report_path = ROOT / "mlops/verification/selected_model_verification.json"
    metrics_path = ROOT / "mlops/verification/selected_model_metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    metrics_path.write_text(json.dumps(report["metrics"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
