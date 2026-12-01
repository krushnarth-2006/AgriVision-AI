"""Evaluate a real AgriVision model against a labeled image directory.

Demo-mode predictions are synthetic and are never accepted for classification
metrics. Evaluation data is expected at ``data/eval_images/<label>/*``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "backend"))

PARAMS_FILE = ROOT / "params.yaml"
REPORT_FILE = ROOT / "mlops" / "evaluation" / "metrics.json"
SCALAR_METRICS_FILE = ROOT / "mlops" / "evaluation" / "dvc_metrics.json"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


class EvaluationError(RuntimeError):
    """Raised when a genuine evaluation cannot safely be performed."""


def _load_params() -> dict[str, Any]:
    return yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8")) if PARAMS_FILE.exists() else {}


def _collect_images(eval_dir: Path) -> list[tuple[Path, str]]:
    """Collect images in ``<class label>/<image>`` directories."""
    if not eval_dir.exists() or not eval_dir.is_dir():
        raise EvaluationError(f"Evaluation dataset directory does not exist: {eval_dir}")
    pairs = [
        (image_path, class_dir.name)
        for class_dir in sorted(eval_dir.iterdir()) if class_dir.is_dir()
        for image_path in sorted(class_dir.iterdir())
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES
    ]
    if not pairs:
        raise EvaluationError(f"Evaluation dataset is empty: {eval_dir}")
    return pairs


def _model_labels(model: Any) -> list[str]:
    """Return the checkpoint's ordered class labels, rejecting invalid maps."""
    id2label = getattr(getattr(model, "config", None), "id2label", None)
    if not isinstance(id2label, dict) or not id2label:
        raise EvaluationError("Loaded model checkpoint has no usable config.id2label class mapping.")
    try:
        labels = [str(id2label[index]) for index in range(len(id2label))]
    except (KeyError, TypeError) as exc:
        raise EvaluationError("Loaded model checkpoint has a non-contiguous id2label mapping.") from exc
    if len(set(labels)) != len(labels) or any(not label for label in labels):
        raise EvaluationError("Loaded model checkpoint has duplicate or empty class labels.")
    return labels


def _validate_images_and_labels(
    pairs: list[tuple[Path, str]], labels: list[str], eval_dir: Path
) -> tuple[list[tuple[Path, str]], str]:
    """Verify every image and label; return valid samples and content identity."""
    from PIL import Image, UnidentifiedImageError

    unknown = sorted({label for _, label in pairs} - set(labels))
    if unknown:
        raise EvaluationError(f"Evaluation dataset contains labels not supported by this model: {unknown}")

    digest = hashlib.sha256()
    valid: list[tuple[Path, str]] = []
    for image_path, label in pairs:
        try:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                image.convert("RGB").load()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise EvaluationError(f"Invalid or unreadable evaluation image {image_path}: {exc}") from exc
        relative = image_path.relative_to(eval_dir).as_posix()
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with image_path.open("rb") as image_file:
            for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
                digest.update(chunk)
        valid.append((image_path, label))
    return valid, f"sha256:{digest.hexdigest()}"


def _predict_label(image: Any, model: Any, processor: Any) -> str:
    """Run inference directly through the loaded checkpoint; never use demo API."""
    import torch

    encoded = processor(images=image.convert("RGB"), return_tensors="pt")
    try:
        device = next(model.parameters()).device
        encoded = {key: value.to(device) for key, value in encoded.items()}
    except (AttributeError, StopIteration, TypeError):
        # Simple model wrappers may not expose parameters; standard HF models do.
        pass
    model.eval()
    with torch.inference_mode():
        logits = model(**encoded).logits
    class_index = int(logits.argmax(dim=-1).item())
    try:
        return str(model.config.id2label[class_index])
    except (AttributeError, KeyError, TypeError) as exc:
        raise EvaluationError(f"Model returned class index {class_index} without a matching label.") from exc


def _model_identity(model: Any, model_cfg: dict[str, Any], configured_checkpoint: str) -> dict[str, str]:
    config = getattr(model, "config", None)
    checkpoint = str(getattr(config, "_name_or_path", None) or configured_checkpoint)
    commit = getattr(config, "_commit_hash", None)
    version = str(commit or "unknown")
    try:
        import model_registry
        active = model_registry.get_active_model()
        if active.get("name") == checkpoint:
            version = str(active.get("version", version))
        elif model_cfg.get("name") == checkpoint:
            version = str(model_cfg.get("version", version))
    except Exception:
        # Registry metadata is optional; it must not prevent model evaluation.
        pass
    return {
        "model_name": checkpoint,
        "model_version": version,
        "checkpoint_reference": checkpoint,
    }


def run_evaluation(
    eval_dir: Path | None = None,
    report_path: Path | None = None,
    dvc_metrics_path: Path | None = None,
    *,
    log_mlflow: bool = True,
    data_origin: str = "provided_labeled_dataset",
) -> dict[str, Any]:
    """Validate inputs, evaluate a loaded real model, and write a JSON report.

    ``log_mlflow=False`` is intended for isolated tests. Reports explicitly
    identify genuine results and contain no metrics for synthetic fixtures.
    """
    if data_origin not in {"provided_labeled_dataset", "test_fixture"}:
        raise EvaluationError(f"Unsupported evaluation data origin: {data_origin!r}")
    if data_origin == "test_fixture" and log_mlflow:
        raise EvaluationError("Test-fixture evaluations must not be logged as model performance in MLflow.")
    if os.getenv("AGRIVISION_DEMO", "0") == "1":
        raise EvaluationError("Evaluation is disabled while AGRIVISION_DEMO=1; unset it to evaluate a real model.")

    import ai_model

    try:
        model, processor = ai_model.require_loaded_model()
    except RuntimeError as exc:
        raise EvaluationError(f"A real model and image processor are required: {exc}") from exc
    if model is None or processor is None:
        raise EvaluationError("A real model and image processor must both be loaded before evaluation.")

    params = _load_params()
    model_cfg = params.get("model", {})
    eval_cfg = params.get("evaluation", {})
    if eval_dir is None:
        eval_dir = ROOT / eval_cfg.get("eval_data_dir", "data/eval_images")
    eval_dir = Path(eval_dir)
    pairs = _collect_images(eval_dir)
    labels = _model_labels(model)
    pairs, dataset_identity = _validate_images_and_labels(pairs, labels, eval_dir)

    from PIL import Image
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    y_true: list[str] = []
    y_pred: list[str] = []
    for image_path, true_label in pairs:
        try:
            with Image.open(image_path) as image:
                predicted_label = _predict_label(image, model, processor)
        except EvaluationError:
            raise
        except Exception as exc:
            raise EvaluationError(f"Inference failed for {image_path}: {exc}") from exc
        if predicted_label not in labels:
            raise EvaluationError(f"Model predicted unsupported label {predicted_label!r} for {image_path}.")
        y_true.append(true_label)
        y_pred.append(predicted_label)

    evaluated_labels = sorted(set(y_true))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=evaluated_labels, average="macro", zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    identity = _model_identity(model, model_cfg, ai_model.MODEL_PATH)
    report: dict[str, Any] = {
        "result_type": "test_fixture_evaluation" if data_origin == "test_fixture" else "genuine_model_evaluation",
        "data_origin": data_origin,
        "synthetic_data": data_origin == "test_fixture",
        **identity,
        "dataset_identity": dataset_identity,
        "dataset_path": str(eval_dir.resolve()),
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "number_of_evaluated_images": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        },
        "confusion_matrix": {"labels": labels, "matrix": matrix.tolist()},
    }

    destination = Path(report_path) if report_path is not None else REPORT_FILE
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    scalar_metrics = {
        key: report[key]
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "number_of_evaluated_images")
    }
    metrics_destination = (
        Path(dvc_metrics_path)
        if dvc_metrics_path is not None
        else SCALAR_METRICS_FILE if destination == REPORT_FILE
        else destination.with_name("dvc_metrics.json")
    )
    metrics_destination.parent.mkdir(parents=True, exist_ok=True)
    metrics_destination.write_text(json.dumps(scalar_metrics, indent=2) + "\n", encoding="utf-8")

    if log_mlflow:
        from mlops.config.mlflow_config import get_tracker

        tracker = get_tracker()
        with tracker.start_run(
            run_name="inference_evaluation",
            tags={
                "model": identity["model_name"],
                "model_version": identity["model_version"],
                "dataset_identity": dataset_identity,
                "result_type": "genuine_model_evaluation",
            },
        ):
            tracker.log_params({
                "model_name": identity["model_name"],
                "model_version": identity["model_version"],
                "checkpoint_reference": identity["checkpoint_reference"],
                "dataset_identity": dataset_identity,
                "evaluation_images": len(y_true),
            })
            tracker.log_metrics({
                "accuracy": report["accuracy"],
                "macro_precision": report["macro_precision"],
                "macro_recall": report["macro_recall"],
                "macro_f1": report["macro_f1"],
            })
            tracker.log_artifact(str(destination))
            tracker.set_tag("eval_status", "complete")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a real AgriVision model on labeled images.")
    parser.add_argument("--eval-dir", type=Path, default=None, help="Labeled image directory (class subfolders).")
    parser.add_argument("--report", type=Path, default=REPORT_FILE, help="Detailed JSON evaluation report path.")
    parser.add_argument("--dvc-metrics", type=Path, default=SCALAR_METRICS_FILE,
                        help="Scalar-only metrics JSON path declared by the DVC stage.")
    args = parser.parse_args()
    try:
        result = run_evaluation(args.eval_dir, args.report, args.dvc_metrics)
    except EvaluationError as exc:
        parser.error(str(exc))
    print(f"Genuine evaluation report written to {args.report}")
    print(json.dumps({key: result[key] for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}, indent=2))
