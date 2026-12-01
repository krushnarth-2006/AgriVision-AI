import csv
import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mlops.retraining.workflow import training_trigger, validate_new_dataset_manifest
from mlops.training.retrain import run_retraining


def test_legacy_retraining_entry_point_cannot_train_or_change_registry():
    result = run_retraining(epochs_override=1)
    assert result["decision"] == "blocked_no_active_baseline"
    assert result["training_authorized"] is False
    assert result["training_performed"] is False
    assert result["registry_changed"] is False


def test_unlabeled_distribution_shift_never_authorizes_training():
    active = {"approval_status": "active", "model_version": "v2", "metrics": {"macro_f1": .9}}
    report = {"models": [{"status": "available", "prediction_drift": {"status": "alert"}, "data_drift": {"features": {}}}]}
    result = training_trigger(active_model=active, monitoring_report=report, audited_metrics=None)
    assert result["decision"] == "human_review_required"
    assert result["training_authorized"] is False


def test_verified_metrics_must_match_the_active_version_and_show_real_degradation():
    active = {"approval_status": "active", "model_version": "v2", "metrics": {"macro_f1": .9}}
    evidence = {"result_type": "genuine_model_evaluation", "data_origin": "real_dataset",
                "synthetic_data": False, "model_version": "v2", "number_of_evaluated_images": 500,
                "macro_f1": .84}
    result = training_trigger(active_model=active, monitoring_report=None, audited_metrics=evidence)
    assert result["decision"] == "candidate_training_review_required"
    assert result["training_authorized"] is False
    evidence["model_version"] = "candidate"
    assert training_trigger(active_model=active, monitoring_report=None,
                            audited_metrics=evidence)["decision"] == "invalid_performance_evidence"


def test_retraining_manifest_rejects_duplicate_group_split_leakage(tmp_path):
    files = []
    for i in range(6):
        path = tmp_path / f"image-{i}.bin"
        path.write_bytes(f"image-{i}".encode())
        files.append(path)
    manifest = tmp_path / "manifest.csv"
    fields = ["image_path", "class_id", "source_sha256", "duplicate_group_id", "split"]
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, path in enumerate(files):
            writer.writerow({"image_path": str(path), "class_id": "a" if index < 3 else "b",
                             "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "duplicate_group_id": "leaked-group" if index in (0, 1) else str(index),
                             "split": ["train", "test", "validation"][index % 3]})
    with pytest.raises(ValueError, match="duplicate group leaks"):
        validate_new_dataset_manifest(manifest, expected_classes={"a", "b"})


def test_retraining_manifest_accepts_isolated_labeled_splits(tmp_path):
    manifest = tmp_path / "manifest.csv"
    fields = ["image_path", "class_id", "source_sha256", "duplicate_group_id", "split"]
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for class_id in ("a", "b"):
            for split in ("train", "validation", "test"):
                for index in range(2):
                    path = tmp_path / f"{class_id}-{split}-{index}.png"
                    data = f"{class_id}-{split}-{index}".encode()
                    path.write_bytes(data)
                    writer.writerow({"image_path": str(path), "class_id": class_id,
                                     "source_sha256": hashlib.sha256(data).hexdigest(),
                                     "duplicate_group_id": f"{class_id}-{split}-{index}", "split": split})
    result = validate_new_dataset_manifest(manifest, expected_classes={"a", "b"})
    assert result["status"] == "passed"
    assert result["split_counts"] == {"train": 4, "validation": 4, "test": 4}
