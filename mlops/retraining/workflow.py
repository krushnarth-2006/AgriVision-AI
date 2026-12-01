"""Safe retraining gates for future labeled data and verified performance evidence.

This planner never trains or changes registry state. Distribution drift alone
can request human review but cannot trigger training or activation.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MINIMUM_AUDIT_IMAGES = 100
DEFAULT_F1_DROP_THRESHOLD = 0.03


def training_trigger(*, active_model: dict | None, monitoring_report: dict | None,
                     audited_metrics: dict | None,
                     f1_drop_threshold: float = DEFAULT_F1_DROP_THRESHOLD) -> dict[str, Any]:
    """Classify retraining signals without using unlabeled drift as ground truth."""
    if not active_model or active_model.get("approval_status") != "active":
        return {"decision": "blocked_no_active_baseline", "training_authorized": False,
                "reason": "No active approved model is available as a production baseline."}
    reports = (monitoring_report or {}).get("models", [])
    distribution_changed = any(
        item.get("status") == "available" and (
            item.get("prediction_drift", {}).get("status") in {"warning", "alert"} or
            any(feature.get("status") in {"warning", "alert"}
                for feature in item.get("data_drift", {}).get("features", {}).values())
        ) for item in reports
    )
    if not isinstance(audited_metrics, dict):
        return {"decision": "human_review_required" if distribution_changed else "not_triggered",
                "training_authorized": False,
                "reason": ("Distribution shift detected; verify labeled field outcomes before retraining."
                           if distribution_changed else "No verified performance degradation signal exists.")}
    expected_version = active_model.get("model_version")
    if (audited_metrics.get("result_type") != "genuine_model_evaluation" or
            audited_metrics.get("data_origin") != "real_dataset" or
            audited_metrics.get("synthetic_data") is not False or
            audited_metrics.get("model_version") != expected_version or
            isinstance(audited_metrics.get("number_of_evaluated_images"), bool) or
            not isinstance(audited_metrics.get("number_of_evaluated_images"), int) or
            audited_metrics["number_of_evaluated_images"] < MINIMUM_AUDIT_IMAGES):
        return {"decision": "invalid_performance_evidence", "training_authorized": False,
                "reason": "Performance evidence must be genuine, labeled, version-matched, and sufficiently large."}
    baseline = active_model.get("metrics", {}).get("macro_f1")
    observed = audited_metrics.get("macro_f1")
    if (not isinstance(baseline, (int, float)) or not isinstance(observed, (int, float)) or
            baseline - observed < f1_drop_threshold):
        return {"decision": "not_triggered", "training_authorized": False,
                "reason": "Verified performance is within the configured degradation threshold."}
    return {"decision": "candidate_training_review_required", "training_authorized": False,
            "reason": "Verified labeled performance degradation exceeded threshold; dataset review and operator authorization are still required."}


def validate_new_dataset_manifest(path: Path, *, expected_classes: set[str],
                                  minimum_per_split: int = 2) -> dict[str, Any]:
    """Validate supplied labels, files, hashes, and duplicate-group split isolation."""
    required = {"image_path", "class_id", "source_sha256", "duplicate_group_id", "split"}
    resolved = path if path.is_absolute() else ROOT / path
    with resolved.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"Dataset manifest missing columns: {sorted(required - set(reader.fieldnames or []))}")
        rows = list(reader)
    if not rows:
        raise ValueError("Dataset manifest contains no labeled images.")
    group_splits: dict[str, set[str]] = defaultdict(set)
    group_classes: dict[str, set[str]] = defaultdict(set)
    hash_splits: dict[str, set[str]] = defaultdict(set)
    hash_classes: dict[str, set[str]] = defaultdict(set)
    class_split_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    allowed_splits = {"train", "validation", "test"}
    for row in rows:
        if row["class_id"] not in expected_classes:
            raise ValueError(f"Unrecognized class_id in manifest: {row['class_id']!r}")
        if row["split"] not in allowed_splits:
            raise ValueError(f"Invalid split: {row['split']!r}")
        if not row["duplicate_group_id"] or not row["source_sha256"]:
            raise ValueError("Every image must have a verified hash and duplicate-group ID.")
        image_path = Path(row["image_path"])
        if not image_path.is_absolute():
            image_path = ROOT / image_path
        if not image_path.is_file():
            raise FileNotFoundError(f"Manifest image is missing: {image_path}")
        hasher = hashlib.sha256()
        with image_path.open("rb") as image_stream:
            for block in iter(lambda: image_stream.read(1024 * 1024), b""):
                hasher.update(block)
        digest = hasher.hexdigest()
        if digest.lower() != row["source_sha256"].removeprefix("sha256:").lower():
            raise ValueError("Image content checksum does not match the manifest.")
        group_splits[row["duplicate_group_id"]].add(row["split"])
        group_classes[row["duplicate_group_id"]].add(row["class_id"])
        hash_splits[digest].add(row["split"])
        hash_classes[digest].add(row["class_id"])
        class_split_counts[row["class_id"]][row["split"]] += 1
    if any(len(splits) > 1 for splits in group_splits.values()):
        raise ValueError("A duplicate group leaks across train, validation, and test splits.")
    if any(len(splits) > 1 for splits in hash_splits.values()):
        raise ValueError("An exact duplicate leaks across train, validation, and test splits.")
    if any(len(classes) > 1 for classes in group_classes.values()) or any(
            len(classes) > 1 for classes in hash_classes.values()):
        raise ValueError("A duplicate group has conflicting class labels.")
    missing_classes = expected_classes - set(class_split_counts)
    if missing_classes:
        raise ValueError(f"Dataset is missing required classes: {sorted(missing_classes)}")
    insufficient = {
        class_id: split for class_id, split in class_split_counts.items()
        if any(split.get(name, 0) < minimum_per_split for name in allowed_splits)
    }
    if insufficient:
        raise ValueError(f"Insufficient class coverage by split: {insufficient}")
    return {"status": "passed", "rows": len(rows), "class_count": len(class_split_counts),
            "split_counts": {split: sum(1 for row in rows if row["split"] == split)
                             for split in ("train", "validation", "test")},
            "duplicate_groups": len(group_splits), "group_leakage": False,
            "exact_hash_leakage": False}


def dry_run() -> dict[str, Any]:
    """Run only the current evidence gate; no dataset or training is fabricated."""
    import sys
    sys.path.insert(0, str(ROOT / "backend"))
    import model_registry

    active = next((record for record in model_registry.list_contract_models()
                   if record.get("task_type") == "plant_identification" and
                   record.get("approval_status") == "active"), None)
    plan = training_trigger(active_model=active, monitoring_report=None, audited_metrics=None)
    plan.update({"training_performed": False, "registry_changed": False,
                 "selected_candidate_models_retrained": False})
    return plan


if __name__ == "__main__":
    result = dry_run()
    target = ROOT / "mlops/retraining/retraining_plan.json"
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
