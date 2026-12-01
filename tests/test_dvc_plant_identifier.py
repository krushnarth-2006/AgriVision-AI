import json
from pathlib import Path

import pytest
import yaml

from mlops.verification.verify_plant_identifier_artifacts import verify_artifacts


def test_dvc_pipeline_uses_safe_validation_and_retraining_gate_stages():
    root = Path(__file__).resolve().parent.parent
    pipeline = yaml.safe_load((root / "dvc.yaml").read_text(encoding="utf-8"))
    stages = pipeline["stages"]
    assert "evaluate" not in stages
    assert "retrain" not in stages
    assert "validate_plant_identification_dataset" in stages
    assert "verify_plant_identification_artifacts" not in stages
    assert "verify_selected_model_lifecycle" in stages
    assert "build_validation_drift_reference" in stages
    assert "retraining_safety_plan" in stages
    commands = [stage["cmd"] for stage in stages.values() if isinstance(stage, dict)]
    assert all(not any(token in command for token in ("mlops.training", "train_plant", "train_unified"))
               for command in commands)
    assert "data/datasets/agri_vision_20k/raw/plantvillage/data.zip" in stages[
        "validate_plant_identification_dataset"
    ]["deps"]


def test_artifact_verification_requires_passed_dataset_validation(tmp_path):
    validation = tmp_path / "validation.json"
    validation.write_text(json.dumps({"status": "failed"}), encoding="utf-8")

    with pytest.raises(ValueError, match="must pass"):
        verify_artifacts(tmp_path, tmp_path, validation)


def test_artifact_verification_fails_for_missing_model_artifacts(tmp_path):
    validation = tmp_path / "validation.json"
    validation.write_text(json.dumps({"status": "passed", "split_counts": {"test": 0}}), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="Missing existing model artifacts"):
        verify_artifacts(tmp_path, tmp_path, validation)
