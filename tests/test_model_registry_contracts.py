"""Focused tests for strict model contracts; all checkpoint files are temporary fixtures."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import model_registry  # noqa: E402
from plant_taxonomy import load_catalog  # noqa: E402
from model_contracts import (  # noqa: E402
    DiseaseClassificationResult,
    ModelContractError,
    PlantIdentificationResult,
    RankedDiseasePrediction,
    RankedPlantPrediction,
    result_to_dict,
    validate_disease_result,
    validate_plant_result,
)


def _record(**updates):
    classes = ["disease.wheat.brown_rust_leaf_rust", "health.wheat.healthy"]
    base = {
        "model_id": "specialist.wheat.disease",
        "task_type": "disease_classification",
        "model_type": "transformers_image_classifier",
        "architecture": "ViT-base-patch16-224",
        "plant_id": "plant.wheat",
        "model_version": "1.0.0",
        "taxonomy_version": load_catalog()["taxonomy_version"],
        "plant_classes": [],
        "disease_classes": classes,
        "dataset_version": "dataset-fixture-v1",
        "metrics": {},
        "checkpoint_location": "temporary-checkpoint.bin",
        "checkpoint_sha256": "0" * 64,
        "mlflow_run_id": None,
        "approval_status": "candidate",
        "class_mapping_digest": model_registry.class_mapping_digest(classes),
    }
    if updates.get("task_type") == "plant_identification":
        base["model_type"] = "pytorch_state_dict"
        base["architecture"] = "AgriVisionSmallCNN-v1"
    base.update(updates)
    return base


def _isolated_registry(monkeypatch, tmp_path):
    registry_path = tmp_path / "registry.json"
    monkeypatch.setattr(model_registry, "REGISTRY_FILE", registry_path)
    monkeypatch.setattr(model_registry, "DATA_DIR", tmp_path)
    registry_path.write_text(json.dumps({"models": [], "contract_models": []}), encoding="utf-8")
    return registry_path


def _evaluate_candidate(monkeypatch, tmp_path, record=None):
    _isolated_registry(monkeypatch, tmp_path)
    entry = record or _record()
    checkpoint = tmp_path / "checkpoint.bin"
    checkpoint.write_bytes(b"fixture checkpoint")
    entry["checkpoint_location"] = str(checkpoint)
    entry["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    evaluation_report = tmp_path / "evaluation.json"
    metrics = {
        "result_type": "genuine_model_evaluation",
        "data_origin": "real_dataset",
        "synthetic_data": False,
        "number_of_evaluated_images": 2,
        "accuracy": 0.5,
        "macro_precision": 0.5,
        "macro_recall": 0.5,
        "macro_f1": 0.5,
        "evaluation_report": str(evaluation_report),
    }
    evaluation_report.write_text(json.dumps({
        "report_type": "genuine_model_evaluation",
        "data_origin": "real_dataset",
        "taxonomy_version": entry["taxonomy_version"],
        "model_version": entry["model_version"],
        "checkpoint": checkpoint.name,
        "evaluated_images": 2,
        "accuracy": 0.5,
        "macro_precision": 0.5,
        "macro_recall": 0.5,
        "macro_f1": 0.5,
    }), encoding="utf-8")
    model_registry.register_contract_model(entry)
    return model_registry.transition_model(
        entry["model_id"], entry["model_version"], "validated",
        genuine_evaluation=metrics, authorized_by="evaluation-reviewer",
    )


def test_identifier_and_specialist_contracts_are_tagged_and_distinct():
    plant_result = PlantIdentificationResult(
        "plant_identification", (RankedPlantPrediction("plant.wheat", 0.9),), False, "1", load_catalog()["taxonomy_version"]
    )
    disease_result = DiseaseClassificationResult(
        "disease_classification", "plant.wheat",
        (RankedDiseasePrediction("disease.wheat.brown_rust_leaf_rust", 0.8),), "1", "dataset-v1"
    )
    assert result_to_dict(plant_result)["task_type"] == "plant_identification"
    assert "plant_id" not in result_to_dict(plant_result)
    assert result_to_dict(disease_result)["task_type"] == "disease_classification"
    assert result_to_dict(disease_result)["plant_id"] == "plant.wheat"


def test_unknown_plant_and_wrong_plant_disease_label_are_rejected():
    with pytest.raises(ModelContractError, match="Unknown plant ID"):
        validate_plant_result(PlantIdentificationResult(
            "plant_identification", (RankedPlantPrediction("plant.unknown", 0.8),), False, "1", load_catalog()["taxonomy_version"]
        ))
    with pytest.raises(ModelContractError, match="does not belong"):
        validate_disease_result(DiseaseClassificationResult(
            "disease_classification", "plant.wheat",
            (RankedDiseasePrediction("disease.rice.leaf_blast", 0.8),), "1", "dataset-v1"
        ))


def test_unknown_task_type_and_taxonomy_mismatch_are_rejected():
    with pytest.raises(model_registry.RegistryValidationError, match="Unknown model task_type"):
        model_registry.validate_model_record(_record(task_type="demo"))
    with pytest.raises(model_registry.RegistryValidationError, match="taxonomy_version"):
        model_registry.validate_model_record(_record(taxonomy_version="99"))
    with pytest.raises(model_registry.RegistryValidationError, match="model_type"):
        model_registry.validate_model_record(_record(model_type="unknown"))


def test_invalid_plant_and_bad_class_mapping_are_rejected():
    with pytest.raises(model_registry.RegistryValidationError, match="Invalid plant ID"):
        model_registry.validate_model_record(_record(plant_id="plant.not_real"))
    with pytest.raises(model_registry.RegistryValidationError, match="wrong-plant"):
        model_registry.validate_model_record(_record(disease_classes=["disease.rice.leaf_blast"]))


def test_duplicate_model_versions_are_rejected(monkeypatch, tmp_path):
    _isolated_registry(monkeypatch, tmp_path)
    entry = _record()
    model_registry.register_contract_model(entry)
    with pytest.raises(model_registry.RegistryValidationError, match="Duplicate"):
        model_registry.register_contract_model(entry)


def test_invalid_lifecycle_transition_and_legacy_active_do_not_approve(monkeypatch, tmp_path):
    _isolated_registry(monkeypatch, tmp_path)
    entry = _record()
    model_registry.register_contract_model(entry)
    with pytest.raises(model_registry.RegistryValidationError, match="Invalid approval transition"):
        model_registry.transition_model(entry["model_id"], entry["model_version"], "active", authorized_by="reviewer")
    legacy = {"active": True, "classes": 9}
    assert not model_registry.is_routable(legacy)
    existing_legacy = model_registry.get_active_model()
    assert existing_legacy["active"] is True  # legacy endpoint compatibility
    assert existing_legacy["approval_status"] == "candidate"
    assert existing_legacy["class_mapping_status"] == "unverified"
    assert not model_registry.is_routable(existing_legacy)


def test_test_fixture_metrics_cannot_advance_model_to_validated(monkeypatch, tmp_path):
    _isolated_registry(monkeypatch, tmp_path)
    entry = _record()
    model_registry.register_contract_model(entry)
    fixture_report = {
        "result_type": "test_fixture_evaluation",
        "data_origin": "test_fixture",
        "synthetic_data": True,
        "number_of_evaluated_images": 2,
        "accuracy": 1.0,
        "macro_precision": 1.0,
        "macro_recall": 1.0,
        "macro_f1": 1.0,
    }
    with pytest.raises(model_registry.RegistryValidationError, match="Genuine evaluation"):
        model_registry.transition_model(
            entry["model_id"], entry["model_version"], "validated", genuine_evaluation=fixture_report,
            authorized_by="evaluation-reviewer",
        )


def test_validation_rejects_missing_checkpoint_and_incorrect_checksum(monkeypatch, tmp_path):
    _isolated_registry(monkeypatch, tmp_path)
    entry = _record()
    entry["checkpoint_location"] = str(tmp_path / "missing.bin")
    report_path = tmp_path / "evaluation.json"
    entry["metrics"] = {
        "result_type": "genuine_model_evaluation", "data_origin": "real_dataset", "synthetic_data": False,
        "number_of_evaluated_images": 2, "accuracy": 0.5, "macro_precision": 0.5,
        "macro_recall": 0.5, "macro_f1": 0.5, "evaluation_report": str(report_path),
    }
    report_path.write_text(json.dumps({
        "report_type": "genuine_model_evaluation", "data_origin": "real_dataset",
        "taxonomy_version": entry["taxonomy_version"], "model_version": entry["model_version"],
        "checkpoint": "missing.bin", "evaluated_images": 2, "accuracy": 0.5,
        "macro_precision": 0.5, "macro_recall": 0.5, "macro_f1": 0.5,
    }), encoding="utf-8")
    model_registry.register_contract_model(entry)
    with pytest.raises(model_registry.RegistryValidationError, match="does not exist"):
        model_registry.transition_model(entry["model_id"], entry["model_version"], "validated",
                                        authorized_by="reviewer")

    checkpoint = tmp_path / "model.bin"
    checkpoint.write_bytes(b"temporary test checkpoint")
    entry["checkpoint_location"] = str(checkpoint)
    entry["checkpoint_sha256"] = "0" * 64
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["checkpoint"] = checkpoint.name
    report_path.write_text(json.dumps(report), encoding="utf-8")
    registry = json.loads(model_registry.REGISTRY_FILE.read_text(encoding="utf-8"))
    registry["contract_models"][0].update(entry)
    model_registry.REGISTRY_FILE.write_text(json.dumps(registry), encoding="utf-8")
    with pytest.raises(model_registry.RegistryValidationError, match="SHA-256"):
        model_registry.transition_model(entry["model_id"], entry["model_version"], "validated",
                                        authorized_by="reviewer")
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() != entry["checkpoint_sha256"]


def test_valid_evidence_requires_explicit_approval_and_active_transitions(monkeypatch, tmp_path):
    validated = _evaluate_candidate(monkeypatch, tmp_path)
    with pytest.raises(model_registry.RegistryValidationError, match="authorized_by"):
        model_registry.transition_model(validated["model_id"], validated["model_version"], "approved")
    approved = model_registry.transition_model(
        validated["model_id"], validated["model_version"], "approved", authorized_by="named-approver"
    )
    assert approved["approval_status"] == "approved"
    assert not model_registry.is_routable(approved)
    active = model_registry.transition_model(
        approved["model_id"], approved["model_version"], "active", authorized_by="release-operator"
    )
    assert active["approval_status"] == "active"
    assert [event["status"] for event in active["lifecycle_history"]] == ["candidate", "validated", "approved", "active"]
    assert model_registry.is_routable(active)


def test_active_status_without_complete_audited_transition_history_is_not_routable(monkeypatch, tmp_path):
    validated = _evaluate_candidate(monkeypatch, tmp_path)
    tampered = dict(validated, approval_status="active")
    with pytest.raises(model_registry.RegistryValidationError, match="Lifecycle history"):
        model_registry._verify_lifecycle_history(tampered)
    assert not model_registry.is_routable(tampered)


def test_identifier_registry_uses_plant_classes_only():
    classes = ["plant.apple", "plant.wheat"]
    record = _record(
        model_id="shared.plant.identifier", task_type="plant_identification", plant_id=None,
        plant_classes=classes, disease_classes=[], class_mapping_digest=model_registry.class_mapping_digest(classes),
    )
    assert model_registry.validate_model_record(record)["plant_classes"] == classes
    with pytest.raises(model_registry.RegistryValidationError, match="plant_classes"):
        model_registry.validate_model_record(_record(
            model_id="shared.plant.identifier", task_type="plant_identification", plant_id=None,
            plant_classes=["plant.rice", "plant.wheat"], disease_classes=[],
            class_mapping_digest=model_registry.class_mapping_digest(["plant.rice", "plant.wheat"]),
        ))
    with pytest.raises(model_registry.RegistryValidationError, match="plant_classes"):
        model_registry.validate_model_record(_record(
            model_id="shared.plant.identifier", task_type="plant_identification", plant_id=None,
            plant_classes=classes, disease_classes=["disease.wheat.brown_rust_leaf_rust"],
            class_mapping_digest=model_registry.class_mapping_digest(classes),
        ))

