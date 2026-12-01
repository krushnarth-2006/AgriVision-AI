"""Registry API authorization and legacy activation safety tests."""
import sys
import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import app as app_module  # noqa: E402
import model_registry  # noqa: E402
from plant_taxonomy import load_catalog  # noqa: E402


def test_registry_registration_requires_admin_and_defaults_inactive(monkeypatch, tmp_path):
    monkeypatch.setenv("AGRIVISION_REGISTRY_ADMIN_TOKEN", "test-registry-secret")
    registry_file = tmp_path / "registry.json"
    registry_file.write_text('{"models": [], "contract_models": []}', encoding="utf-8")
    monkeypatch.setattr(model_registry, "REGISTRY_FILE", registry_file)
    monkeypatch.setattr(model_registry, "DATA_DIR", tmp_path)
    client = TestClient(app_module.app)

    unauthorized = client.post("/model/register", params={"version": "v9", "name": "local/model"})
    assert unauthorized.status_code == 401
    unauthorized_contract = client.post("/model/contract/register", json={})
    assert unauthorized_contract.status_code == 401
    unauthorized_transition = client.post(
        "/model/contract/example/v1/transition", json={"status": "approved"}
    )
    assert unauthorized_transition.status_code == 401
    assert model_registry.list_models() == []

    headers = {
        "Authorization": "Bearer test-registry-secret",
        "X-Registry-Actor": "test-operator",
    }
    registered = client.post("/model/register", params={"version": "v9", "name": "local/model"}, headers=headers)
    assert registered.status_code == 200, registered.text
    assert registered.json()["model"]["active"] is False
    assert registered.json()["model"]["registered_by"] == "test-operator"

    forbidden_activation = client.post(
        "/model/register", params={"version": "v10", "name": "local/model", "set_active": "true"}, headers=headers
    )
    assert forbidden_activation.status_code == 409
    assert len(model_registry.list_models()) == 1


def test_registry_mutation_is_disabled_without_server_side_secret(monkeypatch):
    monkeypatch.delenv("AGRIVISION_REGISTRY_ADMIN_TOKEN", raising=False)
    response = TestClient(app_module.app).post(
        "/model/register", params={"version": "v9", "name": "local/model"},
        headers={"Authorization": "Bearer anything", "X-Registry-Actor": "operator"},
    )
    assert response.status_code == 503


def test_malformed_registry_is_not_replaced_or_erased(monkeypatch, tmp_path):
    registry_file = tmp_path / "registry.json"
    original = "{broken registry metadata"
    registry_file.write_text(original, encoding="utf-8")
    monkeypatch.setattr(model_registry, "REGISTRY_FILE", registry_file)
    monkeypatch.setattr(model_registry, "DATA_DIR", tmp_path)
    try:
        model_registry.list_contract_models()
    except model_registry.RegistryValidationError as exc:
        assert "cannot be read safely" in str(exc)
    else:
        raise AssertionError("Malformed registry should be rejected")
    assert registry_file.read_text(encoding="utf-8") == original


def test_separate_runtime_registry_reads_bundled_history_without_copying_it(monkeypatch, tmp_path):
    runtime = tmp_path / "runtime"
    registry_file = runtime / "model_registry.json"
    monkeypatch.setattr(model_registry, "DATA_DIR", runtime)
    monkeypatch.setattr(model_registry, "REGISTRY_FILE", registry_file)
    records = model_registry.list_contract_models()
    assert any(item.get("model_version") == "candidate-2" for item in records)
    assert any(item.get("model_version") == "candidate-20261129T233923Z" for item in records)
    assert not registry_file.exists()


def test_authenticated_api_can_transition_with_real_evidence_and_active_route_checks(monkeypatch, tmp_path):
    monkeypatch.setenv("AGRIVISION_REGISTRY_ADMIN_TOKEN", "local-test-token")
    registry_file = tmp_path / "registry.json"
    registry_file.write_text(json.dumps({"models": [], "contract_models": []}), encoding="utf-8")
    monkeypatch.setattr(model_registry, "REGISTRY_FILE", registry_file)
    monkeypatch.setattr(model_registry, "DATA_DIR", tmp_path)
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"read-only test artifact")
    taxonomy = load_catalog()["taxonomy_version"]
    classes = ["disease.wheat.brown_rust_leaf_rust", "health.wheat.healthy"]
    metrics = {"result_type": "genuine_model_evaluation", "data_origin": "real_dataset",
               "synthetic_data": False, "number_of_evaluated_images": 200,
               "accuracy": .9, "macro_precision": .9, "macro_recall": .9, "macro_f1": .9}
    report_path = tmp_path / "evaluation.json"
    report_path.write_text(json.dumps({
        "report_type": "genuine_model_evaluation", "data_origin": "real_dataset",
        "taxonomy_version": taxonomy, "model_version": "test-v2",
        "checkpoint": checkpoint.name, "evaluated_images": 200,
        "accuracy": .9, "macro_precision": .9, "macro_recall": .9, "macro_f1": .9,
    }), encoding="utf-8")
    metrics["evaluation_report"] = str(report_path)
    record = {
        "model_id": "test.wheat.disease", "task_type": "disease_classification",
        "model_type": "transformers_image_classifier", "plant_id": "plant.wheat",
        "model_version": "test-v2", "taxonomy_version": taxonomy,
        "plant_classes": [], "disease_classes": classes, "dataset_version": "test-data-v1",
        "metrics": metrics, "architecture": "fixture-classifier",
        "checkpoint_location": str(checkpoint), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "mlflow_run_id": None, "approval_status": "candidate",
        "class_mapping_digest": model_registry.class_mapping_digest(classes),
    }
    model_registry.register_contract_model(record)
    client = TestClient(app_module.app)
    headers = {"Authorization": "Bearer local-test-token", "X-Registry-Actor": "named-test-reviewer"}
    url = "/model/contract/test.wheat.disease/test-v2/transition"
    for status in ("validated", "approved", "active"):
        response = client.post(url, json={"status": status}, headers=headers)
        assert response.status_code == 200, response.text
        assert response.json()["model"]["approval_status"] == status
    active = client.get("/model/contract/active").json()
    assert [entry["model_version"] for entry in active["active_models"]] == ["test-v2"]
    assert active["integrity_failures"] == []
