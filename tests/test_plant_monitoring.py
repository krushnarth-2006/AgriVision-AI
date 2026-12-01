"""Tests for isolated, genuine production plant-identifier monitoring."""
import io
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import app as app_module  # noqa: E402
import plant_monitoring  # noqa: E402
from plant_identifier import MODEL_ID, MODEL_VERSION  # noqa: E402


def _event(**updates):
    entry = {
        "task_type": "plant_identification",
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "outcome": "success",
        "predicted_plant_id": "plant.apple",
        "confidence": 0.75,
        "inference_ms": 10,
        "source": "production",
        "genuine": True,
        "synthetic": False,
        "approval_status": "active",
    }
    entry.update(updates)
    return entry


def _model():
    return {
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "approval_status": "active",
        "plant_classes": ["plant.apple", "plant.maize"],
    }


def test_aggregation_counts_only_genuine_current_plant_model_records():
    records = [
        _event(),
        _event(predicted_plant_id="plant.maize", confidence=1.0, inference_ms=20),
        _event(outcome="abstention", abstained=True, predicted_plant_id="plant.apple"),
        _event(outcome="failure", predicted_plant_id=None, confidence=None, inference_ms=None),
        _event(task_type="disease_classification"),
        _event(source="demo", genuine=False),
        _event(synthetic=True),
        _event(model_version="older-version"),
        _event(genuine=False),
    ]
    stats = plant_monitoring.aggregate_records(records, _model())

    assert stats["total_genuine_predictions"] == 2
    assert stats["abstention_count"] == 1
    assert stats["prediction_counts_by_plant_class"] == {"plant.apple": 1, "plant.maize": 1}
    assert stats["confidence_distribution"]["0.6-0.8"] == 1
    assert stats["confidence_distribution"]["0.8-1.0"] == 1
    assert stats["average_confidence"] == 0.875
    assert stats["average_inference_latency_ms"] == 15
    assert stats["failed_request_count"] == 1
    assert stats["accuracy"] is None
    assert stats["drift"] is None
    assert stats["real_world_performance"] is None


def test_missing_records_return_meaningful_empty_metrics():
    stats = plant_monitoring.aggregate_records([], _model())
    assert stats["empty"] is True
    assert stats["total_genuine_predictions"] == 0
    assert stats["failed_request_count"] == 0
    assert stats["average_confidence"] is None
    assert stats["average_inference_latency_ms"] is None
    assert set(stats["prediction_counts_by_plant_class"].values()) == {0}


def test_demo_and_test_execution_are_not_written_to_production_log(monkeypatch, tmp_path):
    path = tmp_path / "plant.log"
    monkeypatch.setattr(plant_monitoring, "LOG_FILE", path)
    result = {
        "task_type": "plant_identification", "model_id": MODEL_ID,
        "model_version": MODEL_VERSION, "approval_status": "candidate",
        "predicted_plant_id": "plant.apple", "confidence": 0.8,
    }
    monkeypatch.setenv("AGRIVISION_DEMO", "1")
    assert plant_monitoring.collection_status() == "disabled_demo_mode"
    plant_monitoring.record_success(result, 5)
    assert not path.exists()

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("AGRIVISION_DEMO", "0")
    result["approval_status"] = "candidate"
    monkeypatch.setattr(plant_monitoring, "_model_metadata", lambda: {
        "model_id": MODEL_ID, "model_version": MODEL_VERSION,
        "approval_status": "candidate", "plant_classes": ["plant.apple"],
    })
    assert plant_monitoring.collection_status() == "disabled_no_active_model"
    plant_monitoring.record_success(result, 5)
    plant_monitoring.record_failure(503)
    assert not path.exists()

    monkeypatch.delenv("AGRIVISION_DEMO")
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "fixture-test")
    assert plant_monitoring.collection_status() == "disabled_test_execution"
    plant_monitoring.record_success(result, 5)
    plant_monitoring.record_failure(503)
    assert not path.exists()


def test_monitoring_api_records_success_and_safe_failure_without_upload_details(monkeypatch, tmp_path):
    path = tmp_path / "plant.log"
    monkeypatch.setattr(plant_monitoring, "LOG_FILE", path)
    monkeypatch.setattr(plant_monitoring, "monitoring_enabled", lambda: True)
    monkeypatch.setattr(plant_monitoring, "_model_metadata", lambda: {
        "model_id": MODEL_ID, "model_version": MODEL_VERSION,
        "approval_status": "active", "plant_classes": ["plant.apple"],
    })

    class FakeIdentifier:
        def identify(self, _image):
            return {
                "task_type": "plant_identification", "model_id": MODEL_ID,
                "model_version": MODEL_VERSION, "approval_status": "active",
                "predicted_plant_id": "plant.apple", "confidence": 0.81,
            }

    monkeypatch.setattr(app_module, "plant_identifier", FakeIdentifier())
    client = TestClient(app_module.app)
    buffer = io.BytesIO()
    image = Image.new("RGB", (64, 64), (40, 140, 60))
    for x in range(0, 64, 4):
        for y in range(64):
            image.putpixel((x, y), (180, 210, 80))
    image.save(buffer, "PNG")
    response = client.post("/identify-plant", files={"file": ("private-leaf-name.png", buffer.getvalue(), "image/png")})
    assert response.status_code == 200
    assert response.json()["confidence"] == 0.81

    failed = client.post("/identify-plant", files={"file": ("private-name.txt", b"PRIVATE_UPLOAD_CONTENT", "text/plain")})
    assert failed.status_code == 415

    class BrokenIdentifier:
        def identify(self, _image):
            raise RuntimeError("PRIVATE_ERROR_PATH")

    monkeypatch.setattr(app_module, "plant_identifier", BrokenIdentifier())
    buffer.seek(0)
    internal_error = client.post(
        "/identify-plant", files={"file": ("another-private-name.png", buffer.getvalue(), "image/png")}
    )
    assert internal_error.status_code == 500
    assert "PRIVATE_ERROR_PATH" not in internal_error.text

    stats_response = client.get("/plant-identification/monitoring")
    assert stats_response.status_code == 200
    stats = stats_response.json()
    assert stats["task_type"] == "plant_identification"
    assert stats["model_id"] == MODEL_ID
    assert stats["model_version"] == MODEL_VERSION
    assert stats["approval_status"] == "active"
    assert stats["total_genuine_predictions"] == 1
    assert stats["failed_request_count"] == 2
    logged_text = path.read_text(encoding="utf-8")
    assert "private-leaf-name.png" not in logged_text
    assert "PRIVATE_UPLOAD_CONTENT" not in logged_text
    assert "PRIVATE_ERROR_PATH" not in logged_text
    assert "another-private-name.png" not in logged_text


def test_monitoring_api_preserves_disease_stats_and_empty_state(monkeypatch, tmp_path):
    monkeypatch.setattr(plant_monitoring, "LOG_FILE", tmp_path / "not-created.log")
    client = TestClient(app_module.app)
    response = client.get("/plant-identification/monitoring")
    assert response.status_code == 200
    assert response.json()["empty"] is True
    assert client.get("/model/stats").status_code == 200


def test_corrupt_jsonl_line_does_not_hide_valid_monitoring_records(tmp_path):
    path = tmp_path / "plant.log"
    path.write_text(json.dumps(_event()) + "\n{truncated", encoding="utf-8")
    records, read_ok = plant_monitoring._read_records(path)
    stats = plant_monitoring.aggregate_records(records, _model(), read_ok=read_ok)
    assert stats["total_genuine_predictions"] == 1
    assert stats["monitoring_status"] == "available"
