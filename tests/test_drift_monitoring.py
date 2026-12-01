"""Drift reports operate on non-sensitive production aggregates only."""
import sys
from pathlib import Path

import pytest
from PIL import Image
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import drift_monitoring  # noqa: E402
import app as app_module  # noqa: E402


def test_image_features_are_bounded_aggregates_without_pixels():
    features = drift_monitoring.image_features(Image.new("RGB", (100, 80), (20, 180, 50)))
    assert set(features) == {"brightness_mean", "brightness_std", "saturation_mean", "edge_energy", "aspect_ratio"}
    assert all(isinstance(value, float) for value in features.values())
    assert features["aspect_ratio"] == pytest.approx(1.25)


def test_population_stability_index_detects_distribution_shift():
    assert drift_monitoring._psi([100, 0, 0], [0, 0, 100]) > drift_monitoring._LIMITS["psi_alert"]


def test_normal_reference_distribution_is_stable():
    psi = drift_monitoring._psi([100, 0, 0], [100, 0, 0])
    assert psi == pytest.approx(0)
    assert drift_monitoring._status(psi) == "stable"


def test_insufficient_production_window_is_reported_without_drift(monkeypatch):
    monkeypatch.setitem(drift_monitoring._LIMITS, "minimum_window", 2)
    reference = {"models": {"plant_identification": {
        "model_id": "plant", "model_version": "v1", "class_ids": ["plant.tomato"],
        "prediction_counts": {"plant.tomato": 10},
    }}}
    event = {"task_type": "plant_identification", "model_id": "plant", "model_version": "v1",
             "approval_status": "active", "source": "production", "genuine": True,
             "synthetic": False, "prediction_id": "plant.tomato", "confidence": .9,
             "inference_ms": 20, "failure": False, "abstained": False}
    report = drift_monitoring._model_report("plant_identification", {
        "model_id": "plant", "model_version": "v1",
    }, reference, [event])
    assert report["status"] == "insufficient_production_data"
    assert report["production_event_count"] == 1
    assert report["minimum_window"] == 2
    assert report["data_drift"] is None and report["prediction_drift"] is None


def test_drift_summary_separates_tasks_and_excludes_demo_and_test_events(monkeypatch):
    monkeypatch.setitem(drift_monitoring._LIMITS, "minimum_window", 2)
    record = {"model_id": "plant", "model_version": "v2"}
    ref = {"models": {"plant_identification": {
        "model_id": "plant", "model_version": "v2",
        "class_ids": ["plant.apple", "plant.tomato"],
        "prediction_counts": {"plant.apple": 2, "plant.tomato": 0},
        "confidence_histogram": [2] + [0] * 9,
        "image_feature_histograms": {"brightness_mean": [2] + [0] * 9},
    }}}
    base = {"task_type": "plant_identification", "model_id": "plant", "model_version": "v2",
            "approval_status": "active", "source": "production", "genuine": True, "synthetic": False,
            "prediction_id": "plant.tomato", "confidence": .95, "abstained": False, "failure": False,
            "inference_ms": 20, "image_features": {"brightness_mean": .95}}
    events = [dict(base), dict(base), {**base, "task_type": "unified_disease_classification"},
              {**base, "source": "demo"}, {**base, "synthetic": True}]
    report = drift_monitoring._model_report("plant_identification", record, ref, events)
    assert report["production_event_count"] == 2
    assert report["prediction_counts"] == {"plant.apple": 0, "plant.tomato": 2}
    assert report["prediction_drift"]["status"] == "alert"
    assert report["performance_degradation"] is None
    assert report["performance_status"] == "unavailable_without_verified_ground_truth"


def test_candidate_and_test_execution_never_write_monitoring_events(monkeypatch, tmp_path):
    monkeypatch.setattr(drift_monitoring, "EVENT_FILE", tmp_path / "events.jsonl")
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "test_drift_monitoring")
    monkeypatch.setattr(drift_monitoring, "_active_record", lambda *args: None)
    drift_monitoring.record_pipeline_result(Image.new("RGB", (64, 64)), {
        "plant_model_id": "plant", "plant_model_version": "candidate-2",
        "plant_model_status": "candidate", "plant_confidence": .99,
    }, 20)
    assert not (tmp_path / "events.jsonl").exists()


def test_missing_baseline_is_reported_unavailable_not_zero_drift(monkeypatch, tmp_path):
    monkeypatch.setattr(drift_monitoring, "REFERENCE_FILE", tmp_path / "missing.json")
    report = drift_monitoring.drift_report()
    assert report["status"] == "reference_unavailable"
    assert report["data_drift"] is None
    assert report["prediction_drift"] is None
    assert report["performance_degradation"] is None


def test_invalid_reference_shape_is_reported_without_drift(monkeypatch, tmp_path):
    path = tmp_path / "invalid-reference.json"
    path.write_text('["not", "a", "reference"]', encoding="utf-8")
    monkeypatch.setattr(drift_monitoring, "REFERENCE_FILE", path)
    report = drift_monitoring.drift_report()
    assert report["status"] == "reference_invalid"
    assert report["generated_at"] and report["production_event_count"] is None
    assert report["thresholds"]
    assert report["data_drift"] is None and report["prediction_drift"] is None


def test_drift_report_exposes_timestamp_window_and_thresholds(monkeypatch, tmp_path):
    reference = {"reference_version": "test-reference", "models": {}}
    path = tmp_path / "reference.json"
    path.write_text(__import__("json").dumps(reference), encoding="utf-8")
    monkeypatch.setattr(drift_monitoring, "REFERENCE_FILE", path)
    report = drift_monitoring.drift_report()
    assert report["generated_at"]
    assert report["minimum_window"] == drift_monitoring._LIMITS["minimum_window"]
    assert report["thresholds"] == {
        "psi_warning": drift_monitoring._LIMITS["psi_warning"],
        "psi_alert": drift_monitoring._LIMITS["psi_alert"],
    }


def test_drift_api_exposes_candidate_safe_empty_state(monkeypatch, tmp_path):
    monkeypatch.setattr(drift_monitoring, "REFERENCE_FILE", tmp_path / "missing.json")
    response = TestClient(app_module.app).get("/model/monitoring/drift")
    assert response.status_code == 200
    assert response.json()["status"] == "reference_unavailable"


def test_drift_api_has_no_candidate_production_report(monkeypatch, tmp_path):
    reference = {"reference_version": "fixture", "models": {}}
    path = tmp_path / "reference.json"
    path.write_text(__import__("json").dumps(reference), encoding="utf-8")
    monkeypatch.setattr(drift_monitoring, "REFERENCE_FILE", path)
    monkeypatch.setattr(drift_monitoring, "EVENT_FILE", tmp_path / "no-production-events.jsonl")
    report = TestClient(app_module.app).get("/model/monitoring/drift").json()
    assert report["status"] == "available"
    assert report["models"] == []
    assert report["empty"] is True


def test_active_contract_endpoint_does_not_expose_legacy_candidate_as_active():
    response = TestClient(app_module.app).get("/model/contract/active")
    assert response.status_code == 200
    body = response.json()
    assert body["active_models"] == []
    assert body["integrity_failures"] == []
    assert body["empty"] is True
