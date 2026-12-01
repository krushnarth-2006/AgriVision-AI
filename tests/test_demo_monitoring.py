"""Local candidate-demo predictions stay separate from production monitoring."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import demo_monitoring  # noqa: E402


def test_local_demo_predictions_and_failures_are_recorded_without_image_metadata(monkeypatch, tmp_path):
    monkeypatch.setenv("AGRIVISION_DEMO", "1")
    monkeypatch.setenv("AGRIVISION_LOCAL_DISEASE_DEMO", "1")
    monkeypatch.setattr(demo_monitoring, "LOG_FILE", tmp_path / "demo.jsonl")
    demo_monitoring.record_prediction({
        "routing_decision": "routed", "inference_mode": "local_candidate_demo",
        "plant_id": "plant.tomato", "label_id": "health.tomato.healthy",
        "health_status": "healthy", "plant_confidence": 0.97, "disease_confidence": 0.91,
        "plant_model_id": "plant-model", "plant_model_version": "candidate-2",
        "model_id": "disease-model", "model_version": "candidate-disease",
        "disease_model_approval_status": "candidate",
    }, 120.5)
    demo_monitoring.record_failure(503)

    report = demo_monitoring.demo_report()
    records = [json.loads(line) for line in demo_monitoring.LOG_FILE.read_text(encoding="utf-8").splitlines()]
    assert report["prediction_count"] == 1
    assert report["failure_count"] == 1
    assert report["error_count"] == 1
    assert report["request_count"] == 2
    assert report["performance_metrics"] == {
        "inference_sample_count": 1, "mean_inference_ms": 120.5,
    }
    assert report["plant_counts"] == {"plant.tomato": 1}
    assert report["label_counts"] == {"health.tomato.healthy": 1}
    assert report["production_data"] is False
    assert records[0]["genuine_production"] is False
    assert "image" not in records[0] and "filename" not in records[0]
    assert records[1]["failure_code"] == "model_unavailable"


def test_demo_logging_requires_both_explicit_flags(monkeypatch, tmp_path):
    monkeypatch.setenv("AGRIVISION_DEMO", "1")
    monkeypatch.delenv("AGRIVISION_LOCAL_DISEASE_DEMO", raising=False)
    monkeypatch.setattr(demo_monitoring, "LOG_FILE", tmp_path / "demo.jsonl")
    assert demo_monitoring.enabled() is False
    demo_monitoring.record_failure(500)
    assert not demo_monitoring.LOG_FILE.exists()
