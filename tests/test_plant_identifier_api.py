"""API and checkpoint tests for the real plant-identity candidate.

Synthetic in-memory images in these tests exercise inference plumbing only;
they are not used for training, evaluation, or model metrics.
"""
import io
import json
import os
import sys
from pathlib import Path

import pytest

os.environ["AGRIVISION_DEMO"] = "1"  # keep the unrelated legacy disease model offline
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

import app as app_module  # noqa: E402
from plant_identifier import (  # noqa: E402
    MODEL_ID, MODEL_VERSION, RUN_DIR, PlantIdentifierService, PlantModelUnavailable,
    candidate_registry_record, plant_identifier,
)
import model_registry  # noqa: E402
from model_contracts import PlantIdentificationResult, RankedPlantPrediction  # noqa: E402
from plant_taxonomy import load_catalog  # noqa: E402

client = TestClient(app_module.app)


def test_readiness_requires_the_plant_model_to_load(monkeypatch):
    def unavailable():
        raise PlantModelUnavailable("not available")

    monkeypatch.setattr(plant_identifier, "load", unavailable)
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["detail"] == "Plant identification model is not ready."


def test_readiness_succeeds_after_the_plant_model_loads(monkeypatch):
    monkeypatch.setattr(plant_identifier, "load", lambda: None)
    monkeypatch.setattr(plant_identifier, "_record", {
        "model_id": MODEL_ID, "model_version": MODEL_VERSION, "approval_status": "candidate",
    })
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ready", "task": "plant_identification", "model_id": MODEL_ID,
        "model_version": MODEL_VERSION, "approval_status": "candidate",
        "disease_model_id": None, "disease_model_version": None,
        "disease_diagnosis_available": False,
        "local_candidate_disease_demo_enabled": False,
    }


@pytest.mark.requires_model_artifact
def test_registered_cnn_metadata_matches_inference_checkpoint_and_remains_candidate():
    expected = candidate_registry_record()
    registered = next(item for item in model_registry.list_contract_models()
                      if item["model_id"] == MODEL_ID and item["model_version"] == MODEL_VERSION)
    registered_metadata = {key: value for key, value in registered.items() if key != "lifecycle_history"}
    assert registered_metadata == expected
    assert registered["approval_status"] == "candidate"
    assert registered["task_type"] == "plant_identification"
    assert registered["model_type"] == "pytorch_state_dict"
    assert registered["mlflow_run_id"] == "18652d10940c4b79beb0fba2fd2ec4fc"


@pytest.mark.requires_model_artifact
def test_loaded_identifier_refreshes_lifecycle_state_without_reloading_weights(monkeypatch):
    record = candidate_registry_record()
    active = dict(record, approval_status="active", lifecycle_history=[
        {"status": "candidate", "at": "2026-01-01T00:00:00+00:00", "actor": "trainer"},
        {"status": "validated", "at": "2026-01-01T00:01:00+00:00", "actor": "reviewer"},
        {"status": "approved", "at": "2026-01-01T00:02:00+00:00", "actor": "approver"},
        {"status": "active", "at": "2026-01-01T00:03:00+00:00", "actor": "release-operator"},
    ])
    service = PlantIdentifierService()
    service._record = record
    monkeypatch.setattr(model_registry, "list_contract_models", lambda: [active])
    service._refresh_lifecycle_status()
    assert service._record["approval_status"] == "active"


def _png() -> bytes:
    buffer = io.BytesIO()
    image = Image.new("RGB", (96, 96), (54, 128, 62))
    draw = ImageDraw.Draw(image)
    for x in range(0, 96, 4):
        draw.line((x, 0, x, 95), fill=(170, 210, 80) if (x // 4) % 2 else (54, 128, 62), width=2)
    image.save(buffer, "PNG")
    return buffer.getvalue()


@pytest.mark.requires_model_artifact
def test_checkpoint_loads_with_exact_14_class_catalogue_mapping():
    plant_identifier.load()
    mapping = json.loads((RUN_DIR / "class_mapping.json").read_text(encoding="utf-8"))
    assert len(mapping["classes"]) == 14
    assert plant_identifier._class_ids == [
        item["plant_id"] for item in sorted(mapping["classes"], key=lambda x: x["class_index"])
    ]
    assert plant_identifier._record["approval_status"] == "candidate"
    assert plant_identifier._record["task_type"] == "plant_identification"
    assert plant_identifier._record["architecture"] == "AgriVisionPlantResNet18Small-128-v2"
    assert MODEL_VERSION == "candidate-2"


def test_inference_preprocessing_matches_candidate2_validation_transform(tmp_path):
    torch = pytest.importorskip(
        "torch", reason="PyTorch is optional; candidate preprocessing requires the CPU artifact-test extra."
    )
    from mlops.training.train_plant_identifier_candidate2 import _dataset
    from plant_identifier import INPUT_SIZE, preprocess_candidate2

    image_path = tmp_path / "preprocess-check.png"
    image = Image.new("RGB", (173, 91), (26, 105, 207))
    draw = ImageDraw.Draw(image)
    draw.ellipse((17, 13, 151, 80), fill=(184, 86, 34))
    image.save(image_path)
    rows = [{"image_path": str(image_path), "plant_id": "plant.apple"}]
    dataset = _dataset(
        torch, rows, {"plant.apple": 0}, INPUT_SIZE[0], augment=False,
        augmentation={"horizontal_flip_probability": 0, "vertical_flip_probability": 0,
                      "rotation_degrees": 0, "photometric_probability": 0,
                      "brightness_contrast_color_range": [1, 1]},
    )
    actual = preprocess_candidate2(image, torch)[0]
    expected, _ = dataset[0]
    assert actual.shape == (3, 128, 128)
    assert actual.dtype == torch.float32
    assert torch.equal(actual, expected)


@pytest.mark.requires_model_artifact
def test_valid_upload_runs_real_model_and_returns_all_14_probabilities():
    response = client.post(
        "/identify-plant", files={"file": ("leaf.png", _png(), "image/png")}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["task_type"] == "plant_identification"
    assert body["model_version"] == MODEL_VERSION
    assert body["approval_status"] == "candidate"
    assert len(body["class_probabilities"]) == 14
    assert len({item["plant_id"] for item in body["class_probabilities"]}) == 14
    assert body["predicted_plant_id"] == body["class_probabilities"][0]["plant_id"]
    assert body["plant_name"] == body["class_probabilities"][0]["plant_name"]
    assert body["confidence"] == body["class_probabilities"][0]["probability"]
    assert 0.0 <= body["confidence"] <= 1.0
    assert all(0.0 <= item["probability"] <= 1.0 for item in body["class_probabilities"])
    assert abs(sum(item["probability"] for item in body["class_probabilities"]) - 1.0) < 1e-5
    assert "disease" not in body and "disease_id" not in body


def test_unsupported_media_and_corrupt_image_are_rejected():
    unsupported = client.post(
        "/identify-plant", files={"file": ("leaf.txt", b"not an image", "text/plain")}
    )
    assert unsupported.status_code == 415
    corrupt = client.post(
        "/identify-plant", files={"file": ("leaf.png", b"not a png", "image/png")}
    )
    assert corrupt.status_code == 400


def test_severely_blurred_image_is_rejected_before_model_inference():
    image = Image.open(io.BytesIO(_png())).filter(ImageFilter.GaussianBlur(radius=8))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    response = client.post("/identify-plant", files={"file": ("blurred.png", buffer.getvalue(), "image/png")})
    assert response.status_code == 422
    assert "too blurred" in response.json()["detail"]


def test_empty_and_oversized_uploads_are_rejected():
    empty = client.post("/identify-plant", files={"file": ("empty.png", b"", "image/png")})
    assert empty.status_code == 400
    oversized = client.post(
        "/identify-plant", files={"file": ("large.png", b"x" * (10 * 1024 * 1024 + 1), "image/png")}
    )
    assert oversized.status_code == 413


def test_unavailable_checkpoint_returns_service_unavailable(monkeypatch):
    class MissingModel:
        def identify(self, _image):
            raise PlantModelUnavailable("test-only unavailable model")

    monkeypatch.setattr(app_module, "plant_identifier", MissingModel())
    response = client.post(
        "/identify-plant", files={"file": ("leaf.png", _png(), "image/png")}
    )
    assert response.status_code == 503
    assert "not available" in response.json()["detail"]


def test_combined_route_uses_plant_identity_and_refuses_candidate_disease_output(monkeypatch):
    monkeypatch.setattr(plant_identifier, "identify_contract", lambda _image: PlantIdentificationResult(
        "plant_identification", (RankedPlantPrediction("plant.apple", 0.99),), False,
        "candidate-2", load_catalog()["taxonomy_version"],
    ))
    response = client.post("/route-predict", files={"file": ("leaf.png", _png(), "image/png")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["plant_id"] == "plant.apple"
    assert body["plant_model_version"] == "candidate-2"
    assert body["plant_model_status"] == "candidate"
    assert body["plant_confidence"] == 0.99
    assert body["disease_coverage_supported"] is True
    assert body["disease_detection_available"] is False
    assert body["disease_model_status"] == "candidate_not_active"
    assert body["model_version"] == "candidate-20261129T233923Z"
    assert body["label_id"] is None and body["health_status"] is None


def test_combined_route_abstains_on_low_plant_confidence(monkeypatch):
    monkeypatch.setattr(plant_identifier, "identify_contract", lambda _image: PlantIdentificationResult(
        "plant_identification", (RankedPlantPrediction("plant.apple", 0.4),), False,
        "candidate-2", load_catalog()["taxonomy_version"],
    ))
    response = client.post("/route-predict", files={"file": ("leaf.png", _png(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert body["routing_decision"] == "low_identification_confidence"
    assert body["plant_id"] is None
    assert body["plant_candidate_id"] == "plant.apple"
    assert body["label_id"] is None and body["disease_model_status"] != "active"


def test_combined_route_reports_plant_without_unsupported_disease_prediction(monkeypatch):
    monkeypatch.setattr(plant_identifier, "identify_contract", lambda _image: PlantIdentificationResult(
        "plant_identification", (RankedPlantPrediction("plant.soybean", 0.98),), False,
        "candidate-2", load_catalog()["taxonomy_version"],
    ))
    response = client.post("/route-predict", files={"file": ("leaf.png", _png(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert body["plant_id"] == "plant.soybean"
    assert body["routing_decision"] == "unsupported"
    assert body["disease_coverage_supported"] is False
    assert body["label_id"] is None and body["health_status"] is None


def test_local_candidate_demo_requires_both_explicit_demo_flags(monkeypatch):
    calls = []
    monkeypatch.setattr(app_module.plant_identifier, "identify_contract", lambda _image: PlantIdentificationResult(
        "plant_identification", (RankedPlantPrediction("plant.apple", 0.99),), False,
        "candidate-2", load_catalog()["taxonomy_version"],
    ))

    def fake_route(_image, *, plant_id=None, plant_result=None, local_candidate_demo=False):
        calls.append(local_candidate_demo)
        plants = load_catalog()["plants"][:14]
        return {
            "plant_id": "plant.apple", "plant_name": "Apple", "plant_confidence": 0.99,
            "plant_model_id": "plant-model", "plant_model_version": "candidate-2",
            "plant_model_status": "candidate", "plant_predictions": [
                {"plant_id": item["plant_id"], "plant_name": item["display_name"], "probability": 1 / 14}
                for item in plants
            ],
            "routing_decision": "unsupported", "disease_model_status": "candidate_not_active",
            "disease_coverage_supported": True, "disease_detection_available": False,
            "label_id": None, "health_status": None,
        }

    monkeypatch.setattr(app_module.model_router, "route", fake_route)
    monkeypatch.setenv("AGRIVISION_DEMO", "1")
    monkeypatch.setenv("AGRIVISION_LOCAL_DISEASE_DEMO", "1")
    loopback_client = TestClient(app_module.app, base_url="http://127.0.0.1")
    enabled = loopback_client.post("/route-predict", files={"file": ("leaf.png", _png(), "image/png")})
    assert enabled.status_code == 200
    monkeypatch.setenv("AGRIVISION_LOCAL_DISEASE_DEMO", "0")
    disabled = client.post("/route-predict", files={"file": ("leaf.png", _png(), "image/png")})
    assert disabled.status_code == 200
    assert calls == [True, False]


def test_local_candidate_demo_rejects_non_loopback_host(monkeypatch):
    monkeypatch.setenv("AGRIVISION_DEMO", "1")
    monkeypatch.setenv("AGRIVISION_LOCAL_DISEASE_DEMO", "1")
    remote_host_client = TestClient(app_module.app, base_url="http://demo.example")
    response = remote_host_client.post(
        "/route-predict", files={"file": ("leaf.png", _png(), "image/png")}
    )
    assert response.status_code == 403
    assert "loopback" in response.json()["detail"]
