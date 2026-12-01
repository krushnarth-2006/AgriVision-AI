import io
import os
import re
import sys
from pathlib import Path

import pytest

os.environ["AGRIVISION_DEMO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

import ai_model  # noqa: E402
from app import app  # noqa: E402
from model_contracts import PlantIdentificationResult, RankedPlantPrediction  # noqa: E402
from plant_identifier import plant_identifier  # noqa: E402
from plant_taxonomy import load_catalog  # noqa: E402

client = TestClient(app)


def _png():
    buf = io.BytesIO()
    image = Image.new("RGB", (64, 64), (40, 140, 60))
    pixels = image.load()
    for y in range(64):
        for x in range(64):
            if (x // 2 + y // 2) % 2:
                pixels[x, y] = (180, 210, 80)
    image.save(buf, "PNG")
    return buf.getvalue()


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_plants_endpoint_exposes_exactly_the_active_17():
    response = client.get("/plants")
    assert response.status_code == 200
    plants = response.json()
    assert len(plants) == 17
    assert len({plant["plant_id"] for plant in plants}) == 17
    assert all(plant["project_scope"] == "active" for plant in plants)
    dashboard = (Path(__file__).resolve().parent.parent / "dashboard.html").read_text(encoding="utf-8")
    crop_select = re.search(r'<select name="crop">(.*?)</select>', dashboard, flags=re.S)
    assert crop_select is not None
    assert re.findall(r'<option(?:\s+value="[^"]*")?>(.*?)</option>', crop_select.group(1)) == [
        "Apple", "Maize (Corn)", "Soybean", "Potato", "Tomato", "Grapes", "Citrus", "Wheat",
        "Sorghum", "Groundnut", "Blueberry", "Cherry", "Peach", "Bell Pepper", "Raspberry", "Squash", "Strawberry",
    ]
    ai_page = (Path(__file__).resolve().parent.parent / "ai.html").read_text(encoding="utf-8")
    assert re.search(r'<select\b(?=[^>]*\bid=["\']plantId["\'])[^>]*>', ai_page, flags=re.I) is None


def _identify_as(plant_id, confidence=0.99):
    return PlantIdentificationResult(
        "plant_identification", (RankedPlantPrediction(plant_id, confidence),), False,
        "candidate-2", load_catalog()["taxonomy_version"],
    )


def test_combined_prediction_fails_closed_without_supported_disease_coverage(monkeypatch):
    monkeypatch.setattr(plant_identifier, "identify_contract", lambda _image: _identify_as("plant.soybean"))
    r = client.post("/route-predict", files={"file": ("leaf.png", _png(), "image/png")})
    body = r.json()
    assert r.status_code == 200
    assert body["plant_id"] == "plant.soybean"
    assert body["routing_decision"] == "unsupported"
    assert body["disease_coverage_supported"] is False
    assert body["label_id"] is None


def test_supported_plant_candidate_is_never_returned_as_a_disease_diagnosis(monkeypatch):
    monkeypatch.setattr(plant_identifier, "identify_contract", lambda _image: _identify_as("plant.apple"))
    r = client.post("/route-predict", files={"file": ("leaf.png", _png(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["plant_name"] == "Apple"
    assert body["routing_decision"] == "unsupported"
    assert body["disease_model_status"] == "candidate_not_active"
    assert body["label_id"] is None
    assert body["health_status"] is None


def test_route_predict_validates_declared_format_dimensions_and_empty_uploads():
    mismatch = client.post(
        "/route-predict?plant_id=plant.tomato", files={"file": ("leaf.png", _png(), "image/jpeg")}
    )
    assert mismatch.status_code == 415
    tiny_buffer = io.BytesIO()
    Image.new("RGB", (16, 16)).save(tiny_buffer, "PNG")
    tiny = client.post(
        "/route-predict?plant_id=plant.tomato", files={"file": ("tiny.png", tiny_buffer.getvalue(), "image/png")}
    )
    assert tiny.status_code == 400
    empty = client.post(
        "/route-predict?plant_id=plant.tomato", files={"file": ("empty.png", b"", "image/png")}
    )
    assert empty.status_code == 400


def test_disease_taxonomy_endpoint_is_separate_from_knowledge_api():
    labels = client.get("/disease-labels", params={"plant_id": "plant.maize"}).json()
    assert {entry["label_id"] for entry in labels} == {
        "disease.maize.common_rust", "disease.maize.gray_leaf_spot",
        "disease.maize.northern_leaf_blight", "health.maize.healthy"
    }
    assert client.get("/disease-labels", params={"plant_id": "plant.rice"}).json() == []


def test_predict_fails_closed_in_demo_mode():
    with Image.open(io.BytesIO(_png())) as image:
        with pytest.raises(RuntimeError, match="disabled while AGRIVISION_DEMO=1"):
            ai_model.predict_image(image)

    r = client.post("/predict", files={"file": ("leaf.png", _png(), "image/png")})
    assert r.status_code == 503
    body = r.json()
    assert "disabled in demo mode" in body["detail"]
    assert not {"disease", "treatment", "top_predictions"}.intersection(body)


def test_rejects_non_image():
    r = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_rejects_corrupt_image():
    r = client.post("/predict", files={"file": ("x.png", b"not-an-image", "image/png")})
    assert r.status_code == 400


def test_risk_endpoint():
    assert client.get("/risk", params={"temp": 18, "humidity": 95, "rain": 2}).json()[0]["level"] == "High"
