import io
import os
import sys
from pathlib import Path

os.environ["AGRIVISION_DEMO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app import app  # noqa: E402

client = TestClient(app)


def _png():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (40, 140, 60)).save(buf, "PNG")
    return buf.getvalue()


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_predict_returns_rich_result():
    r = client.post("/predict", files={"file": ("leaf.png", _png(), "image/png")})
    body = r.json()
    assert r.status_code == 200
    assert len(body["top_predictions"]) == 3 and body["treatment"] and "severity" in body


def test_rejects_non_image():
    r = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_rejects_corrupt_image():
    r = client.post("/predict", files={"file": ("x.png", b"not-an-image", "image/png")})
    assert r.status_code == 400


def test_risk_endpoint():
    assert client.get("/risk", params={"temp": 18, "humidity": 95, "rain": 2}).json()[0]["level"] == "High"
