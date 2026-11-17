import os
import sys
from pathlib import Path

os.environ["AGRIVISION_DEMO"] = "1"
for _k in ("AGRIVISION_GEMINI_KEY", "GEMINI_API_KEY"):
    os.environ.pop(_k, None)   # tests always use the deterministic local engine
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from fastapi.testclient import TestClient  # noqa: E402

from app import app  # noqa: E402

client = TestClient(app)


def test_languages():
    codes = [l["code"] for l in client.get("/chat/languages").json()]
    assert {"en", "hi", "mr", "bn", "ta", "te"}.issubset(codes)


def test_greeting():
    assert client.post("/chat", json={"message": "hello", "lang": "en"}).json()["intent"] == "greeting"


def test_treatment_english():
    j = client.post("/chat", json={"message": "treatment for late blight", "lang": "en"}).json()
    assert j["intent"] == "treatment" and j.get("disease") == "Late Blight"


def test_treatment_hindi():
    j = client.post("/chat", json={"message": "पीला रतुआ का इलाज", "lang": "hi"}).json()
    assert j["intent"] == "treatment" and "गेहूं" in j["reply"]


def test_telugu_disease_matches():
    j = client.post("/chat", json={"message": "ఆలస్య మంట చికిత్స", "lang": "te"}).json()
    assert j["intent"] == "treatment"


def test_market():
    j = client.post("/chat", json={"message": "market prices", "lang": "en"}).json()
    assert j["intent"] == "market" and "₹" in j["reply"]


def test_weather_with_context():
    j = client.post("/chat", json={"message": "weather risk today", "lang": "en",
                                   "context": {"weather": {"temp": 18, "humidity": 95, "rain": 2}}}).json()
    assert j["intent"] == "weather_risk" and "High" in j["reply"]


def test_fallback():
    assert client.post("/chat", json={"message": "xyz qqq", "lang": "en"}).json()["intent"] == "fallback"


def test_ambiguous_rust_clarifies():
    j = client.post("/chat", json={"message": "rust treatment", "lang": "en"}).json()
    assert "Did you mean" in j["reply"]


def test_short_word_not_false_intent():
    # regression: the Bengali price word 'দাম' must not match inside 'বাদামি' (brown rust)
    assert client.post("/chat", json={"message": "বাদামি রতুয়া", "lang": "bn"}).json()["intent"] != "market"
