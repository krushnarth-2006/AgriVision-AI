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
    assert codes == ["en", "mr", "hi"]


def test_greeting():
    assert client.post("/chat", json={"message": "hello", "lang": "en"}).json()["intent"] == "greeting"


def test_treatment_english():
    j = client.post("/chat", json={"message": "treatment for late blight", "lang": "en"}).json()
    assert j["intent"] == "treatment" and j.get("disease") == "Late Blight"


def test_treatment_hindi_uses_translation_service(monkeypatch):
    from types import SimpleNamespace
    import localization
    monkeypatch.setenv("GOOGLE_CLOUD_TRANSLATE_API_KEY", "test-key")
    captured = {}

    def translate(_url, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"data": {"translations": [{"translatedText": "\u0939\u093f\u0902\u0926\u0940 \u0930\u094b\u0917 \u092e\u093e\u0930\u094d\u0917\u0926\u0930\u094d\u0936\u0928"}]}})

    monkeypatch.setattr(localization.requests, "post", translate)
    j = client.post("/chat", json={"message": "\u092a\u0940\u0932\u093e \u0930\u0924\u0941\u0906 \u0915\u093e \u0907\u0932\u093e\u091c", "lang": "hi"}).json()
    assert j["intent"] == "treatment" and j["reply"] == "\u0939\u093f\u0902\u0926\u0940 \u0930\u094b\u0917 \u092e\u093e\u0930\u094d\u0917\u0926\u0930\u094d\u0936\u0928"
    assert captured["json"]["target"] == "hi"


def test_non_english_chat_fails_closed_without_translation_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLOUD_TRANSLATE_API_KEY", raising=False)
    for language in ("hi", "mr"):
        response = client.post("/chat", json={"message": "late blight symptoms", "lang": language})
        assert response.status_code == 200
        assert response.json()["translation_unavailable"] is True
        assert "English" not in response.json()["reply"]


def test_marathi_disease_reply_uses_marathi_translation_target(monkeypatch):
    from types import SimpleNamespace
    import localization
    monkeypatch.setenv("GOOGLE_CLOUD_TRANSLATE_API_KEY", "test-key")
    captured = {}

    def translate(_url, **kwargs):
        captured.update(kwargs)
        import re
        tokens = re.findall(r"ZXQKEEP\d+ZXQ", kwargs["json"]["q"][0])
        suffix = " " + " ".join(tokens) if tokens else ""
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"data": {"translations": [{"translatedText": "\u092e\u0930\u093e\u0920\u0940 \u092e\u093e\u0939\u093f\u0924\u0940" + suffix}]}})

    monkeypatch.setattr(localization.requests, "post", translate)
    response = client.post("/chat", json={"message": "late blight symptoms and treatment", "lang": "mr"})
    assert response.status_code == 200
    assert response.json()["reply"] == "\u092e\u0930\u093e\u0920\u0940 \u092e\u093e\u0939\u093f\u0924\u0940"
    assert captured["json"]["target"] == "mr"


def test_unsupported_language_is_rejected():
    response = client.post("/chat", json={"message": "disease treatment", "lang": "te"})
    assert response.status_code == 422


def test_market():
    j = client.post("/chat", json={"message": "market prices", "lang": "en"}).json()
    assert j["intent"] == "market" and "₹" in j["reply"]


def test_weather_with_context():
    j = client.post("/chat", json={"message": "weather risk today", "lang": "en",
                                   "context": {"weather": {"temp": 18, "humidity": 95, "rain": 2}}}).json()
    assert j["intent"] == "weather_risk" and "High" in j["reply"]


def test_fallback():
    assert client.post("/chat", json={"message": "xyz qqq", "lang": "en"}).json()["intent"] == "fallback"


def test_historical_rice_scan_context_is_not_reused():
    response = client.post("/chat", json={"message": "what about it", "lang": "en",
                                          "context": {"crop": "Rice", "disease": "Leaf Blast", "severity": "High"}}).json()
    assert response["intent"] == "info"
    assert "Rice" not in response["reply"]


def test_ambiguous_rust_clarifies():
    j = client.post("/chat", json={"message": "rust treatment", "lang": "en"}).json()
    assert "Did you mean" in j["reply"]


def test_unsupported_bengali_language_is_rejected():
    response = client.post("/chat", json={"message": "\u09ac\u09be\u09a6\u09be\u09ae\u09bf \u09b0\u09a4\u09c1\u09af\u09bc\u09be", "lang": "bn"})
    assert response.status_code == 422
