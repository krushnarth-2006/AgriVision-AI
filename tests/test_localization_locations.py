import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
import localization
from app import app

client = TestClient(app)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_translation_requires_key_and_preserves_scientific_names_and_urls(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLOUD_TRANSLATE_API_KEY", raising=False)
    with pytest.raises(localization.ProviderUnavailable):
        localization.translate("Puccinia sorghi causes disease", "mr")
    monkeypatch.setenv("GOOGLE_CLOUD_TRANSLATE_API_KEY", "test-key")
    captured = {}

    def translate_request(_url, **kwargs):
        captured.update(kwargs)
        text = kwargs["json"]["q"][0]
        return FakeResponse({"data": {"translations": [{"translatedText": text.replace("causes disease", "\u0930\u094b\u0917\u093e\u091a\u0947 \u0915\u093e\u0930\u0923")}]}})

    monkeypatch.setattr(localization.requests, "post", translate_request)
    translated = localization.translate("Puccinia sorghi causes disease. Copper-based sprays and Apply balanced fertilizer. https://example.test/advice", "mr")
    assert "\u0930\u094b\u0917\u093e\u091a\u0947 \u0915\u093e\u0930\u0923" in translated
    assert "Puccinia sorghi" in translated
    assert "https://example.test/advice" in translated
    assert "Copper-based sprays" in captured["json"]["q"][0]
    assert "Apply balanced fertilizer" in captured["json"]["q"][0]
    assert captured["json"]["target"] == "mr"


def test_translation_rejects_english_only_provider_output(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_TRANSLATE_API_KEY", "test-key")
    monkeypatch.setattr(localization.requests, "post", lambda *_args, **_kwargs: FakeResponse(
        {"data": {"translations": [{"translatedText": "Symptoms and treatment information."}]}}
    ))
    with pytest.raises(localization.ProviderUnavailable):
        localization.translate("Symptoms and treatment information.", "hi")


def test_maharashtra_dataset_search_covers_prefixes_districts_and_admin_id():
    results = localization.search_maharashtra("Bar")
    baramati = [place for place in results if place["name"].casefold().startswith("baramati")]
    assert baramati
    assert all(place["country_code"] == "IN" and place["admin1_id"] == 1264418 for place in results)
    assert all(place["state"] == "Maharashtra" for place in results)
    assert len({(localization._search_key(place["name"]), localization._search_key(place["district"])) for place in results}) == len(results)
    assert localization.search_maharashtra("kOL")
    assert any(place["name"] == "Ahilyanagar" for place in localization.search_maharashtra("Ahi"))
    assert any(place["name"] == "Chhatrapati Sambhajinagar" for place in localization.search_maharashtra("Chha"))
    assert any(place["name"] == "Dharashiv" for place in localization.search_maharashtra("Dhar"))
    places = localization._load_maharashtra_places()
    districts = {place["district"] for place in places if place["district"] and not place["district"].endswith("Division")}
    assert len(districts) >= 30
    assert all(place["name"] != "Baramati" or place["district"] == "" for place in localization.search_maharashtra("Baramati"))


def test_reverse_geocoder_uses_specific_available_administrative_name(monkeypatch):
    captured = {}

    def get(_url, **kwargs):
        captured.update(kwargs)
        return FakeResponse({"address": {"village": "Example Village", "state_district": "Pune", "state": "Maharashtra", "country": "India"}})

    monkeypatch.setattr(localization.requests, "get", get)
    result = localization.reverse_location(18.5, 73.8)
    assert result == {"city": "Example Village", "district": "Pune", "state": "Maharashtra", "country": "India"}
    assert "User-Agent" in captured["headers"]


def _valid_forecast():
    return {
        "latitude": 18.5, "longitude": 73.8, "timezone": "Asia/Kolkata",
        "current": {"time": "2026-11-30T12:00", "temperature_2m": 26.4,
                    "relative_humidity_2m": 63, "precipitation": 0.2, "weather_code": 2},
        "daily": {"time": ["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-05", "2026-12-06"],
                  "temperature_2m_max": [30.0] * 7, "temperature_2m_min": [20.0] * 7,
                  "precipitation_sum": [0.0] * 7, "precipitation_probability_max": [10] * 7,
                  "weather_code": [2] * 7},
    }


def test_open_meteo_forecast_validates_and_requests_seven_days(monkeypatch):
    captured = {}
    monkeypatch.setattr(localization.requests, "get", lambda url, **kwargs: (captured.update(url=url, **kwargs) or FakeResponse(_valid_forecast())))
    result = localization.weather_forecast(18.5, 73.8)
    assert result["current"]["temperature_2m"] == 26.4
    assert len(result["daily"]["time"]) == 7
    assert result["daily"]["precipitation_sum"][0] == 0
    assert captured["url"] == localization.FORECAST_URL
    assert captured["params"]["forecast_days"] == 7
    assert captured["params"]["latitude"] == 18.5 and captured["params"]["longitude"] == 73.8


def test_known_pune_gps_coordinates_are_forwarded_without_substitution(monkeypatch):
    captured = {}
    def live_data(latitude, longitude):
        captured["coords"] = latitude, longitude
        return _valid_forecast()
    monkeypatch.setattr(localization, "weather_forecast", live_data)
    response = client.get("/weather/forecast?lat=18.4650&lon=73.8665")
    assert response.status_code == 200
    assert captured["coords"] == (18.465, 73.8665)


@pytest.mark.parametrize("mutate", [
    lambda data: data["current"].pop("temperature_2m"),
    lambda data: data["daily"]["precipitation_sum"].pop(),
    lambda data: data["daily"]["time"].__setitem__(0, "not-a-date"),
])
def test_open_meteo_forecast_rejects_invalid_or_incomplete_payload(monkeypatch, mutate):
    data = _valid_forecast()
    mutate(data)
    monkeypatch.setattr(localization.requests, "get", lambda *_args, **_kwargs: FakeResponse(data))
    with pytest.raises(localization.ProviderUnavailable):
        localization.weather_forecast(18.5, 73.8)


@pytest.mark.parametrize("exception", [localization.requests.Timeout("timeout"), localization.requests.ConnectionError("offline")])
def test_open_meteo_forecast_surfaces_provider_failures(monkeypatch, exception):
    def fail(*_args, **_kwargs):
        raise exception
    monkeypatch.setattr(localization.requests, "get", fail)
    with pytest.raises(localization.ProviderUnavailable):
        localization.weather_forecast(18.5, 73.8)


@pytest.mark.parametrize("city", ["Pune", "Mumbai", "Baramati", "Kolhapur", "Nashik", "Nagpur"])
def test_required_maharashtra_cities_resolve_to_valid_coordinates(city):
    results = localization.search_maharashtra(city)
    exact = [item for item in results if item["name"].casefold() == city.casefold()]
    assert exact, f"No exact GeoNames place result for {city}: {[item['name'] for item in results[:5]]}"
    place = exact[0]
    assert -90 <= place["latitude"] <= 90 and -180 <= place["longitude"] <= 180
    assert place["state"] == "Maharashtra" and place["country_code"] == "IN"


def test_tts_uses_language_specific_google_voice_and_requires_credentials(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLOUD_TTS_API_KEY", raising=False)
    with pytest.raises(localization.ProviderUnavailable):
        localization.synthesize("\u0928\u092e\u0938\u094d\u0915\u093e\u0930", "mr")
    monkeypatch.setenv("GOOGLE_CLOUD_TTS_API_KEY", "test-key")
    captured = {}

    def tts_request(_url, **kwargs):
        captured.update(kwargs)
        return FakeResponse({"audioContent": "YXVkaW8="})

    monkeypatch.setattr(localization.requests, "post", tts_request)
    for language, locale in (("en", "en-IN"), ("hi", "hi-IN"), ("mr", "mr-IN")):
        assert localization.synthesize("\u0928\u092e\u0938\u094d\u0915\u093e\u0930", language) == b"audio"
        assert captured["json"]["voice"] == {"languageCode": locale, "name": f"{locale}-Standard-A"}


def test_localization_and_location_api_routes(monkeypatch):
    monkeypatch.setattr(localization, "translate", lambda text, lang: f"{lang}:{text}")
    monkeypatch.setattr(localization, "synthesize", lambda _text, _lang: b"mp3")
    monkeypatch.setattr(localization, "search_maharashtra", lambda query: [{"name": query, "state": "Maharashtra"}])
    monkeypatch.setattr(localization, "reverse_location", lambda _lat, _lon: {"city": "Pune", "state": "Maharashtra"})
    forecast = _valid_forecast()
    monkeypatch.setattr(localization, "weather_forecast", lambda lat, lon: {**forecast, "coords": [lat, lon]})
    assert client.post("/chat/translate", json={"text": "disease", "lang": "mr"}).json() == {"text": "mr:disease"}
    speech = client.post("/chat/speech", json={"text": "hello", "lang": "mr"})
    assert speech.status_code == 200 and speech.headers["content-type"].startswith("audio/mpeg") and speech.content == b"mp3"
    assert client.get("/locations/search?q=Pune").json()["results"][0]["state"] == "Maharashtra"
    assert client.get("/locations/reverse?lat=18.5&lon=73.8").json()["city"] == "Pune"
    assert client.get("/weather/forecast?lat=18.5&lon=73.8").json()["coords"] == [18.5, 73.8]


def test_frontend_weather_flow_matches_committed_direct_provider_and_city_selector():
    root = Path(__file__).resolve().parent.parent
    script = (root / "js" / "script.js").read_text(encoding="utf-8")
    page = (root / "weather.html").read_text(encoding="utf-8")
    assert "https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}" in script
    assert "navigator.geolocation.getCurrentPosition" in script
    assert 'fetchWeather(p.coords.latitude, p.coords.longitude, "Your location")' in script
    assert '<select id="citySelect"></select>' in page
    assert 'id="locationSearch"' not in page


def test_localized_pages_keep_shared_chat_versions_and_weather_keeps_original_entry_points():
    root = Path(__file__).resolve().parent.parent
    for page in ("index.html", "dashboard.html", "ai.html", "about.html", "contact.html", "team.html"):
        html = (root / page).read_text(encoding="utf-8")
        assert 'chat.js?v=chat-20261201-2' in html
        assert 'chat-voice.js?v=voice-20261130-4' in html
        assert 'css/agritech.css?v=i18n-4' in html
    for page in ("ai.html", "dashboard.html"):
        html = (root / page).read_text(encoding="utf-8")
        assert 'js/script.js?v=weather-state-1' in html
    weather = (root / "weather.html").read_text(encoding="utf-8")
    assert '<script src="js/script.js"></script>' in weather
    assert '<script src="js/chat.js"></script>' in weather
    assert '<select id="citySelect"></select>' in weather
    chat = (root / "js/chat.js").read_text(encoding="utf-8")
    assert 'css/v3.css?v=chat-20261130-6' in chat
    assert 'code:"bn"' not in chat and 'code:"ta"' not in chat and 'code:"te"' not in chat
    for action in ('report', 'prevention', 'weather', 'prices'):
        assert f'["{action}","{action}"]' in chat
