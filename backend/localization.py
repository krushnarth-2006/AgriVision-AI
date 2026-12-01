"""Backend-only Google Cloud Translate, Cloud TTS and location provider adapters."""
from __future__ import annotations

import os
import re
import csv
import html
import math
import unicodedata
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import requests

TRANSLATE_URL = "https://translation.googleapis.com/language/translate/v2"
TTS_URL = "https://texttospeech.googleapis.com/v1/text:synthesize"
REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_MAHARASHTRA = "Maharashtra"
_MAHARASHTRA_GEONAMES_ID = 1264418
_LOCATION_DATA = Path(__file__).resolve().parent.parent / "data" / "locations" / "maharashtra_geonames.csv"
_DISTRICT_NAME_ALIASES = {
    "Ahilyanagar": {"Ahilyanagar", "Ahmednagar", "Ahmadnagar"},
    "Chhatrapati Sambhajinagar": {"Chhatrapati Sambhajinagar", "Aurangabad"},
    "Dharashiv": {"Dharashiv", "Osmanabad"},
    "Raigad": {"Raigad", "Raigarh"},
}
_TTS_VOICES = {"hi": ("hi-IN", "hi-IN-Standard-A"), "mr": ("mr-IN", "mr-IN-Standard-A"), "en": ("en-IN", "en-IN-Standard-A")}
_SCIENTIFIC = re.compile(r"\b[A-Z][a-z]{2,}\s+[a-z][a-z-]{2,}\b")
_SCIENTIFIC_NAMES = frozenset({
    "Alternaria solani", "Botryosphaeria obtusa", "Cercospora zeae-maydis",
    "Corynespora cassiicola", "Diplocarpon earlianum", "Exserohilum turcicum",
    "Guignardia bidwellii", "Gymnosporangium juniperi-virginianae",
    "Passalora fulva", "Phytophthora infestans", "Pseudocercospora vitis",
    "Puccinia sorghi", "Puccinia striiformis", "Puccinia triticina",
    "Septoria lycopersici", "Venturia inaequalis", "Xanthomonas arboricola",
    "Xanthomonas campestris", "Xanthomonas", "Trichoderma",
})
_SCIENTIFIC_NAMES_CASEFOLD = frozenset(name.casefold() for name in _SCIENTIFIC_NAMES)
_DEVANAGARI = re.compile(r"[\u0900-\u097f]")
_URL = re.compile(r"https?://[^\s<>]+", re.IGNORECASE)
_CHEMICALS = re.compile(r"\b(?:chlorothalonil|mancozeb|azoxystrobin|propiconazole|copper hydroxide|copper oxychloride|sulfur|sulphur)\b", re.IGNORECASE)


class ProviderUnavailable(RuntimeError):
    pass


def translate(text: str, language: str) -> str:
    if language == "en":
        return text
    if language not in {"hi", "mr"}:
        raise ValueError("Unsupported language")
    key = os.getenv("GOOGLE_CLOUD_TRANSLATE_API_KEY", "").strip()
    if not key:
        raise ProviderUnavailable("translation is not configured")
    protected: dict[str, str] = {}
    matches = sorted(
        {match.group(0) for match in _SCIENTIFIC.finditer(text)
         if match.group(0).casefold() in _SCIENTIFIC_NAMES_CASEFOLD}
        | {match.group(0) for pattern in (_URL, _CHEMICALS) for match in pattern.finditer(text)},
        key=len, reverse=True,
    )
    safe_text = text
    for index, term in enumerate(matches):
        token = f"ZXQKEEP{index:04d}ZXQ"
        safe_text = safe_text.replace(term, token)
        protected[token] = term
    try:
        response = requests.post(TRANSLATE_URL, params={"key": key}, json={"q": [safe_text], "target": language,
                                "format": "text"}, timeout=15)
        response.raise_for_status()
        translated = response.json()["data"]["translations"][0]["translatedText"]
        if not translated:
            raise ValueError("empty translation")
        translated = html.unescape(translated)
        if not _DEVANAGARI.search(translated):
            raise ValueError("translation did not contain the requested Indian-language script")
        if any(token not in translated for token in protected):
            raise ValueError("technical term placeholder missing")
        for token, term in protected.items():
            translated = translated.replace(token, term)
        return translated
    except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
        raise ProviderUnavailable("translation provider failed") from exc


def synthesize(text: str, language: str) -> bytes:
    if language not in _TTS_VOICES:
        raise ValueError("Unsupported language")
    key = os.getenv("GOOGLE_CLOUD_TTS_API_KEY", "").strip()
    if not key:
        raise ProviderUnavailable("speech is not configured")
    locale, voice = _TTS_VOICES[language]
    try:
        response = requests.post(TTS_URL, params={"key": key}, json={
            "input": {"text": text[:4500]}, "voice": {"languageCode": locale, "name": voice},
            "audioConfig": {"audioEncoding": "MP3"},
        }, timeout=20)
        response.raise_for_status()
        import base64
        audio = base64.b64decode(response.json()["audioContent"], validate=True)
        if not audio:
            raise ValueError("empty audio")
        return audio
    except (requests.RequestException, KeyError, ValueError) as exc:
        raise ProviderUnavailable("speech provider failed") from exc


@lru_cache(maxsize=1)
def _load_maharashtra_places() -> list[dict[str, Any]]:
    try:
        with _LOCATION_DATA.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, csv.Error) as exc:
        raise ProviderUnavailable("Maharashtra place index is unavailable") from exc
    places = [row for row in rows if row.get("country_code") == "IN"
              and row.get("admin1_id") == str(_MAHARASHTRA_GEONAMES_ID)]
    if not places:
        raise ProviderUnavailable("Maharashtra place index is empty")
    return places


def _search_key(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold().strip()


def _current_district_name(value: str) -> str | None:
    normalized = _search_key(value)
    return next((canonical for canonical, names in _DISTRICT_NAME_ALIASES.items()
                 if normalized in {_search_key(alias) for alias in names}), None)


def search_maharashtra(query: str) -> list[dict[str, Any]]:
    query = query.strip()[:80]
    key = _search_key(query)
    if len(key) < 2:
        return []
    places = _load_maharashtra_places()
    aliases = next((names for canonical, names in _DISTRICT_NAME_ALIASES.items()
                    if any(_search_key(alias).startswith(key) for alias in names)), None)
    search_keys = {_search_key(alias) for alias in aliases} if aliases else {key}
    matches = []
    for row in places:
        name, ascii_name = row.get("name", ""), row.get("ascii_name", "")
        name_key, ascii_key, district_key = _search_key(name), _search_key(ascii_name), _search_key(row.get("district", ""))
        if not any(search_key in value for search_key in search_keys for value in (name_key, ascii_key, district_key)):
            continue
        exact = bool(search_keys & {name_key, ascii_key})
        prefix = any(name_key.startswith(search_key) or ascii_key.startswith(search_key) for search_key in search_keys)
        matches.append((0 if exact else 1 if prefix else 2, -int(row.get("population") or 0), row))
    matches.sort(key=lambda item: (item[0], item[1], item[2]["ascii_name"].casefold()))
    output = []
    seen: set[tuple[str, str]] = set()
    for _, _, row in matches:
        name = row.get("name", "")
        district = row.get("district", "")
        if district.casefold().endswith(" division"):
            district = ""
        district_alias = _current_district_name(district)
        name_alias = _current_district_name(name)
        district = district_alias or district
        if name_alias and (district_alias or row.get("feature_code") == "ADM2"):
            name = name_alias
        dedupe_key = (_search_key(name), _search_key(district))
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        output.append({"name": name, "district": district, "state": _MAHARASHTRA,
                       "country": "India", "latitude": float(row["latitude"]), "longitude": float(row["longitude"]),
                       "admin1_id": _MAHARASHTRA_GEONAMES_ID, "country_code": "IN"})
        if len(output) == 50:
            break
    return output


def reverse_location(latitude: float, longitude: float) -> dict[str, str]:
    try:
        response = requests.get(REVERSE_URL, params={"lat": latitude, "lon": longitude, "format": "jsonv2",
                                  "zoom": 10, "addressdetails": 1},
                               headers={"User-Agent": "AgriVisionAI/1.0 (weather location lookup)"}, timeout=10)
        response.raise_for_status()
        address = response.json().get("address", {})
    except (requests.RequestException, ValueError) as exc:
        raise ProviderUnavailable("reverse geocoding provider failed") from exc
    city = next((address.get(k) for k in ("city", "town", "village", "municipality", "county", "suburb") if address.get(k)), "")
    district = next((address.get(k) for k in ("state_district", "county", "district") if address.get(k)), "")
    state, country = address.get("state", ""), address.get("country", "")
    if not city and not district and not state and not country:
        raise ProviderUnavailable("reverse geocoder returned no location label")
    return {"city": city, "district": district, "state": state, "country": country}


def weather_forecast(latitude: float, longitude: float) -> dict[str, Any]:
    if (not math.isfinite(latitude) or not math.isfinite(longitude)
            or not -90 <= latitude <= 90 or not -180 <= longitude <= 180):
        raise ProviderUnavailable("weather coordinates are invalid")
    try:
        response = requests.get(FORECAST_URL, params={
            "latitude": latitude, "longitude": longitude,
            "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,weather_code",
            "timezone": "auto", "forecast_days": 7,
        }, timeout=15)
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict):
            raise ValueError("forecast is not an object")
        current, daily = result.get("current"), result.get("daily")
        if not isinstance(current, dict) or not isinstance(daily, dict):
            raise ValueError("forecast sections are missing")

        def finite(value: Any) -> bool:
            return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

        if (not finite(current.get("temperature_2m"))
                or not finite(current.get("relative_humidity_2m"))
                or not 0 <= current["relative_humidity_2m"] <= 100
                or not finite(current.get("precipitation")) or current["precipitation"] < 0
                or not finite(current.get("weather_code"))
                or not isinstance(current.get("time"), str) or not current["time"]):
            raise ValueError("current weather fields are invalid")

        required_series = (
            "time", "temperature_2m_max", "temperature_2m_min", "precipitation_sum",
            "precipitation_probability_max", "weather_code",
        )
        if any(not isinstance(daily.get(key), list) or len(daily[key]) != 7 for key in required_series):
            raise ValueError("seven-day forecast fields are incomplete")
        for date_value in daily["time"]:
            if not isinstance(date_value, str):
                raise ValueError("forecast date is invalid")
            date.fromisoformat(date_value)
        numeric_series = required_series[1:]
        if any(not finite(value) for key in numeric_series for value in daily[key]):
            raise ValueError("forecast contains a non-numeric value")
        if (any(value < 0 for value in daily["precipitation_sum"])
                or any(not 0 <= value <= 100 for value in daily["precipitation_probability_max"])):
            raise ValueError("forecast precipitation is out of range")
        return result
    except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
        raise ProviderUnavailable("weather provider failed") from exc
