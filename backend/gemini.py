"""Gemini-powered answers for Krishi Saathi.

Set AGRIVISION_GEMINI_KEY (or GEMINI_API_KEY) to activate.
Without a key the assistant works fully offline using the local engine.

PowerShell:
    $env:AGRIVISION_GEMINI_KEY="your-key"
    python -m uvicorn app:app --app-dir backend --port 8000
"""
import logging
import os

import requests

log = logging.getLogger("agrivision.gemini")

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Models tried in order; first one that responds successfully is cached for the session.
CANDIDATE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
    "gemini-3.5-flash",
]

_working_model = None   # cached after first successful call


def is_enabled():
    return bool(os.getenv("AGRIVISION_GEMINI_KEY") or os.getenv("GEMINI_API_KEY"))


def _key():
    return os.getenv("AGRIVISION_GEMINI_KEY") or os.getenv("GEMINI_API_KEY") or ""


def _system(lang_name, grounding):
    return (
        "You are Krishi Saathi, a friendly, practical agriculture assistant for small and marginal "
        "farmers in India, built into the AgriVision AI app.\n"
        f"Reply ENTIRELY in {lang_name}, using simple, locally-understood farming words and the script "
        "of that language. Keep it short and useful — a few clear lines with line breaks. "
        "Do not write long essays.\n\n"
        "Topics you help with:\n"
        "• Crop disease identification, symptoms, chemical AND organic treatment\n"
        "• Fertilizer scheduling and nutrient management (which fertilizer, when, how much NPK generally)\n"
        "• Pest scouting, irrigation timing, sowing and harvest seasons\n"
        "• Soil health, compost, water management\n"
        "• Government farmer schemes (PM-KISAN, Fasal Bima, soil health card, KCC, etc.)\n"
        "• Active plant catalogue: Apple, Maize, Soybean, Potato, Tomato, Grapes, Citrus, Wheat, Sorghum, Groundnut, Blueberry, Cherry, Peach, Bell Pepper, Raspberry, Squash, Strawberry. Catalogue membership is not model support; no model is currently AI-approved.\n\n"
        "Safety rules:\n"
        "• Never give exact pesticide dosages. Always say: confirm with the product label and your local "
        "Krishi Vigyan Kendra or agriculture officer.\n"
        "• If a question is not about agriculture, briefly steer back to farming.\n\n"
        "AgriVision disease knowledge base (use when relevant):\n"
        f"{grounding}"
    )


def _call(model, key, body):
    r = requests.post(URL.format(model=model),
                      headers={"Content-Type": "application/json"},
                      params={"key": key},
                      json=body,
                      timeout=25)
    return r


def ask(message, lang_name, grounding, history=None):
    """Return Gemini's answer, or None (falls back to local engine)."""
    global _working_model
    key = _key()
    if not key:
        return None

    contents = []
    if history:
        for role, text in history[-6:]:
            contents.append({"role": "user" if role == "user" else "model",
                             "parts": [{"text": text}]})
    contents.append({"role": "user", "parts": [{"text": message}]})

    body = {
        "systemInstruction": {"parts": [{"text": _system(lang_name, grounding)}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.5, "topP": 0.9, "maxOutputTokens": 600},
    }

    models_to_try = ([_working_model] if _working_model else []) + \
                    [m for m in CANDIDATE_MODELS if m != _working_model]

    for model in models_to_try:
        try:
            r = _call(model, key, body)
            if r.status_code == 200:
                candidates = r.json().get("candidates") or [{}]
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts).strip()
                if text:
                    _working_model = model
                    log.info("Gemini reply via %s (%d chars)", model, len(text))
                    return text
            elif r.status_code in (503, 429):
                log.warning("Gemini %s busy (%d), trying next", model, r.status_code)
                continue
            else:
                log.warning("Gemini %s returned %d, trying next", model, r.status_code)
                continue
        except Exception as exc:
            log.warning("Gemini %s error: %s", model, exc)
            continue

    log.warning("All Gemini models unavailable, falling back to local engine")
    return None
