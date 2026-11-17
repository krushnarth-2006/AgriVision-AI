import io
import logging
from contextlib import asynccontextmanager
import time

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

import ai_model
import assistant
from knowledge import K, weather_risk


class ChatRequest(BaseModel):
    message: str = ""
    lang: str = "en"
    context: dict | None = None

log = logging.getLogger("agrivision")
MAX_BYTES = 10 * 1024 * 1024
ALLOWED = {"image/jpeg", "image/png", "image/webp"}


@asynccontextmanager
async def lifespan(_app):
    ai_model.load_model()  # warm up so the first scan is fast
    yield


app = FastAPI(title="AgriVision AI", version="2.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/")
def home():
    return {"message": "AgriVision AI Backend Running", "version": app.version}


@app.get("/health")
def health():
    return {"status": "ok", **ai_model.model_status()}


@app.get("/diseases")
def diseases():
    """Knowledge base used for recommendations (powers an in-app disease library)."""
    return [{"crop": v["crop"], "disease": v["name"], "severity": v["severity"], "symptoms": v["symptoms"]}
            for v in K.values() if v["crop"] != "Unknown"]


@app.get("/risk")
def risk(temp: float = Query(..., ge=-30, le=60), humidity: float = Query(..., ge=0, le=100), rain: float = Query(0, ge=0)):
    return weather_risk(temp, humidity, rain)


@app.get("/chat/languages")
def chat_languages():
    """Languages the Krishi Saathi assistant can converse in."""
    return [{"code": c, "name": assistant.LANG_NAMES[c], "voice": assistant.VOICE_LANG[c]} for c in assistant.LANGS]


@app.get("/chat/status")
def chat_status():
    """Whether the assistant is using Gemini (needs a key) or the offline local engine."""
    on = assistant.gemini_enabled()
    return {"llm": on, "engine": "gemini" if on else "local"}


@app.post("/chat")
def chat(req: ChatRequest):
    """Krishi Saathi - multilingual farmer assistant (intent + knowledge retrieval)."""
    return assistant.chat(req.message, req.lang or "en", req.context or {})


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED:
        raise HTTPException(415, "Unsupported file type. Upload a JPG, PNG or WEBP image.")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "The file is not a valid image.")
    start = time.perf_counter()
    try:
        result = ai_model.predict_image(image)
    except RuntimeError as exc:
        log.error("prediction failed: %s", exc)
        raise HTTPException(503, "AI model is not available yet. Check the server log.")
    result["inference_ms"] = round((time.perf_counter() - start) * 1000)
    log.info("%s %.1f%% in %d ms", result["label"], result["confidence"], result["inference_ms"])
    return result
