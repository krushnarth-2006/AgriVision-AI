import io
import hmac
import logging
import os
from contextlib import asynccontextmanager
import time

from fastapi import Body, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

import ai_model
import assistant
import model_registry
from knowledge import K, weather_risk
from plant_taxonomy import list_plants
from disease_taxonomy import list_labels
from model_router import router as model_router
from plant_identifier import PlantModelUnavailable, plant_identifier
import plant_monitoring
import drift_monitoring
import demo_monitoring
import localization


class ChatRequest(BaseModel):
    message: str = ""
    lang: str = "en"
    context: dict | None = None


class ChatTextRequest(BaseModel):
    text: str
    lang: str


class ModelTransitionRequest(BaseModel):
    status: str
    genuine_evaluation: dict | None = None


def _require_registry_admin(authorization: str | None, actor: str | None) -> str:
    configured = os.getenv("AGRIVISION_REGISTRY_ADMIN_TOKEN", "")
    if not configured:
        raise HTTPException(503, "Model registry mutations are disabled until AGRIVISION_REGISTRY_ADMIN_TOKEN is configured.")
    scheme, separator, supplied = (authorization or "").partition(" ")
    if not separator or scheme.lower() != "bearer" or not hmac.compare_digest(supplied, configured):
        raise HTTPException(401, "Valid registry administrator Bearer token required.")
    if not actor or not actor.strip():
        raise HTTPException(400, "X-Registry-Actor is required for an auditable registry mutation.")
    return actor.strip()


def _local_candidate_demo_enabled() -> bool:
    """Candidate disease inference is allowed only in explicit demo mode."""
    return (os.getenv("AGRIVISION_DEMO", "0").strip() == "1" and
            os.getenv("AGRIVISION_LOCAL_DISEASE_DEMO", "0").strip() == "1")

log = logging.getLogger("agrivision")
MAX_BYTES = 10 * 1024 * 1024
ALLOWED = {"image/jpeg", "image/png", "image/webp"}
EXPECTED_IMAGE_FORMAT = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
HEAVY_BLUR_LAPLACIAN_VARIANCE_FLOOR = 10.0


def _validated_upload_image(content_type: str | None, data: bytes) -> Image.Image:
    """Validate declared and decoded image properties before model use."""
    if content_type not in ALLOWED:
        raise HTTPException(415, "Unsupported file type. Upload a JPG, PNG or WEBP image.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB.")
    if not data:
        raise HTTPException(400, "The uploaded image is empty.")
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.format != EXPECTED_IMAGE_FORMAT[content_type]:
                raise HTTPException(415, "The image content does not match its declared file type.")
            width, height = source.size
            if width < 32 or height < 32:
                raise HTTPException(400, "Image dimensions must be at least 32 by 32 pixels.")
            if width > 12000 or height > 12000 or width * height > 50_000_000:
                raise HTTPException(413, "Image dimensions are too large to process safely.")
            source.load()
            return source.copy()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "The file is not a valid supported image.") from exc


def _reject_severely_blurred_image(image: Image.Image) -> None:
    """Reject only severe blur; this screening heuristic is not a quality score."""
    import numpy as np

    gray = np.asarray(image.convert("L").resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32)
    laplacian = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1]
                 + gray[1:-1, :-2] + gray[1:-1, 2:])
    if float(laplacian.var()) < HEAVY_BLUR_LAPLACIAN_VARIANCE_FLOOR:
        raise HTTPException(422, "Image is too blurred to analyze reliably. Upload a sharper leaf image.")


@asynccontextmanager
async def lifespan(_app):
    ai_model.load_model()  # warm up so the first scan is fast
    yield


app = FastAPI(title="AgriVision AI", version="2.0", lifespan=lifespan)
_cors_origins = [origin.strip() for origin in os.getenv(
    "AGRIVISION_CORS_ORIGINS", "http://127.0.0.1:5500,http://localhost:5500"
).split(",") if origin.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_cors_origins, allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def monitor_plant_identification_failures(request, call_next):
    if request.url.path not in {"/identify-plant", "/route-predict"}:
        return await call_next(request)
    try:
        response = await call_next(request)
    except Exception:
        plant_monitoring.record_failure(500)
        drift_monitoring.record_failure(500)
        if _local_candidate_demo_enabled():
            demo_monitoring.record_failure(500)
        if request.url.path == "/identify-plant":
            return JSONResponse(status_code=500, content={"detail": "Plant identification request failed."})
        raise
    if response.status_code >= 400:
        plant_monitoring.record_failure(response.status_code)
        drift_monitoring.record_failure(response.status_code)
        if _local_candidate_demo_enabled():
            demo_monitoring.record_failure(response.status_code)
    return response


@app.get("/")
def home():
    return {"message": "AgriVision AI Backend Running", "version": app.version}


@app.get("/health")
def health():
    return {"status": "ok", **ai_model.model_status()}


@app.get("/ready")
def ready():
    """Report readiness only after the registered plant checkpoint is loaded."""
    try:
        plant_identifier.load()
    except PlantModelUnavailable as exc:
        raise HTTPException(503, "Plant identification model is not ready.") from exc
    record = plant_identifier._record or {}
    active_disease = next((item for item in model_registry.list_contract_models()
                           if item.get("task_type") in {"disease_classification", "unified_disease_classification"}
                           and model_registry.is_routable(item)), None)
    return {"status": "ready", "task": "plant_identification",
            "model_id": record.get("model_id"), "model_version": record.get("model_version"),
            "approval_status": record.get("approval_status"),
            "disease_model_id": active_disease.get("model_id") if active_disease else None,
            "disease_model_version": active_disease.get("model_version") if active_disease else None,
            "disease_diagnosis_available": active_disease is not None,
            "local_candidate_disease_demo_enabled": _local_candidate_demo_enabled()}


# ── Model versioning endpoints ───────────────────────────────────────────────

@app.get("/model/versions")
def model_versions():
    """List all registered model versions with metadata."""
    return model_registry.list_models()


@app.get("/model/active")
def model_active():
    """Legacy compatibility endpoint for the older, separate disease workflow."""
    return model_registry.get_active_model()


@app.get("/model/contract/active")
def active_contract_models():
    """Return only strict-registry models with verified active artifacts."""
    records = model_registry.list_contract_models()
    routable = [record for record in records if model_registry.is_routable(record)]
    integrity_failures = [
        {"model_id": record.get("model_id"), "model_version": record.get("model_version")}
        for record in records if record.get("approval_status") == "active" and record not in routable
    ]
    return {"active_models": routable, "integrity_failures": integrity_failures,
            "empty": not routable and not integrity_failures}


@app.get("/model/stats")
def model_stats():
    """Aggregate prediction stats from the audit log (confidence, top diseases, crop breakdown)."""
    return model_registry.prediction_stats()


@app.get("/plant-identification/monitoring")
def plant_identification_monitoring():
    """Return genuine production monitoring for the registered plant identifier only."""
    return plant_monitoring.plant_prediction_stats()


@app.get("/model/monitoring/drift")
def model_drift_monitoring():
    """Return versioned input and prediction drift reports without raw images."""
    return drift_monitoring.drift_report()


@app.get("/model/monitoring/local-demo")
def local_demo_monitoring():
    """Show the isolated local-demo ledger, never the production ledger."""
    return demo_monitoring.demo_report()


@app.get("/plants")
def plants():
    """Return exactly the 17 active project plants and their explicit support status."""
    return list_plants()


@app.get("/disease-labels")
def disease_labels(plant_id: str | None = None):
    """Return the independent disease/health label taxonomy (not farmer guidance)."""
    return list_labels(plant_id)


@app.post("/model/register")
def model_register(
    version: str = Query(..., description="e.g. v1.1"),
    name: str = Query(..., description="HuggingFace repo or local path"),
    architecture: str = Query("ViT", description="Model architecture"),
    changelog: str = Query("", description="What changed"),
    registered_by: str = Query("system"),
    set_active: bool = Query(False, description="Legacy activation is disabled; use the validated lifecycle."),
    authorization: str | None = Header(None),
    x_registry_actor: str | None = Header(None),
):
    """Register an inactive legacy version; mutation requires registry administrator credentials."""
    actor = _require_registry_admin(authorization, x_registry_actor)
    try:
        entry = model_registry.register_model(version, name, architecture, changelog, actor, set_active)
    except model_registry.RegistryValidationError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"registered": True, "model": entry}


@app.post("/model/contract/register")
def register_contract_model(
    record: dict = Body(...),
    authorization: str | None = Header(None),
    x_registry_actor: str | None = Header(None),
):
    """Register a validated metadata record as an inactive candidate version."""
    actor = _require_registry_admin(authorization, x_registry_actor)
    record = dict(record)
    record["registered_by"] = actor
    try:
        entry = model_registry.register_contract_model(record)
    except model_registry.RegistryValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"registered": True, "model": entry}


@app.post("/model/contract/{model_id}/{model_version}/transition")
def transition_contract_model(
    model_id: str,
    model_version: str,
    request: ModelTransitionRequest,
    authorization: str | None = Header(None),
    x_registry_actor: str | None = Header(None),
):
    """Perform an evidence-backed, explicitly authorized lifecycle transition."""
    actor = _require_registry_admin(authorization, x_registry_actor)
    try:
        entry = model_registry.transition_model(
            model_id, model_version, request.status,
            genuine_evaluation=request.genuine_evaluation, authorized_by=actor,
        )
    except model_registry.RegistryValidationError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"transitioned": True, "model": entry}


# ─────────────────────────────────────────────────────────────────────────────


@app.get("/diseases")
def diseases():
    """Return disease guidance associated with plants in the active project scope."""
    return [{"crop": v["crop"], "disease": v["name"], "severity": v["severity"], "symptoms": v["symptoms"]}
            for v in K.values() if v["crop"] != "Unknown" and v.get("plant_id")]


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
    if req.lang not in assistant.LANGS:
        raise HTTPException(422, "Unsupported chatbot language. Choose English, Hindi, or Marathi.")
    lang = req.lang
    result = assistant.chat(req.message, lang, req.context or {})
    if lang in {"hi", "mr"}:
        try:
            result["reply"] = localization.translate(result.get("reply", ""), lang)
        except localization.ProviderUnavailable:
            result["reply"] = ("\u0939\u093f\u0902\u0926\u0940 \u0905\u0928\u0941\u0935\u093e\u0926 \u0905\u092d\u0940 \u0909\u092a\u0932\u092c\u094d\u0927 \u0928\u0939\u0940\u0902 \u0939\u0948. \u0915\u0943\u092a\u092f\u093e \u092c\u093e\u0926 \u092e\u0947\u0902 \u092a\u0941\u0928\u0903 \u092a\u094d\u0930\u092f\u093e\u0938 \u0915\u0930\u0947\u0902."
                               if lang == "hi" else "\u092e\u0930\u093e\u0920\u0940 \u0905\u0928\u0941\u0935\u093e\u0926 \u0938\u0927\u094d\u092f\u093e \u0909\u092a\u0932\u092c\u094d\u0927 \u0928\u093e\u0939\u0940. \u0915\u0943\u092a\u092f\u093e \u0928\u0902\u0924\u0930 \u092a\u0941\u0928\u094d\u0939\u093e \u092a\u094d\u0930\u092f\u0924\u094d\u0928 \u0915\u0930\u093e.")
            result["translation_unavailable"] = True
    return result


@app.post("/chat/translate")
def chat_translate(req: ChatTextRequest):
    if req.lang not in {"en", "hi", "mr"}:
        raise HTTPException(422, "Unsupported language")
    if len(req.text) > 12000:
        raise HTTPException(413, "Text is too long to translate in one request.")
    try:
        return {"text": localization.translate(req.text, req.lang)}
    except localization.ProviderUnavailable as exc:
        raise HTTPException(503, "Translation unavailable for the selected language.") from exc


@app.post("/chat/speech")
def chat_speech(req: ChatTextRequest):
    if req.lang not in {"en", "hi", "mr"}:
        raise HTTPException(422, "Unsupported language")
    if len(req.text) > 4500:
        raise HTTPException(413, "Text is too long for one speech request.")
    try:
        audio = localization.synthesize(req.text, req.lang)
    except localization.ProviderUnavailable as exc:
        raise HTTPException(503, "Speech service unavailable for the selected language.") from exc
    return Response(audio, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})


@app.get("/locations/search")
def location_search(q: str = Query(..., min_length=2, max_length=80)):
    try:
        return {"results": localization.search_maharashtra(q)}
    except localization.ProviderUnavailable as exc:
        raise HTTPException(503, "Location search is temporarily unavailable.") from exc


@app.get("/locations/reverse")
def location_reverse(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180)):
    try:
        return localization.reverse_location(lat, lon)
    except localization.ProviderUnavailable as exc:
        raise HTTPException(503, "Could not resolve the current location name.") from exc


@app.get("/weather/forecast")
def live_weather_forecast(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180)):
    try:
        return localization.weather_forecast(lat, lon)
    except localization.ProviderUnavailable as exc:
        raise HTTPException(503, "Live weather is temporarily unavailable.") from exc


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read(MAX_BYTES + 1)
    image = _validated_upload_image(file.content_type, data)
    if ai_model.is_demo_mode():
        raise HTTPException(
            503,
            "Disease prediction is disabled in demo mode; no diagnosis or treatment was generated.",
        )
    start = time.perf_counter()
    try:
        result = ai_model.predict_image(image)
    except RuntimeError as exc:
        log.error("prediction failed: %s", exc)
        raise HTTPException(503, "AI model is not available yet. Check the server log.")
    result["inference_ms"] = round((time.perf_counter() - start) * 1000)
    log.info("%s %.1f%% in %d ms", result["label"], result["confidence"], result["inference_ms"])
    return result


@app.post("/identify-plant")
def identify_plant(file: UploadFile = File(...)):
    """Identify one of the checkpoint's 14 plant classes; never diagnose disease."""
    data = file.file.read(MAX_BYTES + 1)
    image = _validated_upload_image(file.content_type, data)
    _reject_severely_blurred_image(image)
    try:
        start = time.perf_counter()
        result = plant_identifier.identify(image)
        inference_ms = (time.perf_counter() - start) * 1000
        plant_monitoring.record_success(result, inference_ms)
        drift_monitoring.record_pipeline_result(image, result, inference_ms)
        return result
    except PlantModelUnavailable as exc:
        log.error("Plant identifier unavailable for a request.")
        raise HTTPException(503, "Plant identification model is not available.") from exc


@app.post("/route-predict")
async def route_predict(request: Request, file: UploadFile = File(...), plant_id: str | None = Query(None)):
    """Identify the plant, then route active disease models or an opt-in local demo candidate."""
    local_demo = _local_candidate_demo_enabled()
    if local_demo and request.url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise HTTPException(403, "Local candidate disease demo accepts loopback hostnames only.")
    data = await file.read(MAX_BYTES + 1)
    image = _validated_upload_image(file.content_type, data)
    _reject_severely_blurred_image(image)
    try:
        start = time.perf_counter()
        plant_result = plant_identifier.identify_contract(image)
    except PlantModelUnavailable as exc:
        raise HTTPException(503, "Plant identification model is not available.") from exc
    result = model_router.route(
        image, plant_id=plant_id, plant_result=plant_result,
        local_candidate_demo=local_demo,
    )
    inference_ms = (time.perf_counter() - start) * 1000
    plant_monitoring.record_success({
        "task_type": "plant_identification",
        "predicted_plant_id": result.get("plant_id") or result.get("plant_candidate_id"),
        "confidence": result.get("plant_confidence"),
        "prediction_abstained": result.get("routing_decision") == "low_identification_confidence",
        "approval_status": result.get("plant_model_status"),
        "model_id": result.get("plant_model_id"),
        "model_version": result.get("plant_model_version"),
    }, inference_ms)
    drift_monitoring.record_pipeline_result(image, result, inference_ms)
    if result.get("inference_mode") == "local_candidate_demo":
        demo_monitoring.record_prediction(result, inference_ms)
    elif local_demo and result.get("routing_decision") in {"model_unavailable", "invalid_model_result"}:
        demo_monitoring.record_failure(503)
    return result
