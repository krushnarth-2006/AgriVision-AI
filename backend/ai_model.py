import os
import threading

from knowledge import lookup
import model_registry

MODEL_PATH = os.getenv("AGRIVISION_MODEL", "wambugu71/crop_leaf_diseases_vit")
DEMO_MODE = os.getenv("AGRIVISION_DEMO", "0") == "1"
LOW_CONFIDENCE = 60.0

_lock = threading.Lock()
_state = {"processor": None, "model": None, "error": None}


def is_demo_mode() -> bool:
    """Return the current demo-mode setting (read at call time)."""
    return os.getenv("AGRIVISION_DEMO", "0") == "1"


def load_model():
    """Load the ViT model once (lazy, thread-safe). Returns True when ready."""
    if is_demo_mode():
        return True
    with _lock:
        if _state["model"] is not None:
            return True
        try:
            from transformers import ViTForImageClassification, ViTImageProcessor
            _state["processor"] = ViTImageProcessor.from_pretrained(MODEL_PATH)
            _state["model"] = ViTForImageClassification.from_pretrained(MODEL_PATH).eval()
            _state["error"] = None
            return True
        except Exception as exc:
            _state["error"] = str(exc)
            return False


def require_loaded_model():
    """Load and return a real model and processor, or raise a clear error.

    This deliberately refuses the deterministic demo predictor. Callers that
    report model metrics must use this guard before performing inference.
    """
    if is_demo_mode():
        raise RuntimeError("Evaluation is disabled while AGRIVISION_DEMO=1; unset it to evaluate a real model.")
    if not load_model():
        raise RuntimeError(f"Model checkpoint could not be loaded from {MODEL_PATH!r}: {_state['error']}")
    if _state.get("model") is None or _state.get("processor") is None:
        raise RuntimeError(f"Model checkpoint {MODEL_PATH!r} did not provide both a model and image processor.")
    return _state["model"], _state["processor"]


def model_status():
    active = model_registry.get_active_model()
    return {
        "mode": "demo" if is_demo_mode() else "vit",
        "model": MODEL_PATH,
        "loaded": is_demo_mode() or (_state["model"] is not None and _state["processor"] is not None),
        "error": _state["error"],
        # versioning info
        "model_version": active.get("version", "v1.0"),
        "architecture": active.get("architecture", "ViT"),
        "registered_at": active.get("registered_at"),
        "changelog": active.get("changelog"),
    }


def _demo_scores(image):
    labels = ["Potato___Late_Blight", "Wheat___Yellow_Rust", "Corn___Gray_Leaf_Spot",
              "Tomato___Early_blight", "Wheat___Healthy"]
    seed = sum(image.resize((8, 8)).convert("L").tobytes()) % len(labels)
    order = [labels[seed], labels[(seed + 1) % 5], labels[(seed + 2) % 5]]
    return list(zip(order, [88.4, 7.9, 3.7]))


def predict_image(image, top_k=3):
    import time
    if is_demo_mode():
        raise RuntimeError(
            "Disease inference is disabled while AGRIVISION_DEMO=1; "
            "no diagnosis or treatment was generated."
        )
    image = image.convert("RGB")
    t0 = time.perf_counter()

    if not load_model():
        raise RuntimeError(f"Model could not be loaded: {_state['error']}")
    import torch
    inputs = _state["processor"](images=image, return_tensors="pt")
    with torch.no_grad():
        logits = _state["model"](**inputs).logits
    probs = torch.softmax(logits, dim=1)[0]
    values, idx = torch.topk(probs, k=min(top_k, probs.numel()))
    ranked = [(_state["model"].config.id2label[i.item()], round(v.item() * 100, 2))
              for v, i in zip(values, idx)]

    inference_ms = round((time.perf_counter() - t0) * 1000)
    label, confidence = ranked[0]
    info = lookup(label)

    top_predictions = [
        {"label": lb, "name": lookup(lb)["name"], "crop": lookup(lb)["crop"], "confidence": c}
        for lb, c in ranked
    ]

    severity = ["None", "Low", "Moderate", "High"][info["severity"]]

    # ── log every prediction for model versioning / audit ──────────────
    model_registry.log_prediction(
        label=label,
        disease=info["name"],
        crop=info["crop"],
        confidence=confidence,
        severity=severity,
        inference_ms=inference_ms,
        mode="demo" if is_demo_mode() else "vit",
        top_predictions=top_predictions,
    )

    active = model_registry.get_active_model()

    return {
        "label": label,
        "plant_id": info.get("plant_id"),
        "outcome_type": info.get("outcome_type", "classification"),
        "disease": info["name"],
        "crop": info["crop"],
        "healthy": info["severity"] == 0 and info["crop"] != "Unknown",
        "severity": severity,
        "confidence": confidence,
        "low_confidence": confidence < LOW_CONFIDENCE,
        "top_predictions": top_predictions,
        "symptoms": info["symptoms"],
        "treatment": info["treatment"],
        "organic": info["organic"],
        "prevention": info["prevention"],
        "name_hi": info["name_hi"],
        "treatment_hi": info["treatment_hi"],
        "fertilizer": info["fertilizer"],
        "fertilizer_hi": info["fertilizer_hi"],
        "inference_ms": inference_ms,
        # ── model versioning metadata returned with every prediction ──
        "model_version": active.get("version", "v1.0"),
        "model_name": active.get("name", MODEL_PATH),
        "model_architecture": active.get("architecture", "ViT"),
    }
