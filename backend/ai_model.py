import os
import threading

from knowledge import lookup

MODEL_PATH = os.getenv("AGRIVISION_MODEL", "wambugu71/crop_leaf_diseases_vit")
DEMO_MODE = os.getenv("AGRIVISION_DEMO", "0") == "1"   # lets you present without downloading the model
LOW_CONFIDENCE = 60.0                                   # below this we ask for a better photo

_lock = threading.Lock()
_state = {"processor": None, "model": None, "error": None}


def load_model():
    """Load the ViT model once (lazy, thread-safe). Returns True when ready."""
    if DEMO_MODE:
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
        except Exception as exc:  # network / missing dependency
            _state["error"] = str(exc)
            return False


def model_status():
    return {"mode": "demo" if DEMO_MODE else "vit", "model": MODEL_PATH,
            "loaded": DEMO_MODE or _state["model"] is not None, "error": _state["error"]}


def _demo_scores(image):
    """Deterministic fake scores derived from the image so demos are repeatable."""
    labels = ["Potato___Late_Blight", "Wheat___Yellow_Rust", "Corn___Gray_Leaf_Spot", "Rice___Leaf_Blast", "Wheat___Healthy"]
    seed = sum(image.resize((8, 8)).convert("L").tobytes()) % len(labels)
    order = [labels[seed], labels[(seed + 1) % 5], labels[(seed + 2) % 5]]
    return list(zip(order, [88.4, 7.9, 3.7]))


def predict_image(image, top_k=3):
    image = image.convert("RGB")
    if DEMO_MODE:
        ranked = _demo_scores(image)
    else:
        if not load_model():
            raise RuntimeError(f"Model could not be loaded: {_state['error']}")
        import torch
        inputs = _state["processor"](images=image, return_tensors="pt")
        with torch.no_grad():
            logits = _state["model"](**inputs).logits
        probs = torch.softmax(logits, dim=1)[0]
        values, idx = torch.topk(probs, k=min(top_k, probs.numel()))
        ranked = [(_state["model"].config.id2label[i.item()], round(v.item() * 100, 2)) for v, i in zip(values, idx)]

    label, confidence = ranked[0]
    info = lookup(label)
    return {
        "label": label,
        "disease": info["name"],
        "crop": info["crop"],
        "healthy": info["severity"] == 0 and info["crop"] != "Unknown",
        "severity": ["None", "Low", "Moderate", "High"][info["severity"]],
        "confidence": confidence,
        "low_confidence": confidence < LOW_CONFIDENCE,
        "top_predictions": [{"label": lb, "name": lookup(lb)["name"], "crop": lookup(lb)["crop"], "confidence": c} for lb, c in ranked],
        "symptoms": info["symptoms"],
        "treatment": info["treatment"],
        "organic": info["organic"],
        "prevention": info["prevention"],
        "name_hi": info["name_hi"],
        "treatment_hi": info["treatment_hi"],
        "fertilizer": info["fertilizer"],
        "fertilizer_hi": info["fertilizer_hi"],
    }
