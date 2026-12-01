"""Privacy-conscious input and prediction drift monitoring for active models.

Only aggregate image characteristics and model outputs are persisted. Image
pixels, filenames, upload names, request bodies, and user identifiers are never
written. Distribution drift is a monitoring signal, not proof of degradation.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import model_registry

log = logging.getLogger("agrivision.drift_monitoring")
ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = Path(os.getenv("AGRIVISION_RUNTIME_DIR", str(ROOT / "data"))).resolve()
EVENT_FILE = RUNTIME_DIR / "monitoring" / "production_model_events.jsonl"
REFERENCE_FILE = Path(os.getenv(
    "AGRIVISION_DRIFT_REFERENCE_PATH",
    str(ROOT / "mlops/monitoring/selected_models_validation_reference.json"),
)).resolve()
_lock = threading.Lock()
_FEATURE_BINS = {
    "brightness_mean": [i / 10 for i in range(11)],
    "brightness_std": [i / 20 for i in range(11)],
    "saturation_mean": [i / 10 for i in range(11)],
    "edge_energy": [i / 20 for i in range(11)],
    "aspect_ratio": [0, .5, .75, .9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0],
    "confidence": [i / 10 for i in range(11)],
}
def _load_limits() -> dict[str, float | int]:
    config = {}
    try:
        import yaml
        config = yaml.safe_load((ROOT / "mlops/config/monitoring.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, ValueError):
        log.warning("Drift thresholds configuration unavailable; using conservative defaults.")
    drift = config.get("drift", {})
    return {
        "psi_warning": float(os.getenv("AGRIVISION_DRIFT_PSI_WARNING", drift.get("psi_warning", .10))),
        "psi_alert": float(os.getenv("AGRIVISION_DRIFT_PSI_ALERT", drift.get("psi_alert", .25))),
        "minimum_window": int(os.getenv("AGRIVISION_DRIFT_MINIMUM_WINDOW", drift.get("minimum_production_window", 100))),
        "max_window": int(os.getenv("AGRIVISION_DRIFT_MAX_WINDOW", drift.get("maximum_production_window", 5000))),
    }


_LIMITS = _load_limits()


def image_features(image: Any) -> dict[str, float]:
    """Return low-resolution, non-identifying image-quality statistics."""
    import numpy as np
    from PIL import Image

    original_width, original_height = image.size
    rgb = image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    gray = (0.299 * array[:, :, 0] + 0.587 * array[:, :, 1] + 0.114 * array[:, :, 2])
    dx = np.diff(gray, axis=1)
    dy = np.diff(gray, axis=0)
    saturation = (array.max(axis=2) - array.min(axis=2))
    return {
        "brightness_mean": float(gray.mean()),
        "brightness_std": float(gray.std()),
        "saturation_mean": float(saturation.mean()),
        "edge_energy": float((np.abs(dx).mean() + np.abs(dy).mean()) / 2),
        "aspect_ratio": float(original_width / max(original_height, 1)),
    }


def _active_record(model_id: str, model_version: str, task_type: str) -> dict | None:
    try:
        record = next((item for item in model_registry.list_contract_models()
                       if item.get("model_id") == model_id and
                       item.get("model_version") == model_version and
                       item.get("task_type") == task_type), None)
        if record and record.get("approval_status") == "active":
            model_registry.validate_model_record(record)
            return record
    except (OSError, ValueError, TypeError, model_registry.RegistryValidationError):
        log.warning("Drift monitoring could not verify model registry metadata.")
    return None


def _append(entry: dict[str, Any]) -> None:
    if os.getenv("AGRIVISION_MONITORING_ENABLED", "1").strip().lower() in {"0", "false", "no"}:
        return
    if os.getenv("AGRIVISION_DEMO", "0") == "1" or os.getenv("PYTEST_CURRENT_TEST"):
        return
    try:
        EVENT_FILE.parent.mkdir(parents=True, exist_ok=True)
        with _lock, EVENT_FILE.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    except OSError:
        log.warning("Model drift event could not be recorded.")


def record_pipeline_result(image: Any, result: dict[str, Any], inference_ms: float) -> None:
    """Record real outcomes only for the exact active, verified model versions."""
    plant_id = result.get("plant_model_id", result.get("model_id"))
    plant_version = result.get("plant_model_version", result.get("model_version"))
    plant = _active_record(plant_id, plant_version, "plant_identification") if plant_id and plant_version else None
    plant_status = result.get("plant_model_status", result.get("approval_status"))
    if plant is None or plant_status != "active":
        return
    try:
        features = image_features(image)
    except Exception:
        log.warning("Model drift image feature extraction failed.")
        return
    if isinstance(inference_ms, bool) or not isinstance(inference_ms, (int, float)) or not math.isfinite(inference_ms) or inference_ms < 0:
        return
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    confidence = result.get("plant_confidence", result.get("confidence"))
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
        confidence = None
    _append({
        "timestamp": timestamp, "task_type": "plant_identification",
        "model_id": plant["model_id"], "model_version": plant["model_version"],
        "approval_status": "active", "source": "production", "genuine": True, "synthetic": False,
        "prediction_id": result.get("plant_id", result.get("predicted_plant_id")), "confidence": confidence,
        "abstained": (result.get("routing_decision") == "low_identification_confidence" or
                      result.get("prediction_abstained") is True),
        "inference_ms": float(inference_ms), "failure": result.get("routing_decision") == "model_unavailable",
        "image_features": features,
    })
    disease_id = result.get("model_id")
    disease_version = result.get("model_version")
    disease = _active_record(disease_id, disease_version, "unified_disease_classification") if disease_id and disease_version else None
    decision = result.get("routing_decision")
    disease_prediction = result.get("label_id")
    is_disease_abstention = decision == "low_disease_confidence"
    is_disease_failure = decision == "model_unavailable"
    disease_was_active = (result.get("disease_model_status") == "active" or
                          (is_disease_failure and result.get("disease_model_approval_status") == "active"))
    if (disease is not None and disease_was_active and
            ((decision == "routed" and isinstance(disease_prediction, str)) or
             (is_disease_abstention and isinstance(result.get("disease_confidence"), (int, float))) or
             is_disease_failure)):
        disease_confidence = result.get("confidence")
        if is_disease_abstention:
            disease_confidence = result.get("disease_confidence")
        if not isinstance(disease_confidence, (int, float)) or isinstance(disease_confidence, bool) or not 0 <= disease_confidence <= 1:
            disease_confidence = None
        _append({
            "timestamp": timestamp, "task_type": "unified_disease_classification",
            "model_id": disease["model_id"], "model_version": disease["model_version"],
            "approval_status": "active", "source": "production", "genuine": True, "synthetic": False,
            "prediction_id": disease_prediction, "confidence": disease_confidence,
            "abstained": is_disease_abstention,
            "inference_ms": float(inference_ms), "failure": is_disease_failure,
            "image_features": features,
        })


def record_failure(status_code: int) -> None:
    """Log only safe failure categories when an active plant model exists."""
    try:
        from plant_identifier import MODEL_ID, MODEL_VERSION
        record = _active_record(MODEL_ID, MODEL_VERSION, "plant_identification")
    except Exception:
        record = None
    if record is None:
        return
    code = {400: "invalid_request", 413: "request_too_large", 415: "unsupported_media_type",
            422: "invalid_or_uncertain_input", 503: "model_unavailable"}.get(status_code, "request_failed")
    _append({
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task_type": "plant_identification", "model_id": record["model_id"],
        "model_version": record["model_version"], "approval_status": "active",
        "source": "production", "genuine": True, "synthetic": False,
        "failure": True, "failure_code": code,
    })


def _read_events() -> tuple[list[dict[str, Any]], bool]:
    if not EVENT_FILE.exists():
        return [], True
    events: list[dict[str, Any]] = []
    try:
        with EVENT_FILE.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                    if isinstance(item, dict):
                        events.append(item)
                except json.JSONDecodeError:
                    continue
    except OSError:
        return [], False
    return events[-_LIMITS["max_window"]:], True


def _hist(values: Iterable[float], edges: list[float]) -> list[int]:
    result = [0] * (len(edges) - 1)
    for value in values:
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            continue
        index = next((i for i in range(len(edges) - 1) if edges[i] <= value < edges[i + 1]), None)
        if index is None and value == edges[-1]:
            index = len(result) - 1
        if index is not None:
            result[index] += 1
    return result


def _psi(reference: list[float], current: list[float]) -> float:
    total_ref, total_cur = sum(reference), sum(current)
    if total_ref <= 0 or total_cur <= 0 or len(reference) != len(current):
        return 0.0
    eps = 1e-6
    ref = [(n + eps) / (total_ref + eps * len(reference)) for n in reference]
    cur = [(n + eps) / (total_cur + eps * len(current)) for n in current]
    return sum((c - r) * math.log(c / r) for r, c in zip(ref, cur))


def _status(value: float) -> str:
    return "alert" if value >= _LIMITS["psi_alert"] else "warning" if value >= _LIMITS["psi_warning"] else "stable"


def _model_report(task_type: str, record: dict, reference: dict,
                  events: list[dict[str, Any]]) -> dict[str, Any]:
    baseline = reference.get("models", {}).get(task_type, {})
    if baseline.get("model_id") != record.get("model_id") or baseline.get("model_version") != record.get("model_version"):
        return {"task_type": task_type, "model_id": record["model_id"],
                "model_version": record["model_version"], "status": "reference_model_mismatch",
                "production_event_count": 0, "data_drift": None, "prediction_drift": None,
                "performance_degradation": None,
                "message": "This model version has no matching validation reference; drift is not calculated."}
    selected = [e for e in events if e.get("task_type") == task_type and
                e.get("model_id") == record["model_id"] and e.get("model_version") == record["model_version"] and
                e.get("approval_status") == "active" and e.get("source") == "production" and
                e.get("genuine") is True and e.get("synthetic") is False]
    recent = selected[-_LIMITS["max_window"]:]
    if len(selected) < _LIMITS["minimum_window"]:
        class_ids = baseline.get("class_ids", [])
        counts = {class_id: sum(1 for e in recent if not e.get("failure") and not e.get("abstained")
                                and e.get("prediction_id") == class_id) for class_id in class_ids}
        confidences = [float(e["confidence"]) for e in recent
                       if not e.get("failure") and isinstance(e.get("confidence"), (int, float))
                       and not isinstance(e.get("confidence"), bool) and 0 <= e["confidence"] <= 1]
        latencies = [float(e["inference_ms"]) for e in recent
                     if isinstance(e.get("inference_ms"), (int, float)) and e["inference_ms"] >= 0]
        abstentions = sum(bool(e.get("abstained")) for e in recent)
        failures = sum(bool(e.get("failure")) for e in recent)
        return {"task_type": task_type, "model_id": record["model_id"],
                "model_version": record["model_version"], "status": "insufficient_production_data",
                "production_event_count": len(recent), "minimum_window": _LIMITS["minimum_window"],
                "prediction_counts": counts, "abstention_count": abstentions,
                "failure_count": failures,
                "mean_confidence": sum(confidences) / len(confidences) if confidences else None,
                "mean_inference_ms": sum(latencies) / len(latencies) if latencies else None,
                "data_drift": None, "prediction_drift": None,
                "performance_degradation": None,
                "performance_status": "unavailable_without_verified_ground_truth"}
    features: dict[str, Any] = {}
    for name, edges in _FEATURE_BINS.items():
        ref_counts = baseline.get("image_feature_histograms", {}).get(name)
        values = [e.get("image_features", {}).get(name) for e in recent]
        current = _hist(values, edges)
        if isinstance(ref_counts, list) and len(ref_counts) == len(current):
            psi = _psi([float(v) for v in ref_counts], current)
            features[name] = {"psi": psi, "status": _status(psi), "current_histogram": current}
    class_ids = baseline.get("class_ids", [])
    ref_counts = baseline.get("prediction_counts", {})
    current_counts = {class_id: 0 for class_id in class_ids}
    confidences: list[float] = []
    for event in recent:
        if event.get("failure"):
            continue
        value = event.get("confidence")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1:
            confidences.append(float(value))
        if event.get("abstained"):
            continue
        predicted = event.get("prediction_id")
        if predicted in current_counts:
            current_counts[predicted] += 1
    prediction_psi = _psi([float(ref_counts.get(c, 0)) for c in class_ids],
                         [current_counts[c] for c in class_ids]) if class_ids else None
    confidence_histogram = _hist(confidences, _FEATURE_BINS["confidence"])
    reference_confidence = baseline.get("confidence_histogram", [])
    confidence_psi = (_psi([float(v) for v in reference_confidence], confidence_histogram)
                      if len(reference_confidence) == len(confidence_histogram) else None)
    failures = sum(bool(e.get("failure")) for e in recent)
    abstentions = sum(bool(e.get("abstained")) for e in recent)
    latencies = [float(e["inference_ms"]) for e in recent if isinstance(e.get("inference_ms"), (int, float)) and e["inference_ms"] >= 0]
    return {
        "task_type": task_type, "model_id": record["model_id"], "model_version": record["model_version"],
        "status": "available", "production_event_count": len(recent),
        "data_drift": {"method": "population_stability_index", "features": features,
                       "interpretation": "Input-distribution shift only; not semantic drift."},
        "prediction_drift": {"method": "population_stability_index", "psi": prediction_psi,
                             "status": _status(prediction_psi) if prediction_psi is not None else "unavailable",
                             "reference_split": reference.get("reference_split"),
                             "confidence_psi": confidence_psi,
                             "confidence_status": _status(confidence_psi) if confidence_psi is not None else "unavailable"},
        "prediction_counts": current_counts,
        "mean_confidence": sum(confidences) / len(confidences) if confidences else None,
        "abstention_count": abstentions, "abstention_rate": abstentions / len(recent),
        "failure_count": failures, "mean_inference_ms": sum(latencies) / len(latencies) if latencies else None,
        "performance_degradation": None,
        "performance_status": "unavailable_without_verified_ground_truth",
        "warning": "Distribution shifts do not establish accuracy loss or model degradation.",
    }


def _unavailable_report(status: str) -> dict[str, Any]:
    return {
        "status": status,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "minimum_window": _LIMITS["minimum_window"],
        "thresholds": {"psi_warning": _LIMITS["psi_warning"],
                       "psi_alert": _LIMITS["psi_alert"]},
        "production_event_count": None,
        "data_drift": None,
        "prediction_drift": None,
        "performance_degradation": None,
    }


def drift_report() -> dict[str, Any]:
    try:
        reference = json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _unavailable_report("reference_unavailable")
    if not isinstance(reference, dict) or not isinstance(reference.get("models"), dict):
        return _unavailable_report("reference_invalid")
    events, read_ok = _read_events()
    reports = []
    for model in model_registry.list_contract_models():
        if model.get("task_type") not in {"plant_identification", "unified_disease_classification"}:
            continue
        if model.get("approval_status") != "active" or not model_registry.is_routable(model):
            continue
        reports.append(_model_report(model["task_type"], model, reference, events))
    return {"status": "available" if read_ok else "event_log_unavailable",
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "reference_version": reference.get("reference_version"),
            "minimum_window": _LIMITS["minimum_window"], "models": reports,
            "thresholds": {"psi_warning": _LIMITS["psi_warning"],
                           "psi_alert": _LIMITS["psi_alert"]},
            "empty": not reports,
            "no_active_models_message": "Drift reporting starts after a model is approved and activated." if not reports else None}
