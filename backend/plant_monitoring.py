"""Privacy-conscious monitoring for genuine plant-identification requests."""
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

log = logging.getLogger("agrivision.plant_monitoring")
DATA_DIR = Path(os.getenv(
    "AGRIVISION_RUNTIME_DIR", str(Path(__file__).resolve().parent.parent / "data")
)).resolve()
LOG_FILE = DATA_DIR / "plant_prediction_log.jsonl"
_write_lock = threading.Lock()
_FAILURE_CODES = {
    400: "invalid_request",
    413: "request_too_large",
    415: "unsupported_media_type",
    422: "invalid_request",
    503: "model_unavailable",
}
_CONFIDENCE_BINS = ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0000000001))


def monitoring_enabled() -> bool:
    """Keep demo and test executions out of the genuine production ledger."""
    if os.getenv("AGRIVISION_MONITORING_ENABLED", "1").strip().lower() in {"0", "false", "no"}:
        return False
    if os.getenv("AGRIVISION_DEMO", "0") == "1" or os.getenv("PYTEST_CURRENT_TEST"):
        return False
    return True


def collection_status() -> str:
    if os.getenv("AGRIVISION_MONITORING_ENABLED", "1").strip().lower() in {"0", "false", "no"}:
        return "disabled_by_configuration"
    if os.getenv("AGRIVISION_DEMO", "0") == "1":
        return "disabled_demo_mode"
    if os.getenv("PYTEST_CURRENT_TEST"):
        return "disabled_test_execution"
    if _model_metadata().get("approval_status") != "active":
        return "disabled_no_active_model"
    return "enabled"


def _model_metadata() -> dict[str, Any]:
    from plant_identifier import MODEL_ID, MODEL_VERSION

    result: dict[str, Any] = {
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "approval_status": None,
        "plant_classes": [],
    }
    try:
        record = next((item for item in model_registry.list_contract_models()
                      if item.get("model_id") == MODEL_ID and item.get("model_version") == MODEL_VERSION
                      and item.get("task_type") == "plant_identification"), None)
        if record:
            result["approval_status"] = record.get("approval_status")
            result["plant_classes"] = list(record.get("plant_classes", []))
    except (OSError, ValueError, TypeError):
        log.warning("Plant monitoring could not read model metadata.")
    return result


def _append(entry: dict[str, Any]) -> None:
    if not monitoring_enabled():
        return
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with _write_lock, LOG_FILE.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    except OSError:
        # Monitoring must never change the HTTP prediction result or expose paths.
        log.warning("Plant monitoring record could not be written.")


def record_success(result: dict[str, Any], inference_ms: float) -> None:
    """Append non-image metadata for a genuine active-model response."""
    confidence = result.get("confidence")
    plant_id = result.get("predicted_plant_id")
    if (result.get("task_type") != "plant_identification" or not isinstance(plant_id, str) or
            isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or
            not math.isfinite(confidence) or not 0 <= confidence <= 1 or
            isinstance(inference_ms, bool) or not isinstance(inference_ms, (int, float)) or
            not math.isfinite(inference_ms) or inference_ms < 0):
        return
    meta = _model_metadata()
    if (meta.get("approval_status") != "active" or
            result.get("approval_status") != "active" or
            result.get("model_id") != meta["model_id"] or
            result.get("model_version") != meta["model_version"]):
        return
    _append({
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "task_type": "plant_identification",
        "model_id": meta["model_id"],
        "model_version": meta["model_version"],
        "approval_status": result.get("approval_status", meta["approval_status"]),
        "outcome": "abstention" if result.get("prediction_abstained") is True else "success",
        "predicted_plant_id": plant_id,
        "abstained": result.get("prediction_abstained") is True,
        "confidence": float(confidence),
        "inference_ms": float(inference_ms),
        "source": "production",
        "genuine": True,
        "synthetic": False,
    })


def record_failure(status_code: int) -> None:
    """Append a safe category for a failed production API request."""
    meta = _model_metadata()
    if meta.get("approval_status") != "active":
        return
    _append({
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "task_type": "plant_identification",
        "model_id": meta["model_id"],
        "model_version": meta["model_version"],
        "approval_status": meta["approval_status"],
        "outcome": "failure",
        "failure_code": _FAILURE_CODES.get(status_code, "request_failed"),
        "source": "production",
        "genuine": True,
        "synthetic": False,
    })


def _read_records(path: Path) -> tuple[list[dict[str, Any]], bool]:
    if not path.exists():
        return [], True
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                try:
                    value = json.loads(line)
                    if isinstance(value, dict):
                        records.append(value)
                except json.JSONDecodeError:
                    # A truncated final line does not hide prior valid events.
                    continue
    except OSError:
        return [], False
    return records, True


def aggregate_records(records: Iterable[dict[str, Any]], model: dict[str, Any], *,
                      read_ok: bool = True) -> dict[str, Any]:
    """Aggregate only genuine, production, plant-task events for this version."""
    classes = model.get("plant_classes", [])
    class_counts = {plant_id: 0 for plant_id in classes if isinstance(plant_id, str)}
    confidence_counts = {f"{low:.1f}-{min(high, 1.0):.1f}": 0 for low, high in _CONFIDENCE_BINS}
    success_count = 0
    failure_count = 0
    abstention_count = 0
    confidence_sum = 0.0
    latency_values: list[float] = []
    for item in records:
        if (item.get("task_type") != "plant_identification" or item.get("source") != "production" or
                item.get("genuine") is not True or item.get("synthetic") is not False or
                item.get("approval_status") != "active" or
                item.get("model_id") != model.get("model_id") or
                item.get("model_version") != model.get("model_version")):
            continue
        if item.get("outcome") == "failure":
            failure_count += 1
            continue
        if item.get("outcome") == "abstention" or item.get("abstained") is True:
            abstention_count += 1
            continue
        if item.get("outcome") != "success":
            continue
        plant_id = item.get("predicted_plant_id")
        confidence = item.get("confidence")
        latency = item.get("inference_ms")
        if (not isinstance(plant_id, str) or plant_id not in class_counts or isinstance(confidence, bool) or
                not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or
                not 0 <= confidence <= 1):
            continue
        success_count += 1
        class_counts[plant_id] += 1
        confidence_sum += float(confidence)
        if not isinstance(latency, bool) and isinstance(latency, (int, float)) and math.isfinite(latency) and latency >= 0:
            latency_values.append(float(latency))
        for low, high in _CONFIDENCE_BINS:
            if low <= confidence < high:
                confidence_counts[f"{low:.1f}-{min(high, 1.0):.1f}"] += 1
                break

    has_predictions = success_count > 0
    return {
        "task_type": "plant_identification",
        "total_genuine_predictions": success_count,
        "prediction_counts_by_plant_class": class_counts,
        "confidence_distribution": confidence_counts,
        "average_confidence": confidence_sum / success_count if has_predictions else None,
        "average_inference_latency_ms": sum(latency_values) / len(latency_values) if latency_values else None,
        "failed_request_count": failure_count,
        "abstention_count": abstention_count,
        "model_id": model.get("model_id"),
        "model_version": model.get("model_version"),
        "approval_status": model.get("approval_status"),
        "accuracy": None,
        "accuracy_status": "unavailable_without_ground_truth_labels",
        "drift": None,
        "drift_status": "unavailable_without_reference_distribution",
        "real_world_performance": None,
        "real_world_performance_status": "unavailable_without_verified_outcomes",
        "monitoring_status": "available" if read_ok else "log_unavailable",
        "empty": not has_predictions,
    }


def plant_prediction_stats() -> dict[str, Any]:
    model = _model_metadata()
    records, read_ok = _read_records(LOG_FILE)
    stats = aggregate_records(records, model, read_ok=read_ok)
    stats["collection_status"] = collection_status()
    stats["collection_enabled"] = stats["collection_status"] == "enabled"
    return stats
