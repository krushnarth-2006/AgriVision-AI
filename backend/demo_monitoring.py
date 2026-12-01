"""Separate, privacy-safe monitoring for explicit local candidate demonstrations."""
from __future__ import annotations

import json
import os
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = Path(os.getenv("AGRIVISION_RUNTIME_DIR", str(ROOT / "data"))).resolve()
LOG_FILE = RUNTIME_DIR / "local_demo_predictions.jsonl"
_LOCK = threading.Lock()
_FAILURE_CATEGORIES = {
    400: "invalid_request", 413: "request_too_large", 415: "unsupported_media_type",
    422: "unprocessable_image", 500: "server_error", 503: "model_unavailable",
}


def enabled() -> bool:
    return (os.getenv("AGRIVISION_DEMO", "0").strip() == "1" and
            os.getenv("AGRIVISION_LOCAL_DISEASE_DEMO", "0").strip() == "1")


def _append(record: dict[str, Any]) -> None:
    if not enabled():
        return
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, LOG_FILE.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    except OSError:
        # Monitoring failures must not fail the user's inference request.
        return


def record_prediction(result: dict[str, Any], inference_ms: float) -> None:
    """Record model IDs only; never store image bytes, filenames, or user data."""
    if result.get("inference_mode") != "local_candidate_demo":
        return
    plant_confidence = result.get("plant_confidence")
    disease_confidence = result.get("disease_confidence")
    _append({
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "source": "local_demo",
        "synthetic": False,
        "task_type": "plant_and_disease_classification",
        "outcome": result.get("routing_decision", "unknown"),
        "plant_id": result.get("plant_id") or result.get("plant_candidate_id"),
        "label_id": result.get("label_id"),
        "health_status": result.get("health_status"),
        "plant_confidence": plant_confidence if isinstance(plant_confidence, (int, float)) else None,
        "disease_confidence": disease_confidence if isinstance(disease_confidence, (int, float)) else None,
        "plant_model_id": result.get("plant_model_id"),
        "plant_model_version": result.get("plant_model_version"),
        "disease_model_id": result.get("model_id"),
        "disease_model_version": result.get("model_version"),
        "disease_model_status": result.get("disease_model_approval_status"),
        "inference_ms": max(0.0, float(inference_ms)),
        "genuine_production": False,
    })


def record_failure(status_code: int) -> None:
    _append({
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "source": "local_demo",
        "synthetic": False,
        "task_type": "plant_and_disease_classification",
        "outcome": "failure",
        "failure_code": _FAILURE_CATEGORIES.get(status_code, "request_failed"),
        "genuine_production": False,
    })


def demo_report() -> dict[str, Any]:
    """Aggregate only the local-demo ledger; it is never production monitoring."""
    records: list[dict[str, Any]] = []
    readable = True
    if LOG_FILE.exists():
        try:
            with LOG_FILE.open("r", encoding="utf-8") as stream:
                for line in stream:
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if (isinstance(item, dict) and item.get("source") == "local_demo"
                            and item.get("genuine_production") is False):
                        records.append(item)
        except OSError:
            readable = False
    predictions = [item for item in records if item.get("outcome") != "failure"]
    failures = [item for item in records if item.get("outcome") == "failure"]
    latencies = [float(item["inference_ms"]) for item in predictions
                 if isinstance(item.get("inference_ms"), (int, float)) and
                 not isinstance(item.get("inference_ms"), bool) and
                 float(item["inference_ms"]) >= 0]
    return {
        "status": "enabled" if enabled() else "disabled",
        "source": "local_demo",
        "production_data": False,
        "readable": readable,
        "request_count": len(records),
        "prediction_count": len(predictions),
        "failure_count": len(failures),
        "error_count": len(failures),
        "performance_metrics": {
            "inference_sample_count": len(latencies),
            "mean_inference_ms": sum(latencies) / len(latencies) if latencies else None,
        },
        "plant_counts": dict(Counter(item["plant_id"] for item in predictions if item.get("plant_id"))),
        "label_counts": dict(Counter(item["label_id"] for item in predictions if item.get("label_id"))),
        "health_counts": dict(Counter(item["health_status"] for item in predictions if item.get("health_status"))),
        "model_versions": sorted({
            f"{item.get('disease_model_id')}@{item.get('disease_model_version')}"
            for item in predictions if item.get("disease_model_id") and item.get("disease_model_version")
        }),
        "message": "Local demonstration events are separate from genuine production statistics.",
    }
