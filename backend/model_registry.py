"""AgriVision AI — Model Version Registry

Tracks which model is active, its metadata, and logs every prediction
so the team can review accuracy, confidence trends, and version history.

Files created at runtime (gitignored, stays on the server):
  data/model_registry.json   — model version metadata
  data/prediction_log.jsonl  — one JSON line per prediction (audit trail)
"""

import json
import hashlib
import logging
import math
import os
import threading
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("agrivision.registry")

_BUNDLED_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR = Path(os.getenv("AGRIVISION_RUNTIME_DIR", str(_BUNDLED_DATA_DIR))).resolve()
REGISTRY_FILE = DATA_DIR / "model_registry.json"
PRED_LOG_FILE = DATA_DIR / "prediction_log.jsonl"

_lock = threading.Lock()

# ── current registered models ───────────────────────────────────────────────
# Add a new entry here when you upgrade the model.
# "active": true  → the model currently served by the app.
# Only one entry should have "active": true at a time.

MODELS = [
    {
        "version": "v1.0",
        "name": "wambugu71/crop_leaf_diseases_vit",
        "architecture": "Vision Transformer (ViT-base-patch16-224)",
        "framework": "HuggingFace Transformers + PyTorch",
        "task": "Crop Leaf Disease Classification",
        "crops": ["Wheat", "Corn", "Potato", "Rice"],
        "classes": 9,
        "source": "https://huggingface.co/wambugu71/crop_leaf_diseases_vit",
        "registered_at": "2026-11-16T00:00:00Z",
        "registered_by": "AI4India Innovators",
        "changelog": "Initial production model — 9 disease classes across 4 crops.",
        "active": True,
        # Legacy compatibility only. The 9/13/5 mapping disagreement is not
        # resolved by guessing, and this entry is never routable via the strict registry.
        "approval_status": "candidate",
        "class_mapping_status": "unverified",
        "class_count_conflict": {"registry": 9, "params_yaml": 13, "demo": 5},
    }
]


def _load_registry() -> dict:
    """Load registry without replacing malformed existing metadata."""
    source = REGISTRY_FILE
    if not source.exists() and source.resolve() != (_BUNDLED_DATA_DIR / "model_registry.json").resolve():
        # Container deployments persist mutable registry state separately while
        # reading the reviewed initial registry bundled with the application.
        bundled = _BUNDLED_DATA_DIR / "model_registry.json"
        if bundled.is_file():
            source = bundled
    if source.exists():
        try:
            registry = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RegistryValidationError(f"Existing model registry cannot be read safely: {exc}") from exc
        if not isinstance(registry, dict):
            raise RegistryValidationError("Existing model registry must contain a JSON object.")
        if "models" in registry and not isinstance(registry["models"], list):
            raise RegistryValidationError("Existing legacy models entry must be a list.")
        if any(not isinstance(item, dict) for item in registry.get("models", [])):
            raise RegistryValidationError("Existing legacy model records must be JSON objects.")
        if "contract_models" in registry and not isinstance(registry["contract_models"], list):
            raise RegistryValidationError("Existing contract_models entry must be a list.")
        if any(not isinstance(item, dict) for item in registry.get("contract_models", [])):
            raise RegistryValidationError("Existing contract model records must be JSON objects.")
        return registry
    registry = {"models": MODELS, "updated_at": _now()}
    _save_registry(registry)
    return registry


def _save_registry(registry: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    temporary = REGISTRY_FILE.with_suffix(REGISTRY_FILE.suffix + ".tmp")
    temporary.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(REGISTRY_FILE)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ── public API ───────────────────────────────────────────────────────────────

def get_active_model() -> dict:
    """Return the metadata dict for the currently active model."""
    registry = _load_registry()
    for m in registry.get("models", []):
        if m.get("active"):
            return m
    return MODELS[0]  # fallback


def list_models() -> list:
    """Return all registered model versions."""
    return _load_registry().get("models", MODELS)


def register_model(
    version: str,
    name: str,
    architecture: str,
    changelog: str,
    registered_by: str = "system",
    set_active: bool = False,
) -> dict:
    """
    Register a new model version.

    Args:
        version:       e.g. "v1.1"
        name:          HuggingFace repo or local path
        architecture:  model architecture description
        changelog:     what changed vs the previous version
        registered_by: who registered it
        set_active:    if True, marks this as the active model (deactivates others)

    Returns the new model entry dict.
    """
    if set_active:
        raise RegistryValidationError(
            "Legacy model registration cannot activate a model; register it inactive and use the evidence-backed contract lifecycle."
        )
    if not isinstance(version, str) or not version.strip() or not isinstance(name, str) or not name.strip():
        raise RegistryValidationError("Legacy model version and name must be non-empty strings.")
    with _lock:
        registry = _load_registry()
        if any(item.get("version") == version for item in registry.get("models", [])):
            raise RegistryValidationError("Duplicate legacy model version.")
        new_entry = {
            "version": version,
            "name": name,
            "architecture": architecture,
            "framework": "HuggingFace Transformers + PyTorch",
            "task": "Crop Leaf Disease Classification",
            "crops": ["Wheat", "Corn", "Potato", "Rice"],
            "classes": 9,
            "source": f"https://huggingface.co/{name}" if "/" in name else name,
            "registered_at": _now(),
            "registered_by": registered_by,
            "changelog": changelog,
            "active": False,
        }
        if set_active:
            for m in registry["models"]:
                m["active"] = False
        registry["models"].append(new_entry)
        registry["updated_at"] = _now()
        _save_registry(registry)
        log.info("Registered legacy model %s (inactive)", version)
        return new_entry


def log_prediction(
    label: str,
    disease: str,
    crop: str,
    confidence: float,
    severity: str,
    inference_ms: int,
    mode: str,
    top_predictions: list,
) -> None:
    """
    Append one prediction to the audit log (prediction_log.jsonl).
    One JSON object per line — easy to load with pandas or grep.
    """
    model = get_active_model()
    entry = {
        "ts": _now(),
        "model_version": model.get("version", "unknown"),
        "model_name": model.get("name", "unknown"),
        "mode": mode,                    # "demo" or "vit"
        "label": label,
        "disease": disease,
        "crop": crop,
        "confidence": round(confidence, 2),
        "severity": severity,
        "inference_ms": inference_ms,
        "top_predictions": [
            {"label": p["label"], "confidence": p["confidence"]}
            for p in (top_predictions or [])
        ],
    }
    with _lock:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(PRED_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def prediction_stats() -> dict:
    """
    Return aggregate stats from the prediction log.
    Used by the /model/stats endpoint.
    """
    if not PRED_LOG_FILE.exists():
        return {"total_predictions": 0, "diseases": {}, "crops": {}, "avg_confidence": None}

    entries = []
    try:
        with open(PRED_LOG_FILE, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
    except Exception:
        return {"total_predictions": 0, "error": "could not read prediction log"}

    if not entries:
        return {"total_predictions": 0, "diseases": {}, "crops": {}, "avg_confidence": None}

    diseases: dict = {}
    crops: dict = {}
    conf_sum = 0.0

    for e in entries:
        d = e.get("disease", "Unknown")
        c = e.get("crop", "Unknown")
        diseases[d] = diseases.get(d, 0) + 1
        crops[c] = crops.get(c, 0) + 1
        conf_sum += e.get("confidence", 0)

    # top-5 diseases by frequency
    top_diseases = sorted(diseases.items(), key=lambda x: x[1], reverse=True)[:5]

    return {
        "total_predictions": len(entries),
        "avg_confidence": round(conf_sum / len(entries), 1),
        "top_diseases": [{"disease": k, "count": v} for k, v in top_diseases],
        "crops": crops,
        "first_prediction": entries[0]["ts"],
        "latest_prediction": entries[-1]["ts"],
    }


# Strict, versioned contracts live beside the legacy registry records. The old
# ``models`` list and its active flag remain available to existing API callers,
# but are never accepted as evidence of approval or routability.
REGISTRY_SCHEMA_VERSION = "1.1.0"
LIFECYCLE_STATES = {"candidate", "validated", "approved", "active", "rejected", "deprecated"}
TASK_TYPES = {"plant_identification", "disease_classification", "unified_disease_classification"}
MODEL_TYPES = {"pytorch_state_dict", "transformers_image_classifier"}


class RegistryValidationError(ValueError):
    """Raised when a strict model registry record is invalid or unsafe."""


def class_mapping_digest(class_ids: list[str]) -> str:
    """Return a stable SHA-256 digest for an ordered class mapping."""
    payload = json.dumps(class_ids, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _known_disease_label_ids(plant_id: str | None) -> set[str]:
    # Taxonomy membership is independent of farmer-facing guidance and does not
    # assert that labels have training data.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from disease_taxonomy import list_labels

    return {item["label_id"] for item in list_labels(plant_id)}


def validate_model_record(record: dict) -> dict:
    """Validate a strict versioned model record against current plant/label data."""
    from plant_taxonomy import get_plant, load_catalog

    required = {
        "model_id", "task_type", "plant_id", "model_version", "taxonomy_version",
        "plant_classes", "disease_classes", "dataset_version", "metrics", "model_type", "architecture",
        "checkpoint_location", "checkpoint_sha256", "mlflow_run_id",
        "approval_status", "class_mapping_digest",
    }
    missing = required - record.keys() if isinstance(record, dict) else required
    if missing:
        raise RegistryValidationError(f"Missing registry fields: {sorted(missing)}")
    if not isinstance(record["task_type"], str) or record["task_type"] not in TASK_TYPES:
        raise RegistryValidationError(f"Unknown model task_type: {record['task_type']!r}.")
    if not isinstance(record["approval_status"], str) or record["approval_status"] not in LIFECYCLE_STATES:
        raise RegistryValidationError(f"Invalid approval_status: {record['approval_status']!r}.")
    if not all(isinstance(record[key], str) and record[key].strip() for key in ("model_id", "model_version")):
        raise RegistryValidationError("model_id and model_version must be non-empty strings.")
    if not isinstance(record["metrics"], dict):
        raise RegistryValidationError("metrics must be an object.")
    if not isinstance(record["model_type"], str) or record["model_type"] not in MODEL_TYPES:
        raise RegistryValidationError(f"Unknown model_type: {record['model_type']!r}.")
    if not isinstance(record["architecture"], str) or not record["architecture"].strip():
        raise RegistryValidationError("architecture must be a non-empty string.")
    if record["task_type"] == "plant_identification" and record["model_type"] != "pytorch_state_dict":
        raise RegistryValidationError("Plant identification CNN records must use model_type='pytorch_state_dict'.")
    if record["task_type"] in {"disease_classification", "unified_disease_classification"} and record["model_type"] != "transformers_image_classifier":
        raise RegistryValidationError("Disease classifier records must use model_type='transformers_image_classifier'.")

    plant_classes = record["plant_classes"]
    disease_classes = record["disease_classes"]
    if record["task_type"] == "plant_identification":
        classes = plant_classes
        if record["plant_id"] is not None or disease_classes:
            raise RegistryValidationError("Plant identifier records require plant_classes and no plant_id/disease_classes.")
        catalog = load_catalog()
        if record["taxonomy_version"] != catalog["taxonomy_version"]:
            raise RegistryValidationError("Plant identifier taxonomy_version does not match the canonical catalogue.")
        canonical_ids = {item["plant_id"] for item in catalog["plants"]}
        if (not isinstance(classes, list) or not classes or
                any(not isinstance(item, str) or not item for item in classes) or
                len(classes) != len(set(classes)) or not set(classes) <= canonical_ids):
            raise RegistryValidationError("plant_classes must be unique canonical plant IDs.")
    elif record["task_type"] == "disease_classification":
        classes = disease_classes
        catalog = load_catalog()
        if not isinstance(record["plant_id"], str) or get_plant(record["plant_id"]) is None:
            raise RegistryValidationError(f"Invalid plant ID: {record['plant_id']!r}.")
        if plant_classes:
            raise RegistryValidationError("Disease classifier records use disease_classes, not plant_classes.")
        if (not isinstance(classes, list) or not classes or
                any(not isinstance(item, str) or not item for item in classes) or
                len(classes) != len(set(classes))):
            raise RegistryValidationError("disease_classes must be a non-empty list of unique label IDs.")
        unknown = set(classes) - _known_disease_label_ids(record["plant_id"])
        if unknown:
            raise RegistryValidationError(f"Unknown or wrong-plant disease labels: {sorted(unknown)}")
        if record["taxonomy_version"] != catalog["taxonomy_version"]:
            raise RegistryValidationError("Disease classifier taxonomy_version does not match the canonical catalogue.")
    else:
        classes = disease_classes
        catalog = load_catalog()
        if record["plant_id"] is not None or plant_classes:
            raise RegistryValidationError("Unified disease records require plant_id=null and no plant_classes.")
        if (not isinstance(classes, list) or len(classes) < 2 or
                any(not isinstance(item, str) or not item for item in classes) or
                len(classes) != len(set(classes))):
            raise RegistryValidationError("Unified disease_classes must contain at least two unique label IDs.")
        known = _known_disease_label_ids(None)
        if not set(classes) <= known:
            raise RegistryValidationError("Unified disease_classes contains unknown taxonomy IDs.")
        if record["taxonomy_version"] != catalog["taxonomy_version"]:
            raise RegistryValidationError("Unified disease taxonomy_version does not match the canonical catalogue.")
    if not isinstance(record["dataset_version"], str) or not record["dataset_version"].strip():
        raise RegistryValidationError("dataset_version must be recorded.")
    if record["class_mapping_digest"] != class_mapping_digest(classes):
        raise RegistryValidationError("class_mapping_digest does not match the ordered class mapping.")
    for key in ("checkpoint_location", "checkpoint_sha256"):
        if not isinstance(record[key], str) or not record[key].strip():
            raise RegistryValidationError(f"{key} must be recorded.")
    if len(record["checkpoint_sha256"]) != 64 or any(
        char not in "0123456789abcdefABCDEF" for char in record["checkpoint_sha256"]
    ):
        raise RegistryValidationError("checkpoint_sha256 must be a 64-character hexadecimal SHA-256 digest.")
    if len(record["class_mapping_digest"]) != 64 or any(
        char not in "0123456789abcdefABCDEF" for char in record["class_mapping_digest"]
    ):
        raise RegistryValidationError("class_mapping_digest must be a 64-character hexadecimal SHA-256 digest.")
    if record["mlflow_run_id"] is not None and (
        not isinstance(record["mlflow_run_id"], str) or len(record["mlflow_run_id"]) != 32 or
        any(char not in "0123456789abcdefABCDEF" for char in record["mlflow_run_id"])
    ):
        raise RegistryValidationError("mlflow_run_id must be null or a 32-character run ID.")
    return deepcopy(record)


def _contract_records(registry: dict) -> list[dict]:
    records = registry.get("contract_models", [])
    if not isinstance(records, list):
        raise RegistryValidationError("contract_models must be a list.")
    if any(not isinstance(record, dict) for record in records):
        raise RegistryValidationError("contract_models entries must be JSON objects.")
    return records


def list_contract_models() -> list[dict]:
    """Return strict registry entries, separate from legacy active records."""
    return deepcopy(_contract_records(_load_registry()))


def register_contract_model(record: dict) -> dict:
    """Register a new immutable model/version as a candidate record."""
    normalized = validate_model_record(record)
    if normalized["approval_status"] != "candidate":
        raise RegistryValidationError("New model versions must begin in candidate state.")
    with _lock:
        registry = _load_registry()
        records = _contract_records(registry)
        if any(item.get("model_id") == normalized["model_id"] and
               item.get("model_version") == normalized["model_version"] for item in records):
            raise RegistryValidationError("Duplicate model_id/model_version; versions are immutable.")
        normalized["lifecycle_history"] = [{"status": "candidate", "at": _now(),
                                             "actor": normalized.get("registered_by", "unknown")}]
        records.append(normalized)
        registry["registry_schema_version"] = REGISTRY_SCHEMA_VERSION
        registry["contract_models"] = records
        registry["updated_at"] = _now()
        _save_registry(registry)
    return deepcopy(normalized)


_ALLOWED_TRANSITIONS = {
    "candidate": {"validated", "rejected"},
    "validated": {"approved", "rejected"},
    "approved": {"active", "deprecated"},
    "active": {"deprecated"},
    "rejected": set(),
    "deprecated": set(),
}


def transition_model(model_id: str, model_version: str, status: str, *,
                     genuine_evaluation: dict | None = None,
                     authorized_by: str | None = None) -> dict:
    """Advance lifecycle state with an identified actor and artifact-backed evidence."""
    if not isinstance(authorized_by, str) or not authorized_by.strip():
        raise RegistryValidationError("An authenticated, explicit authorized_by actor is required for lifecycle transitions.")
    with _lock:
        registry = _load_registry()
        records = _contract_records(registry)
        record = next((item for item in records if item.get("model_id") == model_id and
                       item.get("model_version") == model_version), None)
        if record is None:
            raise RegistryValidationError("Model version was not found.")
        current = record.get("approval_status")
        if status not in _ALLOWED_TRANSITIONS.get(current, set()):
            raise RegistryValidationError(f"Invalid approval transition: {current!r} -> {status!r}.")
        if status == "validated":
            evidence = genuine_evaluation if genuine_evaluation is not None else record.get("metrics")
            _verify_evaluation(evidence, record)
            _verify_model_artifact(record)
            record["metrics"] = deepcopy(evidence)
        if status in {"approved", "active"}:
            _verify_evaluation(record.get("metrics"), record)
            _verify_model_artifact(record)
        if status == "active":
            conflict = next((item for item in records if item is not record and
                             item.get("task_type") == record.get("task_type") and
                             item.get("plant_id") == record.get("plant_id") and
                             item.get("approval_status") == "active"), None)
            if conflict:
                raise RegistryValidationError("Another model version is already active for this task and plant.")
        record["approval_status"] = status
        record.setdefault("lifecycle_history", []).append(
            {"status": status, "at": _now(), "actor": authorized_by.strip()}
        )
        registry["updated_at"] = _now()
        _save_registry(registry)
        return deepcopy(record)


def _verify_evaluation(metrics: dict | None, record: dict | None = None) -> None:
    required_metrics = {"accuracy", "macro_precision", "macro_recall", "macro_f1"}
    if not isinstance(metrics, dict) or metrics.get("result_type") != "genuine_model_evaluation" or \
            metrics.get("data_origin") not in {"provided_labeled_dataset", "real_dataset"} or \
            metrics.get("synthetic_data") is not False or \
            isinstance(metrics.get("number_of_evaluated_images"), bool) or \
            not isinstance(metrics.get("number_of_evaluated_images"), int) or \
            metrics["number_of_evaluated_images"] <= 0 or not required_metrics <= metrics.keys():
        raise RegistryValidationError("Genuine evaluation evidence is required for this lifecycle transition.")
    if any(isinstance(metrics[key], bool) or not isinstance(metrics[key], (int, float)) or
           not math.isfinite(metrics[key]) or not 0 <= metrics[key] <= 1 for key in required_metrics):
        raise RegistryValidationError("Evaluation metric values must be probabilities between 0 and 1.")
    if record is not None:
        report_ref = metrics.get("evaluation_report")
        if not isinstance(report_ref, str) or not report_ref.strip():
            raise RegistryValidationError("Evaluation report reference is required as promotion evidence.")
        report_path = Path(report_ref)
        if not report_path.is_absolute():
            report_path = Path(__file__).resolve().parent.parent / report_path
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RegistryValidationError("Recorded evaluation report is unavailable or invalid.") from exc
        if not isinstance(report, dict):
            raise RegistryValidationError("Evaluation report must contain a JSON object.")
        expected = {
            "accuracy": "accuracy", "macro_precision": "macro_precision",
            "macro_recall": "macro_recall", "macro_f1": "macro_f1",
        }
        if (report.get("report_type") != "genuine_model_evaluation" or
                report.get("data_origin") != "real_dataset" or
                report.get("taxonomy_version") != record["taxonomy_version"] or
                report.get("model_version") != record["model_version"] or
                report.get("checkpoint") != Path(record["checkpoint_location"]).name and
                report.get("checkpoint") != _project_relative(record["checkpoint_location"])):
            raise RegistryValidationError("Evaluation report identity does not match this registered model.")
        if report.get("evaluated_images") != metrics["number_of_evaluated_images"]:
            raise RegistryValidationError("Evaluation report image count does not match the recorded metrics.")
        for metric, report_key in expected.items():
            if not isinstance(report.get(report_key), (int, float)) or report[report_key] != metrics[metric]:
                raise RegistryValidationError(f"Evaluation report {metric} does not match recorded metrics.")


def _resolve_checkpoint_path(location: str) -> Path:
    """Resolve relative checkpoint references from the repository root."""
    path = Path(location)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent.parent / path
    return path.resolve()


def _verify_checkpoint(record: dict) -> None:
    path = _resolve_checkpoint_path(record["checkpoint_location"])
    if not path.is_file():
        raise RegistryValidationError(f"Checkpoint does not exist locally: {path}.")
    digest = hashlib.sha256()
    with path.open("rb") as checkpoint:
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest().lower() != record["checkpoint_sha256"].lower():
        raise RegistryValidationError("Checkpoint SHA-256 does not match checkpoint_sha256.")


def _project_relative(path: str) -> str:
    try:
        return _resolve_checkpoint_path(path).relative_to(Path(__file__).resolve().parent.parent).as_posix()
    except ValueError:
        return ""


def _verify_model_artifact(record: dict) -> None:
    """Verify file digest and task-specific model metadata before promotion."""
    _verify_checkpoint(record)
    if record["task_type"] == "plant_identification":
        try:
            import torch
            payload = torch.load(_resolve_checkpoint_path(record["checkpoint_location"]),
                                 map_location="cpu", weights_only=True)
        except Exception as exc:
            raise RegistryValidationError("Plant checkpoint is not a safe readable PyTorch state-dict artifact.") from exc
        if not isinstance(payload, dict):
            raise RegistryValidationError("Plant checkpoint payload must be a state-dict metadata object.")
        mapping = payload.get("class_mapping")
        state_dict = payload.get("state_dict")
        mapping_classes = mapping.get("classes") if isinstance(mapping, dict) else None
        if not isinstance(mapping_classes, list) or any(not isinstance(item, dict) for item in mapping_classes):
            raise RegistryValidationError("Plant checkpoint class mapping metadata is malformed.")
        payload_classes = [item.get("plant_id") for item in sorted(
            mapping_classes, key=lambda item: item.get("class_index", -1)
        )]
        if (not isinstance(state_dict, dict) or not state_dict or
                any(not torch.is_tensor(value) for value in state_dict.values()) or
                payload.get("architecture") != record["architecture"] or
                payload.get("num_classes") != len(record["plant_classes"]) or
                not isinstance(mapping, dict) or
                mapping.get("plant_taxonomy_version") != record["taxonomy_version"] or
                payload_classes != record["plant_classes"]):
            raise RegistryValidationError("Checkpoint model type, task, taxonomy, or class mapping does not match registry metadata.")
    elif record["task_type"] == "unified_disease_classification":
        bundle = record.get("model_bundle_location")
        if not isinstance(bundle, str) or not bundle.strip():
            raise RegistryValidationError("Unified disease model bundle location is required.")
        bundle_path = Path(bundle)
        if not bundle_path.is_absolute():
            bundle_path = Path(__file__).resolve().parent.parent / bundle_path
        try:
            config = json.loads((bundle_path / "config.json").read_text(encoding="utf-8"))
            actual = config.get("id2label")
            if not isinstance(actual, dict):
                raise ValueError("missing id2label")
            ordered = [str(actual[str(i)] if str(i) in actual else actual[i]) for i in range(len(actual))]
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise RegistryValidationError("Unified disease bundle has no readable contiguous class mapping.") from exc
        if ordered != record["disease_classes"]:
            raise RegistryValidationError("Unified disease checkpoint class mapping does not match registry metadata.")


def is_routable(record: dict) -> bool:
    """Return true only for an active record with current verified evidence."""
    try:
        validate_model_record(record)
        if record.get("approval_status") != "active":
            return False
        _verify_lifecycle_history(record)
        _verify_evaluation(record.get("metrics"), record)
        _verify_model_artifact(record)
        return True
    except (RegistryValidationError, OSError, TypeError, ValueError):
        return False


def _verify_lifecycle_history(record: dict) -> None:
    """Reject active metadata that lacks a valid, actor-attributed transition chain."""
    history = record.get("lifecycle_history")
    if not isinstance(history, list) or not history:
        raise RegistryValidationError("Active models require an auditable lifecycle history.")
    statuses: list[str] = []
    previous = None
    for event in history:
        if not isinstance(event, dict) or not isinstance(event.get("actor"), str) or not event["actor"].strip():
            raise RegistryValidationError("Lifecycle history entries require a named actor.")
        status = event.get("status")
        if not isinstance(status, str) or status not in LIFECYCLE_STATES:
            raise RegistryValidationError("Lifecycle history contains an invalid state.")
        try:
            datetime.fromisoformat(str(event.get("at", "")).replace("Z", "+00:00"))
        except ValueError as exc:
            raise RegistryValidationError("Lifecycle history timestamps must be ISO-8601.") from exc
        if previous is None:
            if status != "candidate":
                raise RegistryValidationError("Lifecycle history must begin at candidate.")
        elif status not in _ALLOWED_TRANSITIONS.get(previous, set()):
            raise RegistryValidationError(f"Lifecycle history contains a forbidden transition: {previous!r} -> {status!r}.")
        statuses.append(status)
        previous = status
    if statuses[-1] != record.get("approval_status") or statuses[-1] != "active":
        raise RegistryValidationError("Lifecycle history does not end at the registered active state.")
