"""Fail-closed routing to an active specialist or an explicitly local demo candidate.

This module is separate from the legacy ``/predict`` implementation. It never
consults the old registry ``active`` flag. Candidate inference is opt-in and
limited to one checksum/evidence-verified local demo; it never changes registry
state or presents that result as production-approved.
"""

from __future__ import annotations

import logging
import json
import threading
from pathlib import Path
from typing import Any, Callable

import model_registry
from disease_taxonomy import get_label
from disease_knowledge import lookup as lookup_disease_guidance
from model_contracts import (
    DiseaseClassificationResult,
    PlantIdentificationResult,
    RankedDiseasePrediction,
    RankedPlantPrediction,
    validate_disease_result,
    validate_plant_result,
)
from plant_taxonomy import get_plant, load_catalog

log = logging.getLogger("agrivision.router")
DEFAULT_IDENTIFICATION_THRESHOLD = 0.65
# This is a conservative UI abstention threshold, not a calibrated accuracy
# claim. The validation report does not contain calibration evidence.
DEFAULT_DISEASE_CONFIDENCE_THRESHOLD = 0.65
LOCAL_DEMO_DISEASE_MODEL_ID = "shared.disease.unified.plantvillage9"
LOCAL_DEMO_DISEASE_MODEL_VERSION = "candidate-20261129T233923Z"


class _LocalPlantIdentifier:
    def __init__(self, record: dict):
        self.record = record
        self.model, self.processor = _load_local_model(record)
        self.classes = record["plant_classes"]
        _assert_checkpoint_labels(self.model, self.classes)

    def identify(self, image: Any) -> PlantIdentificationResult:
        ranked = _predict(self.model, self.processor, image, self.classes)
        threshold = DEFAULT_IDENTIFICATION_THRESHOLD
        if not ranked or ranked[0][1] < threshold:
            return PlantIdentificationResult(
                "plant_identification", (), True, self.record["model_version"], self.record["taxonomy_version"]
            )
        result = PlantIdentificationResult(
            "plant_identification",
            tuple(RankedPlantPrediction(plant_id, score) for plant_id, score in ranked),
            False, self.record["model_version"], self.record["taxonomy_version"],
        )
        validate_plant_result(result)
        return result


class _LocalDiseaseClassifier:
    def __init__(self, record: dict):
        self.record = record
        self.model, self.processor = _load_local_model(record)
        self.classes = record["disease_classes"]
        _assert_checkpoint_labels(self.model, self.classes)

    def classify(self, image: Any, *, plant_id: str) -> DiseaseClassificationResult:
        unified = self.record.get("task_type") == "unified_disease_classification"
        if not unified and plant_id != self.record["plant_id"]:
            raise ValueError("Specialist plant_id does not match the requested plant.")
        ranked = (_predict_for_plant(self.model, self.processor, image, self.classes, plant_id)
                  if unified else _predict(self.model, self.processor, image, self.classes))
        result = DiseaseClassificationResult(
            "disease_classification", plant_id,
            tuple(RankedDiseasePrediction(label_id, score) for label_id, score in ranked),
            self.record["model_version"], self.record["dataset_version"],
        )
        validate_disease_result(result)
        return result


def _load_local_model(record: dict) -> tuple[Any, Any]:
    """Load only an already-local checkpoint, never resolving remote model IDs."""
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    location = model_registry._resolve_checkpoint_path(
        record.get("model_bundle_location", record["checkpoint_location"])
    )
    processor = AutoImageProcessor.from_pretrained(location, local_files_only=True)
    model = AutoModelForImageClassification.from_pretrained(location, local_files_only=True).eval()
    return model, processor


def _assert_checkpoint_labels(model: Any, classes: list[str]) -> None:
    id2label = getattr(getattr(model, "config", None), "id2label", None)
    if not isinstance(id2label, dict):
        raise ValueError("Checkpoint has no id2label mapping.")
    try:
        actual = [str(id2label[index]) if index in id2label else str(id2label[str(index)])
                  for index in range(len(id2label))]
    except (KeyError, TypeError) as exc:
        raise ValueError("Checkpoint id2label mapping is not contiguous.") from exc
    if actual != classes:
        raise ValueError("Checkpoint id2label does not match the registry class mapping.")


def _predict(model: Any, processor: Any, image: Any, classes: list[str]) -> list[tuple[str, float]]:
    import torch

    encoded = processor(images=image.convert("RGB"), return_tensors="pt")
    try:
        device = next(model.parameters()).device
        encoded = {key: value.to(device) for key, value in encoded.items()}
    except (AttributeError, StopIteration, TypeError):
        pass
    with torch.inference_mode():
        logits = model(**encoded).logits
    scores = torch.softmax(logits, dim=-1)[0]
    count = min(3, len(classes))
    values, indices = torch.topk(scores, k=count)
    ranked = [(classes[int(index)], float(value)) for value, index in zip(values, indices)]
    return ranked


def _predict_for_plant(model: Any, processor: Any, image: Any, classes: list[str],
                       plant_id: str) -> list[tuple[str, float]]:
    """Condition unified classifier scores on the separately identified plant."""
    import torch

    eligible = [index for index, label_id in enumerate(classes)
                if (get_label(label_id) or {}).get("plant_id") == plant_id]
    if not eligible:
        raise ValueError("Unified disease model has no labels for the selected plant.")
    encoded = processor(images=image.convert("RGB"), return_tensors="pt")
    try:
        device = next(model.parameters()).device
        encoded = {key: value.to(device) for key, value in encoded.items()}
    except (AttributeError, StopIteration, TypeError):
        pass
    with torch.inference_mode():
        logits = model(**encoded).logits
    scores = torch.softmax(logits, dim=-1)[0]
    indices = torch.tensor(eligible, dtype=torch.long, device=scores.device)
    plant_scores = scores.index_select(0, indices)
    plant_scores = plant_scores / plant_scores.sum().clamp_min(torch.finfo(plant_scores.dtype).tiny)
    values, offsets = torch.topk(plant_scores, k=min(3, len(eligible)))
    return [(classes[eligible[int(offset)]], float(value)) for value, offset in zip(values, offsets)]


class ModelRouter:
    """Route strict registry entries; candidate mode is a narrowly scoped local demo."""

    def __init__(self, *, identifier: Any | None = None,
                 classifier_loader: Callable[[dict], Any] | None = None,
                 confidence_threshold: float = DEFAULT_IDENTIFICATION_THRESHOLD,
                 disease_confidence_threshold: float = DEFAULT_DISEASE_CONFIDENCE_THRESHOLD):
        self.identifier = identifier
        self.classifier_loader = classifier_loader or _LocalDiseaseClassifier
        self.confidence_threshold = confidence_threshold
        self.disease_confidence_threshold = disease_confidence_threshold
        self._verified_model_keys: set[str] = set()
        self._classifiers: dict[tuple[str, str, str], Any] = {}
        self._cache_lock = threading.RLock()

    @staticmethod
    def _records() -> list[dict]:
        return model_registry.list_contract_models()

    def _active_identifier(self) -> dict | None:
        for record in self._records():
            if record.get("task_type") == "plant_identification" and self._is_routable(record):
                return record
        return None

    def _verification_key(self, record: dict) -> str:
        payload = {key: value for key, value in record.items() if key != "lifecycle_history"}
        checkpoint = model_registry._resolve_checkpoint_path(record["checkpoint_location"])
        paths = [checkpoint]
        report_ref = record.get("metrics", {}).get("evaluation_report")
        if isinstance(report_ref, str):
            report = Path(report_ref)
            paths.append(report if report.is_absolute() else model_registry.ROOT / report)
        bundle_ref = record.get("model_bundle_location")
        if isinstance(bundle_ref, str):
            bundle = model_registry._resolve_checkpoint_path(bundle_ref)
            paths.extend((bundle / "config.json", bundle / "preprocessor_config.json"))
        payload["_artifact_stats"] = []
        for path in paths:
            try:
                stat = path.stat()
                payload["_artifact_stats"].append([str(path.resolve()), stat.st_size, stat.st_mtime_ns])
            except OSError:
                payload["_artifact_stats"].append([str(path.resolve()), None, None])
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)

    def _is_routable(self, record: dict) -> bool:
        if record.get("approval_status") != "active":
            return False
        key = self._verification_key(record)
        with self._cache_lock:
            if key in self._verified_model_keys:
                return True
        if not model_registry.is_routable(record):
            return False
        with self._cache_lock:
            self._verified_model_keys.add(key)
        return True

    def _load_classifier(self, record: dict) -> Any:
        key = (record["model_id"], record["model_version"], record["checkpoint_sha256"])
        with self._cache_lock:
            classifier = self._classifiers.get(key)
            if classifier is None:
                classifier = self.classifier_loader(record)
                self._classifiers[key] = classifier
            return classifier

    def _specialist(self, plant_id: str, *, local_candidate_demo: bool = False) -> tuple[dict | None, str]:
        exact = [record for record in self._records()
                 if record.get("task_type") == "disease_classification"
                 and record.get("plant_id") == plant_id]
        for record in exact:
            if self._is_routable(record):
                return record, ""
        unified = [record for record in self._records()
                   if record.get("task_type") == "unified_disease_classification"
                   and any((get_label(label_id) or {}).get("plant_id") == plant_id
                           for label_id in record.get("disease_classes", []))]
        for record in unified:
            if self._is_routable(record):
                return record, ""
        if local_candidate_demo:
            demo_candidate = next((record for record in unified
                                   if record.get("model_id") == LOCAL_DEMO_DISEASE_MODEL_ID
                                   and record.get("model_version") == LOCAL_DEMO_DISEASE_MODEL_VERSION
                                   and record.get("approval_status") == "candidate"), None)
            if demo_candidate is not None:
                try:
                    model_registry.validate_model_record(demo_candidate)
                    model_registry._verify_evaluation(demo_candidate.get("metrics"), demo_candidate)
                    model_registry._verify_model_artifact(demo_candidate)
                    return demo_candidate, "local_demo_candidate"
                except (model_registry.RegistryValidationError, OSError, TypeError, ValueError):
                    return None, "active_model_integrity_failure"
        if any(record.get("approval_status") == "active" for record in exact + unified):
            return None, "active_model_integrity_failure"
        if any(record.get("approval_status") in {"candidate", "validated", "approved"}
               for record in exact + unified):
            return None, "model_not_active"
        # A model for a different plant is deliberately never considered here.
        return None, "no_approved_specialist_model"

    def route(self, image: Any, plant_id: str | None = None, *,
              plant_result: PlantIdentificationResult | None = None,
              local_candidate_demo: bool = False) -> dict[str, Any]:
        """Return a structured route outcome; failures contain no fabricated disease label."""
        selected = plant_id
        plant = get_plant(selected) if isinstance(selected, str) else None
        if selected is not None and plant is None:
            return self._result(None, None, "unknown_plant", "Selected plant_id is not in the canonical catalogue.")

        identifier_record = self._active_identifier()
        identifier = self.identifier
        identified_model_version: str | None = None
        if identifier_record and identifier is None and plant_result is None:
            try:
                identifier = _LocalPlantIdentifier(identifier_record)
            except Exception as exc:
                log.warning("Approved plant identifier could not be loaded: %s", exc)
                if selected is None:
                    return self._result(None, None, "unknown_plant", "Approved plant identifier is unavailable.")

        identified_id: str | None = None
        plant_confidence: float | None = None
        plant_predictions: list[dict[str, Any]] = []
        if plant_result is not None or identifier is not None:
            try:
                identified = plant_result
                if identified is None:
                    identified = (identifier.identify_contract(image)
                                  if hasattr(identifier, "identify_contract")
                                  else identifier.identify(image))
                validate_plant_result(identified)
                identified_model_version = identified.model_version
                plant_predictions = [
                    {"plant_id": item.plant_id,
                     "plant_name": (get_plant(item.plant_id) or {}).get("display_name"),
                     "probability": item.confidence}
                    for item in identified.predictions
                ]
                if identified.predictions:
                    plant_confidence = identified.predictions[0].confidence
                if identifier_record is None:
                    identifier_record = next((record for record in self._records()
                                               if record.get("task_type") == "plant_identification" and
                                               record.get("model_version") == identified.model_version), None)
                if identified.taxonomy_version != load_catalog()["taxonomy_version"]:
                    return self._result(selected, plant, "taxonomy_mismatch", "Plant identifier taxonomy version is stale.")
                if identifier_record is not None:
                    if (identified.model_version != identifier_record["model_version"] or
                            identified.taxonomy_version != identifier_record["taxonomy_version"] or
                            any(item.plant_id not in identifier_record["plant_classes"]
                                for item in identified.predictions)):
                        return self._result(selected, plant, "invalid_model_result",
                                            "Plant identifier output does not match its approved registry mapping.",
                                            identifier_record)
                if identified.rejected or not identified.predictions:
                    return self._result(
                        None, None, "low_identification_confidence",
                        "Plant identity is uncertain; no disease model was run.",
                        plant_candidate_id=selected,
                        plant_confidence=plant_confidence,
                        plant_model_id=(identifier_record or {}).get("model_id"),
                        plant_model_version=identified.model_version,
                        plant_model_status=(identifier_record or {}).get("approval_status"),
                        plant_predictions=plant_predictions,
                    )
                else:
                    top = identified.predictions[0]
                    if top.confidence < self.confidence_threshold:
                        return self._result(
                            None, None, "low_identification_confidence",
                            "Plant identity is below the confidence threshold; no disease model was run.",
                            plant_candidate_id=top.plant_id, plant_confidence=top.confidence,
                            plant_model_id=(identifier_record or {}).get("model_id"),
                            plant_model_version=identified.model_version,
                            plant_model_status=(identifier_record or {}).get("approval_status"),
                            plant_predictions=plant_predictions,
                        )
                    identified_id = top.plant_id
            except Exception as exc:
                log.warning("Plant identification failed safely: %s", exc)
                if selected is None:
                    return self._result(None, None, "unknown_plant", "Plant identifier failed; no plant was selected.")

        if selected is not None:
            if identified_id is not None and identified_id != selected:
                return self._result(selected, plant, "plant_conflict",
                                    f"Selected plant {selected} conflicts with identified plant {identified_id}.",
                                    plant_confidence=plant_confidence,
                                    plant_model_id=(identifier_record or {}).get("model_id"),
                                    plant_model_version=identified_model_version,
                                    plant_model_status=(identifier_record or {}).get("approval_status"),
                                    plant_predictions=plant_predictions)
            resolved_id = selected
        else:
            resolved_id = identified_id
            plant = get_plant(resolved_id) if resolved_id else None
            if not resolved_id:
                return self._result(None, None, "unknown_plant", "No plant could be identified.")

        plant = get_plant(resolved_id)
        specialist, failure_reason = self._specialist(resolved_id, local_candidate_demo=local_candidate_demo)
        demo_candidate = failure_reason == "local_demo_candidate"
        if specialist is None:
            support_status = plant["support_status"] if plant else None
            candidate = next((record for record in self._records()
                              if record.get("task_type") == "unified_disease_classification" and
                              record.get("approval_status") in {"candidate", "validated", "approved"} and
                              any((get_label(label_id) or {}).get("plant_id") == resolved_id
                                  for label_id in record.get("disease_classes", []))), None)
            if failure_reason == "model_not_active":
                decision, reason = "unsupported", "The specialist is not active; it has not completed approval and activation."
            elif failure_reason == "active_model_integrity_failure":
                decision, reason = "model_unavailable", "Registered specialist failed checkpoint, checksum, taxonomy, or class-mapping validation."
            else:
                decision, reason = "unsupported", "No approved specialist model exists for this plant."
            return self._result(resolved_id, plant, decision, reason,
                                model=candidate,
                                support_status=support_status,
                                disease_model_status=("candidate_not_active" if failure_reason == "model_not_active"
                                                      else "unsupported"),
                                plant_model_id=(identifier_record or {}).get("model_id"),
                                plant_model_version=identified_model_version,
                                plant_model_status=(identifier_record or {}).get("approval_status"),
                                plant_confidence=plant_confidence,
                                plant_predictions=plant_predictions)

        try:
            classifier = self._load_classifier(specialist)
            prediction = classifier.classify(image, plant_id=resolved_id)
            validate_disease_result(prediction)
            if prediction.plant_id != resolved_id:
                return self._result(resolved_id, plant, "invalid_model_result", "Specialist returned a different plant ID.", specialist)
            if prediction.model_version != specialist["model_version"] or prediction.dataset_version != specialist["dataset_version"]:
                return self._result(resolved_id, plant, "invalid_model_result", "Specialist result version metadata does not match registry.", specialist)
            if not prediction.predictions:
                return self._result(resolved_id, plant, "no_prediction", "Specialist returned no class prediction.", specialist,
                                    plant_model_version=identified_model_version)
            top = prediction.predictions[0]
            if top.label_id not in specialist["disease_classes"]:
                return self._result(resolved_id, plant, "invalid_model_result",
                                    "Specialist returned a label outside its registered class mapping.", specialist)
            taxonomy_label = get_label(top.label_id)
            if taxonomy_label is None or taxonomy_label["plant_id"] != resolved_id:
                return self._result(resolved_id, plant, "invalid_model_result", "Specialist returned a label outside this plant's disease taxonomy.", specialist)
            # Unified-candidate guidance is keyed by the immutable disease
            # taxonomy ID and is displayed only when source references exist.
            guidance_entry = lookup_disease_guidance(top.label_id)
            if top.confidence < self.disease_confidence_threshold:
                return self._result(
                    resolved_id, plant, "low_disease_confidence",
                    "Disease classifier confidence is below the routing threshold; no diagnosis was returned.",
                    specialist, confidence=top.confidence, plant_model_version=identified_model_version,
                    disease_model_status="local_demo_candidate" if demo_candidate else "active",
                    plant_model_id=(identifier_record or {}).get("model_id"),
                    plant_model_status=(identifier_record or {}).get("approval_status"),
                    plant_confidence=plant_confidence, plant_predictions=plant_predictions,
                )
            result = self._result(resolved_id, plant, "routed",
                                  "Local demo used a checksum-verified candidate; this is not production approval."
                                  if demo_candidate else "Approved specialist model evaluated the image.", specialist,
                                  label_id=top.label_id, confidence=top.confidence,
                                  plant_model_version=identified_model_version,
                                  disease_model_status="local_demo_candidate" if demo_candidate else "active",
                                  plant_model_id=(identifier_record or {}).get("model_id"),
                                  plant_model_status=(identifier_record or {}).get("approval_status"),
                                  plant_confidence=plant_confidence,
                                  plant_predictions=plant_predictions)
            result["label_name"] = taxonomy_label["display_name"]
            # Keep the response shape while only exposing source-backed
            # disease knowledge in this inference workflow.
            result["knowledge_available"] = guidance_entry is not None
            result["knowledge"] = dict(guidance_entry) if guidance_entry is not None else None
            result["guidance"] = {
                "available": guidance_entry is not None,
                "source": "curated_source_backed_disease_knowledge" if guidance_entry else None,
                "source_citation_recorded": bool(guidance_entry and guidance_entry.get("sources")),
                "symptoms": guidance_entry.get("symptoms") if guidance_entry else None,
                "causes": guidance_entry.get("causes") if guidance_entry else None,
                "prevention": guidance_entry.get("prevention") if guidance_entry else None,
                "treatment": guidance_entry.get("treatment") if guidance_entry else None,
                "sources": guidance_entry.get("sources", []) if guidance_entry else [],
            }
            return result
        except Exception as exc:
            log.warning("Specialist routing failed safely for %s: %s", resolved_id, exc)
            return self._result(resolved_id, plant, "model_unavailable",
                                "Approved specialist could not be verified or loaded; no diagnosis was produced.", specialist,
                                plant_model_version=identified_model_version,
                                disease_model_status="model_unavailable",
                                plant_model_id=(identifier_record or {}).get("model_id"),
                                plant_model_status=(identifier_record or {}).get("approval_status"),
                                plant_confidence=plant_confidence,
                                plant_predictions=plant_predictions)

    @staticmethod
    def _result(plant_id: str | None, plant: dict | None, decision: str, reason: str,
                model: dict | None = None, *, support_status: str | None = None,
                label_id: str | None = None, confidence: float | None = None,
                plant_model_version: str | None = None,
                disease_model_status: str | None = None,
                plant_candidate_id: str | None = None,
                plant_model_id: str | None = None,
                plant_model_status: str | None = None,
                plant_confidence: float | None = None,
                plant_predictions: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        taxonomy_label = get_label(label_id) if label_id else None
        result_type = taxonomy_label["label_type"] if taxonomy_label else (
            "uncertain" if decision in {"low_identification_confidence", "low_disease_confidence"} else None
        )
        return {
            "plant_id": plant_id,
            "plant_name": plant.get("display_name") if plant else None,
            "support_status": support_status or (plant.get("support_status") if plant else None),
            "routing_decision": decision,
            "disease_model_status": disease_model_status or ("active" if model else "unavailable"),
            "disease_coverage_supported": bool(model and model.get("disease_classes")),
            "disease_detection_available": bool(model and disease_model_status in {"active", "local_demo_candidate"}),
            "model_id": model.get("model_id") if model else None,
            "model_version": model.get("model_version") if model else None,
            "disease_model_approval_status": model.get("approval_status") if model else None,
            "inference_mode": "local_candidate_demo" if disease_model_status == "local_demo_candidate" else "production",
            "label_id": label_id,
            "label_name": taxonomy_label.get("display_name") if taxonomy_label else None,
            "result_type": result_type,
            "health_status": ("healthy" if result_type == "healthy" else
                              "diseased" if result_type == "disease" else None),
            "confidence": confidence,
            "disease_confidence": confidence,
            "plant_candidate_id": plant_candidate_id,
            "plant_model_id": plant_model_id,
            "plant_model_status": plant_model_status,
            "plant_model_version": plant_model_version,
            "plant_confidence": plant_confidence,
            "plant_predictions": plant_predictions or [],
            "reason": reason,
        }


router = ModelRouter()
