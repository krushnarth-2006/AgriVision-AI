"""Local inference service for the trained 14-class plant identifier.

This candidate model predicts plant identity only. It is separate from the
legacy disease predictor and the specialist disease router.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any

from PIL import Image

import model_registry
from model_contracts import (
    PlantIdentificationResult,
    RankedPlantPrediction,
    validate_plant_result,
)
from plant_taxonomy import get_plant, load_catalog

log = logging.getLogger("agrivision.plant_identifier")
ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / "data/datasets/agri_vision_20k/plant_identification/model_artifacts/run_20261130_054401"
CHECKPOINT = RUN_DIR / "best_model.pt"
MODEL_ID = "shared.plant.identifier.plantvillage14"
MODEL_VERSION = "candidate-2"
ARCHITECTURE = "AgriVisionPlantResNet18Small-128-v2"
INPUT_SIZE = (128, 128)
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)
IDENTIFICATION_CONFIDENCE_THRESHOLD = 0.65


class PlantModelUnavailable(RuntimeError):
    """Raised when the registered local candidate cannot safely be loaded."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preprocess_candidate2(image: Image.Image, torch: Any | None = None):
    """Apply the exact non-augmented Candidate-2 validation/inference transform."""
    import numpy as np

    if torch is None:
        import torch
    resized = image.convert("RGB").resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.asarray(_MEAN, dtype=np.float32)[None, None, :]
    std = np.asarray(_STD, dtype=np.float32)[None, None, :]
    array = (array - mean) / std
    return torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0)


def candidate_registry_record() -> dict[str, Any]:
    """Load and cross-check the immutable Candidate-2 registry record."""
    record = next((item for item in model_registry.list_contract_models()
                   if item.get("model_id") == MODEL_ID and
                   item.get("model_version") == MODEL_VERSION), None)
    if record is None:
        raise PlantModelUnavailable("Candidate-2 has no registry record.")
    model_registry.validate_model_record(record)
    if record.get("approval_status") not in {"candidate", "validated", "approved", "active"}:
        raise PlantModelUnavailable("Candidate-2 is not eligible for inference in its current lifecycle state.")
    if model_registry._resolve_checkpoint_path(record["checkpoint_location"]) != CHECKPOINT.resolve():
        raise PlantModelUnavailable("Candidate-2 registry checkpoint path does not match configuration.")
    model_registry._verify_checkpoint(record)
    mapping = json.loads((RUN_DIR / "class_mapping.json").read_text(encoding="utf-8"))
    config = json.loads((RUN_DIR / "training_config.json").read_text(encoding="utf-8"))
    plant_classes = [item["plant_id"] for item in sorted(mapping["classes"], key=lambda item: item["class_index"])]
    payload = __import__("torch").load(CHECKPOINT, map_location="cpu", weights_only=True)
    evaluation = json.loads((RUN_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    if (mapping != payload.get("class_mapping") or record["plant_classes"] != plant_classes or
            config.get("training", {}).get("image_size") != INPUT_SIZE[0] or
            record.get("architecture") != ARCHITECTURE or
            payload.get("architecture") != ARCHITECTURE or
            evaluation.get("model_version") != MODEL_VERSION or
            evaluation.get("checkpoint") != CHECKPOINT.relative_to(ROOT).as_posix()):
        raise PlantModelUnavailable("Candidate-2 checkpoint, mapping, configuration, and evaluation do not agree.")
    return {key: value for key, value in record.items() if key != "lifecycle_history"}


def register_candidate() -> dict[str, Any]:
    """Return the pre-existing immutable candidate; serving never registers models."""
    return candidate_registry_record()


class PlantIdentifierService:
    """Thread-safe, lazy loader and inference wrapper for the local CNN."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model: Any | None = None
        self._torch: Any | None = None
        self._class_ids: list[str] = []
        self._record: dict[str, Any] | None = None
        self._verified_active_signature: str | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                records = model_registry.list_contract_models()
                record = next((item for item in records
                               if item.get("model_id") == MODEL_ID and
                               item.get("model_version") == MODEL_VERSION), None)
                if record is None:
                    raise PlantModelUnavailable("The plant identifier is not registered as a candidate.")
                model_registry.validate_model_record(record)
                if record.get("approval_status") not in {"candidate", "validated", "approved", "active"}:
                    raise PlantModelUnavailable("Candidate-2 is not eligible for inference in its current lifecycle state.")
                if model_registry._resolve_checkpoint_path(record["checkpoint_location"]) != CHECKPOINT.resolve():
                    raise PlantModelUnavailable("Registry checkpoint path does not match the configured local model.")
                model_registry._verify_checkpoint(record)

                record = candidate_registry_record()
                mapping = json.loads((RUN_DIR / "class_mapping.json").read_text(encoding="utf-8"))
                config = json.loads((RUN_DIR / "training_config.json").read_text(encoding="utf-8"))
                import torch
                payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
                class_ids = [item["plant_id"] for item in sorted(mapping["classes"], key=lambda item: item["class_index"])]
                catalog = load_catalog()
                expected_scope = {
                    "plant.apple", "plant.maize", "plant.soybean", "plant.potato", "plant.tomato",
                    "plant.grape", "plant.citrus", "plant.blueberry", "plant.cherry", "plant.peach",
                    "plant.bell_pepper", "plant.raspberry", "plant.squash", "plant.strawberry",
                }
                if set(class_ids) != expected_scope or len(class_ids) != 14:
                    raise PlantModelUnavailable("Checkpoint class mapping is not the approved 14-plant scope.")
                if (mapping != payload.get("class_mapping") or
                        mapping.get("plant_taxonomy_version") != catalog["taxonomy_version"] or
                        record["plant_classes"] != class_ids or
                        record.get("architecture") != ARCHITECTURE or
                        config.get("training", {}).get("architecture") != ARCHITECTURE or
                        config.get("training", {}).get("image_size") != INPUT_SIZE[0] or
                        payload.get("architecture") != ARCHITECTURE or
                        payload.get("num_classes") != len(class_ids)):
                    raise PlantModelUnavailable("Checkpoint, configuration, taxonomy, and class mapping do not agree.")
                for item in mapping["classes"]:
                    plant = get_plant(item["plant_id"])
                    if plant is None or plant["display_name"] != item["display_name"]:
                        raise PlantModelUnavailable("Class display names do not match the canonical plant catalogue.")

                from transformers import ResNetConfig, ResNetForImageClassification

                torch.set_num_threads(min(4, torch.get_num_threads()))
                labels = {str(index): plant_id for index, plant_id in enumerate(class_ids)}
                model_config = ResNetConfig(
                    num_labels=len(class_ids),
                    id2label=labels,
                    label2id={plant_id: index for index, plant_id in enumerate(class_ids)},
                    embedding_size=32,
                    hidden_sizes=[32, 64, 128, 256],
                    depths=[2, 2, 2, 2],
                    layer_type="basic",
                    downsample_in_first_stage=True,
                    problem_type="single_label_classification",
                )
                model = ResNetForImageClassification(model_config)
                model.load_state_dict(payload["state_dict"], strict=True)
                model.eval()
                self._torch = torch
                self._model = model
                self._class_ids = class_ids
                self._record = record
            except PlantModelUnavailable:
                raise
            except Exception as exc:
                log.error("Could not load registered plant identifier.")
                raise PlantModelUnavailable(f"Could not load the local plant identifier: {type(exc).__name__}: {exc}") from exc

    def identify(self, image: Image.Image) -> dict[str, Any]:
        """Predict plant identity; preprocessing exactly matches the training reader."""
        self.load()
        try:
            self._refresh_lifecycle_status()
            input_tensor = preprocess_candidate2(image, self._torch)
            with self._torch.inference_mode():
                logits = self._model(pixel_values=input_tensor).logits
                probabilities = self._torch.softmax(logits, dim=1)[0].cpu().tolist()
            ranked = sorted(zip(self._class_ids, probabilities), key=lambda pair: pair[1], reverse=True)
            result = PlantIdentificationResult(
                "plant_identification",
                tuple(RankedPlantPrediction(plant_id, float(probability)) for plant_id, probability in ranked),
                False,
                MODEL_VERSION,
                self._record["taxonomy_version"],
            )
            validate_plant_result(result)
            top_id, confidence = ranked[0]
            return {
                "task_type": "plant_identification",
                "predicted_plant_id": top_id,
                "plant_name": get_plant(top_id)["display_name"],
                "support_status": get_plant(top_id)["support_status"],
                "confidence": float(confidence),
                "confidence_status": ("accepted" if confidence >= IDENTIFICATION_CONFIDENCE_THRESHOLD
                                      else "low_confidence"),
                "prediction_abstained": confidence < IDENTIFICATION_CONFIDENCE_THRESHOLD,
                "class_probabilities": [
                    {"plant_id": pid, "plant_name": get_plant(pid)["display_name"], "probability": float(prob)}
                    for pid, prob in ranked
                ],
                "model_id": MODEL_ID,
                "model_version": MODEL_VERSION,
                "approval_status": self._record["approval_status"],
                "taxonomy_version": self._record["taxonomy_version"],
            }
        except PlantModelUnavailable:
            raise
        except Exception as exc:
            log.error("Plant identification inference failed.")
            raise PlantModelUnavailable(f"Plant identification failed safely: {type(exc).__name__}.") from exc

    def _refresh_lifecycle_status(self) -> None:
        """Refresh status after authorized transitions without reloading weights."""
        if self._record is None:
            raise PlantModelUnavailable("Plant identifier registry metadata is unavailable.")
        current = next((item for item in model_registry.list_contract_models()
                        if item.get("model_id") == MODEL_ID and
                        item.get("model_version") == MODEL_VERSION), None)
        if current is None:
            raise PlantModelUnavailable("Configured plant identifier registry version was removed.")
        model_registry.validate_model_record(current)
        immutable = ("task_type", "model_type", "taxonomy_version", "plant_classes",
                     "checkpoint_location", "checkpoint_sha256", "class_mapping_digest", "architecture")
        if any(current.get(key) != self._record.get(key) for key in immutable):
            raise PlantModelUnavailable("Plant identifier registry identity changed; restart and verify the service.")
        if current.get("approval_status") not in {"candidate", "validated", "approved", "active"}:
            raise PlantModelUnavailable("Plant identifier is not eligible to serve in its current lifecycle state.")
        if current.get("approval_status") == "active":
            signature = json.dumps({"model_id": current["model_id"], "model_version": current["model_version"],
                                    "sha256": current["checkpoint_sha256"],
                                    "mapping": current["class_mapping_digest"],
                                    "history": current.get("lifecycle_history")},
                                   sort_keys=True, separators=(",", ":"))
            if signature != self._verified_active_signature:
                if not model_registry.is_routable(current):
                    raise PlantModelUnavailable("Active plant model lifecycle evidence is invalid.")
                self._verified_active_signature = signature
        self._record = {key: value for key, value in current.items() if key != "lifecycle_history"}

    def identify_contract(self, image: Image.Image) -> PlantIdentificationResult:
        """Return a validated, abstaining plant result for the combined router."""
        payload = self.identify(image)
        predictions = tuple(
            RankedPlantPrediction(item["plant_id"], float(item["probability"]))
            for item in payload["class_probabilities"]
        )
        result = PlantIdentificationResult(
            "plant_identification", predictions, False,
            payload["model_version"], payload["taxonomy_version"],
        )
        validate_plant_result(result)
        return result


plant_identifier = PlantIdentifierService()
