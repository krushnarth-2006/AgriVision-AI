"""Read-only smoke check for the two unapproved local model candidates.

Uses only validation-split PlantVillage files. It checks artifact metadata,
preprocessing parity, and that disease output remains scoped to the plant
predicted by Candidate-1. It does not change registry state or record metrics.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

import model_registry  # noqa: E402
from model_router import _LocalDiseaseClassifier  # noqa: E402
from plant_identifier import MODEL_ID, MODEL_VERSION, plant_identifier  # noqa: E402


def _ordered_id2label(config_path: Path) -> list[str]:
    labels = json.loads(config_path.read_text(encoding="utf-8"))["id2label"]
    return [str(labels[str(i)] if str(i) in labels else labels[i]) for i in range(len(labels))]


def _validate_records() -> tuple[dict, dict]:
    records = model_registry.list_contract_models()
    plant = next(r for r in records if r.get("model_id") == MODEL_ID and r.get("model_version") == MODEL_VERSION)
    disease = next(r for r in records if r.get("model_id") == "shared.disease.unified.plantvillage9")
    for record in (plant, disease):
        model_registry.validate_model_record(record)
        model_registry._verify_model_artifact(record)
        if record.get("approval_status") != "candidate":
            raise RuntimeError("Smoke command is restricted to these candidate artifacts; registry status changed.")
        path = model_registry._resolve_checkpoint_path(record["checkpoint_location"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != record["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint digest mismatch for {record['model_id']}.")
    disease_bundle = model_registry._resolve_checkpoint_path(disease["model_bundle_location"])
    if _ordered_id2label(disease_bundle / "config.json") != disease["disease_classes"]:
        raise RuntimeError("Disease bundle class mapping differs from the registry order.")
    return plant, disease


def _preprocessing_parity(image_path: Path, bundle: Path) -> tuple[list[int], float]:
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor

    with Image.open(image_path) as opened:
        rgb = opened.convert("RGB")
        processor = AutoImageProcessor.from_pretrained(bundle, local_files_only=True)
        encoded = processor(images=rgb, return_tensors="pt")["pixel_values"]
        resized = rgb.resize((128, 128), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
    mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[None, :, None, None]
    std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[None, :, None, None]
    expected = (torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0) - mean[0]) / std[0]
    if encoded.shape != (1, 3, 128, 128) or encoded.dtype != torch.float32:
        raise RuntimeError("Disease processor returned an unexpected shape or dtype.")
    difference = float((encoded - expected).abs().max().item())
    if difference > 2e-5:
        raise RuntimeError(f"Disease inference preprocessing differs from training (max abs diff {difference}).")
    return list(encoded.shape), difference


def _validation_examples() -> list[dict[str, str]]:
    manifest = ROOT / "data/datasets/agri_vision_20k/unified_disease_proposal/image_manifest.csv"
    base = ROOT / "data/datasets/agri_vision_20k"
    chosen: dict[tuple[str, str], dict[str, str]] = {}
    with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("split") != "validation" or row.get("label_type") not in {"healthy", "disease"}:
                continue
            key = (row["plant_id"], row["label_type"])
            path = base / Path(row["source_image_path"].replace("/", "\u005c"))
            if key not in chosen and path.is_file():
                chosen[key] = {**row, "_path": str(path)}
    return list(chosen.values())


def run() -> dict:
    from PIL import Image, ImageFilter

    plant_record, disease_record = _validate_records()
    plant_identifier.load()
    classifier = _LocalDiseaseClassifier(disease_record)
    examples = _validation_examples()
    if not examples:
        raise RuntimeError("No verified validation images are available for smoke inference.")

    bundle_path = model_registry._resolve_checkpoint_path(disease_record["model_bundle_location"])
    shape, preprocessing_difference = _preprocessing_parity(Path(examples[0]["_path"]), bundle_path)
    outputs = []
    with Image.open(examples[0]["_path"]) as source:
        blurred = source.convert("RGB").filter(ImageFilter.GaussianBlur(radius=8))
        blurred_result = plant_identifier.identify(blurred)

    disease_supported = {
        label.split(".")[1] for label in disease_record["disease_classes"]
    }
    for row in examples:
        with Image.open(row["_path"]) as source:
            image = source.copy()
        plant_result = plant_identifier.identify(image)
        predicted_plant_id = plant_result["predicted_plant_id"]
        disease_result = None
        if (plant_result["confidence_status"] == "accepted" and
                predicted_plant_id.removeprefix("plant.") in disease_supported):
            result = classifier.classify(image, plant_id=predicted_plant_id)
            # The typed contract validator enforces plant-specific label ownership.
            from model_contracts import validate_disease_result
            validate_disease_result(result)
            disease_result = {
                "label_id": result.predictions[0].label_id,
                "confidence": round(result.predictions[0].confidence, 6),
            }
        outputs.append({
            "source_plant_id": row["plant_id"],
            "source_condition": row["label_type"],
            "predicted_plant_id": predicted_plant_id,
            "plant_confidence": round(plant_result["confidence"], 6),
            "plant_confidence_status": plant_result["confidence_status"],
            "disease_candidate_result": disease_result,
        })

    return {
        "status": "passed",
        "mode": "candidate_validation_only_not_production",
        "plant_model_version": plant_record["model_version"],
        "disease_model_version": disease_record["model_version"],
        "class_counts": {"plant": len(plant_record["plant_classes"]), "disease": len(disease_record["disease_classes"])},
        "disease_processor_shape": shape,
        "disease_preprocessing_max_abs_difference": preprocessing_difference,
        "validation_examples": outputs,
        "blurred_image_confidence": round(blurred_result["confidence"], 6),
        "blurred_image_confidence_status": blurred_result["confidence_status"],
        "blur_detection_claimed": False,
        "registry_transition_performed": False,
        "training_or_test_split_used": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
