"""Build deterministic, non-pixel drift baselines from validation splits only."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from drift_monitoring import _FEATURE_BINS, image_features  # noqa: E402
import model_registry  # noqa: E402
from model_router import _LocalDiseaseClassifier  # noqa: E402
from plant_identifier import plant_identifier  # noqa: E402

SEED = 20261130
SAMPLE_LIMIT = 512
OUTPUT = ROOT / "mlops/monitoring/selected_models_validation_reference.json"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _hist(values: list[float], edges: list[float]) -> list[int]:
    counts = [0] * (len(edges) - 1)
    for value in values:
        index = next((i for i in range(len(edges) - 1) if edges[i] <= value < edges[i + 1]), None)
        if index is None and value == edges[-1]:
            index = len(counts) - 1
        if index is not None:
            counts[index] += 1
    return counts


def _hash_json(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_reference() -> dict:
    plant_record = next(r for r in model_registry.list_contract_models()
                        if r.get("model_id") == "shared.plant.identifier.plantvillage14" and
                        r.get("model_version") == "candidate-2")
    disease_record = next(r for r in model_registry.list_contract_models()
                          if r.get("model_id") == "shared.disease.unified.plantvillage9" and
                          r.get("model_version") == "candidate-20261129T233923Z")
    for record in (plant_record, disease_record):
        model_registry.validate_model_record(record)
        model_registry._verify_model_artifact(record)

    plant_rows = [r for r in _read_csv(ROOT / "data/datasets/agri_vision_20k/plant_identification/validation.csv")]
    disease_rows = [r for r in _read_csv(ROOT / "data/datasets/agri_vision_20k/unified_disease_proposal/image_manifest.csv")
                    if r.get("split") == "validation" and r.get("label_type") in {"healthy", "disease"}]
    if not plant_rows or not disease_rows:
        raise ValueError("Validation-only image manifests are missing or empty.")
    rng = random.Random(SEED)
    plant_rows = rng.sample(plant_rows, min(SAMPLE_LIMIT, len(plant_rows)))
    disease_rows = rng.sample(disease_rows, min(SAMPLE_LIMIT, len(disease_rows)))

    plant_identifier.load()
    disease_classifier = _LocalDiseaseClassifier(disease_record)
    disease_plants = {label.split(".")[1] for label in disease_record["disease_classes"]}
    plant_features: list[dict[str, float]] = []
    plant_predictions: Counter[str] = Counter()
    plant_confidence: list[float] = []
    plant_abstentions = 0
    for row in plant_rows:
        path = Path(row["image_path"])
        if not path.is_absolute():
            path = ROOT / path
        from PIL import Image
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        plant_features.append(image_features(image))
        result = plant_identifier.identify(image)
        plant_confidence.append(float(result["confidence"]))
        if result["prediction_abstained"] is True:
            plant_abstentions += 1
        else:
            plant_predictions[result["predicted_plant_id"]] += 1

    disease_features: list[dict[str, float]] = []
    disease_predictions: Counter[str] = Counter()
    disease_confidence: list[float] = []
    disease_abstentions = 0
    from PIL import Image
    for row in disease_rows:
        path = ROOT / "data/datasets/agri_vision_20k" / Path(row["source_image_path"])
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        plant_result = plant_identifier.identify(image)
        predicted_plant = plant_result["predicted_plant_id"]
        if (plant_result["confidence_status"] != "accepted" or
                predicted_plant.removeprefix("plant.") not in disease_plants):
            disease_abstentions += 1
            continue
        disease_features.append(image_features(image))
        result = disease_classifier.classify(image, plant_id=predicted_plant)
        top = result.predictions[0]
        disease_predictions[top.label_id] += 1
        disease_confidence.append(float(top.confidence))

    def model_reference(record: dict, features: list[dict[str, float]],
                        predictions: Counter[str], confidence: list[float], abstentions: int) -> dict:
        classes = record["plant_classes"] or record["disease_classes"]
        return {
            "model_id": record["model_id"], "model_version": record["model_version"],
            "class_ids": classes, "prediction_counts": {class_id: predictions.get(class_id, 0) for class_id in classes},
            "confidence_histogram": _hist(confidence, _FEATURE_BINS["confidence"]),
            "abstention_count": abstentions, "reference_sample_count": len(features),
            "image_feature_histograms": {
                name: _hist([item[name] for item in features], edges)
                for name, edges in _FEATURE_BINS.items() if name in features[0]
            },
        }

    result = {
        "report_type": "validation_reference_distribution",
        "reference_split": "validation_only_no_test_data",
        "seed": SEED,
        "plant_dataset_version": plant_record["dataset_version"],
        "disease_dataset_version": disease_record["dataset_version"],
        "models": {
            "plant_identification": model_reference(plant_record, plant_features, plant_predictions,
                                                       plant_confidence, plant_abstentions),
            "unified_disease_classification": model_reference(disease_record, disease_features,
                                                                 disease_predictions, disease_confidence,
                                                                 disease_abstentions),
        },
    }
    result["reference_version"] = _hash_json(result)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    report = build_reference()
    print(json.dumps({
        "status": "passed", "reference_version": report["reference_version"],
        "split": report["reference_split"],
        "plant_reference_samples": report["models"]["plant_identification"]["reference_sample_count"],
        "disease_reference_samples": report["models"]["unified_disease_classification"]["reference_sample_count"],
        "output": OUTPUT.relative_to(ROOT).as_posix(),
    }, indent=2))
