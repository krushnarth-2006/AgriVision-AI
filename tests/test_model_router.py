"""Isolated router tests; approved registry records/checkpoints exist only in tmp_path fixtures."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import disease_taxonomy  # noqa: E402
import model_registry  # noqa: E402
from knowledge import K  # noqa: E402
from model_contracts import (  # noqa: E402
    DiseaseClassificationResult,
    PlantIdentificationResult,
    RankedDiseasePrediction,
    RankedPlantPrediction,
)
from model_router import (  # noqa: E402
    LOCAL_DEMO_DISEASE_MODEL_ID,
    LOCAL_DEMO_DISEASE_MODEL_VERSION,
    ModelRouter,
    _load_local_model,
)
from plant_taxonomy import load_catalog  # noqa: E402


LABEL = "disease.wheat.brown_rust_leaf_rust"


class FakeIdentifier:
    def __init__(self, result):
        self.result = result

    def identify(self, _image):
        return self.result


class FakeClassifier:
    def __init__(self, result):
        self.result = result

    def classify(self, _image, *, plant_id):
        assert plant_id == self.result.plant_id
        return self.result


def _registry_record(tmp_path, *, plant_id="plant.wheat", status="active", task="disease_classification",
                     labels=None, taxonomy_version=None, checkpoint_exists=True, checksum_matches=True):
    taxonomy_version = taxonomy_version or load_catalog()["taxonomy_version"]
    classes = labels or ([LABEL] if task == "disease_classification" else ["plant.wheat", "plant.maize"])
    checkpoint = tmp_path / f"{task}-{plant_id or 'shared'}.bin"
    if checkpoint_exists:
        checkpoint.write_bytes(b"temporary test model bytes")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint_exists else "0" * 64
    if not checksum_matches:
        digest = "f" * 64 if digest != "f" * 64 else "e" * 64
    states = ["candidate", "validated", "approved", "active"]
    history_states = states[:states.index(status) + 1] if status in states else ["candidate"]
    return {
        "model_id": "test.wheat.specialist" if plant_id else "test.plant.identifier",
        "task_type": task,
        "model_type": "transformers_image_classifier" if task == "disease_classification" else "pytorch_state_dict",
        "architecture": "fixture-transformer" if task == "disease_classification" else "fixture-cnn",
        "plant_id": plant_id,
        "model_version": "test-v1",
        "taxonomy_version": taxonomy_version,
        "plant_classes": classes if task == "plant_identification" else [],
        "disease_classes": classes if task == "disease_classification" else [],
        "dataset_version": "fixture-dataset-v1",
        # Test-only placeholder. This is never reported or accepted as model
        # performance; _wire_registry stubs only the evidence gate while
        # exercising routing and artifact integrity decisions.
        "metrics": {},
        "checkpoint_location": str(checkpoint),
        "checkpoint_sha256": digest,
        "mlflow_run_id": "0" * 32,
        "approval_status": status,
        "lifecycle_history": [
            {"status": state, "at": f"2026-01-01T00:0{index}:00+00:00", "actor": "test-operator"}
            for index, state in enumerate(history_states)
        ],
        "class_mapping_digest": model_registry.class_mapping_digest(classes),
    }


def _wire_registry(monkeypatch, records):
    monkeypatch.setattr(model_registry, "list_contract_models", lambda: records)
    monkeypatch.setattr(model_registry, "_verify_evaluation", lambda _metrics, _record=None: None)


def _disease_result(plant_id="plant.wheat", label=LABEL, confidence=0.91):
    return DiseaseClassificationResult(
        "disease_classification", plant_id,
        (RankedDiseasePrediction(label, confidence),), "test-v1", "fixture-dataset-v1",
    )


def _plant_result(plant_id="plant.wheat", confidence=0.95, *, rejected=False):
    return PlantIdentificationResult(
        "plant_identification",
        () if rejected else (RankedPlantPrediction(plant_id, confidence),),
        rejected, "identifier-v1", load_catalog()["taxonomy_version"],
    )


def test_local_model_loader_resolves_registry_bundle_from_repository_root(monkeypatch):
    calls = []

    class FakeProcessorLoader:
        @classmethod
        def from_pretrained(cls, location, **kwargs):
            calls.append((location, kwargs))
            return "processor"

    class FakeModelLoader:
        @classmethod
        def from_pretrained(cls, location, **kwargs):
            calls.append((location, kwargs))
            return cls()

        def eval(self):
            return self

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoImageProcessor=FakeProcessorLoader, AutoModelForImageClassification=FakeModelLoader,
    ))
    record = {"model_bundle_location": "data/datasets/test/bundle",
              "checkpoint_location": "data/datasets/test/model.safetensors"}

    model, processor = _load_local_model(record)

    expected = (ROOT / "data/datasets/test/bundle").resolve()
    assert isinstance(model, FakeModelLoader)
    assert processor == "processor"
    assert calls == [(expected, {"local_files_only": True}),
                     (expected, {"local_files_only": True})]


def test_active_exact_specialist_routes_and_returns_guidance(monkeypatch, tmp_path):
    specialist = _registry_record(tmp_path)
    _wire_registry(monkeypatch, [specialist])
    result = ModelRouter(classifier_loader=lambda _record: FakeClassifier(_disease_result())).route(object(), "plant.wheat")
    assert result["routing_decision"] == "routed"
    assert result["model_id"] == specialist["model_id"]
    assert result["label_id"] == LABEL
    assert result["plant_name"] == "Wheat"
    assert result["label_name"] == "Brown Rust (Leaf Rust)"
    assert result["result_type"] == "disease"
    assert result["health_status"] == "diseased"
    assert result["model_version"] == specialist["model_version"]
    assert result["knowledge_available"] is True
    assert result["guidance"]["available"] is True
    assert result["guidance"]["sources"]


def test_verified_classifier_is_loaded_once_for_repeated_inference(monkeypatch, tmp_path):
    specialist = _registry_record(tmp_path)
    _wire_registry(monkeypatch, [specialist])
    loads = []
    router = ModelRouter(classifier_loader=lambda _record: (loads.append("loaded") or FakeClassifier(_disease_result())))
    first = router.route(object(), "plant.wheat")
    second = router.route(object(), "plant.wheat")
    assert first["routing_decision"] == second["routing_decision"] == "routed"
    assert loads == ["loaded"]


def test_healthy_prediction_is_distinguished_from_disease(monkeypatch, tmp_path):
    healthy_id = "health.wheat.healthy"
    specialist = _registry_record(tmp_path, labels=[healthy_id])
    _wire_registry(monkeypatch, [specialist])
    result = ModelRouter(classifier_loader=lambda _record: FakeClassifier(
        _disease_result(label=healthy_id)
    )).route(object(), "plant.wheat")
    assert result["routing_decision"] == "routed"
    assert result["result_type"] == "healthy"
    assert result["health_status"] == "healthy"
    assert result["label_name"] == "Healthy"


def test_low_disease_confidence_abstains_without_a_label(monkeypatch, tmp_path):
    specialist = _registry_record(tmp_path)
    _wire_registry(monkeypatch, [specialist])
    router = ModelRouter(
        classifier_loader=lambda _record: FakeClassifier(_disease_result(confidence=0.64)),
        disease_confidence_threshold=0.65,
    )
    result = router.route(object(), "plant.wheat")
    assert result["routing_decision"] == "low_disease_confidence"
    assert result["result_type"] == "uncertain"
    assert result["confidence"] == 0.64
    assert result["label_id"] is None
    assert result["health_status"] is None


def test_removed_plant_id_is_rejected_as_unknown(monkeypatch, tmp_path):
    _wire_registry(monkeypatch, [])
    result = ModelRouter().route(object(), "plant.rice")
    assert result["routing_decision"] == "unknown_plant"
    assert result["support_status"] is None
    assert result["label_id"] is None and result["confidence"] is None


def test_unknown_plant_without_identifier_is_rejected(monkeypatch):
    _wire_registry(monkeypatch, [])
    result = ModelRouter().route(object())
    assert result["routing_decision"] == "unknown_plant"
    assert result["label_id"] is None


def test_low_identification_confidence_stops_before_specialist(monkeypatch, tmp_path):
    specialist = _registry_record(tmp_path)
    _wire_registry(monkeypatch, [specialist])
    router = ModelRouter(identifier=FakeIdentifier(_plant_result(confidence=0.4)))
    result = router.route(object())
    assert result["routing_decision"] == "low_identification_confidence"
    assert result["label_id"] is None


def test_selected_and_identified_plant_conflict_stops_routing(monkeypatch, tmp_path):
    specialist = _registry_record(tmp_path)
    _wire_registry(monkeypatch, [specialist])
    router = ModelRouter(identifier=FakeIdentifier(_plant_result("plant.maize")))
    result = router.route(object(), "plant.wheat")
    assert result["routing_decision"] == "plant_conflict"
    assert result["label_id"] is None


def test_wrong_plant_model_is_never_considered(monkeypatch, tmp_path):
    maize = _registry_record(tmp_path, plant_id="plant.maize", labels=["disease.maize.common_rust"])
    _wire_registry(monkeypatch, [maize])
    called = []
    result = ModelRouter(classifier_loader=lambda record: called.append(record)).route(object(), "plant.wheat")
    assert result["routing_decision"] == "unsupported"
    assert result["label_id"] is None
    assert called == []


@pytest.mark.parametrize("kwargs", [
    {"checkpoint_exists": False},
    {"checkpoint_exists": True, "checksum_matches": False},
    {"taxonomy_version": "wrong"},
])
def test_invalid_checkpoint_checksum_or_taxonomy_never_routes(monkeypatch, tmp_path, kwargs):
    record = _registry_record(tmp_path, **kwargs)
    _wire_registry(monkeypatch, [record])
    result = ModelRouter(classifier_loader=lambda _record: pytest.fail("invalid record reached model loader")).route(
        object(), "plant.wheat"
    )
    assert result["routing_decision"] == "model_unavailable"
    assert result["label_id"] is None


def test_candidate_specialist_is_not_routable(monkeypatch, tmp_path):
    candidate = _registry_record(tmp_path, status="candidate")
    _wire_registry(monkeypatch, [candidate])
    result = ModelRouter().route(object(), "plant.wheat")
    assert result["routing_decision"] == "unsupported"
    assert "not active" in result["reason"]
    assert result["label_id"] is None
    assert result["plant_name"] == "Wheat"
    assert result["disease_model_status"] == "candidate_not_active"


def test_local_candidate_demo_runs_verified_candidate_without_transition(monkeypatch, tmp_path):
    labels = [LABEL, "disease.maize.common_rust"]
    candidate = _registry_record(tmp_path, plant_id=None, status="candidate",
                                 task="unified_disease_classification", labels=labels)
    candidate.update({
        "model_id": LOCAL_DEMO_DISEASE_MODEL_ID,
        "model_version": LOCAL_DEMO_DISEASE_MODEL_VERSION,
        "model_type": "transformers_image_classifier",
        "disease_classes": labels,
        "model_bundle_location": str(tmp_path),
        "class_mapping_digest": model_registry.class_mapping_digest(labels),
    })
    _wire_registry(monkeypatch, [candidate])
    monkeypatch.setattr(model_registry, "_verify_model_artifact", lambda _record: None)
    prediction = DiseaseClassificationResult(
        "disease_classification", "plant.wheat",
        (RankedDiseasePrediction(LABEL, 0.91),),
        LOCAL_DEMO_DISEASE_MODEL_VERSION, "fixture-dataset-v1",
    )
    result = ModelRouter(classifier_loader=lambda _record: FakeClassifier(prediction)).route(
        object(), plant_result=_plant_result(), local_candidate_demo=True
    )
    assert result["routing_decision"] == "routed"
    assert result["label_id"] == LABEL
    assert result["inference_mode"] == "local_candidate_demo"
    assert result["disease_model_status"] == "local_demo_candidate"
    assert result["disease_model_approval_status"] == "candidate"
    assert result["disease_detection_available"] is True
    assert candidate["approval_status"] == "candidate"
    assert result["guidance"]["available"] is True
    assert result["guidance"]["sources"]


def test_disease_taxonomy_can_contain_label_without_farmer_guidance(monkeypatch, tmp_path):
    fixture_label = {
        "label_id": "disease.wheat.fixture_label_without_guidance",
        "plant_id": "plant.wheat",
        "display_name": "Fixture taxonomy label",
        "label_type": "disease",
    }
    taxonomy = {"taxonomy_version": disease_taxonomy._TAXONOMY["taxonomy_version"],
                "labels": [*disease_taxonomy._TAXONOMY["labels"], fixture_label]}
    disease_taxonomy.validate_taxonomy(taxonomy)
    monkeypatch.setattr(disease_taxonomy, "_TAXONOMY", taxonomy)
    monkeypatch.setattr(disease_taxonomy, "_BY_ID", {item["label_id"]: item for item in taxonomy["labels"]})
    record = _registry_record(tmp_path, labels=[fixture_label["label_id"]])
    _wire_registry(monkeypatch, [record])
    prediction = _disease_result(label=fixture_label["label_id"])
    result = ModelRouter(classifier_loader=lambda _record: FakeClassifier(prediction)).route(object(), "plant.wheat")
    assert result["routing_decision"] == "routed"
    assert result["label_id"] == fixture_label["label_id"]
    assert result["knowledge_available"] is False
    assert result["knowledge"] is None


def test_knowledge_labels_exist_in_taxonomy_and_taxonomy_can_include_new_classes():
    taxonomy_ids = {item["label_id"] for item in disease_taxonomy.list_labels()}
    knowledge_ids = {item["label_id"] for item in K.values() if item.get("label_id")}
    # The taxonomy includes all verified classifier classes. Farmer guidance is
    # a smaller, curated catalog and may not yet cover every new class.
    assert knowledge_ids <= taxonomy_ids
    assert all(item.get("label_id") is None for key, item in K.items() if key == "invalid")
    assert len(taxonomy_ids) >= 10


def test_source_backed_guidance_is_attached_for_exact_unified_label(monkeypatch, tmp_path):
    from disease_knowledge import lookup
    label = "disease.apple.black_rot"
    item = disease_taxonomy.get_label(label)
    assert item["plant_id"] == "plant.apple"
    record = _registry_record(tmp_path, plant_id="plant.apple", task="disease_classification",
                             labels=[label])
    _wire_registry(monkeypatch, [record])
    prediction = _disease_result(label=label)
    prediction = DiseaseClassificationResult(
        prediction.task_type, "plant.apple", prediction.predictions,
        prediction.model_version, prediction.dataset_version,
    )
    result = ModelRouter(classifier_loader=lambda _record: FakeClassifier(prediction)).route(
        object(), "plant.apple"
    )
    assert result["routing_decision"] == "routed"
    assert result["label_id"] == label
    assert result["guidance"]["available"] is True
    assert result["guidance"]["sources"] == lookup(label)["sources"]
