"""Typed, deliberately distinct result contracts for AgriVision model tasks.

Confidence values in these contracts are probabilities in the inclusive range
0..1. Legacy ``/predict`` responses retain their existing percentage format.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, Protocol

from plant_taxonomy import get_plant


class ModelContractError(ValueError):
    """Raised when a model input or result violates its task contract."""


@dataclass(frozen=True)
class RankedPlantPrediction:
    plant_id: str
    confidence: float


@dataclass(frozen=True)
class PlantIdentificationResult:
    task_type: Literal["plant_identification"]
    predictions: tuple[RankedPlantPrediction, ...]
    rejected: bool
    model_version: str
    taxonomy_version: str


@dataclass(frozen=True)
class RankedDiseasePrediction:
    label_id: str
    confidence: float


@dataclass(frozen=True)
class DiseaseClassificationResult:
    task_type: Literal["disease_classification"]
    plant_id: str
    predictions: tuple[RankedDiseasePrediction, ...]
    model_version: str
    dataset_version: str


class PlantIdentifier(Protocol):
    """Interface implemented by a shared plant identification model."""

    def identify(self, image: Any) -> PlantIdentificationResult: ...


class DiseaseClassifier(Protocol):
    """Interface implemented by a specialist requiring an explicit plant ID."""

    def classify(self, image: Any, *, plant_id: str) -> DiseaseClassificationResult: ...


def _confidence(value: float) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1:
        raise ModelContractError("Confidence must be a probability between 0 and 1.")


def validate_plant_result(result: PlantIdentificationResult) -> None:
    if result.task_type != "plant_identification":
        raise ModelContractError("Expected a plant_identification result.")
    if not result.model_version or not result.taxonomy_version:
        raise ModelContractError("Model and taxonomy versions are required.")
    if result.rejected and result.predictions:
        raise ModelContractError("A rejected/unknown plant result cannot contain plant predictions.")
    ids = [prediction.plant_id for prediction in result.predictions]
    if len(ids) != len(set(ids)) or any(
        result.predictions[index].confidence < result.predictions[index + 1].confidence
        for index in range(len(result.predictions) - 1)
    ):
        raise ModelContractError("Plant predictions must be unique and ranked by descending confidence.")
    for prediction in result.predictions:
        if get_plant(prediction.plant_id) is None:
            raise ModelContractError(f"Unknown plant ID: {prediction.plant_id!r}.")
        _confidence(prediction.confidence)


def validate_disease_result(result: DiseaseClassificationResult) -> None:
    if result.task_type != "disease_classification":
        raise ModelContractError("Expected a disease_classification result.")
    if get_plant(result.plant_id) is None:
        raise ModelContractError(f"Unknown plant ID: {result.plant_id!r}.")
    if not result.model_version or not result.dataset_version:
        raise ModelContractError("Model and dataset versions are required.")
    ids = [prediction.label_id for prediction in result.predictions]
    if len(ids) != len(set(ids)) or any(
        result.predictions[index].confidence < result.predictions[index + 1].confidence
        for index in range(len(result.predictions) - 1)
    ):
        raise ModelContractError("Disease predictions must be unique and ranked by descending confidence.")
    for prediction in result.predictions:
        if not _label_belongs_to_plant(prediction.label_id, result.plant_id):
            raise ModelContractError(
                f"Disease label {prediction.label_id!r} does not belong to {result.plant_id}."
            )
        _confidence(prediction.confidence)


def _label_belongs_to_plant(label_id: str, plant_id: str) -> bool:
    if not isinstance(label_id, str):
        return False
    from disease_taxonomy import get_label

    label = get_label(label_id)
    return label is not None and label["plant_id"] == plant_id


def result_to_dict(result: PlantIdentificationResult | DiseaseClassificationResult) -> dict:
    """Serialize one explicitly tagged contract without mixing task fields."""
    if isinstance(result, PlantIdentificationResult):
        validate_plant_result(result)
    elif isinstance(result, DiseaseClassificationResult):
        validate_disease_result(result)
    else:
        raise ModelContractError("Unsupported model result type.")
    return asdict(result)
