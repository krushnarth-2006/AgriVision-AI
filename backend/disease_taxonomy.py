"""Stable disease/health labels, independent from farmer guidance content."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from plant_taxonomy import get_plant

TAXONOMY_PATH = Path(__file__).resolve().parent.parent / "data" / "disease_taxonomy.json"


class DiseaseTaxonomyError(ValueError):
    """Raised when the disease label catalogue is invalid."""


def load_taxonomy(path: Path = TAXONOMY_PATH) -> dict[str, Any]:
    try:
        taxonomy = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DiseaseTaxonomyError(f"Could not read disease taxonomy at {path}: {exc}") from exc
    validate_taxonomy(taxonomy)
    return taxonomy


def validate_taxonomy(taxonomy: dict[str, Any]) -> None:
    if not isinstance(taxonomy, dict) or not isinstance(taxonomy.get("taxonomy_version"), str):
        raise DiseaseTaxonomyError("Disease taxonomy requires taxonomy_version.")
    labels = taxonomy.get("labels")
    if not isinstance(labels, list):
        raise DiseaseTaxonomyError("Disease taxonomy labels must be a list.")
    ids: set[str] = set()
    for label in labels:
        if not isinstance(label, dict) or not all(
            isinstance(label.get(key), str) and label[key].strip()
            for key in ("label_id", "plant_id", "display_name", "label_type")
        ):
            raise DiseaseTaxonomyError("Each disease label needs label_id, plant_id, display_name and label_type.")
        if label["label_id"] in ids:
            raise DiseaseTaxonomyError(f"Duplicate disease label ID: {label['label_id']}.")
        ids.add(label["label_id"])
        if get_plant(label["plant_id"]) is None:
            raise DiseaseTaxonomyError(f"Disease label references unknown plant: {label['plant_id']}.")
        expected_prefix = "health" if label["label_type"] == "healthy" else "disease" if label["label_type"] == "disease" else None
        if expected_prefix is None or not label["label_id"].startswith(f"{expected_prefix}.{label['plant_id'].removeprefix('plant.') }."):
            raise DiseaseTaxonomyError(f"Label ID does not match its type/plant: {label['label_id']}.")


_TAXONOMY = load_taxonomy()
_BY_ID = {entry["label_id"]: entry for entry in _TAXONOMY["labels"]}


def list_labels(plant_id: str | None = None) -> list[dict[str, Any]]:
    """Return taxonomy entries; labels need not have corresponding guidance."""
    labels = _TAXONOMY["labels"]
    return deepcopy([entry for entry in labels if plant_id is None or entry["plant_id"] == plant_id])


def get_label(label_id: str) -> dict[str, Any] | None:
    entry = _BY_ID.get(label_id)
    return deepcopy(entry) if entry is not None else None


def resolve_label_id(plant_id: str, display_name: str, label_type: str) -> str | None:
    """Resolve an existing canonical label without creating labels from knowledge text."""
    for entry in _TAXONOMY["labels"]:
        if (entry["plant_id"] == plant_id and entry["display_name"] == display_name
                and entry["label_type"] == label_type):
            return entry["label_id"]
    return None
