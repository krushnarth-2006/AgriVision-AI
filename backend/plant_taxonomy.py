"""Load and validate AgriVision's versioned canonical plant catalogue."""

from __future__ import annotations

import json
import re
import unicodedata
from copy import deepcopy
from pathlib import Path
from typing import Any

CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "plants.json"
SUPPORT_STATUSES = {"catalog_only", "knowledge_only", "candidate", "ai_approved"}
PROJECT_SCOPES = {"active"}
ACTIVE_PLANT_COUNT = 17
DATASET_VERIFICATION_STATUSES = {"not_verified", "pending_verification", "verified"}
_PLANT_ID = re.compile(r"^plant\.[a-z][a-z0-9_]*$")


class PlantTaxonomyError(ValueError):
    """Raised when the plant catalogue violates its schema or uniqueness rules."""


def normalize_alias(value: str) -> str:
    """Normalize display aliases for case and separator-insensitive lookup."""
    normalized = unicodedata.normalize("NFKC", value).casefold().strip()
    return re.sub(r"[\s_-]+", " ", normalized)


def validate_catalog(catalog: dict[str, Any]) -> None:
    """Validate required fields, references, statuses, IDs and alias uniqueness."""
    if not isinstance(catalog, dict):
        raise PlantTaxonomyError("Catalogue root must be an object.")
    version = catalog.get("taxonomy_version")
    groups = catalog.get("groups")
    plants = catalog.get("plants")
    selected_plant_ids = catalog.get("selected_plant_ids")
    if not isinstance(version, str) or not version.strip():
        raise PlantTaxonomyError("Missing required field: taxonomy_version.")
    if not isinstance(groups, dict) or not groups:
        raise PlantTaxonomyError("Missing required field: groups (non-empty object).")
    if not isinstance(plants, list) or not plants:
        raise PlantTaxonomyError("Missing required field: plants (non-empty list).")
    if not isinstance(selected_plant_ids, list) or any(not isinstance(pid, str) for pid in selected_plant_ids):
        raise PlantTaxonomyError("Missing or invalid selected_plant_ids list.")

    for group_id, display_name in groups.items():
        if not isinstance(group_id, str) or not group_id.strip():
            raise PlantTaxonomyError("Group IDs must be non-empty strings.")
        if not isinstance(display_name, str) or not display_name.strip():
            raise PlantTaxonomyError(f"Group {group_id!r} must have a display name.")

    required = {
        "plant_id", "display_name", "group_id", "aliases", "scientific_name",
        "taxonomy_version", "support_status", "project_scope", "dataset_verification_status",
    }
    plant_ids: set[str] = set()
    alias_owners: dict[str, str] = {}
    for index, plant in enumerate(plants):
        if not isinstance(plant, dict):
            raise PlantTaxonomyError(f"Plant entry {index} must be an object.")
        missing = required - plant.keys()
        if missing:
            raise PlantTaxonomyError(f"Plant entry {index} missing required fields: {sorted(missing)}")

        plant_id = plant["plant_id"]
        display_name = plant["display_name"]
        if not isinstance(plant_id, str) or not _PLANT_ID.fullmatch(plant_id):
            raise PlantTaxonomyError(f"Invalid stable plant_id at entry {index}: {plant_id!r}")
        if plant_id in plant_ids:
            raise PlantTaxonomyError(f"Duplicate plant_id: {plant_id}")
        plant_ids.add(plant_id)

        if not isinstance(display_name, str) or not display_name.strip():
            raise PlantTaxonomyError(f"Plant {plant_id} must have a non-empty display_name.")
        if not isinstance(plant["group_id"], str) or plant["group_id"] not in groups:
            raise PlantTaxonomyError(f"Plant {plant_id} references invalid group_id {plant['group_id']!r}.")
        if plant["taxonomy_version"] != version:
            raise PlantTaxonomyError(f"Plant {plant_id} taxonomy_version must match catalogue version {version!r}.")
        if not isinstance(plant["support_status"], str) or plant["support_status"] not in SUPPORT_STATUSES:
            raise PlantTaxonomyError(f"Plant {plant_id} has invalid support_status {plant['support_status']!r}.")
        if plant["project_scope"] not in PROJECT_SCOPES:
            raise PlantTaxonomyError(f"Plant {plant_id} has invalid project_scope {plant['project_scope']!r}.")
        if plant["dataset_verification_status"] not in DATASET_VERIFICATION_STATUSES:
            raise PlantTaxonomyError(
                f"Plant {plant_id} has invalid dataset_verification_status "
                f"{plant['dataset_verification_status']!r}."
            )
        if plant["scientific_name"] is not None and (
            not isinstance(plant["scientific_name"], str) or not plant["scientific_name"].strip()
        ):
            raise PlantTaxonomyError(f"Plant {plant_id} scientific_name must be a non-empty string or null.")
        aliases = plant["aliases"]
        if not isinstance(aliases, list) or any(not isinstance(alias, str) or not alias.strip() for alias in aliases):
            raise PlantTaxonomyError(f"Plant {plant_id} aliases must be a list of non-empty strings.")

        # IDs, canonical display names and aliases share one collision space.
        for value in (plant_id, display_name, *aliases):
            normalized = normalize_alias(value)
            previous_owner = alias_owners.get(normalized)
            if previous_owner is not None:
                raise PlantTaxonomyError(
                    f"Duplicate or ambiguous alias {value!r} for {plant_id}; already used by {previous_owner}."
                )
            alias_owners[normalized] = plant_id

    if len(plants) != ACTIVE_PLANT_COUNT:
        raise PlantTaxonomyError(f"Active catalogue must contain exactly {ACTIVE_PLANT_COUNT} plants.")
    if len(selected_plant_ids) != len(set(selected_plant_ids)):
        raise PlantTaxonomyError("selected_plant_ids contains duplicates.")
    unknown_selected = set(selected_plant_ids) - plant_ids
    if unknown_selected:
        raise PlantTaxonomyError(f"selected_plant_ids references unknown plants: {sorted(unknown_selected)}")
    scoped_selected = {p["plant_id"] for p in plants if p["project_scope"] == "active"}
    if scoped_selected != plant_ids or set(selected_plant_ids) != plant_ids:
        raise PlantTaxonomyError("The active catalogue and selected_plant_ids must contain the same plants.")


def load_catalog(path: Path = CATALOG_PATH) -> dict[str, Any]:
    """Read a catalogue JSON file and validate it before use."""
    try:
        catalog = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PlantTaxonomyError(f"Could not read plant catalogue at {path}: {exc}") from exc
    validate_catalog(catalog)
    return catalog


_CATALOG = load_catalog()
_ALIAS_TO_ID = {
    normalize_alias(value): plant["plant_id"]
    for plant in _CATALOG["plants"]
    for value in (plant["plant_id"], plant["display_name"], *plant["aliases"])
}
_PLANTS_BY_ID = {plant["plant_id"]: plant for plant in _CATALOG["plants"]}


def list_plants() -> list[dict[str, Any]]:
    """Return the exact active project catalogue without exposing mutable state."""
    return deepcopy(_CATALOG["plants"])


def resolve_plant_id(value: str | None) -> str | None:
    """Resolve a stable ID, display name or explicit alias; unknown values return None."""
    if not isinstance(value, str) or not value.strip():
        return None
    return _ALIAS_TO_ID.get(normalize_alias(value))


def get_plant(plant_id: str) -> dict[str, Any] | None:
    """Return one catalogue entry by stable ID."""
    plant = _PLANTS_BY_ID.get(plant_id)
    return deepcopy(plant) if plant is not None else None
