"""Validation and compatibility tests for the canonical plant catalogue."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from plant_taxonomy import (  # noqa: E402
    CATALOG_PATH,
    PlantTaxonomyError,
    get_plant,
    list_plants,
    load_catalog,
    resolve_plant_id,
    validate_catalog,
)
from knowledge import K, lookup  # noqa: E402
from app import diseases as diseases_endpoint, plants as plants_endpoint  # noqa: E402
from assistant import find_crop, find_disease  # noqa: E402


SELECTED_PLANT_IDS = {
    "plant.apple", "plant.maize", "plant.soybean", "plant.potato", "plant.tomato",
    "plant.grape", "plant.citrus", "plant.wheat", "plant.sorghum", "plant.groundnut",
    "plant.blueberry", "plant.cherry", "plant.peach", "plant.bell_pepper", "plant.raspberry",
    "plant.squash", "plant.strawberry",
}


def test_catalog_contains_exactly_the_17_active_plants():
    plants = list_plants()
    assert len(plants) == 17
    assert {plant["plant_id"] for plant in plants} == SELECTED_PLANT_IDS
    assert all(plant["project_scope"] == "active" for plant in plants)
    assert {plant["support_status"] for plant in plants} == {"catalog_only", "knowledge_only"}
    assert sum(plant["support_status"] == "knowledge_only" for plant in plants) == 3
    assert not any(plant["support_status"] == "ai_approved" for plant in plants)
    assert all(plant["taxonomy_version"] == "1.2.0" for plant in plants)
    assert all(plant["support_status"] != "ai_approved" for plant in plants)
    groundnut = get_plant("plant.groundnut")
    assert groundnut["project_scope"] == "active"
    assert groundnut["dataset_verification_status"] == "pending_verification"
    assert groundnut["support_status"] == "catalog_only"


def test_candidate_and_ai_approved_are_valid_schema_states():
    catalog = load_catalog(CATALOG_PATH)
    catalog["plants"][0]["support_status"] = "candidate"
    catalog["plants"][1]["support_status"] = "ai_approved"
    validate_catalog(catalog)


def test_legacy_crop_names_and_aliases_resolve_to_stable_ids():
    assert resolve_plant_id("Corn") == "plant.maize"
    assert resolve_plant_id("MAIZE") == "plant.maize"
    assert resolve_plant_id("pearl-millet") is None
    assert resolve_plant_id("Rice") is None
    assert get_plant("plant.rice") is None
    assert resolve_plant_id("unknown crop") is None
    assert get_plant("plant.maize")["display_name"] == "Maize"


def test_plantvillage_source_names_map_only_into_active_17():
    from mlops.datasets.agri_vision_20k import _plant_id

    expected = {
        "Apple___healthy": "plant.apple",
        "Blueberry___healthy": "plant.blueberry",
        "Cherry_(including_sour)___healthy": "plant.cherry",
        "Corn_(maize)___healthy": "plant.maize",
        "Grape___healthy": "plant.grape",
        "Orange___healthy": "plant.citrus",
        "Peach___healthy": "plant.peach",
        "Pepper,_bell___healthy": "plant.bell_pepper",
        "Potato___healthy": "plant.potato",
        "Raspberry___healthy": "plant.raspberry",
        "Squash___Powdery_mildew": "plant.squash",
        "Strawberry___healthy": "plant.strawberry",
        "Soybean___healthy": "plant.soybean",
        "Tomato___healthy": "plant.tomato",
        "Rice___Leaf_Blast": None,
    }
    assert {source: _plant_id(source) for source in expected} == expected


def test_existing_knowledge_entries_map_to_plants_without_changing_names():
    expected = {
        "wheatbrownrust": ("plant.wheat", "Brown Rust (Leaf Rust)"),
        "corncommonrust": ("plant.maize", "Common Rust"),
        "potatoearlyblight": ("plant.potato", "Early Blight"),
    }
    for key, (plant_id, name) in expected.items():
        assert K[key]["plant_id"] == plant_id
        assert lookup(key)["name"] == name
    assert len(K) == 14  # Existing thirteen crop labels plus the rejection outcome.
    # Historical rice guidance remains readable but is outside the active taxonomy.
    assert K["riceleafblast"]["plant_id"] is None
    assert lookup("riceleafblast")["name"] == "Leaf Blast"
    assert find_crop("rice disease") is None
    assert find_disease("rice leaf blast") is None


def test_not_a_crop_leaf_is_a_rejection_without_plant_or_disease_type():
    for label in ("invalid", "Not a crop leaf"):
        rejection = lookup(label)
        assert rejection["name"] == "Not a crop leaf"
        assert rejection["plant_id"] is None
        assert rejection["label_type"] == "image_rejection"
        assert rejection["outcome_type"] == "image_rejection"


def test_missing_required_field_is_rejected():
    catalog = load_catalog(CATALOG_PATH)
    del catalog["plants"][0]["support_status"]
    with pytest.raises(PlantTaxonomyError, match="missing required fields"):
        validate_catalog(catalog)


def test_duplicate_plant_id_is_rejected():
    catalog = load_catalog(CATALOG_PATH)
    catalog["plants"][1]["plant_id"] = catalog["plants"][0]["plant_id"]
    with pytest.raises(PlantTaxonomyError, match="Duplicate plant_id"):
        validate_catalog(catalog)


def test_duplicate_or_ambiguous_alias_is_rejected():
    catalog = load_catalog(CATALOG_PATH)
    catalog["plants"][0]["aliases"].append("wheat")
    with pytest.raises(PlantTaxonomyError, match="Duplicate or ambiguous alias"):
        validate_catalog(catalog)


def test_invalid_support_status_is_rejected():
    catalog = load_catalog(CATALOG_PATH)
    catalog["plants"][0]["support_status"] = "available"
    with pytest.raises(PlantTaxonomyError, match="invalid support_status"):
        validate_catalog(catalog)


def test_invalid_project_scope_or_dataset_verification_status_is_rejected():
    catalog = load_catalog(CATALOG_PATH)
    catalog["plants"][0]["project_scope"] = "retained"
    with pytest.raises(PlantTaxonomyError, match="invalid project_scope"):
        validate_catalog(catalog)
    catalog = load_catalog(CATALOG_PATH)
    catalog["plants"][0]["dataset_verification_status"] = "assumed"
    with pytest.raises(PlantTaxonomyError, match="dataset_verification_status"):
        validate_catalog(catalog)


def test_invalid_group_reference_is_rejected():
    catalog = load_catalog(CATALOG_PATH)
    catalog["plants"][0]["group_id"] = "grains"
    with pytest.raises(PlantTaxonomyError, match="invalid group_id"):
        validate_catalog(catalog)


def test_catalog_is_returned_as_a_copy():
    plants = list_plants()
    plants[0]["display_name"] = "changed"
    assert list_plants()[0]["display_name"] == "Apple"


def test_plants_endpoint_exposes_catalog_without_changing_diseases_payload():
    assert len(plants_endpoint()) == 17
    disease_rows = diseases_endpoint()
    assert disease_rows
    assert all(set(row) == {"crop", "disease", "severity", "symptoms"} for row in disease_rows)


def test_catalog_only_plants_have_no_disease_knowledge_entries():
    known_plant_ids = {entry["plant_id"] for key, entry in K.items()
                       if key != "invalid" and entry["plant_id"] is not None}
    catalog_knowledge_ids = {
        plant["plant_id"] for plant in list_plants() if plant["support_status"] == "knowledge_only"
    }
    assert known_plant_ids == catalog_knowledge_ids
