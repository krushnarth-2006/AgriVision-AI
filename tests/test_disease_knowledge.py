import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from disease_knowledge import DATA_PATH, lookup
from disease_taxonomy import list_labels


def test_every_guidance_record_maps_to_taxonomy_and_has_cited_treatment():
    taxonomy = {item["label_id"]: item for item in list_labels()}
    content = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    ids = set()
    for entry in content["entries"]:
        assert entry["label_id"] not in ids
        ids.add(entry["label_id"])
        assert entry["label_id"] in taxonomy
        assert taxonomy[entry["label_id"]]["plant_id"] == entry["plant_id"]
        assert entry["symptoms"] and entry["causes"] and entry["prevention"] and entry["treatment"]
        assert entry["sources"]
        if any("treatment" in source["supports"] for source in entry["sources"]):
            assert entry["treatment"]
        else:
            assert "not present in the cited" in entry["treatment"]
        assert all(source["name"] and source["url"].startswith("https://") for source in entry["sources"])


def test_apple_black_rot_guidance_is_available_and_source_backed():
    result = lookup("disease.apple.black_rot")
    assert result["available"] is True
    assert result["disease_name"] == "Black Rot"
    assert "Botryosphaeria obtusa" in result["causes"]
    assert any("West Virginia University Extension" in source["name"] for source in result["sources"])


def test_multiple_classes_return_their_own_plant_specific_entry():
    apple = lookup("disease.apple.black_rot")
    maize = lookup("disease.maize.common_rust")
    assert apple["plant_id"] == "plant.apple"
    assert maize["plant_id"] == "plant.maize"
    assert apple["disease_name"] == "Black Rot"
    assert maize["disease_name"] == "Common Rust"
    assert "Botryosphaeria" in apple["causes"]
    assert "Puccinia sorghi" in maize["causes"]


def test_unverified_or_healthy_classes_remain_without_treatment_guidance():
    assert lookup("disease.wheat.fixture_unknown") is None
    assert lookup("health.apple.healthy") is None
