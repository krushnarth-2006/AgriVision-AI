import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from knowledge import K, lookup, weather_risk  # noqa: E402


def test_label_variants_resolve():
    assert lookup("Potato___Late_Blight")["name"] == "Late Blight"
    assert lookup("potato late blight")["known"]


def test_unknown_label_falls_back():
    info = lookup("Tomato___Leaf_Mold")
    assert not info["known"] and info["crop"] == "Tomato"


def test_every_entry_has_hindi_and_treatment():
    for key, v in K.items():
        assert v["treatment"] and v["name_hi"] and v["treatment_hi"], key


def test_late_blight_high_in_cool_wet_weather():
    top = weather_risk(18, 95, 2)[0]
    assert top["disease"] == "Late Blight" and top["level"] == "High"


def test_hot_dry_weather_is_low_risk():
    assert all(r["level"] == "Low" for r in weather_risk(38, 30, 0))
