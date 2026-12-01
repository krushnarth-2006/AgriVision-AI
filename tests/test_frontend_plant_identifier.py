"""Static contract checks for the farmer-facing plant identifier page."""
from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def test_scanner_exposes_only_the_14_model_classes():
    html = (ROOT / "ai.html").read_text(encoding="utf-8")
    script = (ROOT / "js/script.js").read_text(encoding="utf-8")
    assert re.search(r'<select\b(?=[^>]*\bid=["\']plantId["\'])[^>]*>', html, re.I) is None
    classes = script.split("const PLANT_IDENTIFIER_CLASSES = [", 1)[1].split("];", 1)[0]
    ids = re.findall(r'id: "(plant\.[a-z_]+)"', classes)
    assert ids == [
        "plant.apple", "plant.maize", "plant.soybean", "plant.potato", "plant.tomato",
        "plant.grape", "plant.citrus", "plant.blueberry", "plant.cherry", "plant.peach",
        "plant.bell_pepper", "plant.raspberry", "plant.squash", "plant.strawberry",
    ]
    assert not {"plant.wheat", "plant.sorghum", "plant.groundnut"}.intersection(ids)


def test_scanner_runs_plant_and_disease_workflow_with_one_upload():
    script = (ROOT / "js/script.js").read_text(encoding="utf-8")
    html = (ROOT / "ai.html").read_text(encoding="utf-8")
    assert 'form.append("file", file)' in script
    assert '"/route-predict"' in script
    assert '}/identify-plant`' not in script
    assert 'diseaseForm.append("file", file)' not in script
    assert "diseasePlantConfirmation" not in script
    assert "candidate_not_active" in script
    assert 'data.routing_decision === "low_identification_confidence"' in script
    assert "Both models remain candidates" in html
    assert "form.append(\"plant_id\"" not in script
    assert "form.append('plant_id'" not in script


def test_scanner_labels_candidate_and_only_displays_existing_guidance():
    html = (ROOT / "ai.html").read_text(encoding="utf-8")
    script = (ROOT / "js/script.js").read_text(encoding="utf-8")
    assert 'id="result"' in html
    assert 'id="previewImage"' in html
    assert "data.plant_name" in script
    assert "data.plant_confidence" in script
    assert "data.plant_model_version" in script
    assert "probabilities.map(item" in script
    assert "Candidate models use PlantVillage images" in script
    assert "No plant or disease result was generated." in script
    assert "No diagnosis was returned." in script
    assert "data.guidance" in script
    assert "guidance.treatment" in script
    assert "guidance.causes" in script
    assert "Local demo candidate — not approved or active" in script
    assert "guidance.sources" in script
    assert "noopener noreferrer" in script
    assert "No matching verified guidance is available" in script
    section = re.search(
        r'<section\b(?=[^>]*\bclass=["\']prediction["\'])[^>]*>(.*?)</section>',
        html,
        re.S | re.I,
    )
    assert section is not None
    scanner = section.group(1)
    assert "Treatment Plan" not in scanner
    assert "candidate-only results are clearly marked" in scanner.lower()
    assert "guidance is shown only when an existing matching knowledge entry is available" in scanner.lower()


def test_existing_frontend_pages_still_reference_shared_assets():
    for page in ("index.html", "ai.html", "dashboard.html", "weather.html", "about.html", "team.html", "contact.html"):
        path = ROOT / page
        assert path.is_file(), page
        html = path.read_text(encoding="utf-8")
        assert 'href="css/style.css"' in html, page
        assert (ROOT / "js/script.js").is_file()


def test_dashboard_uses_server_monitoring_separate_from_local_history():
    html = (ROOT / "dashboard.html").read_text(encoding="utf-8")
    script = (ROOT / "js/script.js").read_text(encoding="utf-8")
    assert 'id="plantMonitoringContent"' in html
    assert 'id="monitoringClassCounts"' in html
    assert 'id="monitoringConfidenceDistribution"' in html
    assert "/plant-identification/monitoring" in script
    assert 'id="modelDriftReports"' in html
    assert "/model/monitoring/drift" in script
    assert "Distribution changes do not establish performance loss." in script
    assert "No genuine production predictions have been recorded" in script
    assert "Confidence is not accuracy." in html
