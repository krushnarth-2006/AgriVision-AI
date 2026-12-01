"""Shared deterministic runtime data for tests that do not require DVC outputs."""
from pathlib import Path
import importlib.util
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))


def pytest_collection_modifyitems(config, items):
    """Report optional checkpoint tests as skipped when runner-local assets are absent."""
    run = ROOT / "data/datasets/agri_vision_20k/plant_identification/model_artifacts/run_20261130_054401"
    disease = ROOT / "data/datasets/agri_vision_20k/unified_disease_model_artifacts/run_20261129_214703/best_model_bundle"
    required = [
        ROOT / "data/model_registry.json",
        run / "best_model.pt",
        run / "class_mapping.json",
        run / "training_config.json",
        run / "evaluation_report.json",
        disease / "model.safetensors",
        disease / "config.json",
        disease / "preprocessor_config.json",
    ]
    missing = [path.relative_to(ROOT).as_posix() for path in required if not path.is_file()]
    torch_missing = importlib.util.find_spec("torch") is None
    if not missing and not torch_missing:
        return

    if missing:
        reason = "optional DVC model artifacts are not materialized: " + ", ".join(missing)
    else:
        reason = "optional checkpoint tests require the CPU PyTorch artifact-test dependency"
    skip = pytest.mark.skip(reason=reason)
    for item in items:
        if item.get_closest_marker("requires_model_artifact"):
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def deterministic_runtime_json(monkeypatch):
    """Keep core tests independent of locally hydrated, DVC-managed runtime JSON."""
    import assistant
    import knowledge

    fixture_dir = Path(__file__).resolve().parent / "fixtures" / "runtime_data"
    monkeypatch.setattr(assistant, "MARKET", fixture_dir / "market.json")
    monkeypatch.setattr(knowledge, "RULES_PATH", fixture_dir / "risk_rules.json")
