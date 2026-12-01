"""Focused guards for genuine-model evaluation (fixtures are never production data)."""

import contextlib
import json
import sys
import types
from pathlib import Path

import pytest
from PIL import Image
from sklearn import metrics as _sklearn_metrics  # Load SciPy's optional dependency checks before torch is mocked.

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import ai_model  # noqa: E402
from mlops.evaluation import evaluate  # noqa: E402


class _Logits:
    def __init__(self, index):
        self.index = index

    def argmax(self, dim=-1):
        return types.SimpleNamespace(item=lambda: self.index)


class _Model:
    config = types.SimpleNamespace(
        id2label={0: "class_a", 1: "class_b"},
        _name_or_path="fixture-checkpoint",
        _commit_hash="fixture-commit",
    )

    def parameters(self):
        return iter(())

    def eval(self):
        return self

    def __call__(self, **_inputs):
        return types.SimpleNamespace(logits=_Logits(0))


class _Processor:
    def __call__(self, *, images, return_tensors):
        assert images.mode == "RGB"
        assert return_tensors == "pt"
        return {}


def _dataset(root: Path):
    for label in ("class_a", "class_b"):
        folder = root / label
        folder.mkdir(parents=True)
        Image.new("RGB", (3, 3), "green").save(folder / "leaf.png")


def _mock_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(inference_mode=contextlib.nullcontext))


def test_demo_mode_rejected_before_model_or_dataset(monkeypatch, tmp_path):
    monkeypatch.setenv("AGRIVISION_DEMO", "1")
    monkeypatch.setattr(ai_model, "require_loaded_model", lambda: pytest.fail("must reject before loading"))
    with pytest.raises(evaluate.EvaluationError, match="AGRIVISION_DEMO=1"):
        evaluate.run_evaluation(tmp_path, tmp_path / "metrics.json", log_mlflow=False)
    assert not (tmp_path / "metrics.json").exists()


def test_missing_model_rejected(monkeypatch, tmp_path):
    monkeypatch.delenv("AGRIVISION_DEMO", raising=False)
    monkeypatch.setattr(ai_model, "require_loaded_model", lambda: (_ for _ in ()).throw(RuntimeError("checkpoint missing")))
    with pytest.raises(evaluate.EvaluationError, match="checkpoint missing"):
        evaluate.run_evaluation(tmp_path, tmp_path / "metrics.json", log_mlflow=False)
    assert not (tmp_path / "metrics.json").exists()


def test_empty_dataset_rejected(monkeypatch, tmp_path):
    monkeypatch.delenv("AGRIVISION_DEMO", raising=False)
    monkeypatch.setattr(ai_model, "require_loaded_model", lambda: (_Model(), _Processor()))
    with pytest.raises(evaluate.EvaluationError, match="empty"):
        evaluate.run_evaluation(tmp_path, tmp_path / "metrics.json", log_mlflow=False)
    assert not (tmp_path / "metrics.json").exists()


def test_unknown_class_label_rejected(monkeypatch, tmp_path):
    monkeypatch.delenv("AGRIVISION_DEMO", raising=False)
    _dataset(tmp_path)
    (tmp_path / "unknown").mkdir()
    Image.new("RGB", (3, 3), "red").save(tmp_path / "unknown" / "leaf.png")
    monkeypatch.setattr(ai_model, "require_loaded_model", lambda: (_Model(), _Processor()))
    with pytest.raises(evaluate.EvaluationError, match="not supported"):
        evaluate.run_evaluation(tmp_path, tmp_path / "metrics.json", log_mlflow=False)
    assert not (tmp_path / "metrics.json").exists()


def test_valid_evaluation_writes_genuine_report_and_confusion_matrix(monkeypatch, tmp_path):
    assert _sklearn_metrics.accuracy_score(["fixture"], ["fixture"]) == 1.0
    monkeypatch.delenv("AGRIVISION_DEMO", raising=False)
    _mock_torch(monkeypatch)
    _dataset(tmp_path / "data")
    monkeypatch.setattr(ai_model, "require_loaded_model", lambda: (_Model(), _Processor()))
    monkeypatch.setattr(ai_model, "MODEL_PATH", "fixture-checkpoint")
    monkeypatch.setattr(ai_model, "predict_image", lambda *_args, **_kwargs: pytest.fail("demo-capable API must not be called"))

    report_path = tmp_path / "report.json"
    report = evaluate.run_evaluation(
        tmp_path / "data", report_path, log_mlflow=False, data_origin="test_fixture"
    )
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    dvc_metrics_path = tmp_path / "dvc_metrics.json"
    dvc_metrics = json.loads(dvc_metrics_path.read_text(encoding="utf-8"))

    assert report == saved
    assert report["result_type"] == "test_fixture_evaluation"
    assert report["data_origin"] == "test_fixture"
    assert report["synthetic_data"] is True
    assert report_path.parent == tmp_path
    assert dvc_metrics_path.parent == tmp_path
    assert set(dvc_metrics) == {
        "accuracy", "macro_precision", "macro_recall", "macro_f1", "number_of_evaluated_images"
    }
    assert all(isinstance(value, (int, float)) for value in dvc_metrics.values())
    assert report["model_name"] == "fixture-checkpoint"
    assert report["model_version"] == "fixture-commit"
    assert report["dataset_identity"].startswith("sha256:")
    assert report["number_of_evaluated_images"] == 2
    assert set(("accuracy", "macro_precision", "macro_recall", "macro_f1")) <= report.keys()
    assert set(report["per_class"]) == {"class_a", "class_b"}
    assert report["confusion_matrix"] == {"labels": ["class_a", "class_b"], "matrix": [[1, 0], [1, 0]]}


def test_corrupt_image_rejected(monkeypatch, tmp_path):
    monkeypatch.delenv("AGRIVISION_DEMO", raising=False)
    _dataset(tmp_path)
    (tmp_path / "class_a" / "bad.png").write_bytes(b"not an image")
    monkeypatch.setattr(ai_model, "require_loaded_model", lambda: (_Model(), _Processor()))
    with pytest.raises(evaluate.EvaluationError, match="Invalid or unreadable"):
        evaluate.run_evaluation(tmp_path, tmp_path / "metrics.json", log_mlflow=False)
    assert not (tmp_path / "metrics.json").exists()
