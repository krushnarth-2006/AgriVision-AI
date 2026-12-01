from pathlib import Path
from urllib.parse import unquote

from mlops.config.mlflow_config import ROOT, _resolve_artifact_location, _resolve_tracking_uri


def test_sqlite_tracking_uri_resolves_relative_database_to_project_root():
    uri = _resolve_tracking_uri("sqlite:///mlflow.db")

    assert uri.startswith("sqlite:///")
    assert "mlflow.db" in uri
    assert Path(ROOT, "mlflow.db").resolve().as_posix() in unquote(uri)


def test_sqlite_tracking_uri_preserves_absolute_database_path(tmp_path):
    database = tmp_path / "tracking.db"
    uri = _resolve_tracking_uri(f"sqlite:///{database.as_posix()}")

    assert uri.startswith("sqlite:///")
    assert "tracking.db" in uri
    assert str(tmp_path.name) in unquote(uri)


def test_mlflow_artifact_uri_is_preserved_for_container_shared_storage():
    uri = _resolve_artifact_location("file:///mlruns/artifacts")

    assert uri == "file:///mlruns/artifacts"


def test_relative_mlflow_artifact_path_resolves_from_project_root():
    uri = _resolve_artifact_location("./mlartifacts")

    assert uri == (ROOT / "mlartifacts").resolve().as_uri()
