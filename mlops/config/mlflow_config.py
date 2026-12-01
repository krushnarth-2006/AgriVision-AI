"""AgriVision AI — MLflow configuration helper.

Usage anywhere in the project:
    from mlops.config.mlflow_config import get_tracker
    tracker = get_tracker()
    with tracker.start_run("inference_eval"):
        tracker.log_params({...})
        tracker.log_metrics({...})
"""
import os
from pathlib import Path
from urllib.parse import quote, unquote

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
PARAMS_FILE = ROOT / "params.yaml"


def _resolve_tracking_uri(configured_uri: str) -> str:
    """Resolve local paths against the project root and keep backend URIs intact.

    MLflow 3 requires a database-backed tracking store. SQLite URIs are made
    absolute so invoking the application from another working directory does
    not create a second, unrelated tracking database.
    """
    value = configured_uri.strip()
    if value.startswith("sqlite:///"):
        database = unquote(value[len("sqlite:///"):])
        database_path = Path(database)
        if not database_path.is_absolute():
            database_path = ROOT / database_path
        database_uri_path = quote(database_path.resolve().as_posix(), safe="/")
        return f"sqlite:///{database_uri_path}"
    if "://" in value:
        return value
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve().as_uri()


def _resolve_artifact_location(configured_location: str) -> str:
    """Keep configured URIs intact and resolve local paths from the project root."""
    if "://" in configured_location:
        return configured_location
    path = Path(configured_location)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve().as_uri()


def _load_params() -> dict:
    if PARAMS_FILE.exists():
        return yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))
    return {}


class MLflowTracker:
    """Thin wrapper around mlflow so the rest of the code stays clean."""

    def __init__(self):
        import mlflow  # imported lazily — not needed if mlflow not installed
        self._mlflow = mlflow
        params = _load_params()
        cfg = params.get("mlflow", {})
        configured_uri = os.getenv(
            "MLFLOW_TRACKING_URI",
            str(cfg.get("tracking_uri", "sqlite:///mlflow.db")),
        )
        self.experiment_name = os.getenv(
            "MLFLOW_EXPERIMENT_NAME",
            cfg.get("experiment_name", "agrivision-crop-disease-detection"),
        )
        mlflow.set_tracking_uri(_resolve_tracking_uri(configured_uri))
        artifact_location = os.getenv(
            "MLFLOW_ARTIFACT_LOCATION", cfg.get("artifact_location", "./mlartifacts")
        )
        artifact_location = _resolve_artifact_location(artifact_location)
        experiment = mlflow.get_experiment_by_name(self.experiment_name)
        if experiment is None:
            mlflow.create_experiment(
                self.experiment_name,
                artifact_location=artifact_location,
            )
        else:
            mlflow.set_experiment(experiment_id=experiment.experiment_id)

    def start_run(self, run_name: str, tags: dict | None = None):
        """Context manager — returns an mlflow ActiveRun."""
        return self._mlflow.start_run(run_name=run_name, tags=tags or {})

    def log_params(self, params: dict):
        self._mlflow.log_params(params)

    def log_metrics(self, metrics: dict, step: int | None = None):
        self._mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, path: str, artifact_path: str | None = None):
        self._mlflow.log_artifact(path, artifact_path=artifact_path)

    def log_dict(self, d: dict, filename: str):
        self._mlflow.log_dict(d, filename)

    def set_tag(self, key: str, value: str):
        self._mlflow.set_tag(key, value)

    @property
    def active_run(self):
        return self._mlflow.active_run()


_tracker: MLflowTracker | None = None


def get_tracker() -> MLflowTracker:
    """Return the singleton tracker (creates it on first call)."""
    global _tracker
    if _tracker is None:
        _tracker = MLflowTracker()
    return _tracker
