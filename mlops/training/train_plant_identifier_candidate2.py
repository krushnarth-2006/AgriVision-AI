"""Train and evaluate a separate Candidate-2 without changing Candidate-1.

Only the saved train/validation assignments are read before validation selects
the checkpoint. The test split is first opened after that selection is locked.
All model and evaluation files are written to a new run-specific directory.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/datasets/agri_vision_20k/plant_identification"
RUNS = DATA / "model_artifacts"
CONFIG = ROOT / "mlops/config/plant_identifier_candidate2.yaml"
ARCHITECTURE = "AgriVisionPlantResNet18Small-128-v2"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _build_model(num_classes: int, class_ids: list[str]):
    from transformers import ResNetConfig, ResNetForImageClassification

    config = ResNetConfig(
        num_labels=num_classes,
        id2label={str(i): class_id for i, class_id in enumerate(class_ids)},
        label2id={class_id: i for i, class_id in enumerate(class_ids)},
        embedding_size=32,
        hidden_sizes=[32, 64, 128, 256],
        depths=[2, 2, 2, 2],
        layer_type="basic",
        downsample_in_first_stage=True,
        problem_type="single_label_classification",
    )
    return ResNetForImageClassification(config)


def _dataset(torch: Any, rows: list[dict[str, str]], class_to_index: dict[str, int],
             image_size: int, *, augment: bool, augmentation: dict[str, Any]):
    import numpy as np
    from PIL import Image, ImageEnhance, ImageOps

    mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)[None, None, :]
    std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)[None, None, :]

    class IndexedImages(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, index: int):
            row = rows[index]
            path = Path(row["image_path"])
            if not path.is_absolute():
                path = ROOT / path
            with Image.open(path) as opened:
                image = opened.convert("RGB").resize(
                    (image_size, image_size), Image.Resampling.BILINEAR
                )
            if augment:
                if random.random() < float(augmentation["horizontal_flip_probability"]):
                    image = ImageOps.mirror(image)
                if random.random() < float(augmentation["vertical_flip_probability"]):
                    image = ImageOps.flip(image)
                rotation = float(augmentation["rotation_degrees"])
                if rotation and random.random() < 0.4:
                    image = image.rotate(random.uniform(-rotation, rotation), resample=Image.Resampling.BILINEAR)
                if random.random() < float(augmentation["photometric_probability"]):
                    low, high = augmentation["brightness_contrast_color_range"]
                    image = ImageEnhance.Brightness(image).enhance(random.uniform(low, high))
                    image = ImageEnhance.Contrast(image).enhance(random.uniform(low, high))
                    image = ImageEnhance.Color(image).enhance(random.uniform(low, high))
            array = np.asarray(image, dtype=np.float32) / 255.0
            array = (array - mean) / std
            tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))
            return tensor, class_to_index[row["plant_id"]]

    return IndexedImages()


def _candidate1_dataset(torch: Any, rows: list[dict[str, str]], class_to_index: dict[str, int]):
    """Candidate-1's exact saved inference preprocessing, used only for comparison."""
    import numpy as np
    from PIL import Image

    mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[:, None, None]
    std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[:, None, None]

    class Candidate1Images(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, index: int):
            row = rows[index]
            path = Path(row["image_path"])
            if not path.is_absolute():
                path = ROOT / path
            with Image.open(path) as image:
                image.draft("RGB", (64, 64))
                image = image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
                array = np.asarray(image, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)
            return (tensor - mean) / std, class_to_index[row["plant_id"]]

    return Candidate1Images()


def _logits(model: Any, loader: Any, *, transformers_model: bool, device: Any):
    import torch

    all_logits: list[Any] = []
    all_targets: list[Any] = []
    model.eval()
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device)
            output = model(pixel_values=images).logits if transformers_model else model(images)
            all_logits.append(output.cpu())
            all_targets.append(targets.cpu())
    return torch.cat(all_logits), torch.cat(all_targets)


def _calibration(logits: Any, targets: Any, *, bins: int = 15) -> dict[str, float]:
    import torch
    import torch.nn.functional as F

    probs = torch.softmax(logits, dim=1)
    confidence, prediction = probs.max(dim=1)
    correct = prediction.eq(targets)
    ece = torch.zeros((), dtype=torch.float64)
    for bin_index in range(bins):
        low = bin_index / bins
        high = (bin_index + 1) / bins
        mask = (confidence >= low) & ((confidence < high) if bin_index < bins - 1 else (confidence <= high))
        if mask.any():
            ece += mask.double().mean() * (confidence[mask].double().mean() - correct[mask].double().mean()).abs()
    one_hot = F.one_hot(targets, num_classes=logits.shape[1]).to(probs.dtype)
    return {
        "ece_15_bins": float(ece.item()),
        "multiclass_brier_score": float(((probs - one_hot) ** 2).sum(dim=1).mean().item()),
        "nll": float(F.cross_entropy(logits, targets).item()),
    }


def _fit_temperature(logits: Any, targets: Any) -> float:
    """Fit one scalar temperature on validation logits only."""
    from scipy.optimize import minimize_scalar
    import torch.nn.functional as F

    def objective(value: float) -> float:
        return float(F.cross_entropy(logits / value, targets).item())

    fit = minimize_scalar(objective, bounds=(0.05, 20.0), method="bounded", options={"xatol": 1e-4})
    return float(fit.x)


def _metrics(logits: Any, targets: Any, class_ids: list[str], *, temperature: float = 1.0) -> dict[str, Any]:
    import numpy as np
    import torch
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    calibrated_logits = logits / temperature
    predicted = calibrated_logits.argmax(dim=1).numpy()
    truth = targets.numpy()
    p, r, f, support = precision_recall_fscore_support(
        truth, predicted, labels=list(range(len(class_ids))), average=None, zero_division=0
    )
    macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(
        truth, predicted, labels=list(range(len(class_ids))), average="macro", zero_division=0
    )
    matrix = confusion_matrix(truth, predicted, labels=list(range(len(class_ids))))
    per_class = {
        class_id: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                   "support": int(support[i])}
        for i, class_id in enumerate(class_ids)
    }
    result = {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f),
        "evaluated_images": int(len(truth)),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "calibration": _calibration(calibrated_logits, targets),
        "temperature": float(temperature),
    }
    if not np.isfinite(result["accuracy"]):
        raise ValueError("Evaluation produced a non-finite accuracy.")
    return result


def _evaluate_candidate1(torch: Any, rows: list[dict[str, str]], class_ids: list[str], batch_size: int):
    sys.path.insert(0, str(ROOT / "backend"))
    from plant_identifier import plant_identifier

    plant_identifier.load()
    if plant_identifier._class_ids != class_ids:
        raise ValueError("Candidate-1 class mapping does not match Candidate-2/data mapping.")
    torch.set_num_threads(6)
    loader = torch.utils.data.DataLoader(
        _candidate1_dataset(torch, rows, {class_id: i for i, class_id in enumerate(class_ids)}),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )
    logits, targets = _logits(plant_identifier._model, loader, transformers_model=False,
                              device=torch.device("cpu"))
    return logits, targets


def _save_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run() -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    import yaml

    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    train_cfg = config["training"]
    seed = int(train_cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(int(train_cfg["cpu_threads"]))
    device = torch.device("cpu")

    mapping_path = DATA / config["dataset"]["class_mapping"]
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    class_ids = [item["plant_id"] for item in sorted(mapping["classes"], key=lambda x: x["class_index"])]
    if len(class_ids) != 14 or mapping["class_to_index"] != {key: i for i, key in enumerate(class_ids)}:
        raise ValueError("Candidate-2 requires the exact existing ordered 14-class mapping.")

    # Only these two saved split files are opened before model selection.
    train_rows = _read_csv(DATA / config["dataset"]["train_split"])
    validation_rows = _read_csv(DATA / config["dataset"]["validation_split"])
    expected_train = int(config["dataset"]["expected_train_images"])
    expected_val = int(config["dataset"]["expected_validation_images"])
    if len(train_rows) != expected_train or len(validation_rows) != expected_val:
        raise ValueError("Existing train/validation split counts differ from the recorded dataset report.")
    allowed = set(class_ids)
    if any(row["plant_id"] not in allowed for row in train_rows + validation_rows):
        raise ValueError("Train/validation split contains a class outside the existing mapping.")
    if {row["plant_id"] for row in train_rows} != allowed or {row["plant_id"] for row in validation_rows} != allowed:
        raise ValueError("Train/validation split is missing one of the existing plant classes.")
    train_hashes = {row["source_sha256"] for row in train_rows}
    val_hashes = {row["source_sha256"] for row in validation_rows}
    if train_hashes & val_hashes:
        raise ValueError("Existing train/validation SHA-256 identities overlap.")

    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    model_dir = run_dir / "model"
    model_dir.mkdir()
    (run_dir / "class_mapping.json").write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    runtime_config = {
        **config,
        "run_id": run_id,
        "device": "cpu",
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "train_count": len(train_rows),
        "validation_count": len(validation_rows),
        "train_sha256_set_digest": hashlib.sha256("\n".join(sorted(train_hashes)).encode()).hexdigest(),
        "validation_sha256_set_digest": hashlib.sha256("\n".join(sorted(val_hashes)).encode()).hexdigest(),
        "test_split_opened_before_selection": False,
        "pretrained_weights": False,
    }
    _save_json(run_dir / "training_config.json", runtime_config)

    model = _build_model(len(class_ids), class_ids).to(device)
    train_counts = Counter(row["plant_id"] for row in train_rows)
    exponent = float(train_cfg["class_weight_exponent"])
    class_weights = torch.tensor(
        [(len(train_rows) / (len(class_ids) * train_counts[class_id])) ** exponent for class_id in class_ids],
        dtype=torch.float32,
    )
    class_weights /= class_weights.mean()
    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=float(train_cfg["label_smoothing"]),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1,
    )
    class_to_index = {class_id: i for i, class_id in enumerate(class_ids)}
    train_loader = torch.utils.data.DataLoader(
        _dataset(torch, train_rows, class_to_index, int(train_cfg["image_size"]),
                 augment=True, augmentation=train_cfg["augmentation"]),
        batch_size=int(train_cfg["batch_size"]), shuffle=True, num_workers=int(train_cfg["num_workers"]),
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = torch.utils.data.DataLoader(
        _dataset(torch, validation_rows, class_to_index, int(train_cfg["image_size"]),
                 augment=False, augmentation=train_cfg["augmentation"]),
        batch_size=int(train_cfg["batch_size"]), shuffle=False, num_workers=0,
    )

    best_macro_f1 = -1.0
    best_epoch = 0
    stale = 0
    history: list[dict[str, Any]] = []
    best_path = run_dir / "best_model.pt"
    start = time.perf_counter()
    min_epochs = int(train_cfg["min_epochs"])
    max_epochs = int(train_cfg["max_epochs"])
    patience = int(train_cfg["early_stopping_patience"])
    for epoch in range(1, max_epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        total_loss = 0.0
        seen = 0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(pixel_values=images).logits
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(targets)
            seen += len(targets)
        val_logits, val_targets = _logits(model, validation_loader, transformers_model=True, device=device)
        val_metrics = _metrics(val_logits, val_targets, class_ids)
        scheduler.step(val_metrics["macro_f1"])
        duration = time.perf_counter() - epoch_start
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(1, seen),
            "validation_loss": float(F.cross_entropy(val_logits, val_targets).item()),
            "validation_accuracy": val_metrics["accuracy"],
            "validation_macro_f1": val_metrics["macro_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": duration,
        }
        history.append(row)
        with (run_dir / "training_history.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
            writer.writerows(history)
        improved = val_metrics["macro_f1"] > best_macro_f1
        if improved:
            best_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            stale = 0
            payload = {
                "state_dict": model.state_dict(),
                "architecture": ARCHITECTURE,
                "num_classes": len(class_ids),
                "class_mapping": mapping,
                "best_epoch": epoch,
                "validation_metrics": val_metrics,
                "input_size": int(train_cfg["image_size"]),
                "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
            }
            temporary = best_path.with_suffix(".tmp")
            torch.save(payload, temporary)
            temporary.replace(best_path)
        else:
            stale += 1
        print(
            f"epoch={epoch} train_loss={row['train_loss']:.4f} val_loss={row['validation_loss']:.4f} "
            f"val_accuracy={row['validation_accuracy']:.4f} val_macro_f1={row['validation_macro_f1']:.4f} "
            f"best_epoch={best_epoch} stale={stale} seconds={duration:.1f}",
            flush=True,
        )
        if epoch >= min_epochs and stale >= patience:
            print("early_stopping=validation_macro_f1", flush=True)
            break

    if not best_path.is_file():
        raise RuntimeError("No validation-selected Candidate-2 checkpoint was written.")
    # The selection is locked before the test split is read.
    payload = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["state_dict"], strict=True)
    best_val_logits, val_targets = _logits(model, validation_loader, transformers_model=True, device=device)
    temperature = _fit_temperature(best_val_logits, val_targets)
    val_metrics_raw = _metrics(best_val_logits, val_targets, class_ids)
    val_metrics_calibrated = _metrics(best_val_logits, val_targets, class_ids, temperature=temperature)
    selection = {
        "status": "validation_selected_test_not_yet_opened",
        "best_epoch": best_epoch,
        "selection_metric": "validation_macro_f1",
        "best_validation_macro_f1": best_macro_f1,
        "temperature_fitted_on_validation_only": temperature,
    }
    _save_json(run_dir / "selection.json", selection)

    # Candidate-1 validation calibration is computed after Candidate-2 selection,
    # and neither model is selected using Candidate-1 or Candidate-2 test results.
    c1_val_logits, c1_val_targets = _evaluate_candidate1(torch, validation_rows, class_ids,
                                                         int(train_cfg["batch_size"]))
    c1_temperature = _fit_temperature(c1_val_logits, c1_val_targets)
    validation_report = {
        "report_type": "genuine_validation_evaluation",
        "data_origin": "real_dataset",
        "split": "validation.csv",
        "evaluated_images": len(validation_rows),
        "taxonomy_version": mapping["plant_taxonomy_version"],
        "candidate1": {
            "model_version": "candidate-1",
            "metrics": _metrics(c1_val_logits, c1_val_targets, class_ids),
            "temperature_fitted_on_validation": c1_temperature,
            "calibrated_metrics": _metrics(c1_val_logits, c1_val_targets, class_ids,
                                            temperature=c1_temperature),
        },
        "candidate2": {
            "model_version": "candidate-2",
            "metrics": val_metrics_raw,
            "temperature_fitted_on_validation": temperature,
            "calibrated_metrics": val_metrics_calibrated,
        },
    }
    _save_json(run_dir / "validation_report.json", validation_report)

    # Only now load test.csv. It is used once for final comparison, never tuning.
    test_rows = _read_csv(DATA / config["dataset"]["test_split"])
    if len(test_rows) != int(config["dataset"]["expected_test_images"]):
        raise ValueError("Existing test split count differs from the recorded dataset report.")
    test_hashes = {row["source_sha256"] for row in test_rows}
    if test_hashes & (train_hashes | val_hashes):
        raise ValueError("Saved test split SHA-256 identities overlap train/validation.")
    if {row["plant_id"] for row in test_rows} != allowed:
        raise ValueError("Saved test split does not contain exactly the existing 14 classes.")

    test_loader_c2 = torch.utils.data.DataLoader(
        _dataset(torch, test_rows, class_to_index, int(train_cfg["image_size"]),
                 augment=False, augmentation=train_cfg["augmentation"]),
        batch_size=int(train_cfg["batch_size"]), shuffle=False, num_workers=0,
    )
    c2_test_logits, test_targets = _logits(model, test_loader_c2, transformers_model=True, device=device)
    c1_test_logits, c1_test_targets = _evaluate_candidate1(torch, test_rows, class_ids,
                                                          int(train_cfg["batch_size"]))
    if not torch.equal(test_targets, c1_test_targets):
        raise ValueError("Candidate-1 and Candidate-2 test row ordering/labels differ.")
    test_report = {
        "report_type": "genuine_model_evaluation",
        "data_origin": "real_dataset",
        "synthetic_data": False,
        "model_version": "candidate-2",
        "checkpoint": best_path.relative_to(ROOT).as_posix(),
        "split": "test.csv",
        "test_set_opened_after_candidate2_selection": True,
        "test_evaluated_for_selection_or_tuning": False,
        "taxonomy_version": mapping["plant_taxonomy_version"],
        "evaluated_images": len(test_rows),
        "class_ids": class_ids,
        "candidate1": {
            "model_version": "candidate-1",
            **_metrics(c1_test_logits, c1_test_targets, class_ids),
            "temperature_fitted_on_validation": c1_temperature,
            "calibrated_metrics": _metrics(c1_test_logits, c1_test_targets, class_ids,
                                            temperature=c1_temperature),
            "existing_saved_test_metrics": json.loads((
                DATA / "model_artifacts/run_20261129_195943/evaluation.json"
            ).read_text(encoding="utf-8")),
        },
        "candidate2": {
            "model_version": "candidate-2",
            "checkpoint": best_path.relative_to(ROOT).as_posix(),
            **_metrics(c2_test_logits, test_targets, class_ids),
            "temperature_fitted_on_validation": temperature,
            "calibrated_metrics": _metrics(c2_test_logits, test_targets, class_ids,
                                            temperature=temperature),
        },
    }
    # Top-level metrics are the registry contract; keep them aligned with the
    # uncalibrated Candidate-2 scores while retaining calibrated scores below.
    test_report.update({
        key: test_report["candidate2"][key]
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")
    })
    _save_json(run_dir / "evaluation_report.json", test_report)
    with (run_dir / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["true\\pred", *class_ids])
        for class_id, values in zip(class_ids, test_report["candidate2"]["confusion_matrix"]):
            writer.writerow([class_id, *values])

    training_seconds = time.perf_counter() - start
    checkpoint_sha = _sha256(best_path)
    evaluation_summary = test_report["candidate2"]
    c2_metrics = {
        "result_type": "genuine_model_evaluation",
        "data_origin": "real_dataset",
        "synthetic_data": False,
        "number_of_evaluated_images": len(test_rows),
        "accuracy": evaluation_summary["accuracy"],
        "macro_precision": evaluation_summary["macro_precision"],
        "macro_recall": evaluation_summary["macro_recall"],
        "macro_f1": evaluation_summary["macro_f1"],
        "per_class": evaluation_summary["per_class"],
        "evaluation_report": (run_dir / "evaluation_report.json").relative_to(ROOT).as_posix(),
    }

    # A separate MLflow experiment/run; no disease experiment or prior run is changed.
    from mlops.config.mlflow_config import _resolve_tracking_uri
    import mlflow

    mlflow.set_tracking_uri(_resolve_tracking_uri(config["mlflow"]["tracking_uri"]))
    mlflow.set_experiment(config["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name=f"plant_identifier_candidate2_{run_id}", tags={
        "task": "plant_identification", "model_status": "candidate",
        "data_origin": "real_dataset", "model_version": "candidate-2",
    }) as active_run:
        mlflow_run_id = active_run.info.run_id
        mlflow.log_params({
            "architecture": ARCHITECTURE,
            "initialization": "random_from_scratch",
            "pretrained_weights": False,
            "seed": seed,
            "input_size": 128,
            "batch_size": int(train_cfg["batch_size"]),
            "min_epochs": min_epochs,
            "max_epochs": max_epochs,
            "early_stopping_patience": patience,
            "optimizer": "AdamW",
            "loss": "sqrt_inverse_frequency_weighted_cross_entropy_label_smoothing_0.02",
            "dataset_version": "PlantVillage-color-9e97599868962bd0079b8db4b7f1efa9185fa1e7-seed-20261129-v1",
            "taxonomy_version": mapping["plant_taxonomy_version"],
            "train_images": len(train_rows),
            "validation_images": len(validation_rows),
            "test_images": len(test_rows),
            "validation_selection_metric": "macro_f1",
            "temperature_fit_split": "validation",
        })
        for prefix, values in (("validation", validation_report["candidate2"]["calibrated_metrics"]),
                               ("test", test_report["candidate2"]["calibrated_metrics"])):
            mlflow.log_metrics({
                f"{prefix}_accuracy": values["accuracy"],
                f"{prefix}_macro_precision": values["macro_precision"],
                f"{prefix}_macro_recall": values["macro_recall"],
                f"{prefix}_macro_f1": values["macro_f1"],
                f"{prefix}_ece_15_bins": values["calibration"]["ece_15_bins"],
                f"{prefix}_multiclass_brier_score": values["calibration"]["multiclass_brier_score"],
                f"{prefix}_nll": values["calibration"]["nll"],
            })
        mlflow.log_metric("best_epoch", float(best_epoch))
        mlflow.log_metric("training_seconds", training_seconds)
        for artifact in (best_path, run_dir / "class_mapping.json", run_dir / "training_config.json",
                         run_dir / "training_history.csv", run_dir / "selection.json",
                         run_dir / "validation_report.json", run_dir / "evaluation_report.json",
                         run_dir / "confusion_matrix.csv"):
            mlflow.log_artifact(str(artifact), artifact_path="candidate2")

    (run_dir / "evaluation_report.json").write_text(
        json.dumps(test_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    model_record = {
        "model_id": config["registry"]["model_id"],
        "task_type": "plant_identification",
        "model_type": "pytorch_state_dict",
        "plant_id": None,
        "model_version": config["registry"]["model_version"],
        "taxonomy_version": mapping["plant_taxonomy_version"],
        "plant_classes": class_ids,
        "disease_classes": [],
        "dataset_version": "PlantVillage-color-9e97599868962bd0079b8db4b7f1efa9185fa1e7-seed-20261129-v1",
        "metrics": c2_metrics,
        "checkpoint_location": best_path.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": checkpoint_sha,
        "mlflow_run_id": mlflow_run_id,
        "approval_status": "candidate",
        "class_mapping_digest": hashlib.sha256(
            json.dumps(class_ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "architecture": ARCHITECTURE,
        "registered_by": "plant_identifier_candidate2_training_pipeline",
    }
    sys.path.insert(0, str(ROOT / "backend"))
    import model_registry
    registered = model_registry.register_contract_model(model_record)
    model_registry.validate_model_record(registered)
    model_registry._verify_evaluation(registered["metrics"], registered)
    model_registry._verify_model_artifact(registered)

    summary = {
        "status": "completed",
        "run_directory": run_dir.relative_to(ROOT).as_posix(),
        "device": "cpu",
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "training_seconds": training_seconds,
        "checkpoint": best_path.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": checkpoint_sha,
        "mlflow_experiment": config["mlflow"]["experiment_name"],
        "mlflow_run_id": mlflow_run_id,
        "registry_model_id": registered["model_id"],
        "registry_model_version": registered["model_version"],
        "registry_status": registered["approval_status"],
        "candidate1_test": test_report["candidate1"],
        "candidate2_test": test_report["candidate2"],
        "test_evaluated_after_selection": True,
        "model_registry_approval_transition_performed": False,
    }
    _save_json(run_dir / "run_summary.json", summary)
    with mlflow.start_run(run_id=mlflow_run_id):
        mlflow.log_artifact(str(run_dir / "run_summary.json"), artifact_path="candidate2")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    run()
