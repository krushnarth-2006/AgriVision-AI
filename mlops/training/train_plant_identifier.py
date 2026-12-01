"""Train and evaluate a compact 14-class plant identifier on CPU.

This module uses only the local, already validated PlantVillage index and its
existing SHA-256 identities. It does not load pretrained weights or download
anything. Validation selects the checkpoint; the test split is used once, at
the end, for the final report.
"""
from __future__ import annotations

import argparse
import csv
import json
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
OUT = DATA / "model_artifacts"
sys.path.insert(0, str(ROOT / "backend"))


def _rows(name: str) -> list[dict[str, str]]:
    with (DATA / name).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _metrics(y_true: list[int], y_pred: list[int], ids: list[str]) -> dict[str, Any]:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(ids))), average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(ids))), average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "per_class": {
            plant_id: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, plant_id in enumerate(ids)
        },
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(ids)))
        ).tolist(),
    }


def build_model(torch: Any, num_classes: int):
    """Small CNN initialized from random weights; no external model is used."""

    nn = torch.nn

    def block(in_ch: int, out_ch: int):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
        )

    class PlantIdentifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                block(3, 16), block(16, 32), block(32, 64), block(64, 96)
            )
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.25), nn.Linear(96, num_classes))

        def forward(self, x):
            return self.classifier(self.pool(self.features(x)))

    return PlantIdentifier()


def _dataset_class(torch: Any, rows: list[dict[str, str]], class_to_index: dict[str, int], train: bool):
    from PIL import Image, ImageOps
    import numpy as np

    class IndexedImages(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, index: int):
            row = rows[index]
            path = ROOT / Path(row["image_path"].replace("/", os.sep))
            with Image.open(path) as im:
                # Decode JPEGs near target size to reduce CPU input overhead.
                im.draft("RGB", (64, 64))
                im = im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
                if train and random.random() < 0.5:
                    im = ImageOps.mirror(im)
                array = np.asarray(im, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(array).permute(2, 0, 1)
            mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[:, None, None]
            std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[:, None, None]
            return (tensor - mean) / std, class_to_index[row["plant_id"]]

    return IndexedImages()


def _predict(torch: Any, model: Any, loader: Any, device: Any) -> tuple[list[int], list[int], float]:
    import torch.nn.functional as F

    y_true: list[int] = []
    y_pred: list[int] = []
    loss_total = 0.0
    seen = 0
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss_total += float(F.cross_entropy(logits, labels, reduction="sum").item())
            seen += len(labels)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(1).cpu().tolist())
    return y_true, y_pred, loss_total / max(seen, 1)


def run_training(*, max_epochs: int = 8, patience: int = 2, batch_size: int = 128) -> Path:
    import numpy as np
    import torch

    if max_epochs < 1 or patience < 1:
        raise ValueError("max_epochs and patience must be positive")
    map_data = json.loads((DATA / "class_mapping.json").read_text(encoding="utf-8"))
    class_to_index = map_data["class_to_index"]
    plant_ids = [item["plant_id"] for item in map_data["classes"]]
    train_rows, val_rows, test_rows = _rows("train.csv"), _rows("validation.csv"), _rows("test.csv")
    for split, rows in (("train", train_rows), ("validation", val_rows), ("test", test_rows)):
        if not rows or {r["plant_id"] for r in rows} != set(plant_ids):
            raise ValueError(f"{split} split is empty or missing a plant class")
        if any(r["plant_id"] not in class_to_index for r in rows):
            raise ValueError(f"{split} contains an unknown plant ID")
    # Prove the splits remain identity-disjoint before any training starts.
    hash_sets = [{r["source_sha256"] for r in rs} for rs in (train_rows, val_rows, test_rows)]
    if any(hash_sets[i] & hash_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("SHA-256 identity leakage detected across dataset splits")

    seed = int(map_data["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = torch.device("cpu")
    train_counts = Counter(r["plant_id"] for r in train_rows)
    weights = torch.tensor(
        [len(train_rows) / (len(plant_ids) * train_counts[pid]) for pid in plant_ids],
        dtype=torch.float32,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    run_dir = OUT / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir.mkdir()
    (run_dir / "class_mapping.json").write_text(
        json.dumps(map_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    config = {
        "architecture": "AgriVisionSmallCNN-v1",
        "initialization": "random_from_scratch",
        "pretrained_weights": False,
        "dataset": "PlantVillage color; local verified index",
        "dataset_directory": str(DATA),
        "taxonomy_version": map_data["plant_taxonomy_version"],
        "seed": seed,
        "input_size": [64, 64],
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "early_stopping_patience": patience,
        "optimizer": "AdamW",
        "learning_rate": 0.001,
        "loss": "class-weighted cross entropy (inverse-frequency weights)",
        "device": "cpu",
        "training_count": len(train_rows),
        "validation_count": len(val_rows),
        "test_count": len(test_rows),
    }
    (run_dir / "training_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    train_loader = torch.utils.data.DataLoader(
        _dataset_class(torch, train_rows, class_to_index, True), batch_size=batch_size,
        shuffle=True, num_workers=0, pin_memory=False,
    )
    val_loader = torch.utils.data.DataLoader(
        _dataset_class(torch, val_rows, class_to_index, False), batch_size=batch_size,
        shuffle=False, num_workers=0,
    )
    model = build_model(torch, len(plant_ids)).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    best_f1 = -1.0
    best_epoch = 0
    stale = 0
    log_path = run_dir / "training_log.csv"
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "validation_loss", "validation_accuracy", "validation_macro_f1", "seconds"])
        writer.writeheader()
        for epoch in range(1, max_epochs + 1):
            epoch_start = time.perf_counter()
            model.train()
            total_loss = 0.0
            total = 0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(images), labels)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(labels)
                total += len(labels)
            yv, pv, val_loss = _predict(torch, model, val_loader, device)
            vm = _metrics(yv, pv, plant_ids)
            duration = time.perf_counter() - epoch_start
            writer.writerow({"epoch": epoch, "train_loss": total_loss / max(total, 1), "validation_loss": val_loss,
                             "validation_accuracy": vm["accuracy"], "validation_macro_f1": vm["macro_f1"], "seconds": duration})
            f.flush()
            print(f"epoch={epoch} train_loss={total_loss/max(total,1):.4f} val_loss={val_loss:.4f} val_accuracy={vm['accuracy']:.4f} val_macro_f1={vm['macro_f1']:.4f} seconds={duration:.1f}", flush=True)
            if vm["macro_f1"] > best_f1:
                best_f1, best_epoch, stale = vm["macro_f1"], epoch, 0
                torch.save({"state_dict": model.state_dict(), "architecture": config["architecture"],
                            "num_classes": len(plant_ids), "class_mapping": map_data,
                            "best_epoch": best_epoch, "validation_metrics": vm}, run_dir / "best_model.pt")
            else:
                stale += 1
                if stale >= patience:
                    print("early_stopping=validation_macro_f1", flush=True)
                    break

    checkpoint = run_dir / "best_model.pt"
    if not checkpoint.is_file():
        raise RuntimeError("No genuine checkpoint was saved")
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(payload["state_dict"])
    test_loader = torch.utils.data.DataLoader(
        _dataset_class(torch, test_rows, class_to_index, False), batch_size=batch_size,
        shuffle=False, num_workers=0,
    )
    yt, yp, test_loss = _predict(torch, model, test_loader, device)
    metrics = _metrics(yt, yp, plant_ids)
    evaluation = {
        "report_type": "genuine_model_evaluation",
        "data_origin": "real_dataset",
        "dataset": "PlantVillage color; local verified dataset split",
        "test_split": "test.csv; read once after validation-selected checkpoint",
        "model_name": "AgriVisionSmallCNN-v1 plant identifier",
        "model_version": "candidate-1",
        "checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
        "taxonomy_version": map_data["plant_taxonomy_version"],
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluated_images": len(test_rows),
        "best_epoch_selected_by_validation_macro_f1": best_epoch,
        "test_loss": test_loss,
        **metrics,
    }
    (run_dir / "evaluation.json").write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
    with (run_dir / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["true\\pred", *plant_ids])
        for plant_id, values in zip(plant_ids, metrics["confusion_matrix"]):
            writer.writerow([plant_id, *values])

    # MLflow uses the configured local file store. If local tracking is unavailable,
    # the checkpoint and JSON/CSV run artifacts remain the authoritative evidence.
    try:
        from mlops.config.mlflow_config import get_tracker
        tracker = get_tracker()
        with tracker.start_run("plant_identification_candidate_1", tags={"model_status": "candidate", "data_origin": "real_dataset"}):
            tracker.log_params({k: str(v)[:500] for k, v in config.items() if k not in {"dataset_directory"}})
            tracker.log_metrics({"test_accuracy": metrics["accuracy"], "test_macro_precision": metrics["macro_precision"],
                                 "test_macro_recall": metrics["macro_recall"], "test_macro_f1": metrics["macro_f1"],
                                 "best_epoch": float(best_epoch), "training_seconds": time.perf_counter() - started})
            tracker.log_artifact(str(checkpoint), "model")
            tracker.log_artifact(str(run_dir / "evaluation.json"), "evaluation")
            tracker.log_artifact(str(run_dir / "training_log.csv"), "training")
        evaluation["mlflow_logged"] = True
    except Exception as exc:  # local artifact generation must not be lost to tracker failure
        evaluation["mlflow_logged"] = False
        evaluation["mlflow_error"] = f"{type(exc).__name__}: {exc}"
        print(f"mlflow_warning={type(exc).__name__}: {exc}", flush=True)
    (run_dir / "evaluation.json").write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"checkpoint": str(checkpoint), "evaluation": str(run_dir / 'evaluation.json'),
                      "training_log": str(log_path), "epochs_completed": epoch,
                      "training_seconds": round(time.perf_counter() - started, 2),
                      "test_metrics": {k: metrics[k] for k in ('accuracy','macro_precision','macro_recall','macro_f1')}}, indent=2), flush=True)
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    checkpoint = run_training(max_epochs=args.max_epochs, patience=args.patience, batch_size=args.batch_size)
    print(f"checkpoint={checkpoint}")


if __name__ == "__main__":
    main()
