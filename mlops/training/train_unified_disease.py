"""Train/evaluate a new unified PlantVillage disease candidate from the exact proposal splits.

This pipeline never copies or changes source images and never modifies existing model
checkpoints. It refuses stale/invalid manifests and registers only an inactive candidate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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
DATASET = ROOT / "data/datasets/agri_vision_20k"
PROPOSAL = DATASET / "unified_disease_proposal"
CONFIG_PATH = ROOT / "mlops/config/unified_disease_training.yaml"
OUTPUT = DATASET / "unified_disease_model_artifacts"
sys.path.insert(0, str(ROOT / "backend"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config() -> dict[str, Any]:
    import yaml
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Unified disease config must be a YAML object.")
    return config


def validate_dataset(config: dict[str, Any], *, verify_images: bool = True) -> dict[str, Any]:
    """Validate manifest provenance, taxonomy, image readability, splits and groups."""
    manifest_path = ROOT / config["dataset"]["manifest"]
    taxonomy_path = ROOT / config["dataset"]["taxonomy"]
    source_index_path = ROOT / config["dataset"]["source_index"]
    rows = read_csv(manifest_path)
    taxonomy_rows = read_csv(taxonomy_path)
    source_rows = read_csv(source_index_path)
    source_by_hash = {r["sha256"].lower(): r for r in source_rows}
    if len(source_by_hash) != len(source_rows):
        raise ValueError("Source image index contains duplicate SHA-256 identities.")

    classes = [r for r in taxonomy_rows if r["label_type"] in {"disease", "healthy"}]
    class_ids = [r["label_id"] for r in classes]
    if len(classes) != config["dataset"]["expected_classes"] or len(set(class_ids)) != len(class_ids):
        raise ValueError("Taxonomy proposal does not contain exactly 32 unique disease/healthy classes.")
    if any(r["proposal_status"] == "excluded_pending_pest_scope" for r in classes):
        raise ValueError("Pest class may not be part of the unified disease classifier.")

    from disease_taxonomy import get_label
    from plant_taxonomy import load_catalog
    catalog = load_catalog()
    if len(catalog["plants"]) != 17:
        raise ValueError("Canonical plant catalogue must remain at exactly 17 plants.")
    class_map = {r["label_id"]: {"plant_id": r["plant_id"], "display_name": r["display_name"],
                                  "label_type": r["label_type"], "source_label": r["source_label"]}
                 for r in classes}
    for label_id, entry in class_map.items():
        actual = get_label(label_id)
        if actual is None or actual["plant_id"] != entry["plant_id"] or actual["display_name"] != entry["display_name"]:
            raise ValueError(f"Approved disease taxonomy does not match proposal class {label_id}.")

    counts = Counter()
    seen_hashes: set[str] = set()
    group_splits: dict[str, set[str]] = {}
    checked_images = 0
    allowed_splits = {"train", "validation", "test"}
    root = DATASET.resolve()
    from PIL import Image, UnidentifiedImageError
    for row in rows:
        split = row["split"]
        if split == "quarantine_label_conflict":
            if row["review_status"] != "quarantined_conflicting_near_duplicate_labels":
                raise ValueError("Quarantined row has an inconsistent review status.")
            continue
        if row["label_type"] == "pest":
            if split not in {"excluded_pest_scope", "quarantine_label_conflict"}:
                raise ValueError("Pest row was assigned to a disease training split.")
            continue
        if split not in allowed_splits:
            raise ValueError(f"Unexpected disease/healthy split value: {split!r}.")
        if row["proposed_label_id"] not in class_map:
            raise ValueError(f"Manifest row references unknown proposed label {row['proposed_label_id']}.")
        class_info = class_map[row["proposed_label_id"]]
        if row["plant_id"] != class_info["plant_id"] or row["label_type"] != class_info["label_type"]:
            raise ValueError(f"Manifest plant/type does not match taxonomy for {row['proposed_label_id']}.")
        if row["source_revision"] != config["dataset"]["source_revision"]:
            raise ValueError("Manifest source revision differs from the pinned dataset revision.")
        source = source_by_hash.get(row["source_sha256"].lower())
        if source is None:
            raise ValueError("Manifest source hash is missing from the validated PlantVillage index.")
        if (source["relative_path"] != row["source_image_path"] or
                source["original_class_name"] != row["original_source_class"] or
                source["plant_id"] != row["plant_id"] or
                source["source_image_reference"] != row["source_image_reference"]):
            raise ValueError("Manifest source path, label or source reference does not match the indexed source row.")
        image_path = (DATASET / Path(row["source_image_path"].replace("/", os.sep))).resolve()
        if not image_path.is_relative_to(root) or not image_path.is_file():
            raise ValueError(f"Manifest image path is missing or escapes dataset root: {row['source_image_path']}.")
        if row["source_sha256"].lower() in seen_hashes:
            raise ValueError("Duplicate exact image hash appears in disease model splits.")
        seen_hashes.add(row["source_sha256"].lower())
        group_splits.setdefault(row["duplicate_group_id"], set()).add(split)
        counts[(split, row["proposed_label_id"])] += 1
        if verify_images:
            try:
                with Image.open(image_path) as image:
                    image.verify()
            except (OSError, UnidentifiedImageError) as exc:
                raise ValueError(f"Unreadable image in {split}: {row['source_image_path']}") from exc
            checked_images += 1

    split_totals = Counter()
    for (split, _label), n in counts.items():
        split_totals[split] += n
    expected = config["dataset"]["expected_splits"]
    if any(split_totals[s] != expected[s] for s in allowed_splits):
        raise ValueError(f"Manifest split counts differ from approved counts: {dict(split_totals)}.")
    if any(len(splits) != 1 for splits in group_splits.values()):
        raise ValueError("A near-duplicate group crosses train/validation/test.")
    missing = [(s, label) for s in allowed_splits for label in class_ids if counts[(s, label)] == 0]
    if missing:
        raise ValueError(f"Every class must be present in every split; missing entries: {missing}.")
    quarantined = sum(r["split"] == "quarantine_label_conflict" for r in rows)
    pest = sum(r["label_type"] == "pest" for r in rows)
    if quarantined != config["dataset"]["excluded_quarantine_rows"]:
        raise ValueError(f"Expected 149 quarantined rows, found {quarantined}.")
    if pest != config["dataset"]["excluded_pest_rows"]:
        raise ValueError(f"Expected 1,676 pest rows, found {pest}.")
    manifest_digest = sha256(manifest_path)
    return {
        "status": "passed",
        "manifest_path": manifest_path.relative_to(ROOT).as_posix(),
        "manifest_sha256": manifest_digest,
        "source_index_rows": len(source_rows),
        "manifest_rows": len(rows),
        "verified_image_paths_and_decodes": checked_images,
        "classes": len(class_ids),
        "class_ids": class_ids,
        "split_counts": dict(split_totals),
        "class_split_counts": {label: {s: counts[(s, label)] for s in ("train", "validation", "test")} for label in class_ids},
        "quarantined_rows_excluded": quarantined,
        "pest_rows_excluded": pest,
        "duplicate_group_split_leakage": 0,
        "taxonomy_version": catalog["taxonomy_version"],
    }


def build_model(num_classes: int, labels: list[str]):
    from transformers import ResNetConfig, ResNetForImageClassification
    config = ResNetConfig(
        num_labels=num_classes,
        id2label={str(i): label for i, label in enumerate(labels)},
        label2id={label: i for i, label in enumerate(labels)},
        embedding_size=32,
        hidden_sizes=[32, 64, 128, 256],
        depths=[2, 2, 2, 2],
        layer_type="basic",
        downsample_in_first_stage=True,
        problem_type="single_label_classification",
    )
    return ResNetForImageClassification(config)


def make_dataset(torch: Any, rows: list[dict[str, str]], class_to_index: dict[str, int],
                 image_size: int, train: bool):
    import numpy as np
    from PIL import Image, ImageEnhance, ImageOps
    mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)[None, None, :]
    std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)[None, None, :]

    class ImageDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, index: int):
            row = rows[index]
            image_path = DATASET / Path(row["source_image_path"].replace("/", os.sep))
            with Image.open(image_path) as opened:
                image = opened.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
            if train:
                if random.random() < 0.5:
                    image = ImageOps.mirror(image)
                if random.random() < 0.25:
                    image = ImageOps.flip(image)
                if random.random() < 0.5:
                    image = image.rotate(random.uniform(-15, 15), resample=Image.Resampling.BILINEAR)
                if random.random() < 0.5:
                    image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
                    image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
                    image = ImageEnhance.Color(image).enhance(random.uniform(0.85, 1.15))
            array = np.asarray(image, dtype=np.float32) / 255.0
            array = (array - mean) / std
            tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))
            return tensor, class_to_index[row["proposed_label_id"]]

    return ImageDataset()


def evaluate(torch: Any, model: Any, loader: Any, device: Any, labels: list[str]):
    import numpy as np
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    import torch.nn.functional as F
    model.eval()
    truth: list[int] = []
    pred: list[int] = []
    loss_sum = 0.0
    with torch.inference_mode():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(pixel_values=images).logits
            loss_sum += float(F.cross_entropy(logits, targets, reduction="sum").item())
            truth.extend(targets.cpu().tolist())
            pred.extend(logits.argmax(dim=1).cpu().tolist())
    p, r, f, support = precision_recall_fscore_support(
        truth, pred, labels=list(range(len(labels))), average=None, zero_division=0
    )
    macro = precision_recall_fscore_support(
        truth, pred, labels=list(range(len(labels))), average="macro", zero_division=0
    )
    cm = confusion_matrix(truth, pred, labels=list(range(len(labels))))
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_precision": float(macro[0]), "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]), "loss": loss_sum / max(1, len(truth)),
        "evaluated_images": len(truth),
        "per_class": {label: {"precision": float(p[i]), "recall": float(r[i]),
                               "f1": float(f[i]), "support": int(support[i])}
                      for i, label in enumerate(labels)},
        "confusion_matrix": cm.tolist(),
    }


def write_loss_svg(history: list[dict[str, Any]], path: Path) -> None:
    width, height, pad = 900, 480, 55
    series = [("train_loss", "#2864a5"), ("validation_loss", "#d48221")]
    vals = [float(row[key]) for row in history for key, _ in series]
    lo, hi = min(vals), max(vals)
    if hi == lo:
        hi = lo + 1
    def point(i: int, value: float):
        x = pad + i * (width - 2 * pad) / max(1, len(history) - 1)
        y = height - pad - (value - lo) * (height - 2 * pad) / (hi - lo)
        return f"{x:.1f},{y:.1f}"
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="450" y="28" text-anchor="middle" font-family="sans-serif" font-size="18">Unified disease training and validation loss</text>']
    for key, color in series:
        coords = " ".join(point(i, float(row[key])) for i, row in enumerate(history))
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{coords}"/>')
    lines += ['<text x="60" y="455" font-family="sans-serif" font-size="13">Epoch</text>',
              f'<text x="20" y="240" transform="rotate(-90 20 240)" font-family="sans-serif" font-size="13">Loss ({lo:.3f}–{hi:.3f})</text>',
              '<text x="700" y="65" fill="#2864a5" font-family="sans-serif">Train</text>',
              '<text x="760" y="65" fill="#d48221" font-family="sans-serif">Validation</text>', '</svg>']
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(*, register: bool = True, resume_from: Path | None = None,
        resume_epoch: int = 0) -> Path:
    import numpy as np
    import torch
    import yaml
    from PIL import Image
    from transformers import ViTImageProcessor

    cfg = load_config()
    validation = validate_dataset(cfg, verify_images=True)
    data_rows = read_csv(ROOT / cfg["dataset"]["manifest"])
    train_rows = [r for r in data_rows if r["split"] == "train" and r["label_type"] != "pest"]
    val_rows = [r for r in data_rows if r["split"] == "validation" and r["label_type"] != "pest"]
    test_rows = [r for r in data_rows if r["split"] == "test" and r["label_type"] != "pest"]
    taxonomy_rows = [r for r in read_csv(ROOT / cfg["dataset"]["taxonomy"]) if r["label_type"] in {"disease", "healthy"}]
    labels = [r["label_id"] for r in taxonomy_rows]
    class_to_index = {label: i for i, label in enumerate(labels)}
    seed = int(cfg["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    thread_count = min(int(cfg["training"]["cpu_threads"]), os.cpu_count() or 1)
    torch.set_num_threads(thread_count)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch = int(cfg["training"]["batch_size"])
    image_size = int(cfg["training"]["image_size"])
    worker_count = int(cfg["training"]["num_workers"])

    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    run_dir = OUTPUT / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    model_dir = run_dir / "best_model_bundle"
    model_dir.mkdir()
    (run_dir / "dataset_validation_report.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    class_mapping = [{"class_index": i, "label_id": label,
                      "plant_id": next(r["plant_id"] for r in taxonomy_rows if r["label_id"] == label),
                      "label_type": next(r["label_type"] for r in taxonomy_rows if r["label_id"] == label),
                      "display_name": next(r["display_name"] for r in taxonomy_rows if r["label_id"] == label)}
                     for i, label in enumerate(labels)]
    (run_dir / "class_mapping.json").write_text(json.dumps(class_mapping, indent=2) + "\n", encoding="utf-8")

    processor = ViTImageProcessor(
        do_resize=True, size={"height": image_size, "width": image_size},
        do_center_crop=False, do_rescale=True, rescale_factor=1 / 255,
        do_normalize=True, image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )
    processor.save_pretrained(model_dir)
    if resume_from is not None:
        from transformers import ResNetForImageClassification
        model = ResNetForImageClassification.from_pretrained(resume_from, local_files_only=True)
        id2label = model.config.id2label
        checkpoint_labels = [str(id2label[str(i)] if str(i) in id2label else id2label[i])
                             for i in range(len(id2label))]
        if checkpoint_labels != labels:
            raise ValueError("Resume checkpoint class mapping differs from the validated dataset taxonomy.")
        model = model.to(device)
    else:
        model = build_model(len(labels), labels).to(device)
    train_counts = Counter(r["proposed_label_id"] for r in train_rows)
    weights = torch.tensor(
        [np.sqrt(len(train_rows) / (len(labels) * train_counts[label])) for label in labels],
        dtype=torch.float32, device=device,
    )
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["learning_rate"]),
                                  weight_decay=float(cfg["training"]["weight_decay"]))
    train_generator = torch.Generator().manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(
        make_dataset(torch, train_rows, class_to_index, image_size, True), batch_size=batch,
        shuffle=True, num_workers=worker_count, pin_memory=False, generator=train_generator,
    )
    val_loader = torch.utils.data.DataLoader(
        make_dataset(torch, val_rows, class_to_index, image_size, False), batch_size=batch,
        shuffle=False, num_workers=worker_count, pin_memory=False,
    )
    test_loader = torch.utils.data.DataLoader(
        make_dataset(torch, test_rows, class_to_index, image_size, False), batch_size=batch,
        shuffle=False, num_workers=worker_count, pin_memory=False,
    )
    config = {
        **cfg, "device": str(device), "cuda_available": torch.cuda.is_available(),
        "cpu_count": os.cpu_count(), "torch_threads": thread_count,
        "available_ram_gib_at_start": None,
        "preflight_benchmark_batch_size": 32,
        "preflight_benchmark_batch_seconds": 0.28,
        "preflight_estimated_total_minutes": "approximately 3-6 CPU hours for up to 40 epochs; benchmark plus data-loading allowance",
        "training_count": len(train_rows), "validation_count": len(val_rows),
        "test_count": len(test_rows), "classes": labels,
        "manifest_sha256": validation["manifest_sha256"],
        "taxonomy_version": validation["taxonomy_version"],
        "pretrained_weights": False,
    }
    try:
        import psutil
        config["available_ram_gib_at_start"] = round(psutil.virtual_memory().available / 2**30, 2)
    except ImportError:
        pass
    (run_dir / "training_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_validation: dict[str, Any] | None = None
    best_epoch = 0
    stale = 0
    if resume_from is not None:
        prior_run = resume_from.parent
        history_file = prior_run / "training_history.csv"
        best_file = prior_run / "best_validation_metrics.json"
        if not history_file.is_file() or not best_file.is_file():
            raise ValueError("Resume source must have its original training history and best validation metrics.")
        with history_file.open("r", encoding="utf-8", newline="") as source:
            history = list(csv.DictReader(source))
        best_validation = json.loads(best_file.read_text(encoding="utf-8"))
        best_f1 = float(best_validation["macro_f1"])
        best_epoch = int(resume_epoch or max(int(row["epoch"]) for row in history))
        if not best_epoch or best_epoch > max(int(row["epoch"]) for row in history):
            raise ValueError("Resume epoch does not match the saved training history.")
        model.save_pretrained(model_dir, safe_serialization=True)
        (run_dir / "best_validation_metrics.json").write_text(
            json.dumps(best_validation, indent=2) + "\n", encoding="utf-8"
        )
        (run_dir / "resume_metadata.json").write_text(json.dumps({
            "resume_source": str(resume_from.resolve()),
            "resume_epoch": best_epoch,
            "resume_mode": "weights_only; prior optimizer state was not saved",
        }, indent=2) + "\n", encoding="utf-8")
    patience = int(cfg["training"]["early_stopping_patience"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)
    start = time.perf_counter()
    prior_seconds = sum(float(row["seconds"]) for row in history)
    log_path = run_dir / "training_history.csv"
    fields = ["epoch", "train_loss", "validation_loss", "validation_accuracy", "validation_macro_f1", "learning_rate", "seconds"]
    with log_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)
        handle.flush()
        for epoch in range(best_epoch + 1, int(cfg["training"]["max_epochs"]) + 1):
            epoch_start = time.perf_counter()
            model.train()
            total_loss = 0.0
            seen = 0
            for images, targets in train_loader:
                images, targets = images.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(pixel_values=images).logits, targets)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(targets)
                seen += len(targets)
            val = evaluate(torch, model, val_loader, device, labels)
            scheduler.step(val["macro_f1"])
            seconds = time.perf_counter() - epoch_start
            item = {"epoch": epoch, "train_loss": total_loss / max(1, seen),
                    "validation_loss": val["loss"], "validation_accuracy": val["accuracy"],
                    "validation_macro_f1": val["macro_f1"], "learning_rate": optimizer.param_groups[0]["lr"],
                    "seconds": seconds}
            history.append(item)
            writer.writerow(item)
            handle.flush()
            epoch_checkpoint_dir = run_dir / "checkpoints" / f"epoch_{epoch:03d}"
            model.save_pretrained(epoch_checkpoint_dir, safe_serialization=True)
            print(f"epoch={epoch} train_loss={item['train_loss']:.4f} val_loss={val['loss']:.4f} "
                  f"val_accuracy={val['accuracy']:.4f} val_macro_f1={val['macro_f1']:.4f} seconds={seconds:.1f}", flush=True)
            if val["macro_f1"] > best_f1:
                best_f1, best_epoch, stale = val["macro_f1"], epoch, 0
                best_validation = val
                model.save_pretrained(model_dir, safe_serialization=True)
                (run_dir / "best_validation_metrics.json").write_text(json.dumps(val, indent=2) + "\n", encoding="utf-8")
            else:
                stale += 1
                if epoch >= int(cfg["training"]["min_epochs_before_early_stopping"]) and stale >= patience:
                    print("early_stopping=validation_macro_f1", flush=True)
                    break

    train_seconds = prior_seconds + time.perf_counter() - start
    if best_epoch == 0 or not (model_dir / "model.safetensors").is_file():
        raise RuntimeError("Training did not produce a best validation checkpoint.")
    # Reload only the validation-selected best checkpoint, then touch test exactly once.
    from transformers import ResNetForImageClassification
    selected = ResNetForImageClassification.from_pretrained(model_dir, local_files_only=True).to(device)
    test_metrics = evaluate(torch, selected, test_loader, device, labels)
    eval_report = {
        "report_type": "genuine_model_evaluation", "data_origin": "real_dataset",
        "dataset": "PlantVillage color; grouped manifest proposal",
        "test_split": "image_manifest.csv split=test; evaluated after validation-selected checkpoint",
        "model_name": cfg["model"]["architecture"], "model_version": "pending_candidate_registration",
        "taxonomy_version": validation["taxonomy_version"],
        "manifest_sha256": validation["manifest_sha256"],
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluated_images": len(test_rows), "best_epoch_selected_by_validation_macro_f1": best_epoch,
        "training_seconds": train_seconds, "validation_best_macro_f1": best_f1,
        "validation_metrics": {key: value for key, value in (best_validation or {}).items()
                               if key not in {"confusion_matrix", "per_class"}},
        **test_metrics,
    }
    checkpoint = model_dir / "model.safetensors"
    checkpoint_rel = checkpoint.relative_to(ROOT).as_posix()
    checkpoint_digest = sha256(checkpoint)
    eval_report["checkpoint_sha256"] = checkpoint_digest
    version = "candidate-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    eval_report["model_version"] = version
    eval_report["checkpoint"] = checkpoint_rel
    report_path = run_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")
    with (run_dir / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["true\\pred", *labels])
        for label, values in zip(labels, test_metrics["confusion_matrix"]):
            writer.writerow([label, *values])
    write_loss_svg(history, run_dir / "loss_curves.svg")
    config["training_seconds"] = train_seconds
    config["best_epoch"] = best_epoch
    (run_dir / "training_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    # Log one genuine run and all reviewable evidence. Registration is inactive by construction.
    os.environ["MLFLOW_EXPERIMENT_NAME"] = cfg["mlflow"]["experiment_name"]
    os.environ["MLFLOW_TRACKING_URI"] = cfg["mlflow"]["tracking_uri"]
    from mlops.config.mlflow_config import get_tracker
    tracker = get_tracker()
    with tracker.start_run("unified_disease_" + version, tags={
        "task_type": "unified_disease_classification", "model_status": "candidate",
        "data_origin": "real_dataset", "pretrained_weights": "false",
    }) as mlflow_run:
        run_metrics = {f"validation_best_{k}": float(v) for k, v in (best_validation or {}).items()
                       if k in {"accuracy", "macro_precision", "macro_recall", "macro_f1", "loss"}}
        run_metrics.update({f"test_{k}": float(test_metrics[k]) for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "loss")})
        run_metrics.update({"best_epoch": float(best_epoch), "training_seconds": float(train_seconds)})
        tracker.log_params({"architecture": cfg["model"]["architecture"], "pretrained_weights": False,
                            "seed": seed, "image_size": image_size, "batch_size": batch,
                            "max_epochs": cfg["training"]["max_epochs"], "early_stopping_patience": patience,
                            "optimizer": cfg["training"]["optimizer"], "learning_rate": cfg["training"]["learning_rate"],
                            "loss": cfg["training"]["loss"], "manifest_sha256": validation["manifest_sha256"],
                            "taxonomy_version": validation["taxonomy_version"], "num_classes": len(labels),
                            "train_images": len(train_rows), "validation_images": len(val_rows), "test_images": len(test_rows),
                            "device": str(device), "torch_version": torch.__version__})
        tracker.log_metrics(run_metrics)
        for artifact in (checkpoint, report_path, run_dir / "training_config.yaml", run_dir / "training_history.csv",
                         run_dir / "confusion_matrix.csv", run_dir / "loss_curves.svg", run_dir / "class_mapping.json",
                         run_dir / "dataset_validation_report.json", run_dir / "best_validation_metrics.json"):
            tracker.log_artifact(str(artifact), artifact_path="candidate")
        mlflow_run_id = mlflow_run.info.run_id

    registry_entry = None
    if register:
        import model_registry
        from plant_taxonomy import load_catalog
        catalog_version = load_catalog()["taxonomy_version"]
        metrics = {"result_type": "genuine_model_evaluation", "data_origin": "real_dataset",
                   "synthetic_data": False, "number_of_evaluated_images": len(test_rows),
                   "accuracy": test_metrics["accuracy"], "macro_precision": test_metrics["macro_precision"],
                   "macro_recall": test_metrics["macro_recall"], "macro_f1": test_metrics["macro_f1"],
                   "evaluation_report": report_path.relative_to(ROOT).as_posix(),
                   "best_epoch": best_epoch, "training_seconds": train_seconds,
                   "validation_macro_f1": best_f1}
        dataset_version = "PlantVillage-color-unified9-" + validation["manifest_sha256"][:16]
        entry = {
            "model_id": "shared.disease.unified.plantvillage9",
            "task_type": "unified_disease_classification", "model_type": "transformers_image_classifier",
            "plant_id": None, "model_version": version, "taxonomy_version": catalog_version,
            "plant_classes": [], "disease_classes": labels, "dataset_version": dataset_version,
            "metrics": metrics, "architecture": cfg["model"]["architecture"],
            "checkpoint_location": checkpoint_rel, "checkpoint_sha256": checkpoint_digest,
            "model_bundle_location": model_dir.relative_to(ROOT).as_posix(),
            "mlflow_run_id": mlflow_run_id, "approval_status": "candidate",
            "class_mapping_digest": model_registry.class_mapping_digest(labels),
            "registered_by": "unified_disease_training_pipeline",
            "manifest_sha256": validation["manifest_sha256"],
            "training_config": cfg,
        }
        registry_entry = model_registry.register_contract_model(entry)
        eval_report["mlflow_run_id"] = mlflow_run_id
        eval_report["registry_model_id"] = registry_entry["model_id"]
        eval_report["registry_model_version"] = registry_entry["model_version"]
        report_path.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")

    summary = {"status": "completed", "run_directory": run_dir.relative_to(ROOT).as_posix(),
               "device": str(device), "cuda_available": torch.cuda.is_available(),
               "train_images": len(train_rows), "validation_images": len(val_rows),
               "test_images": len(test_rows), "classes": len(labels), "best_epoch": best_epoch,
               "training_seconds": train_seconds, "test_metrics": test_metrics,
               "checkpoint": checkpoint_rel, "checkpoint_sha256": checkpoint_digest,
               "mlflow_run_id": mlflow_run_id,
               "registry_model_id": registry_entry["model_id"] if registry_entry else None,
               "registry_model_version": registry_entry["model_version"] if registry_entry else None,
               "approval_status": "candidate" if registry_entry else None}
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true", help="Validate data without training.")
    parser.add_argument("--no-register", action="store_true", help="Train/log but do not add registry candidate.")
    parser.add_argument("--resume-from", type=Path, help="Resume weights from a saved local model bundle.")
    parser.add_argument("--resume-epoch", type=int, default=0, help="Epoch represented by --resume-from.")
    args = parser.parse_args()
    cfg = load_config()
    if args.validate_only:
        print(json.dumps(validate_dataset(cfg, verify_images=True), indent=2))
        return
    run(register=not args.no_register, resume_from=args.resume_from, resume_epoch=args.resume_epoch)


if __name__ == "__main__":
    main()
