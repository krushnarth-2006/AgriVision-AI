"""Read-only integrity checks for the existing plant identification dataset.

The validator reuses indexed SHA-256 identities and checks referenced paths;
it never hashes, copies, resizes, labels, or rewrites image data or split CSVs.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data/datasets/agri_vision_20k/plant_identification"
OUTPUT = ROOT / "mlops/verification/plant_identification_dataset_validation.json"


def _json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_dataset(dataset_dir: Path = DATASET) -> dict[str, Any]:
    """Validate split metadata, taxonomy mappings, identities, and paths."""
    dataset_dir = dataset_dir.resolve()
    required = (
        "image_index.csv", "train.csv", "validation.csv", "test.csv",
        "class_mapping.json", "plant_counts.csv", "dataset_report.json",
    )
    missing = [name for name in required if not (dataset_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing plant identification dataset files: {', '.join(missing)}")

    mapping = _json(dataset_dir / "class_mapping.json")
    dataset_report = _json(dataset_dir / "dataset_report.json")
    index_rows = _rows(dataset_dir / "image_index.csv")
    index_by_hash: dict[str, str] = {}
    for row in index_rows:
        identity = row.get("sha256", "").strip().lower()
        plant_id = row.get("plant_id", "").strip()
        if len(identity) != 64 or not plant_id:
            raise ValueError("Image index contains a missing or malformed SHA-256 identity or plant ID")
        if identity in index_by_hash:
            raise ValueError(f"Duplicate SHA-256 identity in image_index.csv: {identity}")
        index_by_hash[identity] = plant_id

    classes = mapping.get("classes", [])
    class_ids = [item.get("plant_id") for item in classes]
    if len(classes) != 14 or len(set(class_ids)) != 14:
        raise ValueError("Class mapping must contain exactly 14 unique plant IDs")
    class_indices = [item.get("class_index") for item in classes]
    if class_indices != list(range(14)):
        raise ValueError("Class mapping indices must be ordered from 0 through 13")
    if set(mapping.get("class_to_index", {})) != set(class_ids):
        raise ValueError("class_to_index keys do not match classes")
    catalog = _json(ROOT / "data/plants.json")
    catalog_ids = {plant.get("plant_id") for plant in catalog.get("plants", [])}
    if not set(class_ids).issubset(catalog_ids):
        raise ValueError("Dataset class mapping contains plant IDs absent from the canonical catalogue")

    splits: dict[str, list[dict[str, str]]] = {
        name: _rows(dataset_dir / f"{name}.csv") for name in ("train", "validation", "test")
    }
    split_counts: dict[str, int] = {}
    class_counts: dict[str, dict[str, int]] = {}
    seen_hashes: dict[str, str] = {}
    checked_paths = 0
    root_resolved = ROOT.resolve()
    allowed_class_ids = set(class_ids)
    for split_name, rows in splits.items():
        split_counts[split_name] = len(rows)
        counts: Counter[str] = Counter()
        for row in rows:
            identity = row.get("source_sha256", "").strip().lower()
            plant_id = row.get("plant_id", "").strip()
            image_path = row.get("image_path", "").strip()
            if len(identity) != 64 or not image_path:
                raise ValueError(f"{split_name}.csv contains a missing image path or SHA-256 identity")
            if plant_id not in allowed_class_ids:
                raise ValueError(f"{split_name}.csv contains unmapped plant ID {plant_id!r}")
            if index_by_hash.get(identity) != plant_id:
                raise ValueError(f"Image identity/plant mapping disagrees with image_index.csv: {identity}")
            previous_split = seen_hashes.setdefault(identity, split_name)
            if previous_split != split_name:
                raise ValueError(f"Image identity leaks across {previous_split}/{split_name}: {identity}")
            path = Path(image_path)
            if not path.is_absolute():
                path = ROOT / path
            resolved = path.resolve()
            if not resolved.is_relative_to(root_resolved):
                raise ValueError(f"Image path escapes the project root: {image_path}")
            if not resolved.is_file():
                raise FileNotFoundError(f"Referenced training image does not exist: {image_path}")
            checked_paths += 1
            counts[plant_id] += 1
        if set(counts) != allowed_class_ids:
            raise ValueError(f"{split_name}.csv does not contain every mapped plant class")
        class_counts[split_name] = dict(sorted(counts.items()))

    indexed_hashes = set(index_by_hash)
    if set(seen_hashes) != indexed_hashes:
        raise ValueError("Train/validation/test identities do not exactly cover image_index.csv")
    expected_totals = dataset_report.get("split_totals", {})
    if split_counts != expected_totals:
        raise ValueError("Split CSV row totals disagree with dataset_report.json")
    if len(index_rows) != dataset_report.get("total_images"):
        raise ValueError("image_index.csv total disagrees with dataset_report.json")

    counts_rows = _rows(dataset_dir / "plant_counts.csv")
    counted_plants = {row.get("plant_id"): int(row.get("image_count", "-1")) for row in counts_rows}
    expected_plants = Counter(index_by_hash.values())
    if counted_plants != dict(expected_plants):
        raise ValueError("plant_counts.csv does not match image_index.csv")

    return {
        "report_type": "plant_identification_dataset_integrity",
        "status": "passed",
        "dataset_name": dataset_report.get("dataset_name"),
        "taxonomy_version": mapping.get("plant_taxonomy_version"),
        "image_count": len(index_rows),
        "class_count": len(classes),
        "split_counts": split_counts,
        "class_counts_by_split": class_counts,
        "referenced_paths_checked": checked_paths,
        "unique_indexed_sha256_count": len(indexed_hashes),
        "split_identity_leakage": False,
        "sha256_recomputed": False,
        "source_images_modified": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = validate_dataset(args.dataset_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
