"""Build an optimized, provenance-preserving training set from validated labels.

This script reuses the SHA-256 values and duplicate decisions in the existing
PlantVillage index. It never hashes source images or modifies raw/indexed data.
Only taxonomy-compatible, disease-labeled and healthy-labeled images are copied.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[2]
sys_path = str(ROOT / "backend")
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)

from disease_taxonomy import get_label  # noqa: E402
from plant_taxonomy import load_catalog  # noqa: E402

DATASET = ROOT / "data" / "datasets" / "agri_vision_20k"
INDEX = DATASET / "processed" / "image_index.csv"
REJECTED = DATASET / "processed" / "rejected_files.csv"
OUTPUT = DATASET / "training_clean"
STAGING = DATASET / ".training_clean.tmp"
TARGET_SIZE = (224, 224)
JPEG_QUALITY = 85


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _tree_bytes(path: Path) -> int:
    total = 0
    for directory, _, filenames in os.walk(path):
        for filename in filenames:
            try:
                total += (Path(directory) / filename).stat().st_size
            except OSError:
                continue
    return total


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_rows() -> list[dict[str, str]]:
    with INDEX.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def build_dataset() -> dict[str, Any]:
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError(f"Refusing to overwrite existing output or staging directory: {OUTPUT}")
    if not INDEX.is_file() or not REJECTED.is_file():
        raise FileNotFoundError("Expected validated image_index.csv and rejected_files.csv are required.")

    baseline_bytes = _tree_bytes(DATASET)
    rows = _read_rows()
    plants = {plant["plant_id"]: plant for plant in load_catalog()["plants"]}
    invalid_rows: list[dict[str, Any]] = []
    clean_rows: list[dict[str, Any]] = []
    source_bytes = 0
    output_bytes = 0
    label_counts: Counter[str] = Counter()
    plant_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    exclusions: Counter[str] = Counter()
    seen_hashes: set[str] = set()

    STAGING.mkdir(parents=True)
    (STAGING / "images").mkdir()
    for number, row in enumerate(rows, 1):
        relpath = row.get("relative_path", "")
        source = (DATASET / relpath).resolve()
        if not source.is_relative_to(DATASET.resolve()):
            invalid_rows.append({"relative_path": relpath, "reason": "path_outside_dataset_root"})
            continue
        if not source.is_file():
            invalid_rows.append({"relative_path": relpath, "reason": "missing_source_path"})
            continue

        plant_id = row.get("plant_id", "")
        label_id = row.get("disease_label_id", "")
        if not plant_id or not label_id:
            exclusions["unresolved_label"] += 1
            continue
        plant = plants.get(plant_id)
        label = get_label(label_id)
        if not plant or not label or label.get("plant_id") != plant_id:
            exclusions["incompatible_taxonomy_label"] += 1
            invalid_rows.append({"relative_path": relpath, "reason": "plant_label_mapping_mismatch",
                                 "plant_id": plant_id, "disease_label_id": label_id})
            continue

        source_hash = row.get("sha256", "").lower()
        if len(source_hash) != 64 or any(char not in "0123456789abcdef" for char in source_hash):
            exclusions["invalid_existing_sha256_reference"] += 1
            invalid_rows.append({"relative_path": relpath, "reason": "invalid_existing_sha256_reference"})
            continue
        if source_hash in seen_hashes:
            exclusions["duplicate_sha256_in_index"] += 1
            invalid_rows.append({"relative_path": relpath, "reason": "duplicate_sha256_in_index",
                                 "sha256": source_hash})
            continue
        seen_hashes.add(source_hash)
        source_bytes += source.stat().st_size

        label_type = "healthy" if label_id.startswith("health.") else "disease"
        relative_output = Path("images") / plant_id / label_type / label_id / f"{source_hash}.jpg"
        destination = STAGING / relative_output
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with Image.open(source) as image:
                image.load()
                converted = image.convert("RGB")
                converted = converted.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
                converted.save(destination, format="JPEG", quality=JPEG_QUALITY, optimize=True)
                converted.close()
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            invalid_rows.append({"relative_path": relpath,
                                 "reason": f"unreadable_image:{type(exc).__name__}"})
            exclusions["unreadable_labeled_image"] += 1
            continue

        output_bytes += destination.stat().st_size
        label_counts[label_id] += 1
        plant_counts[plant_id] += 1
        type_counts[label_type] += 1
        clean_rows.append({
            "relative_path": relative_output.as_posix(),
            "source_relative_path": relpath,
            "source_sha256": source_hash,
            "plant_id": plant_id,
            "display_name": plant["display_name"],
            "disease_label_id": label_id,
            "label_type": label_type,
            "original_class_name": row.get("original_class_name", ""),
            "source_dataset": row.get("source_dataset", ""),
            "source_image_reference": row.get("source_image_reference", ""),
            "license_reference": row.get("license_reference", ""),
            "source_image_format": row.get("image_format", ""),
            "source_width": row.get("image_width", ""),
            "source_height": row.get("image_height", ""),
            "training_format": "jpeg",
            "training_width": TARGET_SIZE[0],
            "training_height": TARGET_SIZE[1],
            "training_relative_path": (Path("training_clean") / relative_output).as_posix(),
        })
        if number % 1000 == 0:
            print(f"Checked {number}/{len(rows)} index rows; copied {len(clean_rows)} labeled images.", flush=True)

    _write_csv(STAGING / "image_index.csv", clean_rows, list(clean_rows[0]) if clean_rows else [
        "relative_path", "source_relative_path", "source_sha256", "plant_id", "display_name",
        "disease_label_id", "label_type", "original_class_name", "source_dataset",
        "source_image_reference", "license_reference", "source_image_format", "source_width",
        "source_height", "training_format", "training_width", "training_height", "training_relative_path",
    ])
    plant_count_rows = [{"plant_id": pid, "display_name": plants[pid]["display_name"], "images": count}
                        for pid, count in sorted(plant_counts.items())]
    disease_count_rows = [{"disease_label_id": lid, "label_type": "healthy" if lid.startswith("health.") else "disease",
                           "plant_id": get_label(lid)["plant_id"], "images": count}
                          for lid, count in sorted(label_counts.items())]
    _write_csv(STAGING / "plant_counts.csv", plant_count_rows, ["plant_id", "display_name", "images"])
    _write_csv(STAGING / "disease_counts.csv", disease_count_rows,
               ["disease_label_id", "label_type", "plant_id", "images"])
    _write_csv(STAGING / "invalid_images.csv", invalid_rows,
               ["relative_path", "reason", "plant_id", "disease_label_id", "sha256"])

    duplicate_rows: list[dict[str, Any]] = []
    with REJECTED.open(encoding="utf-8", newline="") as stream:
        for duplicate in csv.DictReader(stream):
            if duplicate.get("reason") == "exact_duplicate":
                duplicate_rows.append({**duplicate, "source_dataset": "PlantVillage",
                    "duplicate_relative_path": (Path("raw/plantvillage/extracted") / duplicate["relative_path"]).as_posix(),
                    "canonical_relative_path": (Path("raw/plantvillage/extracted") / duplicate["duplicate_of"]).as_posix(),
                    "removed": False})
    _write_csv(STAGING / "duplicate_report.csv", duplicate_rows,
               ["source_dataset", "duplicate_relative_path", "canonical_relative_path", "reason",
                "sha256", "removed"])

    source_summary: dict[str, dict[str, Any]] = {}
    for item in clean_rows:
        source_summary[item["source_dataset"]] = {
            "source_image_reference": item["source_image_reference"].split(":raw/", 1)[0],
            "license_reference": item["license_reference"],
        }
    source_manifest = {
        "dataset_name": "AgriVision-20K training_clean",
        "generated_at": _now(),
        "plant_taxonomy_version": load_catalog()["taxonomy_version"],
        "disease_taxonomy_version": json.loads((ROOT / "data" / "disease_taxonomy.json").read_text(encoding="utf-8"))["taxonomy_version"],
        "sources": [{"source_dataset": name, **details} for name, details in sorted(source_summary.items())],
        "included_sources": list(sorted(source_summary)),
        "not_integrated_without_a_validated_processed_index": ["Wheat", "Sorghum", "Groundnut", "Digital Green"],
        "source_images_are_unchanged": True,
        "optimized_training_images": {"format": "JPEG", "quality": JPEG_QUALITY,
                                       "dimensions": list(TARGET_SIZE), "resampling": "LANCZOS"},
    }
    (STAGING / "source_manifest.json").write_text(json.dumps(source_manifest, indent=2, ensure_ascii=False) + "\n",
                                                  encoding="utf-8")
    post_clean_copy_bytes = _tree_bytes(STAGING)
    storage_report = {
        "generated_at": _now(),
        "dataset_root": str(DATASET.relative_to(ROOT)),
        "bytes_before_cleaned_copy": baseline_bytes,
        "bytes_after_cleaned_copy": baseline_bytes + post_clean_copy_bytes,
        "cleaned_training_copy_bytes": post_clean_copy_bytes,
        "labeled_source_image_bytes": source_bytes,
        "optimized_image_bytes": output_bytes,
        "net_training_image_copy_savings_bytes": source_bytes - output_bytes,
        "source_extractions_and_archives_preserved": True,
        "dvc_configuration_changed": False,
    }
    (STAGING / "storage_before_after_report.json").write_text(
        json.dumps(storage_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    original_validation = json.loads((DATASET / "validation_report.json").read_text(encoding="utf-8"))
    report = {
        "generated_at": _now(),
        "source_index_rows": len(rows),
        "indexed_missing_paths": sum(row["reason"] == "missing_source_path" for row in invalid_rows),
        "invalid_or_incompatible_images": len(invalid_rows),
        "exact_duplicate_files_in_source_extraction": len(duplicate_rows),
        "source_validation_summary_before_pruning": {
            "source_image_files": original_validation.get("source_image_files_in_color_tree"),
            "exact_duplicates": original_validation.get("exact_duplicates_rejected"),
            "corrupt_or_unreadable": original_validation.get("corrupt_or_unreadable_rejected"),
            "unsupported_files": original_validation.get("unsupported_files_rejected"),
            "near_duplicate_candidates_retained": original_validation.get("near_duplicate_candidate_pairs_dhash_hamming_le_4"),
        },
        "duplicate_source_files_removed": 0,
        "indexed_exact_unique_images": len(rows),
        "training_images_included": len(clean_rows),
        "images_excluded": dict(exclusions),
        "images_by_plant": dict(plant_counts),
        "images_by_label": dict(label_counts),
        "images_by_label_type": dict(type_counts),
        "training_dimensions": list(TARGET_SIZE),
        "training_format": "JPEG",
        "training_quality": JPEG_QUALITY,
        "storage": storage_report,
    }
    (STAGING / "cleaning_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
    STAGING.replace(OUTPUT)
    return report


def prune_verified_extracted_duplicates() -> dict[str, Any]:
    """Remove SHA-verified duplicate extractions recoverable from the DVC archive."""
    clean_report_path = OUTPUT / "cleaning_report.json"
    if not clean_report_path.is_file():
        raise FileNotFoundError("Build and verify training_clean before duplicate pruning.")
    clean_report = json.loads(clean_report_path.read_text(encoding="utf-8"))
    if clean_report.get("invalid_or_incompatible_images") != 0 or clean_report.get("indexed_missing_paths") != 0:
        raise RuntimeError("Cleaned dataset validation failed; refusing duplicate pruning.")

    archive = DATASET / "raw" / "plantvillage" / "data.zip"
    pointer = archive.with_name("data.zip.dvc")
    cache = ROOT / ".dvc_storage" / "files" / "md5" / "c8" / "70563e10d0fe13f94870c49137f5a9"
    extracted_root = (DATASET / "raw" / "plantvillage" / "extracted").resolve()
    if not archive.is_file() or not pointer.is_file() or not cache.is_file():
        raise RuntimeError("PlantVillage archive, DVC pointer or local recovery cache is missing.")
    expected_size = int(json.loads((DATASET / "validation_report.json").read_text(encoding="utf-8"))["archive_bytes"])
    pointer_text = pointer.read_text(encoding="utf-8")
    if (archive.stat().st_size != expected_size or cache.stat().st_size != expected_size
            or "c870563e10d0fe13f94870c49137f5a9" not in pointer_text):
        raise RuntimeError("Archive size or DVC cache metadata mismatch; refusing pruning.")
    for dvc_file in DATASET.rglob("*.dvc"):
        if "extracted" in dvc_file.read_text(encoding="utf-8", errors="replace"):
            raise RuntimeError(f"Extracted tree is referenced by DVC metadata: {dvc_file}")

    sha_by_path = {row["relative_path"]: row["sha256"].lower() for row in _read_rows()}
    with REJECTED.open(encoding="utf-8", newline="") as stream:
        duplicates = [row for row in csv.DictReader(stream) if row.get("reason") == "exact_duplicate"]
    if len(duplicates) != clean_report.get("exact_duplicate_files_in_source_extraction"):
        raise RuntimeError("Duplicate report count changed; refusing pruning.")

    plan: list[tuple[Path, int]] = []
    with zipfile.ZipFile(archive) as source_zip:
        archive_members = set(source_zip.namelist())
    for row in duplicates:
        duplicate_rel, canonical_rel = row["relative_path"], row["duplicate_of"]
        duplicate_index_path = (Path("raw/plantvillage/extracted") / duplicate_rel).as_posix()
        canonical_index_path = (Path("raw/plantvillage/extracted") / canonical_rel).as_posix()
        duplicate_path = (extracted_root / Path(duplicate_rel)).resolve()
        canonical_path = (extracted_root / Path(canonical_rel)).resolve()
        if not duplicate_path.is_relative_to(extracted_root) or not canonical_path.is_relative_to(extracted_root):
            raise RuntimeError("Duplicate report contains a path outside the source extraction.")
        if not duplicate_path.is_file() or not canonical_path.is_file():
            raise RuntimeError(f"Duplicate or canonical source path missing: {duplicate_rel}")
        if row.get("sha256", "").lower() != sha_by_path.get(canonical_index_path):
            raise RuntimeError(f"Existing SHA-256 evidence does not match canonical index: {duplicate_rel}")
        if duplicate_index_path in sha_by_path:
            raise RuntimeError(f"Duplicate unexpectedly appears in the unique image index: {duplicate_rel}")
        if duplicate_rel not in archive_members or canonical_rel not in archive_members:
            raise RuntimeError(f"Recovery archive is missing a duplicate source member: {duplicate_rel}")
        plan.append((duplicate_path, duplicate_path.stat().st_size))

    # All entries were validated above, and every original is recoverable from
    # the untouched DVC-tracked archive before deletion begins.
    released_bytes = 0
    for path, size in plan:
        path.unlink()
        released_bytes += size

    duplicate_report_path = OUTPUT / "duplicate_report.csv"
    with duplicate_report_path.open(encoding="utf-8", newline="") as stream:
        report_rows = list(csv.DictReader(stream))
    fields = list(report_rows[0]) if report_rows else ["source_dataset", "duplicate_relative_path",
        "canonical_relative_path", "reason", "sha256", "removed"]
    for row in report_rows:
        row["removed"] = "true"
    _write_csv(duplicate_report_path, report_rows, fields)

    clean_report["duplicate_source_files_removed"] = len(plan)
    clean_report["duplicate_source_bytes_released"] = released_bytes
    storage = clean_report["storage"]
    storage["duplicate_extraction_bytes_removed"] = released_bytes
    storage["bytes_after_cleaning_and_pruning"] = _tree_bytes(DATASET)
    storage["net_workspace_delta_bytes"] = storage["bytes_after_cleaning_and_pruning"] - storage["bytes_before_cleaned_copy"]
    (OUTPUT / "cleaning_report.json").write_text(json.dumps(clean_report, indent=2, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
    (OUTPUT / "storage_before_after_report.json").write_text(json.dumps(storage, indent=2, ensure_ascii=False) + "\n",
                                                              encoding="utf-8")
    return {"duplicates_removed": len(plan), "bytes_released": released_bytes,
            "archive_preserved": True, "dvc_cache_preserved": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Create the separate optimized labeled training dataset.")
    parser.add_argument("--prune-verified-duplicates", action="store_true",
                        help="Remove only exact duplicate extractions after verifying the clean set and DVC recovery path.")
    args = parser.parse_args()
    if args.build == args.prune_verified_duplicates:
        parser.error("Choose exactly one of --build or --prune-verified-duplicates.")
    report = build_dataset() if args.build else prune_verified_extracted_duplicates()
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
