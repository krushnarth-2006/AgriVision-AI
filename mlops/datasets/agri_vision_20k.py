"""Acquire, curate and validate the selected PlantVillage source without training.

Commands are safe to resume. Existing completed archives/extractions are never
overwritten. The processed index references immutable raw images; it does not
copy or transform them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from disease_taxonomy import get_label  # noqa: E402
from plant_taxonomy import list_plants  # noqa: E402

DATASET_ROOT = ROOT / "data" / "datasets" / "agri_vision_20k"
RAW_ROOT = DATASET_ROOT / "raw" / "plantvillage"
ARCHIVE = RAW_ROOT / "data.zip"
PARTIAL = RAW_ROOT / "data.zip.part"
EXTRACTED = RAW_ROOT / "extracted"
PROCESSED = DATASET_ROOT / "processed"
SOURCE_REPO = "mohanty/PlantVillage"
SOURCE_REVISION = "9e97599868962bd0079b8db4b7f1efa9185fa1e7"
SOURCE_URL = f"https://huggingface.co/datasets/{SOURCE_REPO}/resolve/{SOURCE_REVISION}/data.zip"
LICENSE_REF = "https://creativecommons.org/licenses/by-sa/3.0/"
EXPECTED_ARCHIVE_BYTES = 2_184_723_441
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
PLANT_PREFIXES = {
    "Apple": "plant.apple",
    "Blueberry": "plant.blueberry",
    "Cherry_(including_sour)": "plant.cherry",
    "Corn_(maize)": "plant.maize",
    "Grape": "plant.grape",
    "Orange": "plant.citrus",
    "Peach": "plant.peach",
    "Pepper,_bell": "plant.bell_pepper",
    "Potato": "plant.potato",
    "Raspberry": "plant.raspberry",
    "Squash": "plant.squash",
    "Strawberry": "plant.strawberry",
    "Soybean": "plant.soybean",
    "Tomato": "plant.tomato",
}
SOURCE_LABELS = {
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "disease.maize.gray_leaf_spot",
    "Corn_(maize)___Common_rust_": "disease.maize.common_rust",
    "Corn_(maize)___Northern_Leaf_Blight": "disease.maize.northern_leaf_blight",
    "Corn_(maize)___healthy": "health.maize.healthy",
    "Potato___Early_blight": "disease.potato.early_blight",
    "Potato___Late_blight": "disease.potato.late_blight",
    "Potato___healthy": "health.potato.healthy",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download() -> dict[str, Any]:
    """Resume an HTTP Range download from the selected author dataset source."""
    import requests

    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = DATASET_ROOT / "download_log.json"
    log_data = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {"downloads": []}
    if ARCHIVE.exists():
        raise FileExistsError(f"Refusing to overwrite existing archive: {ARCHIVE}")
    started = _now()
    errors: list[str] = []
    etag = None
    for attempt in range(1, 4):
        offset = PARTIAL.stat().st_size if PARTIAL.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with requests.get(SOURCE_URL, headers=headers, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                etag = response.headers.get("ETag") or response.headers.get("X-Linked-Etag")
                if offset and response.status_code != 206:
                    offset = 0
                mode = "ab" if offset and response.status_code == 206 else "wb"
                with PARTIAL.open(mode) as output:
                    for block in response.iter_content(chunk_size=8 * 1024 * 1024):
                        if block:
                            output.write(block)
                    output.flush()
                    os.fsync(output.fileno())
            size = PARTIAL.stat().st_size
            if size != EXPECTED_ARCHIVE_BYTES:
                raise IOError(f"Archive size mismatch: expected {EXPECTED_ARCHIVE_BYTES}, received {size} bytes.")
            if not zipfile.is_zipfile(PARTIAL):
                raise IOError("Downloaded archive is not a valid ZIP file.")
            digest = _sha256(PARTIAL)
            PARTIAL.replace(ARCHIVE)
            result = {
                "source_dataset": SOURCE_REPO, "source_url": SOURCE_URL, "revision": SOURCE_REVISION,
                "started_at": started, "completed_at": _now(), "status": "success",
                "attempts": attempt, "http_etag": etag, "expected_bytes": EXPECTED_ARCHIVE_BYTES,
                "downloaded_bytes": size, "sha256": digest,
                "official_checksum_available": False,
            }
            log_data["downloads"].append(result)
            _write_json(log_path, log_data)
            return result
        except Exception as exc:  # Keep partial data so the next run can resume.
            errors.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
            if attempt < 3:
                time.sleep(attempt * 2)
    log_data["downloads"].append({
        "source_dataset": SOURCE_REPO, "source_url": SOURCE_URL, "revision": SOURCE_REVISION,
        "started_at": started, "completed_at": _now(), "status": "failed",
        "partial_bytes": PARTIAL.stat().st_size if PARTIAL.exists() else 0, "errors": errors,
    })
    _write_json(log_path, log_data)
    raise RuntimeError("PlantVillage download failed after three attempts: " + " | ".join(errors))


def extract() -> Path:
    """Extract source archive once, preserving its original tree and labels."""
    if not ARCHIVE.is_file():
        raise FileNotFoundError(f"Source archive is missing: {ARCHIVE}")
    if EXTRACTED.exists() and any(EXTRACTED.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing extraction: {EXTRACTED}")
    EXTRACTED.mkdir(parents=True, exist_ok=True)
    root = EXTRACTED.resolve()
    with zipfile.ZipFile(ARCHIVE) as archive:
        for member in archive.infolist():
            relative = PurePosixPath(member.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe archive member path: {member.filename!r}")
            destination = (EXTRACTED / Path(*relative.parts)).resolve()
            if not destination.is_relative_to(root):
                raise ValueError(f"Archive member escapes extraction root: {member.filename!r}")
        archive.extractall(EXTRACTED)
    return EXTRACTED


def _color_root() -> Path:
    candidates = [path for path in EXTRACTED.rglob("color") if path.is_dir()]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected exactly one source color/ directory; found {len(candidates)}.")
    return candidates[0]


def _plant_id(source_class: str) -> str | None:
    source_plant = source_class.split("___", 1)[0]
    return PLANT_PREFIXES.get(source_plant)


def _disease_id(source_class: str) -> str | None:
    label_id = SOURCE_LABELS.get(source_class)
    return label_id if label_id and get_label(label_id) else None


def _dhash(path: Path) -> int:
    from PIL import Image

    with Image.open(path) as image:
        pixels = list(image.convert("L").resize((9, 8)).getdata())
    value = 0
    for row in range(8):
        for col in range(8):
            value = (value << 1) | int(pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return value


def _near_duplicate_pairs(items: list[tuple[int, str]]) -> list[tuple[int, int, int]]:
    """Find possible near duplicates with a 5-band dHash index (Hamming <= 4)."""
    bands: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, (value, _) in enumerate(items):
        for band in range(5):
            width = 13 if band < 4 else 12
            shift = 64 - (13 * band + width)
            mask = (1 << width) - 1
            bands[(band, (value >> shift) & mask)].append(index)
    checked: set[tuple[int, int]] = set()
    found: list[tuple[int, int, int]] = []
    for members in bands.values():
        if len(members) > 500:
            # Extremely common low-information hashes are not useful candidate buckets.
            continue
        for offset, left in enumerate(members):
            left_hash = items[left][0]
            for right in members[offset + 1:]:
                pair = (left, right)
                if pair in checked:
                    continue
                checked.add(pair)
                distance = (left_hash ^ items[right][0]).bit_count()
                if 0 < distance <= 4:
                    found.append((left, right, distance))
    return found


def prepare_and_validate() -> dict[str, Any]:
    """Build provenance index and reports from the original RGB color tree."""
    from PIL import Image, UnidentifiedImageError

    color_root = _color_root()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    index_path = PROCESSED / "image_index.csv"
    rejected_path = PROCESSED / "rejected_files.csv"
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    source_files = sorted(path for path in color_root.rglob("*") if path.is_file())
    dhashes: list[tuple[int, str]] = []
    class_counts: Counter[str] = Counter()
    plant_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    health_counts: Counter[str] = Counter()

    for path in source_files:
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            rejected.append({"relative_path": path.relative_to(EXTRACTED).as_posix(),
                             "reason": "unsupported_format", "sha256": ""})
            continue
        class_name = path.parent.name
        sha = _sha256(path)
        relative = path.relative_to(EXTRACTED).as_posix()
        if sha in seen:
            rejected.append({"relative_path": relative, "reason": "exact_duplicate", "sha256": sha,
                             "duplicate_of": seen[sha]})
            continue
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
                image_format = (image.format or path.suffix.lstrip(".")).lower()
                image.convert("RGB").load()
            perceptual = _dhash(path)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            rejected.append({"relative_path": relative, "reason": f"corrupt_or_unreadable: {exc}", "sha256": sha})
            continue

        seen[sha] = relative
        plant_id = _plant_id(class_name)
        disease_id = _disease_id(class_name)
        source_ref = f"{SOURCE_REPO}@{SOURCE_REVISION}:{relative}"
        accepted.append({
            "image_id": f"sha256:{sha}",
            "relative_path": (Path("raw") / "plantvillage" / "extracted" / Path(relative)).as_posix(),
            "plant_id": plant_id or "",
            "disease_label_id": disease_id or "",
            "original_class_name": class_name,
            "source_dataset": "PlantVillage",
            "source_image_reference": source_ref,
            "license_reference": LICENSE_REF,
            "image_format": image_format,
            "image_width": width,
            "image_height": height,
            "sha256": sha,
        })
        dhashes.append((perceptual, relative))
        class_counts[class_name] += 1
        plant_counts[plant_id or "unresolved"] += 1
        source_counts["PlantVillage"] += 1
        label_counts[disease_id or "unresolved"] += 1
        taxonomy_label = get_label(disease_id) if disease_id else None
        if taxonomy_label:
            kind = "healthy_label_mapped" if taxonomy_label["label_type"] == "healthy" else "disease_label_mapped"
        else:
            kind = "healthy_label_unmapped" if class_name.lower().endswith("healthy") else "disease_label_unmapped"
        health_counts[kind] += 1

    fieldnames = ["image_id", "relative_path", "plant_id", "disease_label_id", "original_class_name",
                  "source_dataset", "source_image_reference", "license_reference", "image_format",
                  "image_width", "image_height", "sha256"]
    with index_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(accepted)
    with rejected_path.open("w", newline="", encoding="utf-8") as stream:
        fields = ["relative_path", "reason", "sha256", "duplicate_of"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rejected)

    near_pairs = _near_duplicate_pairs(dhashes)
    with (PROCESSED / "near_duplicate_candidates.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["relative_path_a", "relative_path_b", "dhash_hamming_distance"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for left, right, distance in near_pairs:
            writer.writerow({"relative_path_a": dhashes[left][1], "relative_path_b": dhashes[right][1],
                             "dhash_hamming_distance": distance})

    all_plants = list_plants()
    with (DATASET_ROOT / "plant_coverage.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["plant_id", "display_name", "support_status", "unique_images", "coverage_status"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for plant in all_plants:
            count = plant_counts.get(plant["plant_id"], 0)
            writer.writerow({"plant_id": plant["plant_id"], "display_name": plant["display_name"],
                             "support_status": plant["support_status"], "unique_images": count,
                             "coverage_status": "represented" if count else "no_verified_images_in_selected_source"})

    with (DATASET_ROOT / "class_distribution.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["original_class_name", "disease_label_id", "unique_images"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for class_name, count in sorted(class_counts.items()):
            writer.writerow({"original_class_name": class_name,
                             "disease_label_id": SOURCE_LABELS.get(class_name, ""), "unique_images": count})

    report = {
        "generated_at": _now(),
        "source_dataset": SOURCE_REPO,
        "selected_source_configuration": "color (original RGB)",
        "archive_sha256": _sha256(ARCHIVE),
        "archive_bytes": ARCHIVE.stat().st_size,
        "extracted_source_tree_bytes": sum(path.stat().st_size for path in EXTRACTED.rglob("*") if path.is_file()),
        "source_image_files_in_color_tree": len(source_files),
        "valid_unique_images_indexed": len(accepted),
        "exact_duplicates_rejected": sum(item["reason"] == "exact_duplicate" for item in rejected),
        "corrupt_or_unreadable_rejected": sum(item["reason"].startswith("corrupt_or_unreadable") for item in rejected),
        "unsupported_files_rejected": sum(item["reason"] == "unsupported_format" for item in rejected),
        "near_duplicate_candidate_pairs_dhash_hamming_le_4": len(near_pairs),
        "near_duplicate_method": "64-bit difference hash, five-band candidate index, Hamming distance <= 4; buckets above 500 entries are skipped to bound work; candidates are reported and not deleted",
        "near_duplicate_scan_exhaustive": False,
        "unique_images_by_plant_id": dict(plant_counts),
        "unique_images_by_source": dict(source_counts),
        "unique_images_by_original_class": dict(class_counts),
        "unique_images_by_canonical_label_or_unresolved": dict(label_counts),
        "source_health_and_disease_label_mapping": dict(health_counts),
        "image_format_counts": dict(Counter(item["image_format"] for item in accepted)),
        "image_dimensions": {
            "min_width": min((item["image_width"] for item in accepted), default=None),
            "max_width": max((item["image_width"] for item in accepted), default=None),
            "min_height": min((item["image_height"] for item in accepted), default=None),
            "max_height": max((item["image_height"] for item in accepted), default=None),
        },
        "class_imbalance": {
            "class_count": len(class_counts),
            "min_images_in_class": min(class_counts.values(), default=0),
            "max_images_in_class": max(class_counts.values(), default=0),
        },
        "total_represented_canonical_plants": sum(plant_counts.get(p["plant_id"], 0) > 0 for p in all_plants),
        "canonical_plant_count": len(all_plants),
        "plant_taxonomy_version": json.loads((ROOT / "data" / "plants.json").read_text(encoding="utf-8"))["taxonomy_version"],
        "disease_taxonomy_version": json.loads((ROOT / "data" / "disease_taxonomy.json").read_text(encoding="utf-8"))["taxonomy_version"],
        "unresolved_plant_images": plant_counts.get("unresolved", 0),
        "unresolved_canonical_label_images": label_counts.get("unresolved", 0),
        "source_class_counts_include_only_sha256_unique_readable_color_images": True,
        "split_status": "not created; pending review of validation and duplicate candidates",
    }
    _write_json(PROCESSED / "validation_report.json", report)
    _write_json(DATASET_ROOT / "validation_report.json", report)
    _write_json(DATASET_ROOT / "dataset_manifest.json", {
        "dataset_name": "AgriVision-20K",
        "manifest_version": "1.0.0",
        "prepared_at": _now(),
        "plant_taxonomy_version": json.loads((ROOT / "data" / "plants.json").read_text(encoding="utf-8"))["taxonomy_version"],
        "disease_taxonomy_version": json.loads((ROOT / "data" / "disease_taxonomy.json").read_text(encoding="utf-8"))["taxonomy_version"],
        "sources": [{"dataset": "PlantVillage", "repository": SOURCE_REPO, "revision": SOURCE_REVISION,
                     "configuration": "color", "license": "CC BY-SA 3.0", "license_reference": LICENSE_REF,
                     "archive": "raw/plantvillage/data.zip", "archive_sha256": report["archive_sha256"]}],
        "image_index": "processed/image_index.csv",
        "validation_report": "validation_report.json",
        "counts": {"valid_unique_color_images": len(accepted),
                   "represented_plants": report["total_represented_canonical_plants"],
                   "active_plants": report["canonical_plant_count"]},
        "not_a_model_claim": "Dataset presence does not indicate model training, evaluation, or plant AI support.",
    })
    _write_readme(report)
    return report


def _write_readme(report: dict[str, Any]) -> None:
    text = f"""# AgriVision-20K dataset

## Purpose

A provenance-first image collection for later agricultural computer-vision research. This workflow does not train models. Image presence does not confer AI support.

## Source and layout

The selected source is PlantVillage (`mohanty/PlantVillage`, color/original RGB), distributed under CC BY-SA 3.0. Attribution: Sharada P. Mohanty, David P. Hughes and Marcel Salathé, *Using deep learning for image-based plant disease detection* (2016), DOI: https://doi.org/10.3389/fpls.2016.01419. See `source_and_license_report.md` for the pre-download review and exclusions. Review share-alike obligations before publishing derivatives or model weights.

```text
data/datasets/agri_vision_20k/
  raw/plantvillage/data.zip
  raw/plantvillage/extracted/
  processed/image_index.csv
  processed/rejected_files.csv
  processed/near_duplicate_candidates.csv
  dataset_manifest.json
  validation_report.json
  plant_coverage.csv
  class_distribution.csv
  download_log.json
```

## Calculated counts

- Readable SHA-256-unique original RGB images indexed: {report['valid_unique_images_indexed']}
- Represented canonical plants: {report['total_represented_canonical_plants']} / {report['canonical_plant_count']}
- Exact duplicates excluded from the unique index: {report['exact_duplicates_rejected']} (raw files retained)
- Corrupt/unreadable files: {report['corrupt_or_unreadable_rejected']}
- Unsupported files: {report['unsupported_files_rejected']}
- Near-duplicate candidate pairs flagged for review: {report['near_duplicate_candidate_pairs_dhash_hamming_le_4']}
- Disease labels without a verified taxonomy mapping remain blank and unresolved.

These counts are calculated from local source files; they are not model results. PlantVillage has controlled backgrounds and cannot stand alone as field validation. `validation_report.json` and `plant_coverage.csv` give source class counts and plant coverage. No train/validation/test split has been generated pending duplicate review.

## Reproduction

From the repository root with Python 3.14.4: `.\\.venv314\\Scripts\\python.exe -m mlops.datasets.agri_vision_20k download`, then replace `download` with `extract` and `prepare`. The downloader resumes `.part` files, records the source ETag and computes a local SHA-256. No upstream checksum was published.
"""
    (DATASET_ROOT / "README.md").write_text(text, encoding="utf-8")


def remap_active_scope() -> dict[str, Any]:
    """Reconcile existing validated PlantVillage metadata to the active catalogue.

    This operation does not reopen, copy, delete, or rehash any image files. It
    changes only canonical plant/disease IDs and derived CSV/JSON summaries.
    """
    index_path = PROCESSED / "image_index.csv"
    with index_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RuntimeError("The existing validated image index is empty.")

    for row in rows:
        if row.get("source_dataset") == "PlantVillage":
            row["plant_id"] = _plant_id(row.get("original_class_name", "")) or ""
            row["disease_label_id"] = _disease_id(row.get("original_class_name", "")) or ""
        elif row.get("plant_id") and row["plant_id"] not in {p["plant_id"] for p in list_plants()}:
            row["plant_id"] = ""
            row["disease_label_id"] = ""

    temp_index = index_path.with_name(index_path.name + ".tmp")
    fields = ["image_id", "relative_path", "plant_id", "disease_label_id", "original_class_name",
              "source_dataset", "source_image_reference", "license_reference", "image_format",
              "image_width", "image_height", "sha256"]
    with temp_index.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp_index.replace(index_path)

    plants = list_plants()
    plant_counts = Counter(row["plant_id"] or "unresolved" for row in rows)
    class_counts = Counter((row.get("original_class_name", ""), row.get("disease_label_id", "")) for row in rows)
    label_counts = Counter(row.get("disease_label_id") or "unresolved" for row in rows)
    health_counts: Counter[str] = Counter()
    for row in rows:
        label_id = row.get("disease_label_id", "")
        taxonomy_label = get_label(label_id) if label_id else None
        if taxonomy_label:
            health_counts[f"{taxonomy_label['label_type']}_mapped"] += 1
        elif row.get("original_class_name", "").casefold().endswith("healthy"):
            health_counts["healthy_label_unmapped"] += 1
        else:
            health_counts["disease_label_unmapped"] += 1

    coverage_path = DATASET_ROOT / "plant_coverage.csv"
    with coverage_path.open("w", encoding="utf-8", newline="") as stream:
        coverage_fields = ["plant_id", "display_name", "support_status", "unique_images",
                           "coverage_status", "dataset_verification_status"]
        writer = csv.DictWriter(stream, fieldnames=coverage_fields)
        writer.writeheader()
        for plant in plants:
            count = plant_counts.get(plant["plant_id"], 0)
            writer.writerow({"plant_id": plant["plant_id"], "display_name": plant["display_name"],
                             "support_status": plant["support_status"], "unique_images": count,
                             "coverage_status": "represented" if count else "no_verified_images_in_selected_source",
                             "dataset_verification_status": plant["dataset_verification_status"]})

    distribution_path = DATASET_ROOT / "class_distribution.csv"
    with distribution_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["original_class_name", "disease_label_id", "unique_images"])
        writer.writeheader()
        for (class_name, label_id), count in sorted(class_counts.items()):
            writer.writerow({"original_class_name": class_name, "disease_label_id": label_id,
                             "unique_images": count})

    report_path = PROCESSED / "validation_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report.update({
        "unique_images_by_plant_id": dict(plant_counts),
        "unique_images_by_canonical_label_or_unresolved": dict(label_counts),
        "source_health_and_disease_label_mapping": dict(health_counts),
        "total_represented_canonical_plants": sum(plant_counts.get(p["plant_id"], 0) > 0 for p in plants),
        "canonical_plant_count": len(plants),
        "unresolved_plant_images": plant_counts.get("unresolved", 0),
        "plant_taxonomy_version": json.loads((ROOT / "data" / "plants.json").read_text(encoding="utf-8"))["taxonomy_version"],
        "disease_taxonomy_version": json.loads((ROOT / "data" / "disease_taxonomy.json").read_text(encoding="utf-8"))["taxonomy_version"],
        "scope_remap_note": "Existing validated source classes were reconciled to the 17-plant taxonomy; image bytes and SHA-256 values were unchanged.",
    })
    _write_json(report_path, report)
    _write_json(DATASET_ROOT / "validation_report.json", report)

    manifest_path = DATASET_ROOT / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update({"manifest_version": "1.1.0", "plant_taxonomy_version": report["plant_taxonomy_version"],
                     "disease_taxonomy_version": report["disease_taxonomy_version"]})
    manifest.setdefault("counts", {}).update({"valid_unique_color_images": len(rows),
        "represented_plants": report["total_represented_canonical_plants"], "active_plants": len(plants)})
    manifest["scope_note"] = "Only the 17 canonical plants in data/plants.json are active. Plant presence is not AI approval."
    _write_json(manifest_path, manifest)
    _write_readme(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices={"download", "extract", "prepare", "remap-scope"})
    args = parser.parse_args()
    if args.action == "download":
        print(json.dumps(download(), indent=2))
    elif args.action == "extract":
        print(f"Extracted source tree: {extract()}")
    elif args.action == "prepare":
        print(json.dumps(prepare_and_validate(), indent=2))
    else:
        print(json.dumps(remap_active_scope(), indent=2))


if __name__ == "__main__":
    main()
