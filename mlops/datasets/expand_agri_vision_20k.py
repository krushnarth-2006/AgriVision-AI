"""Acquire and integrate licensed selected-scope crop datasets without training models.

Archives are immutable source inputs. Extraction is source-specific and the
processed index references extracted source files without altering pixels.
Only source-verified original images are eligible for the unique-image count.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from disease_taxonomy import get_label  # noqa: E402
from plant_taxonomy import list_plants  # noqa: E402

DATASET_ROOT = ROOT / "data" / "datasets" / "agri_vision_20k"
RAW_ROOT = DATASET_ROOT / "raw"
PROCESSED = DATASET_ROOT / "processed"
INDEX = PROCESSED / "image_index.csv"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
DATASET_CARD = "https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images"
DG_REVISION = "2b18be861bddeb525c83cf2d7e07eb7f649dfed9"

# Licenses, publisher records, and expected archive lengths were checked before
# acquisition. Mendeley expected lengths are transfer lengths, not image counts.
ARCHIVES: dict[str, dict[str, Any]] = {
    "sorghum": {"dataset": "Sorghum Disease Image Dataset", "plant_id": "plant.sorghum",
        "url": "https://data.mendeley.com/public-api/zip/fgb3cmfrg2/download/1",
        "filename": "fgb3cmfrg2-v1.zip", "bytes": 1_374_330_946, "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/", "source_url": "https://doi.org/10.17632/fgb3cmfrg2.1"},
    "wheat": {"dataset": "Wheat nitrogen deficiency and leaf rust image dataset", "plant_id": "plant.wheat",
        "url": "https://data.mendeley.com/public-api/zip/th422bg4yd/download/1",
        "filename": "th422bg4yd-v1.zip", "bytes": 535_483_742, "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/", "source_url": "https://doi.org/10.17632/th422bg4yd.1"},
    "groundnut": {"dataset": "Dataset of groundnut plant leaf images for classification and detection", "plant_id": "plant.groundnut",
        "url": "https://data.mendeley.com/public-api/zip/22p2vcbxfk/download/3",
        "filename": "22p2vcbxfk-v3.zip", "bytes": 925_920_853, "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/", "source_url": "https://doi.org/10.17632/22p2vcbxfk.3"},
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _md5(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 - used only to verify a publisher's MD5
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _log_record(record: dict[str, Any]) -> None:
    path = DATASET_ROOT / "download_log.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"downloads": []}
    data.setdefault("downloads", []).append(record)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _download(url: str, destination: Path, *, expected_bytes: int | None = None,
              expected_md5: str | None = None) -> dict[str, Any]:
    import requests

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    if destination.exists():
        actual_size = destination.stat().st_size
        if expected_bytes is not None and actual_size != expected_bytes:
            raise FileExistsError(f"Existing source file has unexpected size; refusing to overwrite: {destination}")
        if expected_md5 and _md5(destination).lower() != expected_md5.lower():
            raise FileExistsError(f"Existing source file has an unexpected publisher MD5; refusing to overwrite: {destination}")
        digest = _sha256(destination)
        return {"source_url": url, "destination": destination.relative_to(DATASET_ROOT).as_posix(),
                "completed_at": _now(), "status": "already_present_verified_by_length", "downloaded_bytes": actual_size,
                "sha256": digest}
    started = _now()
    record: dict[str, Any] = {"source_url": url, "destination": destination.relative_to(DATASET_ROOT).as_posix(),
                              "started_at": started, "status": "failed", "errors": []}
    for attempt in range(1, 4):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                if offset and response.status_code != 206:
                    offset = 0
                mode = "ab" if offset and response.status_code == 206 else "wb"
                record["http_etag"] = response.headers.get("ETag") or response.headers.get("X-Linked-Etag")
                with partial.open(mode) as stream:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            stream.write(chunk)
            size = partial.stat().st_size
            if expected_bytes is not None and size != expected_bytes:
                raise IOError(f"Expected {expected_bytes} bytes, received {size}.")
            digest = _sha256(partial)
            if expected_md5:
                md5 = _md5(partial)
                if md5.lower() != expected_md5.lower():
                    raise IOError(f"MD5 mismatch: expected {expected_md5}, got {md5}.")
                record["md5"] = md5
            partial.replace(destination)
            record.update({"completed_at": _now(), "status": "success", "attempts": attempt,
                           "downloaded_bytes": size, "sha256": digest})
            _log_record(record)
            return record
        except Exception as exc:  # log source failure while preserving resumable .part
            record["errors"].append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
            if attempt < 3:
                time.sleep(2 * attempt)
    record["completed_at"] = _now()
    record["partial_bytes"] = partial.stat().st_size if partial.exists() else 0
    _log_record(record)
    raise RuntimeError(f"Could not acquire {url}: {record['errors'][-1]}")


def download() -> None:
    from huggingface_hub import snapshot_download

    expected_total = sum(int(x["bytes"]) for x in ARCHIVES.values()) + 183_000_000
    free = shutil.disk_usage(ROOT).free
    if free < expected_total * 2:
        raise OSError(f"Insufficient free disk for source archives and extraction headroom: {free} available, "
                      f"at least {expected_total * 2} required.")
    # The two source repositories are pinned. No PlantVillage download is made.
    dg = RAW_ROOT / "digitalgreen"
    started = _now()
    snapshot_download("DigiGreen/Crop_Disease_Images", repo_type="dataset", revision="2b18be861bddeb525c83cf2d7e07eb7f649dfed9",
                      local_dir=dg, allow_patterns=["README.md", "annotations.csv", "images/*.jpg"])
    dg_files = [p for p in dg.rglob("*") if p.is_file()]
    _log_record({"source_dataset": "DigiGreen Crop Disease Images", "source_url": DATASET_CARD,
                 "revision": DG_REVISION, "started_at": started, "completed_at": _now(), "status": "success",
                 "downloaded_bytes": sum(p.stat().st_size for p in dg_files), "downloaded_files": len(dg_files),
                 "license": "CC BY 4.0"})
    for key, item in ARCHIVES.items():
        _download(item["url"], RAW_ROOT / key / "archives" / item["filename"], expected_bytes=item["bytes"])


def _safe_extract(archive_path: Path, destination: Path) -> None:
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to overwrite extracted source tree: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            relative = PurePosixPath(member.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe archive member: {member.filename!r}")
            target = (destination / Path(*relative.parts)).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Archive member escapes extraction root: {member.filename!r}")
        archive.extractall(destination)


def extract() -> None:
    for key, item in ARCHIVES.items():
        archive_path = RAW_ROOT / key / "archives" / item["filename"]
        _safe_extract(archive_path, RAW_ROOT / key / "extracted")


def _dhash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = list(image.convert("L").resize((9, 8)).getdata())
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | int(pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return bits


def _label_id(plant_id: str, original_class_name: str) -> str:
    """Map only exact, plant-scoped labels already in the AgriVision taxonomy."""
    disease_text = original_class_name.partition("___")[2] if "___" in original_class_name else original_class_name
    if " | " in disease_text or ";" in disease_text:
        return ""
    text = disease_text.casefold().replace("_", " ").replace("-", " ")
    text = " ".join(text.split())
    candidates = {
        ("plant.wheat", "healthy"): "health.wheat.healthy",
        ("plant.wheat", "leaf rust"): "disease.wheat.brown_rust_leaf_rust",
        ("plant.wheat", "stripe rust"): "disease.wheat.yellow_stripe_rust",
        ("plant.maize", "healthy"): "health.maize.healthy",
        ("plant.maize", "common rust"): "disease.maize.common_rust",
        ("plant.maize", "gray leaf spot"): "disease.maize.gray_leaf_spot",
        ("plant.maize", "northern leaf blight"): "disease.maize.northern_leaf_blight",
        ("plant.potato", "healthy"): "health.potato.healthy",
        ("plant.potato", "early blight"): "disease.potato.early_blight",
        ("plant.potato", "late blight"): "disease.potato.late_blight",
    }
    label_id = candidates.get((plant_id, text), "")
    return label_id if label_id and get_label(label_id) else ""


def _plant_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for plant in list_plants():
        for alias in [plant["display_name"], *plant.get("aliases", [])]:
            key = " ".join(alias.casefold().replace("_", " ").split())
            if key in lookup and lookup[key] != plant["plant_id"]:
                raise ValueError(f"Ambiguous canonical plant alias: {alias}")
            lookup[key] = plant["plant_id"]
    # Dataset-specific common names with explicit source evidence.
    return lookup


def _near_duplicate_pairs(rows: list[dict[str, Any]], baseline_count: int) -> tuple[list[dict[str, Any]], int]:
    """Find dHash candidates involving at least one new image; skip dense buckets."""
    items: list[tuple[int, str]] = []
    for row in rows:
        path = ROOT / Path(row["relative_path"])
        try:
            items.append((_dhash(path), row["relative_path"]))
        except (OSError, ValueError, UnidentifiedImageError):
            items.append((-1, row["relative_path"]))
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, (value, _) in enumerate(items):
        if value < 0:
            continue
        for band in range(5):
            width = 13 if band < 4 else 12
            shift = 64 - (13 * band + width)
            buckets[(band, (value >> shift) & ((1 << width) - 1))].append(index)
    seen_pairs: set[tuple[int, int]] = set()
    found: list[dict[str, Any]] = []
    skipped_buckets = 0
    for members in buckets.values():
        if len(members) > 500:
            skipped_buckets += 1
            continue
        for offset, left in enumerate(members):
            left_value = items[left][0]
            for right in members[offset + 1:]:
                if left < baseline_count and right < baseline_count:
                    continue
                pair = (left, right)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                distance = (left_value ^ items[right][0]).bit_count()
                if 0 < distance <= 4:
                    found.append({"relative_path_a": items[left][1], "relative_path_b": items[right][1],
                                  "dhash_hamming_distance": distance})
    return found, skipped_buckets


def _write_expansion_docs(report: dict[str, Any]) -> None:
    manifest_path = DATASET_ROOT / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = list(manifest.get("sources", []))
    additions = [{"dataset": x["dataset"], "source_url": x["source_url"], "version": x["source_url"].rsplit("/", 1)[-1],
                  "plant_id": x["plant_id"], "license": x["license"], "license_reference": x["license_url"],
                  "archive": f"raw/{key}/archives/{x['filename']}"}
                 for key, x in ARCHIVES.items()]
    additions.append({"dataset": "DigiGreen Crop Disease Images", "source_url": DATASET_CARD,
                      "revision": DG_REVISION, "license": "CC BY 4.0",
                      "license_reference": "https://creativecommons.org/licenses/by/4.0/",
                      "source_files": "raw/digitalgreen/"})
    existing_names = {x.get("dataset") for x in sources}
    sources.extend(x for x in additions if x["dataset"] not in existing_names)
    manifest.update({"sources": sources,
                    "plant_taxonomy_version": report["plant_taxonomy_version"],
                    "disease_taxonomy_version": report["disease_taxonomy_version"],
                    "counts": {"valid_unique_images": report["valid_unique_images_indexed"],
                    "represented_plants": sum(v > 0 for k, v in report["unique_images_by_plant_id"].items() if k != "unresolved"),
                    "new_unique_images": report["new_unique_images_indexed"],
                    "active_plants": len(list_plants())},
                    "not_a_model_claim": "Dataset presence does not indicate model training, evaluation, or plant AI support."})
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    readme = f"""# AgriVision-20K dataset

## Purpose and current status

This is a provenance-first image collection; it has not been used to train or approve a model. The existing PlantVillage release remains unchanged. Newly acquired sources are stored separately under `raw/` and indexed without rewriting source pixels.

- Total readable SHA-256-unique images indexed: {report['valid_unique_images_indexed']}
- New unique images added by this expansion: {report['new_unique_images_indexed']}
- Canonical plants with at least one image: {report['represented_plant_count']} / 17
- Exact duplicates excluded from the index: {report['exact_duplicates_rejected']} (source files retained)
- Corrupt/unreadable files excluded: {report['corrupt_or_unreadable_rejected']}
- Near-duplicate candidates involving new images: {report['near_duplicate_candidate_pairs']}; scan exhaustive: false
- A train/validation/test split has not been generated.

## Sources and attribution

Source records, versions, class labels, licenses and acquisition checksums are listed in `dataset_manifest.json`, `download_log.json`, and `source_and_license_report.md`. CC BY sources require attribution and license notices; the source files remain in distinct subfolders. PlantVillage remains CC BY-SA 3.0 and its existing share-alike obligations still apply.

## Curation and validation

`processed/image_index.csv` preserves existing PlantVillage rows and appends unique images from the additional in-scope sources. Unmatched or out-of-scope crop names remain unresolved. Disease IDs are assigned only when a source label exactly matches a plant-scoped ID already present in `data/disease_taxonomy.json`.

`plant_coverage.csv` reports actual counts for the 17 active plants. `class_distribution.csv` preserves original source classes, including classes that lack approved disease taxonomy labels. `processed/rejected_files.csv` records duplicates and invalid files without deleting raw data. Near-duplicate candidates are for review only.

## Reproduction

From the repository root with the existing environment: `..\\.venv314\\Scripts\\python.exe -m mlops.datasets.expand_agri_vision_20k download`, then run the same command with `extract` and `prepare`. Download actions use pinned source versions, resume partial archives, and refuse to overwrite mismatched complete files.
"""
    (DATASET_ROOT / "README.md").write_text(readme, encoding="utf-8")


def _image_record(path: Path, source: str, source_ref: str, license_ref: str,
                  plant_id: str, class_name: str, sha: str, image_format: str,
                  width: int, height: int) -> dict[str, Any]:
    return {"image_id": f"sha256:{sha}", "relative_path": path.relative_to(ROOT).as_posix(),
            "plant_id": plant_id, "disease_label_id": _label_id(plant_id, class_name),
            "original_class_name": class_name, "source_dataset": source,
            "source_image_reference": source_ref, "license_reference": license_ref,
            "image_format": image_format, "image_width": width, "image_height": height,
            "sha256": sha}


def _read_digigreen(plant_lookup: dict[str, str]) -> list[tuple[Path, str, str, str, str]]:
    root = RAW_ROOT / "digitalgreen"
    annotation_path = root / "annotations.csv"
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with annotation_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            grouped[row["image_file"]].append(row)
    items = []
    revision = "2b18be861bddeb525c83cf2d7e07eb7f649dfed9"
    for image_ref, annotations in grouped.items():
        crop_names = {" ".join(a["crop"].casefold().split()) for a in annotations}
        mapped = {plant_lookup[name] for name in crop_names if name in plant_lookup}
        plant_id = mapped.pop() if len(mapped) == 1 else ""
        # All reviewer rows remain in the source CSV. Conflicting crops are not guessed.
        labels = sorted({a["diagnosis"].strip() for a in annotations if a["diagnosis"].strip()})
        crop_display = sorted({a["crop"].strip() for a in annotations})
        class_name = f"{'; '.join(crop_display)}___{' | '.join(labels)}"
        path = root / image_ref
        items.append((path, plant_id, class_name,
                      f"DigiGreen/Crop_Disease_Images@{revision}:{image_ref}",
                      "https://creativecommons.org/licenses/by/4.0/"))
    return items


def _archive_images() -> list[tuple[Path, str, str, str, str]]:
    result: list[tuple[Path, str, str, str, str]] = []
    for key, item in ARCHIVES.items():
        base = RAW_ROOT / key / "extracted"
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            relative_parts = path.relative_to(base).parts
            # Only source-marked original data are eligible. Exclude augmented copies.
            folded = {part.casefold() for part in relative_parts}
            if "augmented" in folded or "augmentation" in folded or "synthetic" in folded:
                continue
            class_name = path.parent.name
            source_ref = f"{item['source_url']}:{PurePosixPath(*relative_parts).as_posix()}"
            result.append((path, item["plant_id"], class_name, source_ref, item["license_url"]))
    return result


def prepare() -> dict[str, Any]:
    if not INDEX.exists():
        raise FileNotFoundError(f"Task 7 image index is required and was not found: {INDEX}")
    with INDEX.open(encoding="utf-8-sig", newline="") as stream:
        existing = list(csv.DictReader(stream))
    # Reconcile preserved baseline rows from source class names so a taxonomy
    # scope change cannot leave removed plant IDs routable in the processed index.
    sys.path.insert(0, str(ROOT))
    from mlops.datasets.agri_vision_20k import _disease_id as _pv_disease_id
    from mlops.datasets.agri_vision_20k import _plant_id as _pv_plant_id
    active_plant_ids = {plant["plant_id"] for plant in list_plants()}
    for row in existing:
        if row.get("source_dataset") == "PlantVillage":
            row["plant_id"] = _pv_plant_id(row.get("original_class_name", "")) or ""
            row["disease_label_id"] = _pv_disease_id(row.get("original_class_name", "")) or ""
        elif row.get("plant_id") and row["plant_id"] not in active_plant_ids:
            row["plant_id"] = ""
            row["disease_label_id"] = ""
    baseline_report_path = DATASET_ROOT / "validation_report.json"
    baseline_report = json.loads(baseline_report_path.read_text(encoding="utf-8")) if baseline_report_path.exists() else {}
    prior_rejected_path = PROCESSED / "rejected_files.csv"
    prior_rejected: list[dict[str, str]] = []
    if prior_rejected_path.exists():
        with prior_rejected_path.open(encoding="utf-8-sig", newline="") as stream:
            prior_rejected = list(csv.DictReader(stream))
    prior_near_path = PROCESSED / "near_duplicate_candidates.csv"
    prior_near: list[dict[str, Any]] = []
    if prior_near_path.exists():
        with prior_near_path.open(encoding="utf-8-sig", newline="") as stream:
            prior_near = list(csv.DictReader(stream))
    prior_classes: Counter[tuple[str, str, str]] = Counter()
    prior_class_path = DATASET_ROOT / "class_distribution.csv"
    if prior_class_path.exists():
        with prior_class_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                prior_classes[("PlantVillage", row["original_class_name"], row.get("disease_label_id", ""))] += int(row["unique_images"])
    original_rows = [row for row in existing if row["source_dataset"] == "PlantVillage"]
    seen = {row["sha256"] for row in existing}
    index_rows = list(existing)
    rejected: list[dict[str, str]] = []
    source_counts: Counter[str] = Counter()
    class_counts: Counter[tuple[str, str, str]] = Counter(prior_classes)
    plant_counts: Counter[str] = Counter(row["plant_id"] or "unresolved" for row in existing)
    label_counts: Counter[str] = Counter(row["disease_label_id"] or "unresolved" for row in existing)
    health_disease_counts: Counter[str] = Counter()
    format_counts: Counter[str] = Counter(row["image_format"] for row in existing)
    dimensions: list[tuple[int, int]] = [(int(r["image_width"]), int(r["image_height"])) for r in existing]
    plant_lookup = _plant_lookup()
    candidates = _read_digigreen(plant_lookup) + _archive_images()

    for path, plant_id, class_name, source_ref, license_ref in candidates:
        source = path.relative_to(RAW_ROOT).parts[0]
        try:
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                rejected.append({"relative_path": path.relative_to(ROOT).as_posix(), "reason": "unsupported_format", "source_dataset": source})
                continue
            sha = _sha256(path)
            if sha in seen:
                rejected.append({"relative_path": path.relative_to(ROOT).as_posix(), "reason": "exact_duplicate", "sha256": sha, "source_dataset": source})
                continue
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
                fmt = (image.format or path.suffix.lstrip(".")).lower()
                image.convert("RGB").load()
            record = _image_record(path, source, source_ref, license_ref, plant_id, class_name, sha, fmt, width, height)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            rejected.append({"relative_path": path.relative_to(ROOT).as_posix(), "reason": f"corrupt_or_unreadable: {exc}", "source_dataset": source})
            continue
        seen.add(sha)
        index_rows.append(record)
        source_counts[source] += 1
        plant_counts[plant_id or "unresolved"] += 1
        label_counts[record["disease_label_id"] or "unresolved"] += 1
        class_counts[(source, class_name, record["disease_label_id"])] += 1
        fmt_key = fmt.casefold()
        format_counts[fmt_key] += 1
        dimensions.append((width, height))
        if record["disease_label_id"]:
            label = get_label(record["disease_label_id"])
            health_disease_counts[label["label_type"]] += 1
        elif class_name.casefold().endswith("healthy"):
            health_disease_counts["healthy_unmapped"] += 1
        else:
            health_disease_counts["disease_or_condition_unmapped"] += 1

    # Count taxonomy mapping status across the full combined index, including
    # the preserved PlantVillage baseline.
    health_disease_counts.clear()
    for row in index_rows:
        if row["disease_label_id"]:
            label = get_label(row["disease_label_id"])
            health_disease_counts[f"{label['label_type']}_mapped"] += 1
            continue
        label_text = row["original_class_name"].partition("___")[2].casefold()
        if label_text == "healthy" or label_text.endswith("___healthy"):
            health_disease_counts["healthy_unmapped"] += 1
        else:
            health_disease_counts["condition_or_disease_unmapped"] += 1

    fields = ["image_id", "relative_path", "plant_id", "disease_label_id", "original_class_name",
              "source_dataset", "source_image_reference", "license_reference", "image_format",
              "image_width", "image_height", "sha256"]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    with INDEX.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(index_rows)
    old_rejected_count = len(prior_rejected)
    with (PROCESSED / "rejected_files.csv").open("w", encoding="utf-8", newline="") as stream:
        fields_rejected = ["relative_path", "reason", "sha256", "source_dataset"]
        writer = csv.DictWriter(stream, fieldnames=fields_rejected)
        writer.writeheader()
        for old in prior_rejected:
            writer.writerow({**old, "source_dataset": old.get("source_dataset") or "PlantVillage"})
        writer.writerows(rejected)
    with (DATASET_ROOT / "plant_coverage.csv").open("w", encoding="utf-8", newline="") as stream:
        plants = list_plants()
        writer = csv.DictWriter(stream, fieldnames=["plant_id", "display_name", "support_status", "unique_images", "coverage_status"])
        writer.writeheader()
        for plant in plants:
            count = plant_counts.get(plant["plant_id"], 0)
            writer.writerow({"plant_id": plant["plant_id"], "display_name": plant["display_name"],
                             "support_status": plant["support_status"], "unique_images": count,
                             "coverage_status": "represented" if count else "no_verified_images"})
    with (DATASET_ROOT / "class_distribution.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source_dataset", "original_class_name", "disease_label_id", "unique_images"])
        writer.writeheader()
        for (source, class_name, label_id), count in sorted(class_counts.items()):
            writer.writerow({"source_dataset": source, "original_class_name": class_name,
                             "disease_label_id": label_id, "unique_images": count})

    # Scan new images against the original and one another. Dense buckets are
    # skipped to bound work; candidate pairs are never removed automatically.
    near_new, skipped_buckets = _near_duplicate_pairs(index_rows, len(existing))
    prior_pair_keys = {(r.get("relative_path_a"), r.get("relative_path_b")) for r in prior_near}
    with prior_near_path.open("w", encoding="utf-8", newline="") as stream:
        near_fields = ["relative_path_a", "relative_path_b", "dhash_hamming_distance"]
        writer = csv.DictWriter(stream, fieldnames=near_fields)
        writer.writeheader()
        writer.writerows(prior_near)
        for pair in near_new:
            key = (pair["relative_path_a"], pair["relative_path_b"])
            if key not in prior_pair_keys:
                writer.writerow(pair)
                prior_pair_keys.add(key)

    report = {
        "generated_at": _now(), "dataset_name": "AgriVision-20K", "canonical_plant_count": len(list_plants()),
        "plant_taxonomy_version": json.loads((ROOT / "data" / "plants.json").read_text(encoding="utf-8"))["taxonomy_version"],
        "disease_taxonomy_version": json.loads((ROOT / "data" / "disease_taxonomy.json").read_text(encoding="utf-8"))["taxonomy_version"],
        "valid_unique_images_indexed": len(index_rows),
        "existing_plantvillage_rows_preserved": len(original_rows),
        "new_unique_images_indexed": len(index_rows) - len(existing),
        "represented_plant_count": sum(plant_counts.get(p["plant_id"], 0) > 0 for p in list_plants()),
        "new_images_by_source_dataset": dict(source_counts),
        "unique_images_by_plant_id": {p["plant_id"]: plant_counts.get(p["plant_id"], 0) for p in list_plants()} |
                                       {"unresolved": plant_counts.get("unresolved", 0)},
        "exact_duplicates_rejected": sum(r["reason"] == "exact_duplicate" for r in prior_rejected + rejected),
        "corrupt_or_unreadable_rejected": sum(r["reason"].startswith("corrupt_or_unreadable") for r in prior_rejected + rejected),
        "unsupported_files_rejected": sum(r["reason"] == "unsupported_format" for r in prior_rejected + rejected),
        "unresolved_label_counts": dict(label_counts), "mapped_health_and_disease_counts": dict(health_disease_counts),
        "image_format_counts": dict(format_counts),
        "image_dimensions": {"min_width": min((d[0] for d in dimensions), default=None),
                             "max_width": max((d[0] for d in dimensions), default=None),
                             "min_height": min((d[1] for d in dimensions), default=None),
                             "max_height": max((d[1] for d in dimensions), default=None)},
        "split_status": "not created; cross-source near-duplicate review and grouping are pending",
        "near_duplicate_candidate_pairs": len(prior_pair_keys),
        "near_duplicate_method": "64-bit dHash, five-band candidate index, Hamming distance <= 4; dense buckets >500 skipped",
        "near_duplicate_buckets_skipped": skipped_buckets,
        "near_duplicate_scan_exhaustive": False,
        "model_training_status": "not performed",
        "model_approval_status": "none",
        "source_validation_note": "Published dataset counts are source claims; actual local unique counts are in this report and CSVs.",
        "plantvillage_baseline_report": baseline_report,
        "preserved_preexisting_rejected_rows": old_rejected_count,
    }
    (PROCESSED / "validation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (DATASET_ROOT / "validation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_expansion_docs(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices={"download", "extract", "prepare"})
    args = parser.parse_args()
    if args.action == "download":
        download()
    elif args.action == "extract":
        extract()
    else:
        print(json.dumps(prepare(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
