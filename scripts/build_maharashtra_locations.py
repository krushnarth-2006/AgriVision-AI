"""Build a compact Maharashtra place index from the GeoNames country dump.

GeoNames country dump: https://download.geonames.org/export/dump/IN.zip
State/district identifiers are resolved from the accompanying admin code files.
"""
from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data" / "locations" / "maharashtra_geonames.csv"
BASE = "https://download.geonames.org/export/dump/"
HEADERS = {"User-Agent": "AgriVisionAI/1.0 (Maharashtra place index build)"}


def download(name: str) -> bytes:
    response = requests.get(BASE + name, headers=HEADERS, timeout=90)
    response.raise_for_status()
    return response.content


def main() -> None:
    state_codes = download("admin1CodesASCII.txt").decode("utf-8").splitlines()
    state_rows = [line.split("\t") for line in state_codes]
    state = next((row for row in state_rows if row[0].startswith("IN.") and row[1].casefold() == "maharashtra"), None)
    if not state:
        raise RuntimeError("Maharashtra GeoNames state identifier was not found")
    admin1_code = state[0].split(".", 1)[1]
    state_geonames_id = int(state[3])

    divisions = {}
    for line in download("admin2Codes.txt").decode("utf-8").splitlines():
        row = line.split("\t")
        if len(row) >= 3 and row[0].startswith(f"IN.{admin1_code}."):
            divisions[row[0]] = row[2] or row[1]
    country_dump = zipfile.ZipFile(io.BytesIO(download("IN.zip")))
    rows = []
    seen = set()
    for raw in country_dump.read("IN.txt").decode("utf-8").splitlines():
        fields = raw.split("\t")
        if len(fields) < 19 or fields[8] != "IN" or fields[10] != admin1_code:
            continue
        feature_class, feature_code = fields[6], fields[7]
        if feature_class != "P" and feature_code not in {"ADM2", "ADM3", "ADM4"}:
            continue
        identifier = int(fields[0])
        if identifier in seen:
            continue
        seen.add(identifier)
        rows.append({
            "geoname_id": identifier,
            "name": fields[1],
            "ascii_name": fields[2],
            "latitude": fields[4],
            "longitude": fields[5],
            "feature_code": feature_code,
            "district": divisions.get(f"IN.{admin1_code}.{fields[11]}", ""),
            "population": int(fields[14] or 0),
            "admin1_id": state_geonames_id,
            "country_code": "IN",
        })
    rows.sort(key=lambda row: (row["ascii_name"].casefold(), row["geoname_id"]))
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    with DESTINATION.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} Maharashtra place/admin records to {DESTINATION}")
    print(f"GeoNames state id: {state_geonames_id}; GeoNames admin1 code: {admin1_code}")


if __name__ == "__main__":
    main()
