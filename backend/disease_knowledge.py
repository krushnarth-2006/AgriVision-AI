"""Source-backed guidance for unified disease taxonomy labels.

Only entries with an authoritative reference are returned. This is deliberately
separate from the legacy chat/weather knowledge dictionary.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "disease_knowledge.json"


@lru_cache(maxsize=1)
def _load() -> dict:
    try:
        data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("Disease guidance data could not be loaded") from exc
    return {item["label_id"]: item for item in data.get("entries", [])}


def lookup(label_id: str) -> dict | None:
    """Return verified-by-reference facts for an exact taxonomy ID."""
    item = _load().get(label_id)
    if item is None:
        return None
    return dict(item, available=True)
