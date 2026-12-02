"""Curated, immutable comparison checkpoints shared by API and inference."""
from __future__ import annotations

import json
import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

from .models import ModelReference


@lru_cache(maxsize=1)
def model_catalog() -> dict[str, Any]:
    return json.loads(Path(__file__).with_name("model_catalog.json").read_text(encoding="utf-8"))


DEFAULT_FAMILY = "elevation_v2"
GENERIC_ALIASES = frozenset({
    "auto_latest", "latest", "latest-candidate", "best", "best-validated", "production", "latest-successful",
})


def entry_family(entry: dict[str, Any]) -> str:
    return str(entry.get("family") or DEFAULT_FAMILY)


def catalog_entry(ref: str, family: str | None = None) -> dict[str, Any]:
    """Resolve an alias or immutable key, optionally within one detector family.

    Generic aliases (``auto_latest``, ``production``...) belong to the elevation
    family unless ``family`` selects another family, in which case that family's
    published default is used. A family with no published checkpoint fails
    closed so a plan page is never served by elevation weights.
    """

    catalog = model_catalog()
    requested = str(ref or "auto_latest")
    if family and family != DEFAULT_FAMILY and requested in GENERIC_ALIASES:
        published = (catalog.get("families") or {}).get(family) or {}
        default = published.get("default")
        if not default:
            raise ValueError(
                f"No {family} checkpoint is published on this inference endpoint; "
                f"{published.get('status') or 'train and publish one first'}"
            )
        requested = str(default)
    key = catalog["aliases"].get(requested, requested)
    for entry in catalog["models"]:
        if entry["key"] == key:
            if family and entry_family(entry) != family:
                raise ValueError(
                    f"Checkpoint {ref!r} belongs to {entry_family(entry)}, not {family}"
                )
            return entry
    raise ValueError(f"Checkpoint {ref!r} is not available on this inference endpoint")


def catalog_reference(entry: dict[str, Any], endpoint_id: str) -> ModelReference:
    return ModelReference(
        bucket="runpod", key=entry["key"],
        uri=f"runpod://{endpoint_id}/{entry['key']}",
        etag=entry["sha256"], sha256=entry["sha256"], size=entry["size"],
        run_name=entry["run_name"], inference=entry["inference"],
        family=entry_family(entry),
        requires_review=entry_family(entry) == "plan_v1" and entry.get("metrics", {}).get("qualified") is False,
    )


@lru_cache(maxsize=4)
def verify_checkpoint(path: str, expected_sha256: str, expected_size: int) -> None:
    checkpoint = Path(path)
    if checkpoint.stat().st_size != expected_size:
        raise ValueError("Baked checkpoint size does not match the catalog")
    with checkpoint.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError("Baked checkpoint SHA-256 does not match the catalog")
