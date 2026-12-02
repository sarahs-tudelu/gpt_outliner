"""Validate the CPU preparation supplied by VECTRIM before reusing native text."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

NATIVE_INPUT_SCHEMA = "canopy-native-input-v1"
MAX_NATIVE_INPUT_BYTES = 32_000_000


def validate_native_preparation(payload: Any, source, document, numbers: list[int]) -> dict[int, dict]:
    def require(condition, message):
        if not condition:
            raise ValueError(f"Invalid native preparation: {message}")

    require(isinstance(payload, dict), "expected an object")
    require(payload.get("schema") == NATIVE_INPUT_SCHEMA, "unsupported schema")
    require(payload.get("coordinate_space") == "rotated_pdf_points", "unsupported coordinate frame")
    require(payload.get("source_page_numbers") == numbers, "source page selection differs")
    require(type(payload.get("pdf_page_count")) is int and payload["pdf_page_count"] == document.page_count,
            "PDF page count differs")
    digest = hashlib.sha256()
    if isinstance(source, (bytes, bytearray)):
        digest.update(source)
    else:
        with Path(source).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    require(payload.get("source_pdf_sha256") == digest.hexdigest(), "PDF checksum differs")
    pages = payload.get("pages")
    require(isinstance(pages, list) and len(pages) == len(numbers), "page list differs")
    result = {}
    for number, raw in zip(numbers, pages, strict=True):
        require(isinstance(raw, dict) and type(raw.get("page_number")) is int
                and raw["page_number"] == number, "source page identity differs")
        page = document[number - 1]
        for name, expected in (("page_width", page.rect.width), ("page_height", page.rect.height),
                               ("rotation", page.rotation), ("embedded_images_count", len(page.get_images(full=True)))):
            value = raw.get(name)
            require(type(value) in (int, float) and math.isfinite(value) and abs(value - expected) < .001,
                    f"page {number} {name} differs")
        texts = raw.get("texts")
        require(isinstance(texts, list), f"page {number} needs native text entries")
        cleaned = []
        for entry in texts:
            require(isinstance(entry, dict) and isinstance(entry.get("text"), str)
                    and entry.get("source") == "pdf_text", "invalid native text entry")
            box = entry.get("bbox")
            require(isinstance(box, list) and len(box) == 4
                    and all(type(v) in (int, float) and math.isfinite(v) for v in box), "invalid text bounds")
            require(box[0] <= box[2] and box[1] <= box[3], "inverted text bounds")
            cleaned.append({"text": entry["text"], "bbox": box, "source": "pdf_text"})
        # Do not accept caller-supplied model routing, recovered text or view
        # regions. Those belong to this service's preprocessing stages.
        result[number] = {"page_number": number, "page_width": page.rect.width,
                          "page_height": page.rect.height, "texts": cleaned,
                          "embedded_images_count": raw["embedded_images_count"]}
    return result
