from __future__ import annotations

import json

from fastapi import HTTPException

from ..models import ExemplarMetadata


def parse_prompts(raw: str | None, default_prompts: list[str]) -> list[str]:
    if not raw:
        return default_prompts
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except Exception:
        pass
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_exemplars(raw: str | None) -> ExemplarMetadata | None:
    if not raw:
        return None
    try:
        return ExemplarMetadata.model_validate(json.loads(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid exemplar_metadata JSON: {exc}") from exc
