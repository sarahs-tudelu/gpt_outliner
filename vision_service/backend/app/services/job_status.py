from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException

from ..state import utc_now

ACTIVE_STATUSES = {"queued", "running"}


def enrich_job_status(record: dict[str, Any], stale_seconds: int) -> dict[str, Any]:
    enriched = dict(record)
    now = datetime.now(timezone.utc)
    created_at = _parse_timestamp(record.get("created_at"))
    updated_at = _parse_timestamp(record.get("updated_at"))

    if created_at:
        enriched["runtime_seconds"] = round((now - created_at).total_seconds(), 1)
    if updated_at:
        stage_age = max(0.0, (now - updated_at).total_seconds())
        enriched["stage_age_seconds"] = round(stage_age, 1)
    else:
        stage_age = 0.0

    warnings = list(record.get("operational_warnings", []))
    is_stale = record.get("status") in ACTIVE_STATUSES and stage_age >= stale_seconds
    if is_stale:
        warnings.append(
            (
                f"No job update for {int(stage_age)}s while status={record.get('status')} "
                f"stage={record.get('stage')}. The worker or SAM Batch path may be stalled."
            )
        )

    enriched["is_stale"] = is_stale
    enriched["operational_warnings"] = warnings
    return enriched


def mark_job_for_retry(job_id: str, state: Any) -> dict[str, Any]:
    if not state.get(job_id):
        raise HTTPException(status_code=404, detail="Job not found.")

    def mutate(record: dict[str, Any]) -> None:
        if record.get("status") == "completed":
            raise HTTPException(status_code=409, detail="Completed jobs cannot be retried.")
        if record.get("status") in ACTIVE_STATUSES:
            raise HTTPException(status_code=409, detail="This job is already queued or running.")
        metrics = record.setdefault("metrics", {})
        metrics["retry_count"] = int(metrics.get("retry_count") or 0) + 1
        metrics["last_retry_at"] = utc_now()
        record["status"] = "queued"
        record["stage"] = "queued_retry"
        record["progress"] = 0
        record["errors"] = []
        previous_error = record.get("error")
        record["error"] = None
        record["operational_warnings"] = [
            warning for warning in record.get("operational_warnings", []) if warning != previous_error
        ]
        record.setdefault("logs", []).append("Job requeued for retry.")

    return state.update(job_id, mutate)


def _parse_timestamp(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        text = str(value)
        if text.endswith("Z"):
            text = f"{text[:-1]}+00:00"
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)
