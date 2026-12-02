from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException

from app.services.job_status import enrich_job_status, mark_job_for_retry


class FakeState:
    def __init__(self, record: dict | None):
        self.record = record

    def get(self, job_id: str) -> dict | None:
        if self.record and self.record["job_id"] == job_id:
            return self.record
        return None

    def update(self, job_id: str, mutator):
        if not self.record or self.record["job_id"] != job_id:
            raise KeyError(job_id)
        mutator(self.record)
        return self.record


def _iso(seconds_ago: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)).isoformat()


def test_enrich_job_status_flags_stale_active_job() -> None:
    record = {
        "job_id": "job-1",
        "status": "running",
        "stage": "sam3_segmentation",
        "progress": 55,
        "created_at": _iso(300),
        "updated_at": _iso(180),
    }

    enriched = enrich_job_status(record, stale_seconds=120)

    assert enriched["is_stale"] is True
    assert enriched["runtime_seconds"] >= 299
    assert enriched["stage_age_seconds"] >= 179
    assert "No job update" in enriched["operational_warnings"][0]


def test_enrich_job_status_does_not_flag_completed_job_stale() -> None:
    record = {
        "job_id": "job-1",
        "status": "completed",
        "stage": "completed",
        "progress": 100,
        "created_at": _iso(300),
        "updated_at": _iso(180),
    }

    enriched = enrich_job_status(record, stale_seconds=120)

    assert enriched["is_stale"] is False
    assert enriched["operational_warnings"] == []


def test_mark_job_for_retry_resets_failed_job() -> None:
    state = FakeState(
        {
            "job_id": "job-1",
            "status": "failed",
            "stage": "failed",
            "progress": 55,
            "errors": ["boom"],
            "logs": [],
            "metrics": {"retry_count": 1},
        }
    )

    record = mark_job_for_retry("job-1", state)

    assert record["status"] == "queued"
    assert record["stage"] == "queued_retry"
    assert record["progress"] == 0
    assert record["errors"] == []
    assert record["metrics"]["retry_count"] == 2
    assert record["logs"] == ["Job requeued for retry."]


def test_mark_job_for_retry_rejects_completed_job() -> None:
    state = FakeState({"job_id": "job-1", "status": "completed"})

    with pytest.raises(HTTPException) as exc:
        mark_job_for_retry("job-1", state)

    assert exc.value.status_code == 409
