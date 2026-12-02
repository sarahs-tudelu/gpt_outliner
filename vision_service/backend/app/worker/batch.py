from __future__ import annotations

import json
import logging
from typing import Any

from app.state import make_state_store

logger = logging.getLogger("canopy-sam-batch")

SAM_BATCH_WATCH_INTERVAL_SECONDS = 30
SAM_BATCH_PROGRESS = {
    "SUBMITTED": 15,
    "PENDING": 18,
    "RUNNABLE": 20,
    "STARTING": 25,
    "RUNNING": 30,
}
SAM_BATCH_MODES = {"sam3_text", "sam3_exemplar", "hybrid_vector_sam3", "hybrid_vision_sam3"}


def _service_quotas_client(settings: Any):
    import boto3

    return boto3.client("service-quotas", region_name=settings.aws_region)


def _batch_client(settings: Any):
    import boto3

    return boto3.client("batch", region_name=settings.aws_region)


def _dynamodb_table(settings: Any):
    import boto3

    return boto3.resource("dynamodb", region_name=settings.aws_region).Table(settings.dynamodb_table)


def submit_sam_batch(job_id: str, settings: Any) -> bool:
    state = make_state_store(settings)
    record = state.get(job_id)
    if not record:
        raise KeyError(job_id)
    if record["config"]["sam_mode"] == "hybrid_vision_sam3" and getattr(settings, "runpod_serverless_enabled", False):
        return False
    if record["config"]["sam_mode"] not in SAM_BATCH_MODES:
        return False
    if not settings.sam_batch_enabled:
        _log_state(
            state,
            job_id,
            "SAM 3 Batch is disabled for fast MVP processing; using deterministic geometry/vector fallback.",
        )
        return False
    if not settings.sam_batch_job_queue or not settings.sam_batch_job_definition:
        return False
    if record.get("artifacts", {}).get("sam_batch_fallback_forced"):
        return False

    allowed, quota_message = _gpu_quota_allows_submit(settings)
    if quota_message:
        _log_state(state, job_id, quota_message)
    if not allowed:
        return False

    response = _batch_client(settings).submit_job(
        jobName=f"canopy-sam3-{job_id[:12]}",
        jobQueue=settings.sam_batch_job_queue,
        jobDefinition=settings.sam_batch_job_definition,
        containerOverrides={
            "environment": [
                {"name": "JOB_ID", "value": job_id},
                {"name": "CANOPY_SAM3_ENABLED", "value": "true"},
            ]
        },
    )
    _mark_batch_submitted(state, job_id, response["jobId"])
    return True


def watch_sam_batch_jobs(settings: Any, state: Any, queue: Any) -> None:
    records = _submitted_sam_batch_records(settings)
    if not records:
        return

    by_batch_id = {record["artifacts"]["sam_batch_job_id"]: record for record in records}
    response = _batch_client(settings).describe_jobs(jobs=list(by_batch_id.keys()))
    for job in response.get("jobs", []):
        status = job.get("status")
        record = by_batch_id.get(job["jobId"])
        if not record:
            continue
        if status == "FAILED":
            _requeue_after_failed_sam_batch(state, queue, record, status, job.get("statusReason"))
        elif status in SAM_BATCH_PROGRESS:
            _update_sam_batch_status(state, record, status, job.get("statusReason"))


def _gpu_quota_allows_submit(settings: Any) -> tuple[bool, str | None]:
    if not settings.sam_batch_quota_check_enabled:
        return True, None

    try:
        response = _service_quotas_client(settings).get_service_quota(
            ServiceCode="ec2",
            QuotaCode=settings.sam_batch_gpu_quota_code,
        )
        value = float(response["Quota"]["Value"])
    except Exception as exc:
        return True, f"SAM 3 GPU quota check unavailable; submitting Batch job anyway: {exc}"

    required = float(settings.sam_batch_required_g_vcpus)
    if value >= required:
        return True, None
    return (
        False,
        (
            "SAM 3 GPU Batch skipped because AWS EC2 quota "
            f"'Running On-Demand G and VT instances' is {value:g} vCPUs; "
            f"need at least {required:g} for one g5.xlarge. "
            "Using deterministic geometry/vector fallback for this job."
        ),
    )


def _submitted_sam_batch_records(settings: Any, limit: int = 25) -> list[dict[str, Any]]:
    if settings.state_backend != "dynamodb" or not settings.dynamodb_table:
        return []

    records: list[dict[str, Any]] = []
    scan_kwargs: dict[str, Any] = {"ProjectionExpression": "job_id,payload"}
    while True:
        response = _dynamodb_table(settings).scan(**scan_kwargs)
        records.extend(_submitted_records_from_items(response.get("Items", []), limit - len(records)))
        if len(records) >= limit or "LastEvaluatedKey" not in response:
            return records
        scan_kwargs["ExclusiveStartKey"] = response["LastEvaluatedKey"]


def _submitted_records_from_items(items: list[dict[str, Any]], remaining: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in items:
        try:
            record = json.loads(item["payload"])
        except Exception:
            continue
        if _is_active_sam_batch_record(record):
            records.append(record)
            if len(records) >= remaining:
                return records
    return records


def _is_active_sam_batch_record(record: dict[str, Any]) -> bool:
    artifacts = record.get("artifacts", {})
    stage = str(record.get("stage") or "")
    return (
        record.get("status") == "running"
        and stage.startswith("sam3_batch")
        and bool(artifacts.get("sam_batch_job_id"))
        and not artifacts.get("sam_batch_fallback_forced")
    )


def _log_state(state: Any, job_id: str, message: str) -> None:
    def mutate(existing: dict[str, Any]) -> None:
        existing.setdefault("logs", []).append(message)

    state.update(job_id, mutate)


def _mark_batch_submitted(state: Any, job_id: str, batch_job_id: str) -> None:
    def mutate(existing: dict[str, Any]) -> None:
        existing["status"] = "running"
        existing["stage"] = "sam3_batch_submitted"
        existing["progress"] = 15
        existing.setdefault("artifacts", {})["sam_batch_job_id"] = batch_job_id
        existing.setdefault("logs", []).append(f"SAM 3 Batch job submitted: {batch_job_id}")

    state.update(job_id, mutate)


def _requeue_after_failed_sam_batch(
    state: Any,
    queue: Any,
    record: dict[str, Any],
    batch_status: str,
    reason: str | None,
) -> None:
    job_id = record["job_id"]
    batch_job_id = record.get("artifacts", {}).get("sam_batch_job_id")

    def mutate(existing: dict[str, Any]) -> None:
        artifacts = existing.setdefault("artifacts", {})
        artifacts["sam_batch_failed_job_id"] = batch_job_id
        artifacts["sam_batch_fallback_forced"] = True
        existing["status"] = "queued"
        existing["stage"] = "queued_after_sam3_batch_failed"
        existing["progress"] = 17
        existing.setdefault("logs", []).append(
            (
                "SAM 3 Batch job failed"
                f" ({batch_status}{': ' + reason if reason else ''}); "
                "requeued for deterministic geometry/vector fallback."
            )
        )

    state.update(job_id, mutate)
    queue.send({"job_id": job_id})
    logger.warning("Requeued job_id=%s after failed SAM 3 Batch job_id=%s", job_id, batch_job_id)


def _update_sam_batch_status(state: Any, record: dict[str, Any], batch_status: str, reason: str | None) -> None:
    job_id = record["job_id"]
    progress = SAM_BATCH_PROGRESS.get(batch_status, 15)

    def mutate(existing: dict[str, Any]) -> None:
        artifacts = existing.setdefault("artifacts", {})
        previous = artifacts.get("sam_batch_last_status")
        artifacts["sam_batch_last_status"] = batch_status
        artifacts["sam_batch_last_checked_at"] = _utc_now()
        existing["stage"] = f"sam3_batch_{batch_status.lower()}"
        existing["progress"] = max(int(existing.get("progress") or 0), progress)
        if previous != batch_status:
            existing.setdefault("logs", []).append(
                f"SAM 3 Batch status: {batch_status}{' - ' + reason if reason else ''}"
            )

    state.update(job_id, mutate)


def _utc_now() -> str:
    from app.state import utc_now

    return utc_now()
