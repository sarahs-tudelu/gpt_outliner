from __future__ import annotations

from types import SimpleNamespace

from app.worker import batch
from workers.geometry import worker


class _FakeQuotasClient:
    def get_service_quota(self, ServiceCode: str, QuotaCode: str) -> dict:
        assert ServiceCode == "ec2"
        assert QuotaCode == "L-DB2E81BA"
        return {"Quota": {"Value": 0.0}}


def test_gpu_quota_check_blocks_batch_when_g_quota_is_zero(monkeypatch) -> None:
    monkeypatch.setattr(batch, "_service_quotas_client", lambda settings: _FakeQuotasClient())
    settings = SimpleNamespace(
        aws_region="us-east-1",
        sam_batch_quota_check_enabled=True,
        sam_batch_gpu_quota_code="L-DB2E81BA",
        sam_batch_required_g_vcpus=4,
    )

    allowed, message = batch._gpu_quota_allows_submit(settings)

    assert allowed is False
    assert message is not None
    assert "Running On-Demand G and VT instances" in message


def test_submitted_sam_batch_records_ignores_forced_fallback(monkeypatch) -> None:
    class FakeTable:
        def scan(self, **kwargs) -> dict:
            assert kwargs["ProjectionExpression"] == "job_id,payload"
            return {
                "Items": [
                    {
                        "job_id": "job-1",
                        "payload": (
                            '{"job_id":"job-1","status":"running","stage":"sam3_batch_submitted",'
                            '"artifacts":{"sam_batch_job_id":"batch-1","sam_batch_fallback_forced":true}}'
                        ),
                    },
                    {
                        "job_id": "job-2",
                        "payload": (
                            '{"job_id":"job-2","status":"running","stage":"sam3_batch_runnable",'
                            '"artifacts":{"sam_batch_job_id":"batch-2"}}'
                        ),
                    },
                ]
            }

    monkeypatch.setattr(batch, "_dynamodb_table", lambda settings: FakeTable())
    settings = SimpleNamespace(state_backend="dynamodb", dynamodb_table="jobs")

    records = batch._submitted_sam_batch_records(settings)

    assert [record["job_id"] for record in records] == ["job-2"]


def test_remote_weight_refresh_failure_does_not_stop_worker(monkeypatch, caplog) -> None:
    def fail_refresh(settings, *, force=False):
        raise RuntimeError("temporary registry outage")

    monkeypatch.setattr(worker, "refresh_yolo_weights", fail_refresh)
    settings = SimpleNamespace(yolo_remote_enabled=True, yolo_checkpoint_refresh_seconds=60)

    worker._refresh_yolo_weights(settings, force=True)
    next_refresh = worker._refresh_yolo_weights_when_due(0.0, settings)

    assert next_refresh > 0
    assert "worker will continue" in caplog.text
