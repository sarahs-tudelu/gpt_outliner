from __future__ import annotations

import json
from pathlib import Path

import app.model_weights as model_weights
import app.pipeline.runner as runner
from app.config import Settings
from app.model_weights import refresh_yolo_weights
from app.models import JobConfig, JobRecord, ModelReference, YoloInferenceProfile
from app.pipeline.runner import run_pipeline_job
from app.pipeline.synthetic import create_synthetic_pdf
from app.state import FileStateStore, utc_now
from app.storage import LocalObjectStorage


FAKE_REMOTE = {
    "bucket": "bucket",
    "key": "training/yolo/checkpoints/canopy-yolo-2026-07-10_15-53-16Z.pt",
    "etag": "abc123",
    "size": 5505477,
    "uploaded_at": "2026-07-10T15:53:16Z",
}


def _enabled_settings(tmp_path: Path) -> Settings:
    return Settings(
        yolo_remote_enabled=True,
        yolo_checkpoint_bucket="bucket",
        yolo_model_path=tmp_path / "weights" / "canopy-yolo.pt",
        yolo_checkpoint_refresh_seconds=60,
    )


def test_refresh_is_noop_when_remote_disabled(tmp_path: Path) -> None:
    settings = Settings(yolo_remote_enabled=False, yolo_model_path=tmp_path / "w.pt")
    assert refresh_yolo_weights(settings, force=True) == []


def test_refresh_downloads_then_respects_ttl(monkeypatch, tmp_path: Path) -> None:
    settings = _enabled_settings(tmp_path)
    calls = {"resolve": 0, "download": 0}

    def fake_resolve(_settings):
        calls["resolve"] += 1
        return dict(FAKE_REMOTE)

    def fake_download(model_path, remote, _settings):
        calls["download"] += 1
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_bytes(b"weights")
        model_weights._metadata_path(model_path).write_text(json.dumps(remote), encoding="utf-8")

    monkeypatch.setattr(model_weights, "_last_refresh_at", 0.0)
    monkeypatch.setattr(model_weights, "_resolve_remote_checkpoint", fake_resolve)
    monkeypatch.setattr(model_weights, "_download_checkpoint", fake_download)

    notes = refresh_yolo_weights(settings)
    assert calls == {"resolve": 1, "download": 1}
    assert notes and "Updated YOLO weights" in notes[0]
    assert FAKE_REMOTE["key"] in notes[0]

    # inside the TTL window nothing happens
    assert refresh_yolo_weights(settings) == []
    assert calls["resolve"] == 1

    # force bypasses the TTL; weights are already current so no re-download
    notes = refresh_yolo_weights(settings, force=True)
    assert calls == {"resolve": 2, "download": 1}
    assert notes and "already current" in notes[0]


def test_refresh_failure_surfaces_note_and_keeps_local_weights(monkeypatch, tmp_path: Path) -> None:
    settings = _enabled_settings(tmp_path)

    def broken_resolve(_settings):
        raise RuntimeError("expired token")

    monkeypatch.setattr(model_weights, "_last_refresh_at", 0.0)
    monkeypatch.setattr(model_weights, "_resolve_remote_checkpoint", broken_resolve)

    notes = refresh_yolo_weights(settings, force=True)
    assert notes and "refresh failed" in notes[0]
    assert "expired token" in notes[0]


def test_is_checkpoint_key() -> None:
    prefix = "training/yolo/checkpoints"
    good = f"{prefix}/canopy-yolo-2026-07-10_15-53-16Z.pt"
    assert model_weights._is_checkpoint_key(good, prefix)
    assert not model_weights._is_checkpoint_key(f"{prefix}/latest.pt", prefix)
    assert not model_weights._is_checkpoint_key("training/yolo/run/output/weights/best.pt", prefix)
    assert not model_weights._is_checkpoint_key(f"{prefix}/canopy-yolo-x.txt", prefix)


def test_local_checkpoint_is_current(tmp_path: Path) -> None:
    model_path = tmp_path / "canopy-yolo.pt"
    assert not model_weights._local_checkpoint_is_current(model_path, FAKE_REMOTE)

    model_path.write_bytes(b"weights")
    assert not model_weights._local_checkpoint_is_current(model_path, FAKE_REMOTE)

    model_weights._metadata_path(model_path).write_text(json.dumps(FAKE_REMOTE), encoding="utf-8")
    assert model_weights._local_checkpoint_is_current(model_path, FAKE_REMOTE)

    stale = {**FAKE_REMOTE, "etag": "different"}
    assert not model_weights._local_checkpoint_is_current(model_path, stale)


def test_pipeline_refreshes_weights_before_vision_inference(monkeypatch, tmp_path: Path) -> None:
    pdf = create_synthetic_pdf(tmp_path / "multi.pdf", "multi")
    settings = Settings(
        data_dir=tmp_path,
        storage_backend="local",
        state_backend="file",
        queue_backend="local",
        sam3_enabled=False,
        yolo_enabled=True,
        yolo_remote_enabled=True,
        yolo_checkpoint_bucket="bucket",
        yolo_model_path=tmp_path / "weights" / "canopy-yolo.pt",
    )
    refreshed: list[bool] = []

    def fake_refresh(_settings, *, force: bool = False):
        refreshed.append(force)
        return ["Updated YOLO weights from s3://bucket/checkpoints/canopy-yolo-test.pt (now)."]

    monkeypatch.setattr(runner, "refresh_yolo_weights", fake_refresh)
    monkeypatch.setattr(
        runner,
        "run_yolo_segmentation",
        lambda image, bundle, settings, model_path=None: ([], ["yolo stubbed"]),
    )

    storage = LocalObjectStorage(settings.object_root)
    state = FileStateStore(settings.state_path)
    storage.put_bytes("jobs/test/input.pdf", pdf.read_bytes(), "application/pdf")
    now = utc_now()
    config = JobConfig(
        job_id="test",
        pdf_key="jobs/test/input.pdf",
        page_number=1,
        dpi=144,
        sam_mode="vision_yolo",
        text_prompts=settings.default_prompts,
    )
    state.put(
        JobRecord(
            job_id="test",
            status="queued",
            progress=0,
            stage="queued",
            config=config,
            created_at=now,
            updated_at=now,
        ).model_dump(mode="json")
    )

    geojson = run_pipeline_job("test", settings, storage, state)

    assert refreshed == [False]  # refreshed once, TTL-gated (not forced)
    assert geojson["features"] == []
    record = state.get("test")
    assert any("Updated YOLO weights" in line for line in record["logs"])
    assert any("Strict vision_yolo excluded" in line for line in record["logs"])


def test_pipeline_uses_job_scoped_model_without_refreshing_latest(monkeypatch, tmp_path: Path) -> None:
    pdf = create_synthetic_pdf(tmp_path / "multi.pdf", "multi")
    selected_model = tmp_path / "weights" / "immutable.pt"
    selected_model.parent.mkdir(parents=True)
    selected_model.write_bytes(b"weights")
    settings = Settings(
        data_dir=tmp_path,
        storage_backend="local",
        state_backend="file",
        queue_backend="local",
        sam3_enabled=False,
        yolo_enabled=True,
        yolo_remote_enabled=True,
        yolo_checkpoint_bucket="bucket",
        yolo_model_path=tmp_path / "weights" / "default.pt",
    )
    used_paths: list[Path | None] = []
    used_profiles: list[tuple[float, dict[str, float], float]] = []

    monkeypatch.setattr(
        runner,
        "refresh_yolo_weights",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("latest must not refresh")),
    )
    monkeypatch.setattr(runner, "materialize_yolo_weight", lambda *_args: selected_model)
    monkeypatch.setattr(
        runner,
        "run_yolo_segmentation",
        lambda image, bundle, app_settings, model_path=None: (
            used_paths.append(model_path)
            or used_profiles.append(
                (
                    app_settings.yolo_confidence,
                    app_settings.yolo_class_confidence,
                    app_settings.yolo_tile_merge_iou,
                )
            )
            or [],
            ["yolo stubbed"],
        ),
    )

    storage = LocalObjectStorage(settings.object_root)
    state = FileStateStore(settings.state_path)
    storage.put_bytes("jobs/immutable/input.pdf", pdf.read_bytes(), "application/pdf")
    now = utc_now()
    reference = ModelReference(
        bucket="bucket",
        key="training/yolo/checkpoints/runs/test/model.pt",
        uri="s3://bucket/training/yolo/checkpoints/runs/test/model.pt",
        etag="etag",
        size=7,
        inference=YoloInferenceProfile(
            label="Max F2",
            confidence=0.0025,
            class_confidence={
                "canopy-deck": 0.01,
                "hangar-rod": 0.0025,
                "bolt-connection": 0.3,
            },
            tile_merge_iou=0.5,
        ),
    )
    config = JobConfig(
        job_id="immutable",
        pdf_key="jobs/immutable/input.pdf",
        page_number=1,
        dpi=144,
        sam_mode="vision_yolo",
        text_prompts=settings.default_prompts,
        model_reference=reference,
    )
    state.put(
        JobRecord(
            job_id="immutable",
            status="queued",
            progress=0,
            stage="queued",
            config=config,
            created_at=now,
            updated_at=now,
        ).model_dump(mode="json")
    )

    run_pipeline_job("immutable", settings, storage, state)

    assert used_paths == [selected_model]
    assert used_profiles == [
        (
            0.0025,
            {
                "canopy-deck": 0.01,
                "hangar-rod": 0.0025,
                "bolt-connection": 0.3,
            },
            0.5,
        )
    ]
    assert any("Using job-scoped YOLO model" in line for line in state.get("immutable")["logs"])
    assert any("Using checkpoint inference profile Max F2" in line for line in state.get("immutable")["logs"])
