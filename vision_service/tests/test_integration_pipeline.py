from app.config import Settings
from app.models import JobConfig, JobRecord
from app.pipeline.synthetic import create_synthetic_pdf
from app.pipeline.runner import run_pipeline_job
from app.state import FileStateStore, utc_now
from app.storage import LocalObjectStorage


def test_pipeline_generates_overlay_and_geojson(tmp_path) -> None:
    pdf = create_synthetic_pdf(tmp_path / "multi.pdf", "multi")
    settings = Settings(
        data_dir=tmp_path,
        storage_backend="local",
        state_backend="file",
        queue_backend="local",
        sam3_enabled=False,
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
        sam_mode="geometry_only",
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
    classes = {feature["properties"]["class"] for feature in geojson["features"]}
    assert classes == {"canopy"}
    assert storage.exists("jobs/test/overlay.png")
    assert storage.exists("jobs/test/result.geojson")
