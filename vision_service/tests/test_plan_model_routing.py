from __future__ import annotations

import pytest
from fastapi import HTTPException

from app.config import Settings
from app.model_catalog import catalog_entry, catalog_reference, model_catalog
from app.model_weights import resolve_yolo_weight
from app.services import job_records


def test_catalog_has_pinned_plan_candidate_and_preserves_elevation_default() -> None:
    catalog = model_catalog()
    assert {entry["family"] for entry in catalog["models"]} == {"elevation_v2", "plan_v1"}
    assert catalog["families"]["plan_v1"]["default"] == "plan-latest-successful"
    plan = catalog_entry("auto_latest", "plan_v1")
    assert plan["source_sha256"] == "a6a5716dc2bbe4db177c53eb8ad83a4aae4d2442968243ccea5905eba5a02d02"
    assert plan["filename"] == "canopy-plan-r17-epoch12.pt"
    assert catalog_entry("plan-r16-epoch6", "plan_v1")["metrics"]["epoch"] == 6
    assert plan["metrics"]["qualified"] is False
    assert catalog_reference(plan, "gpu").requires_review
    assert catalog_reference(catalog_entry("production"), "gpu").family == "elevation_v2"


def test_generic_alias_in_unpublished_family_fails_closed(monkeypatch) -> None:
    from copy import deepcopy
    from app import model_catalog as module
    empty = deepcopy(model_catalog())
    empty["families"]["plan_v1"]["default"] = None
    monkeypatch.setattr(module, "model_catalog", lambda: empty)
    with pytest.raises(ValueError, match="No plan_v1 checkpoint"):
        catalog_entry("auto_latest", "plan_v1")


def test_elevation_checkpoint_cannot_be_requested_as_plan() -> None:
    with pytest.raises(ValueError, match="belongs to elevation_v2"):
        catalog_entry("original-3-class", "plan_v1")


def test_resolve_plan_weight_uses_baked_plan_key(tmp_path) -> None:
    settings = Settings(
        data_dir=tmp_path, runpod_serverless_enabled=True, runpod_endpoint_id="endpoint",
        runpod_model_key="training/yolo/checkpoints/runs/elev/model.pt",
        runpod_plan_model_key="training/yolo/checkpoints/runs/plan-v1/model.pt",
    )
    reference = resolve_yolo_weight(settings, "auto_latest", "plan_v1")
    assert reference.family == "plan_v1"
    assert reference.key.endswith("plan-v1/model.pt")
    elevation = resolve_yolo_weight(settings, "auto_latest")
    assert elevation.key.endswith("elev/model.pt")
    assert elevation.family is None


def test_resolve_plan_weight_without_any_plan_source_is_an_error(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path, runpod_serverless_enabled=True, runpod_endpoint_id="endpoint",
                        runpod_model_key="training/yolo/checkpoints/runs/elev/model.pt")
    with pytest.raises(ValueError, match="No plan_v1 checkpoint is available"):
        resolve_yolo_weight(settings, "auto_latest", "plan_v1")


def test_explicit_plan_job_resolves_plan_checkpoint(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        job_records, "settings",
        lambda: Settings(data_dir=tmp_path, runpod_model_catalog_enabled=True, runpod_endpoint_id="endpoint"),
    )
    assert job_records._resolve_job_model(None, "vision_yolo", "plan").family == "plan_v1"
    # Auto routing keeps the elevation default and defers the plan decision to the worker.
    assert job_records._resolve_job_model(None, "vision_yolo", "auto").family == "elevation_v2"


def test_local_plan_weights_need_no_registry_reference(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(job_records, "settings", lambda: Settings(data_dir=tmp_path, yolo_plan_model_path=tmp_path / "plan.pt"))
    assert job_records._resolve_job_model(None, "vision_yolo", "plan") is None
