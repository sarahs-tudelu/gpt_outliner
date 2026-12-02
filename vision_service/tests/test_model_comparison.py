import pytest

from app.config import Settings
from app.model_catalog import catalog_entry, catalog_reference
from app.model_weights import list_yolo_weights, resolve_yolo_weight
from app.pipeline.runner import _yolo_settings_for_job
from app.pipeline.tiling import merge_tile_detections
from app.services.runpod_inference import _supports_record, _validated_output


def test_comparison_models_have_distinct_verified_identities():
    settings = Settings(runpod_model_catalog_enabled=True, runpod_serverless_enabled=True,
                        runpod_endpoint_id="endpoint", runpod_api_key="test", runpod_model_key="default")
    result = list_yolo_weights(settings)
    assert [len(item["classes"]) for item in result["checkpoints"]] == [9, 9, 12, 12, 3]
    assert result["channels"]["best_validated"] is None
    refs = [resolve_yolo_weight(settings, name) for name in ("latest-successful", "best-12-class", "original-3-class")]
    assert len({ref.sha256 for ref in refs}) == 3
    assert resolve_yolo_weight(settings).key == refs[0].key
    assert result["active"]["current_key"] == refs[0].key
    assert result["channels"]["production"]["key"] == refs[0].key
    for ref in refs:
        record = {"config": {"sam_mode": "vision_yolo", "model_reference": ref.model_dump(mode="json")}}
        assert _supports_record(record, settings)
        record["config"]["model_reference"]["sha256"] = "wrong"
        assert not _supports_record(record, settings)
    with pytest.raises(ValueError):
        resolve_yolo_weight(settings, "unavailable")


def test_comparison_profile_preserves_head_resolution_and_rod_merging():
    reference = catalog_reference(catalog_entry("best-12-class"), "endpoint")
    settings = _yolo_settings_for_job(Settings(), reference)
    assert settings.yolo_end2end is False
    assert settings.yolo_imgsz == settings.yolo_tile_imgsz == 2560
    assert settings.yolo_max_det == 500
    # IoU 0.4: neighboring rods survive the rod override, duplicate decks do not.
    detections = [
        {"score": score, "vision_class": cls, "bbox_px": bbox}
        for cls in ["hangar-rod", "canopy-deck"]
        for score, bbox in [(0.9, [0, 0, 10, 10]), (0.8, [4, 0, 14, 10])]
    ]
    merged = merge_tile_detections(detections, iou_threshold=0.3, ios_threshold=0.8,
                                   class_thresholds=settings.yolo_class_page_nms)
    assert [d["vision_class"] for d in merged].count("hangar-rod") == 2
    assert [d["vision_class"] for d in merged].count("canopy-deck") == 1


def test_catalog_default_is_pinned_when_no_model_ref_is_provided(monkeypatch):
    from app.services import job_records

    settings = Settings(runpod_model_catalog_enabled=True, yolo_remote_enabled=False,
                        runpod_endpoint_id="endpoint")
    monkeypatch.setattr(job_records, "settings", lambda: settings)
    reference = job_records._resolve_job_model(None, "vision_yolo")
    assert reference.key == catalog_entry("latest-successful")["key"]
    assert reference.sha256 == catalog_entry("latest-successful")["sha256"]
    assert catalog_entry("latest-successful")["metrics"]["run_status"] == "SUCCEEDED"


def test_worker_rejects_corrupt_checkpoint(tmp_path):
    from workers.runpod.handler import _verify_checkpoint
    path = tmp_path / "model.pt"
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        _verify_checkpoint(str(path), "0" * 64, 5)


def test_worker_result_must_match_checkpoint_digest():
    result = {"status": "COMPLETED", "output": {
        "geojson": {"type": "FeatureCollection", "features": []}, "overlay_base64": "",
        "model_reference": {"key": "model", "sha256": "wrong"},
    }}
    with pytest.raises(RuntimeError, match="SHA-256"):
        _validated_output(result, {"key": "model", "sha256": "expected"})


def test_latest_checkpoint_profile_preserves_disabled_ios_suppression():
    reference = catalog_reference(catalog_entry('latest-successful'),'endpoint')
    settings = _yolo_settings_for_job(Settings(),reference)
    assert settings.yolo_class_page_nms['hangar-rod'] == {'iou':.9,'ios':None}
    # A narrow nested rod has IoS=1 but low IoU; the selected profile retains it.
    detections = [{'score':.9,'vision_class':'hangar-rod','bbox_px':[0,0,10,100]},
                  {'score':.8,'vision_class':'hangar-rod','bbox_px':[2,20,8,40]}]
    assert len(merge_tile_detections(detections,iou_threshold=settings.yolo_tile_merge_iou,
                                   ios_threshold=settings.yolo_tile_merge_ios,
                                   class_thresholds=settings.yolo_class_page_nms)) == 2
