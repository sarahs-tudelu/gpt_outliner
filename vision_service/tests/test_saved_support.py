from copy import deepcopy

from app.pipeline.classifier import refresh_saved_support, SUPPORT_CLASSIFICATION_VERSION


def legacy_feature():
    return {"id": "det-020", "geometry": {"type": "Polygon", "coordinates": [[[100, 200], [300, 215]]]},
            "properties": {"class": "canopy", "system_type": "mixed_support", "needs_review": True, "confidence": 0.71,
                           "diagnostics": {"candidate_source": "yolo_assembly", "view_family": "elevation",
                            "support_bbox_pdf": [100, 200, 300, 215], "support_inference_label": "hanger-rod",
                            "assembly_role_counts": {"deck": 1, "post": 1}, "posts_detected": 16, "hanger_rods_detected": 19,
                            "assembly_parts": [{"role": "deck", "bbox_pdf": [100, 200, 300, 215], "score": 0.25},
                                               {"role": "post", "bbox_pdf": [120, 210, 130, 350], "score": 0.105}],
                            "support_lines": [{"kind": "hanger_rod", "x1": 200, "x2": 200, "y1": 100, "y2": 350}]}}}


def test_saved_evidence_repair_is_idempotent_and_preserves_geometry_confidence_review():
    item = legacy_feature(); before = deepcopy(item)
    refresh_saved_support(item)
    assert item["geometry"] == before["geometry"]
    props = item["properties"]
    assert props["system_type"] == "post_supported"
    assert props["confidence"] == 0.71 and props["needs_review"]
    assert props["diagnostics"]["support_classification_version"] == SUPPORT_CLASSIFICATION_VERSION
    assert props["diagnostics"]["previous_system_type"] == "mixed_support"
    assert props["diagnostics"]["posts_detected"] == 1
    assert props["diagnostics"]["hanger_rods_detected"] == 0
    repaired = deepcopy(item); refresh_saved_support(item)
    assert item == repaired


def test_manual_and_plan_results_are_not_reclassified():
    for update in [{"manually_corrected": True}, {"diagnostics": {"view_family": "plan"}}]:
        item = legacy_feature(); item["properties"].update(update); before = deepcopy(item)
        refresh_saved_support(item)
        assert item == before


def test_job_result_refresh_does_not_write_artifacts_and_preserves_legacy_manual_jobs(monkeypatch):
    import json
    from app.api import routes
    source = {"type": "FeatureCollection", "features": [legacy_feature()]}
    class ReadOnlyStore:
        def exists(self, key):
            return True
        def get_json(self, key):
            return deepcopy(source)
    record = {"artifacts": {"result": "result.geojson"}, "logs": []}
    monkeypatch.setattr(routes, "storage", ReadOnlyStore)
    monkeypatch.setattr(routes, "_get_record", lambda job_id: record)
    result = json.loads(routes.get_result("job").body)
    assert result["features"][0]["properties"]["system_type"] == "post_supported"
    assert source["features"][0]["properties"]["system_type"] == "mixed_support"
    record["logs"].append("Manual corrections saved.")
    assert json.loads(routes.get_result("job").body) == source
