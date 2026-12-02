from app.pipeline.geojson import detections_to_geojson


def test_geojson_schema_shape() -> None:
    geojson = detections_to_geojson(
        [
            {
                "id": "det-001",
                "polygon_pdf": [[0, 0], [10, 0], [10, 5], [0, 5], [0, 0]],
                "class": "canopy",
                "vision_class": "front-hanger-rod-canopy",
                "confidence": 0.7,
                "sam_score": 0.0,
                "bbox_px": [0, 0, 10, 5],
                "bbox_pdf": [0, 0, 10, 5],
                "prompts_used": [],
                "diagnostics": {"needs_review": False},
                "needs_review": False,
            }
        ]
    )
    assert geojson["type"] == "FeatureCollection"
    assert geojson["features"][0]["geometry"]["type"] == "Polygon"
    assert geojson["features"][0]["properties"]["class"] == "canopy"
    assert geojson["features"][0]["properties"]["vision_class"] == "front-hanger-rod-canopy"
    assert geojson["features"][0]["properties"]["source"] is None
