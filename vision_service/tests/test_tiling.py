from __future__ import annotations

from app.pipeline.tiling import (
    TileWindow,
    clip_bbox_to_tile,
    generate_tile_windows,
    is_bbox_clipped_by_tile,
    merge_tile_detections,
    project_bbox_from_tile,
)


def test_tile_windows_cover_page_edges_with_overlap() -> None:
    windows = generate_tile_windows(10_800, 7_200, 2_560, 0.25)

    assert windows[0] == TileWindow(0, 0, 2560, 2560)
    assert max(window.x1 for window in windows) == 10_800
    assert max(window.y1 for window in windows) == 7_200
    assert len(windows) == 24


def test_clip_and_project_bbox_preserves_global_coordinates() -> None:
    window = TileWindow(1000, 500, 3560, 3060)

    local, visibility = clip_bbox_to_tile([1200, 700, 1300, 900], window, min_visibility=0.9)

    assert visibility == 1.0
    assert local == [200.0, 200.0, 300.0, 400.0]
    assert project_bbox_from_tile(local, window) == [1200.0, 700.0, 1300.0, 900.0]


def test_partial_boundary_box_is_rejected_and_detected_as_clipped() -> None:
    window = TileWindow(1000, 0, 3560, 2560)

    local, visibility = clip_bbox_to_tile([950, 100, 1050, 300], window, min_visibility=0.9)

    assert local is None
    assert visibility == 0.5
    assert is_bbox_clipped_by_tile([0, 100, 50, 300], window, (5000, 3000)) is True


def test_merge_tile_detections_suppresses_same_class_overlap_only() -> None:
    detections = [
        {"vision_class": "hangar-rod", "bbox_px": [100, 100, 110, 300], "score": 0.8, "tile_id": "a"},
        {"vision_class": "hangar-rod", "bbox_px": [101, 101, 111, 299], "score": 0.7, "tile_id": "b"},
        {"vision_class": "bolt-connection", "bbox_px": [101, 101, 111, 299], "score": 0.9, "tile_id": "b"},
    ]

    merged = merge_tile_detections(detections, iou_threshold=0.5, ios_threshold=0.8)

    assert len(merged) == 2
    rod = next(item for item in merged if item["vision_class"] == "hangar-rod")
    assert rod["score"] == 0.8
    assert rod["merged_tile_sources"] == ["a", "b"]
