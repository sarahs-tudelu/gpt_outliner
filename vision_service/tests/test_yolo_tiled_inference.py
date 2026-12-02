from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app.config import Settings
from app.pipeline.tiling import generate_tile_windows
from app.pipeline.yolo import run_yolo_segmentation


def test_yolo_tiles_project_to_page_and_merge_before_grouping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = Image.new("RGB", (300, 200), "white")
    model_path = tmp_path / "model.pt"
    model_path.touch()
    target_bbox = [80.0, 70.0, 120.0, 90.0]
    windows = generate_tile_windows(300, 200, 128, 0.25)

    class FakeYOLO:
        instance: "FakeYOLO | None" = None

        def __init__(self, path: str) -> None:
            assert path == str(model_path)
            self.tile_call = 0
            self.calls: list[tuple[tuple[int, int], int]] = []
            FakeYOLO.instance = self

        def predict(self, *, source, imgsz: int, **kwargs):
            assert isinstance(source, Image.Image)
            self.calls.append((source.size, imgsz))
            if source.size == image.size:
                return [_result(target_bbox, 0.70)]

            window = windows[self.tile_call]
            self.tile_call += 1
            x0, y0, x1, y1 = target_bbox
            if x0 >= window.x0 and y0 >= window.y0 and x1 <= window.x1 and y1 <= window.y1:
                return [_result([x0 - window.x0, y0 - window.y0, x1 - window.x0, y1 - window.y0], 0.90)]
            return [_result(None, 0.0)]

    ultralytics = ModuleType("ultralytics")
    ultralytics.YOLO = FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", ultralytics)
    settings = Settings(
        yolo_view_policy="grid",
        yolo_enabled=True,
        yolo_model_path=model_path,
        yolo_tiling_enabled=True,
        yolo_tile_size=128,
        yolo_tile_overlap=0.25,
        yolo_tile_imgsz=256,
        yolo_tile_batch=1,
        yolo_tile_max_tiles=16,
        yolo_imgsz=128,
    )

    candidates, logs = run_yolo_segmentation(image, {"dpi": 300}, settings)

    assert len(candidates) == 1
    assert candidates[0]["bbox_px"] == pytest.approx(target_bbox)
    assert candidates[0]["inference_scale"] == "tile"
    assert set(candidates[0]["merged_tile_sources"]) == {
        "full",
        "x0_y0_w128_h128",
    }
    assert FakeYOLO.instance is not None
    assert FakeYOLO.instance.calls[0] == ((300, 200), 128)
    assert len(FakeYOLO.instance.calls) == 1 + len(windows)
    assert any("before canopy-part grouping" in message for message in logs)


def _result(bbox: list[float] | None, score: float) -> SimpleNamespace:
    boxes = []
    if bbox is not None:
        boxes.append(
            SimpleNamespace(
                conf=np.asarray([score]),
                cls=np.asarray([0]),
                xyxy=np.asarray([bbox]),
            )
        )
    return SimpleNamespace(
        names={0: "canopy-deck"},
        boxes=boxes,
        masks=None,
    )
