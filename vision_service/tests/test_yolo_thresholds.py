from __future__ import annotations

from app.config import Settings
from app.pipeline.yolo import _class_confidence, _prediction_confidence


def test_yolo_uses_lowest_class_threshold_for_prediction_collection() -> None:
    settings = Settings(
        yolo_confidence=0.35,
        yolo_class_confidence={
            "canopy-deck": 0.075,
            "hangar-rod": 0.075,
            "bolt-connection": 0.15,
        },
    )

    assert _prediction_confidence(settings) == 0.075
    assert _class_confidence("hangar-rod", settings) == 0.075
    assert _class_confidence("canopy-deck", settings) == 0.075
    assert _class_confidence("bolt-connection", settings) == 0.15
    assert _class_confidence("unknown", settings) == 0.35
