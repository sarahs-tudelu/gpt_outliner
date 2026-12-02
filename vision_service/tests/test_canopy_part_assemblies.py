from __future__ import annotations

from app.pipeline.assemblies import FRONT_ASSEMBLY, assemble_canopy_parts
from app.pipeline.coordinates import rect_polygon
from app.pipeline.runner import _classified_detection


def _part(label: str, bbox: list[float], score: float = 0.82) -> dict:
    return {
        "id": "",
        "source": "yolo",
        "polygon_pdf": rect_polygon(bbox),
        "bbox_pdf": bbox,
        "bbox_px": bbox,
        "score": score,
        "sam_score": 0.0,
        "yolo_score": score,
        "vector_geometry_score": 0.0,
        "prompts_used": [label],
        "vision_class": label,
        "mask": None,
    }


def test_assemble_generic_canopy_part_labels() -> None:
    parts = [
        _part("canopy-deck", [100.0, 220.0, 360.0, 235.0], 0.86),
        _part("hangar-rod", [140.0, 150.0, 143.0, 222.0], 0.72),
        _part("hangar-rod", [280.0, 150.0, 283.0, 222.0], 0.74),
        _part("bolt-connection", [138.0, 146.0, 145.0, 153.0], 0.66),
    ]

    assemblies, logs = assemble_canopy_parts(parts, {"dpi": 72})

    assert logs[0].startswith("YOLO part assembly produced")
    assert len(assemblies) == 1
    assembly = assemblies[0]
    assert assembly["source"] == "yolo_assembly"
    assert assembly["vision_class"] == FRONT_ASSEMBLY
    assert assembly["assembly_diagnostics"]["assembly_role_counts"] == {
        "deck": 1,
        "rod": 2,
        "bolt": 1,
    }
    assert assembly["bbox_pdf"][0] <= 100.0
    assert assembly["bbox_pdf"][3] >= 235.0

    classified = _classified_detection(assembly, {"lines": []})
    assert classified["diagnostics"]["assembly_parts"] == assembly["assembly_diagnostics"]["assembly_parts"]
