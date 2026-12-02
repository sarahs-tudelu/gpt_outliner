from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class TileWindow:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def as_list(self) -> list[int]:
        return [self.x0, self.y0, self.x1, self.y1]


def generate_tile_windows(
    image_width: int,
    image_height: int,
    tile_size: int,
    overlap_ratio: float,
) -> list[TileWindow]:
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")
    if tile_size <= 0:
        raise ValueError("Tile size must be positive.")
    if not 0.0 <= overlap_ratio < 1.0:
        raise ValueError("Tile overlap ratio must be in [0, 1).")

    tile_width = min(tile_size, image_width)
    tile_height = min(tile_size, image_height)
    stride = max(1, round(tile_size * (1.0 - overlap_ratio)))
    x_positions = _axis_positions(image_width, tile_width, stride)
    y_positions = _axis_positions(image_height, tile_height, stride)
    return [
        TileWindow(x0=x, y0=y, x1=x + tile_width, y1=y + tile_height)
        for y in y_positions
        for x in x_positions
    ]


def clip_bbox_to_tile(
    bbox_px: Iterable[float],
    window: TileWindow,
    *,
    min_visibility: float,
) -> tuple[list[float] | None, float]:
    if not 0.0 <= min_visibility <= 1.0:
        raise ValueError("Minimum visibility must be in [0, 1].")
    x0, y0, x1, y1 = [float(value) for value in bbox_px]
    original_area = _bbox_area([x0, y0, x1, y1])
    if original_area <= 0:
        return None, 0.0

    clipped = [
        max(x0, float(window.x0)),
        max(y0, float(window.y0)),
        min(x1, float(window.x1)),
        min(y1, float(window.y1)),
    ]
    visible_area = _bbox_area(clipped)
    visibility = visible_area / original_area
    if visible_area <= 0 or visibility < min_visibility:
        return None, visibility
    return [
        clipped[0] - window.x0,
        clipped[1] - window.y0,
        clipped[2] - window.x0,
        clipped[3] - window.y0,
    ], visibility


def is_bbox_clipped_by_tile(
    local_bbox_px: Iterable[float],
    window: TileWindow,
    image_size: tuple[int, int],
    *,
    margin_px: float = 2.0,
) -> bool:
    x0, y0, x1, y1 = [float(value) for value in local_bbox_px]
    image_width, image_height = image_size
    touches_internal_left = window.x0 > 0 and x0 <= margin_px
    touches_internal_top = window.y0 > 0 and y0 <= margin_px
    touches_internal_right = window.x1 < image_width and x1 >= window.width - margin_px
    touches_internal_bottom = window.y1 < image_height and y1 >= window.height - margin_px
    return any(
        (touches_internal_left, touches_internal_top, touches_internal_right, touches_internal_bottom)
    )


def project_bbox_from_tile(local_bbox_px: Iterable[float], window: TileWindow) -> list[float]:
    x0, y0, x1, y1 = [float(value) for value in local_bbox_px]
    return [x0 + window.x0, y0 + window.y0, x1 + window.x0, y1 + window.y0]


def merge_tile_detections(
    detections: list[dict[str, Any]],
    *,
    iou_threshold: float,
    ios_threshold: float,
    class_thresholds: dict[str, dict[str, float | None]] | None = None,
    stable_confidence_order: bool = False,
) -> list[dict[str, Any]]:
    if not 0.0 <= iou_threshold <= 1.0 or not 0.0 <= ios_threshold <= 1.0:
        raise ValueError("Merge thresholds must be in [0, 1].")

    ordered = sorted(detections, key=lambda item: -float(item.get("score") or 0.0)) if stable_confidence_order else sorted(
        detections,
        key=lambda item: (
            float(item.get("score") or 0.0),
            1 if item.get("inference_scale") == "tile" else 0,
            _bbox_area(item.get("bbox_px") or [0, 0, 0, 0]),
        ),
        reverse=True,
    )
    kept: list[dict[str, Any]] = []
    for candidate in ordered:
        candidate_class = str(candidate.get("vision_class") or "")
        overrides = (class_thresholds or {}).get(candidate_class, {})
        class_iou = overrides.get("iou", iou_threshold)
        class_ios = overrides.get("ios", ios_threshold)
        if (class_iou is not None and not 0.0 <= class_iou <= 1.0) or (class_ios is not None and not 0.0 <= class_ios <= 1.0):
            raise ValueError("Class merge thresholds must be in [0, 1].")
        candidate_bbox = candidate.get("bbox_px") or [0, 0, 0, 0]
        duplicate = False
        for existing in kept:
            if existing.get("view_region_id") != candidate.get("view_region_id"):
                continue
            if str(existing.get("vision_class") or "") != candidate_class:
                continue
            existing_bbox = existing.get("bbox_px") or [0, 0, 0, 0]
            if (
                (class_iou is not None and _bbox_iou(candidate_bbox, existing_bbox) >= class_iou)
                or (class_ios is not None and _bbox_ios(candidate_bbox, existing_bbox) >= class_ios)
            ):
                existing.setdefault("merged_tile_sources", []).extend(
                    candidate.get("merged_tile_sources") or [candidate.get("tile_id")]
                )
                duplicate = True
                break
        if not duplicate:
            item = dict(candidate)
            item["merged_tile_sources"] = list(
                candidate.get("merged_tile_sources") or [candidate.get("tile_id")]
            )
            kept.append(item)
    return kept


def _axis_positions(length: int, tile_length: int, stride: int) -> list[int]:
    if length <= tile_length:
        return [0]
    positions = list(range(0, length - tile_length + 1, stride))
    final = length - tile_length
    if positions[-1] != final:
        positions.append(final)
    return positions


def _bbox_area(bbox: Iterable[float]) -> float:
    x0, y0, x1, y1 = [float(value) for value in bbox]
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _bbox_intersection(a: Iterable[float], b: Iterable[float]) -> float:
    ax0, ay0, ax1, ay1 = [float(value) for value in a]
    bx0, by0, bx1, by1 = [float(value) for value in b]
    return _bbox_area([max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)])


def _bbox_iou(a: Iterable[float], b: Iterable[float]) -> float:
    intersection = _bbox_intersection(a, b)
    union = _bbox_area(a) + _bbox_area(b) - intersection
    return intersection / union if union > 0 else 0.0


def _bbox_ios(a: Iterable[float], b: Iterable[float]) -> float:
    intersection = _bbox_intersection(a, b)
    smaller = min(_bbox_area(a), _bbox_area(b))
    return intersection / smaller if smaller > 0 else 0.0
