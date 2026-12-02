from __future__ import annotations


def pdf_to_px_point(point: list[float] | tuple[float, float], dpi: int) -> list[float]:
    scale = dpi / 72.0
    return [float(point[0]) * scale, float(point[1]) * scale]


def px_to_pdf_point(point: list[float] | tuple[float, float], dpi: int) -> list[float]:
    scale = 72.0 / dpi
    return [float(point[0]) * scale, float(point[1]) * scale]


def pdf_to_px_bbox(bbox: list[float] | tuple[float, float, float, float], dpi: int) -> list[float]:
    x0, y0 = pdf_to_px_point((bbox[0], bbox[1]), dpi)
    x1, y1 = pdf_to_px_point((bbox[2], bbox[3]), dpi)
    return [x0, y0, x1, y1]


def px_to_pdf_bbox(bbox: list[float] | tuple[float, float, float, float], dpi: int) -> list[float]:
    x0, y0 = px_to_pdf_point((bbox[0], bbox[1]), dpi)
    x1, y1 = px_to_pdf_point((bbox[2], bbox[3]), dpi)
    return [x0, y0, x1, y1]


def bbox_from_polygon(points: list[list[float]]) -> list[float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def rect_polygon(bbox: list[float]) -> list[list[float]]:
    x0, y0, x1, y1 = bbox
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def bbox_area(bbox: list[float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def bbox_iou(a: list[float], b: list[float]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    inter = bbox_area([x0, y0, x1, y1])
    union = bbox_area(a) + bbox_area(b) - inter
    return inter / union if union > 0 else 0.0


def polygon_area(points: list[list[float]]) -> float:
    if len(points) < 3:
        return 0.0
    area = 0.0
    ring = points if points[0] == points[-1] else [*points, points[0]]
    for idx in range(len(ring) - 1):
        area += ring[idx][0] * ring[idx + 1][1] - ring[idx + 1][0] * ring[idx][1]
    return abs(area) / 2.0
