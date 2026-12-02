from __future__ import annotations

from typing import Any

import numpy as np

from .coordinates import px_to_pdf_bbox, px_to_pdf_point


def mask_to_polygons(mask: Any, dpi: int, min_area_px: int = 80) -> list[list[list[float]]]:
    try:
        import cv2
    except Exception:
        arr = np.asarray(mask).astype(bool)
        ys, xs = np.where(arr)
        if len(xs) == 0:
            return []
        bbox = [xs.min(), ys.min(), xs.max(), ys.max()]
        x0, y0, x1, y1 = px_to_pdf_bbox(bbox, dpi)
        return [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]

    arr = np.asarray(mask)
    if arr.dtype != np.uint8:
        arr = (arr > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(arr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[list[float]]] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < min_area_px:
            continue
        epsilon = max(1.5, 0.01 * cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, epsilon, True)
        points = [px_to_pdf_point(point[0], dpi) for point in approx]
        if len(points) < 3:
            continue
        if points[0] != points[-1]:
            points.append(points[0])
        polygons.append(points)
    return polygons


def mask_bbox_px(mask: Any) -> list[float]:
    arr = np.asarray(mask).astype(bool)
    ys, xs = np.where(arr)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def encode_mask_png(mask: Any) -> bytes:
    from io import BytesIO

    from PIL import Image

    arr = (np.asarray(mask).astype(bool) * 255).astype(np.uint8)
    image = Image.fromarray(arr, mode="L")
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()
