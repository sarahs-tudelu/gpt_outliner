from __future__ import annotations

import json
from typing import Any

from fastapi import HTTPException, UploadFile

from ..models import ExemplarCoordinateSpace, ExemplarMetadata
from ..pipeline.coordinates import bbox_from_polygon, pdf_to_px_bbox
from ..pipeline.pdf_extract import render_and_extract
from ..storage import ObjectStorage


def validate_exemplar_request(
    exemplar_pdf: UploadFile | None,
    exemplar_geojson: UploadFile | None,
    exemplar_page_number: int,
) -> None:
    if exemplar_page_number < 1:
        raise HTTPException(status_code=400, detail="exemplar_page_number must be 1 or greater.")
    if bool(exemplar_pdf) != bool(exemplar_geojson):
        raise HTTPException(status_code=400, detail="Provide both exemplar_pdf and exemplar_geojson, or neither.")
    if exemplar_pdf and exemplar_pdf.content_type and "pdf" not in exemplar_pdf.content_type.lower():
        raise HTTPException(status_code=400, detail="Exemplar upload must be a PDF.")


async def build_exemplar_metadata(
    job_id: str,
    exemplar_pdf: UploadFile | None,
    exemplar_geojson: UploadFile | None,
    exemplar_page_number: int,
    dpi: int,
    coordinate_space: ExemplarCoordinateSpace,
    storage: ObjectStorage,
    existing: ExemplarMetadata | None = None,
) -> ExemplarMetadata | None:
    if not exemplar_pdf or not exemplar_geojson:
        return existing

    pdf_bytes = await exemplar_pdf.read()
    geojson_bytes = await exemplar_geojson.read()
    try:
        geojson = json.loads(geojson_bytes.decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid exemplar GeoJSON: {exc}") from exc

    try:
        bundle, page_png = render_and_extract(pdf_bytes, exemplar_page_number, dpi)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid exemplar PDF/page: {exc}") from exc

    boxes_px = _extract_boxes_px(geojson, dpi, coordinate_space, bundle["image_width"], bundle["image_height"])
    if not boxes_px:
        raise HTTPException(status_code=400, detail="Exemplar GeoJSON did not contain any rectangle polygons.")

    pdf_key = f"jobs/{job_id}/exemplar/input.pdf"
    geojson_key = f"jobs/{job_id}/exemplar/boxes.geojson"
    image_key = f"jobs/{job_id}/exemplar/page.png"
    storage.put_bytes(pdf_key, pdf_bytes, "application/pdf")
    storage.put_bytes(geojson_key, geojson_bytes, "application/geo+json")
    storage.put_bytes(image_key, page_png, "image/png")

    metadata = existing or ExemplarMetadata()
    metadata.boxes_px.extend(boxes_px)
    metadata.pdf_key = pdf_key
    metadata.geojson_key = geojson_key
    metadata.rendered_image_key = image_key
    metadata.page_number = exemplar_page_number
    metadata.coordinate_space = coordinate_space
    metadata.rendered_image_width = int(bundle["image_width"])
    metadata.rendered_image_height = int(bundle["image_height"])
    return metadata


def _extract_boxes_px(
    geojson: dict[str, Any],
    dpi: int,
    coordinate_space: ExemplarCoordinateSpace,
    image_width: int,
    image_height: int,
) -> list[list[float]]:
    boxes: list[list[float]] = []
    for polygon in _iter_polygons(geojson):
        if len(polygon) < 3:
            continue
        bbox = bbox_from_polygon([[float(point[0]), float(point[1])] for point in polygon])
        if coordinate_space == "pdf_points":
            bbox = pdf_to_px_bbox(bbox, dpi)
        box = _normalize_box(bbox, image_width, image_height)
        if box and _box_area(box) >= 4:
            boxes.append([round(value, 3) for value in box])
    return boxes


def _iter_polygons(geojson: dict[str, Any]) -> list[list[list[float]]]:
    geo_type = geojson.get("type")
    if geo_type == "FeatureCollection":
        polygons: list[list[list[float]]] = []
        for feature in geojson.get("features", []):
            if isinstance(feature, dict):
                polygons.extend(_iter_polygons(feature))
        return polygons
    if geo_type == "Feature":
        geometry = geojson.get("geometry")
        return _iter_polygons(geometry) if isinstance(geometry, dict) else []
    if geo_type == "GeometryCollection":
        polygons = []
        for geometry in geojson.get("geometries", []):
            if isinstance(geometry, dict):
                polygons.extend(_iter_polygons(geometry))
        return polygons
    if geo_type == "Polygon":
        coordinates = geojson.get("coordinates", [])
        return [coordinates[0]] if coordinates else []
    if geo_type == "MultiPolygon":
        return [polygon[0] for polygon in geojson.get("coordinates", []) if polygon]
    return []


def _normalize_box(
    bbox: list[float],
    image_width: int,
    image_height: int,
) -> list[float] | None:
    x0, x1 = sorted([float(bbox[0]), float(bbox[2])])
    y0, y1 = sorted([float(bbox[1]), float(bbox[3])])
    x0 = max(0.0, min(float(image_width), x0))
    x1 = max(0.0, min(float(image_width), x1))
    y0 = max(0.0, min(float(image_height), y0))
    y1 = max(0.0, min(float(image_height), y1))
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


def _box_area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
