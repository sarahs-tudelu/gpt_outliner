from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..config import Settings
from .coordinates import px_to_pdf_bbox, px_to_pdf_point, rect_polygon
from .masks import mask_bbox_px, mask_to_polygons
from .drawing_views import DRAWING_VIEW_POLICY, drawing_windows, routed_drawing_windows
from .tiling import (
    TileWindow,
    generate_tile_windows,
    is_bbox_clipped_by_tile,
    merge_tile_detections,
    project_bbox_from_tile,
)


def run_yolo_segmentation(
    image: Image.Image,
    bundle: dict[str, Any],
    settings: Settings,
    model_path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    if not settings.yolo_enabled:
        return [], ["YOLO vision model disabled; set CANOPY_YOLO_ENABLED=true to use trained canopy weights."]
    if (bundle.get("view_localization") or {}).get("status") == "failed":
        raise RuntimeError("Drawing view routing requires review: " + bundle["view_localization"]["error"])
    if settings.yolo_require_cuda:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("YOLO requires a CUDA GPU; CPU inference is prohibited")
    selected_model_path = model_path or settings.yolo_model_path
    if not selected_model_path.exists():
        if settings.yolo_require_cuda:
            raise FileNotFoundError(selected_model_path)
        return [], [f"YOLO vision model weights not found at {selected_model_path}."]

    try:
        model = _load_yolo_model(
            str(selected_model_path.resolve()),
            selected_model_path.stat().st_mtime_ns,
            selected_model_path.stat().st_size,
        )
    except Exception as exc:
        if settings.yolo_require_cuda:
            raise
        return [], [f"YOLO vision model failed to load: {exc}"]

    if settings.yolo_view_policy == DRAWING_VIEW_POLICY or "view_regions" in bundle:
        return _run_drawing_views(model, image, bundle, settings)

    page_window = TileWindow(0, 0, image.width, image.height)
    raw_detections: list[dict[str, Any]] = []
    logs: list[str] = []
    successful_passes = 0

    run_full_page = not settings.yolo_tiling_enabled or settings.yolo_tile_include_full_page
    if run_full_page:
        try:
            full_results = _predict(model, image, settings, imgsz=settings.yolo_imgsz)
            full_detections, dropped = _collect_predictions(
                full_results,
                [page_window],
                image.size,
                int(bundle["dpi"]),
                settings,
                inference_scale="full",
            )
            raw_detections.extend(full_detections)
            successful_passes += 1
            logs.append(
                f"YOLO full-page pass returned {len(full_detections)} accepted part candidate(s)"
                f" at imgsz={settings.yolo_imgsz}; {dropped} internal-edge candidate(s) dropped."
            )
        except Exception as exc:
            if settings.yolo_require_cuda:
                raise
            logs.append(f"YOLO full-page inference failed: {exc}")

    tile_windows: list[TileWindow] = []
    completed_tiles = 0
    tile_edge_drops = 0
    if settings.yolo_tiling_enabled:
        tile_windows = generate_tile_windows(
            image.width,
            image.height,
            settings.yolo_tile_size,
            settings.yolo_tile_overlap,
        )
        if run_full_page and tile_windows == [page_window]:
            tile_windows = []
        if len(tile_windows) > settings.yolo_tile_max_tiles:
            logs.append(
                f"YOLO tiled pass skipped because {len(tile_windows)} tiles exceeds "
                f"CANOPY_YOLO_TILE_MAX_TILES={settings.yolo_tile_max_tiles}."
            )
            tile_windows = []
        elif tile_windows:
            batch_size = max(1, settings.yolo_tile_batch)
            for start in range(0, len(tile_windows), batch_size):
                windows = tile_windows[start : start + batch_size]
                crops = [image.crop((window.x0, window.y0, window.x1, window.y1)) for window in windows]
                source: Image.Image | list[Image.Image] = crops[0] if len(crops) == 1 else crops
                try:
                    tile_results = _predict(
                        model,
                        source,
                        settings,
                        imgsz=settings.yolo_tile_imgsz,
                    )
                    batch_detections, dropped = _collect_predictions(
                        tile_results,
                        windows,
                        image.size,
                        int(bundle["dpi"]),
                        settings,
                        inference_scale="tile",
                    )
                except Exception as exc:
                    if settings.yolo_require_cuda:
                        raise
                    logs.append(
                        f"YOLO tiled inference stopped after {completed_tiles}/{len(tile_windows)} tiles: {exc}"
                    )
                    break
                raw_detections.extend(batch_detections)
                tile_edge_drops += dropped
                completed_tiles += len(windows)
            if completed_tiles:
                successful_passes += 1
            logs.append(
                f"YOLO tiled pass processed {completed_tiles}/{len(tile_windows)} tile(s) "
                f"at {settings.yolo_tile_size}px with {settings.yolo_tile_overlap:.0%} overlap "
                f"and imgsz={settings.yolo_tile_imgsz}; {tile_edge_drops} clipped edge candidate(s) dropped."
            )

    if not successful_passes:
        return [], [*logs, "YOLO vision inference failed on every configured scale."]

    detections = merge_tile_detections(
        raw_detections,
        iou_threshold=settings.yolo_tile_merge_iou,
        ios_threshold=settings.yolo_tile_merge_ios,
        class_thresholds=settings.yolo_class_page_nms,
    )
    logs.append(
        f"YOLO cross-scale merge reduced {len(raw_detections)} raw candidate(s) to "
        f"{len(detections)} candidate(s) before canopy-part grouping."
    )
    return detections, logs


def _run_drawing_views(model: Any, image: Image.Image, bundle: dict[str, Any], settings: Settings):
    """Execute every qualified view in evaluator order; never silently skip a grid."""
    views = routed_drawing_windows(image.width, image.height, bundle)
    raw, edge_drops = [], 0
    batch = max(1, settings.yolo_tile_batch)
    for start in range(0, len(views), batch):
        chunk = views[start:start + batch]
        crops = [image.crop(window.as_list()) for window, _, _ in chunk]
        try:
            results = _predict(model, crops, settings, imgsz=settings.yolo_imgsz)
            if len(results) != len(chunk):
                raise ValueError("YOLO did not return every configured drawing view")
            for result, (window, strategy, region) in zip(results, chunk, strict=True):
                detections, dropped = _collect_predictions(
                    [result], [window], image.size, int(bundle["dpi"]), settings,
                    inference_scale="full" if strategy == "full_context" else "tile")
                for detection in detections:
                    detection["view_strategy"] = strategy
                    if region is not None:
                        detection.update(view_region_id=region["id"], view_family=region["family"],
                                         view_region_bbox_pdf=region["bbox_pdf"])
                raw.extend(detections)
                edge_drops += dropped
        finally:
            for crop in crops:
                crop.close()
    detections = merge_tile_detections(raw, iou_threshold=settings.yolo_tile_merge_iou,
                                       ios_threshold=settings.yolo_tile_merge_ios,
                                       class_thresholds=settings.yolo_class_page_nms,
                                       stable_confidence_order=True)
    return detections, [
        f"YOLO {DRAWING_VIEW_POLICY}: processed all {len(views)} view(s), batch={batch}, "
        f"imgsz={settings.yolo_imgsz}; {edge_drops} internal-edge candidate(s) dropped.",
        f"YOLO cross-scale merge reduced {len(raw)} raw candidate(s) to {len(detections)} "
        "candidate(s) before canopy-part grouping."]


@lru_cache(maxsize=4)
def _load_yolo_model(path: str, _modified_ns: int, _size: int) -> Any:
    """Load each immutable checkpoint once per warm worker process."""
    from ultralytics import YOLO

    return YOLO(path)


def _predict(model: Any, source: Any, settings: Settings, *, imgsz: int) -> list[Any]:
    options = {"end2end": settings.yolo_end2end} if settings.yolo_end2end is not None else {}
    if settings.yolo_require_cuda:
        options["device"] = 0
    results = list(
        model.predict(
            source=source,
            conf=_prediction_confidence(settings),
            iou=settings.yolo_iou,
            imgsz=imgsz,
            verbose=False,
            half=False,
            max_det=settings.yolo_max_det,
            **options,
        )
    )
    if settings.yolo_require_cuda and model.predictor.device.type != "cuda":
        raise RuntimeError("YOLO predictor did not execute on CUDA")
    return results


def cuda_model_metrics(model_path: Path) -> dict[str, Any]:
    """Report the actual device of the predictor used for this checkpoint."""
    import torch

    model = _load_yolo_model(str(model_path.resolve()), model_path.stat().st_mtime_ns, model_path.stat().st_size)
    device = model.predictor.device
    if device.type != "cuda":
        raise RuntimeError("YOLO predictor did not execute on CUDA")
    return {
        "yolo_device": str(device),
        "yolo_gpu_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def _collect_predictions(
    results: list[Any],
    windows: list[TileWindow],
    page_size: tuple[int, int],
    dpi: int,
    settings: Settings,
    *,
    inference_scale: str,
) -> tuple[list[dict[str, Any]], int]:
    if len(results) != len(windows):
        raise ValueError(f"YOLO returned {len(results)} result(s) for {len(windows)} inference window(s).")

    detections: list[dict[str, Any]] = []
    edge_drops = 0
    for result, window in zip(results, windows, strict=True):
        names = result.names or {}
        boxes = result.boxes
        if boxes is None:
            continue
        masks = result.masks
        mask_arrays = masks.data.cpu().numpy() if masks is not None and masks.data is not None else []
        for idx, box in enumerate(boxes):
            confidence = float(box.conf[0].item()) if box.conf is not None else 0.0
            class_index = int(box.cls[0].item()) if box.cls is not None else -1
            if class_index in names:
                class_name = str(names[class_index])
            else:
                class_name = _class_name_from_settings(class_index, settings)
            if confidence < _class_confidence(class_name, settings):
                continue
            local_bbox_px = [float(value) for value in box.xyxy[0].tolist()]
            if inference_scale == "tile" and is_bbox_clipped_by_tile(
                local_bbox_px,
                window,
                page_size,
                margin_px=settings.yolo_tile_edge_margin,
            ):
                edge_drops += 1
                continue
            bbox_px = project_bbox_from_tile(local_bbox_px, window)
            polygon_pdf, geometry_bbox_px, mask = _geometry_from_prediction(
                idx,
                mask_arrays,
                local_bbox_px,
                window,
                page_size,
                dpi,
                retain_mask=inference_scale == "full",
            )
            detections.append(
                {
                    "id": "",
                    "source": "yolo",
                    "polygon_pdf": polygon_pdf,
                    "bbox_pdf": px_to_pdf_bbox(geometry_bbox_px or bbox_px, dpi),
                    "bbox_px": geometry_bbox_px or bbox_px,
                    "score": confidence,
                    "sam_score": 0.0,
                    "yolo_score": confidence,
                    "vector_geometry_score": 0.0,
                    "prompts_used": [class_name],
                    "vision_class": class_name,
                    "mask": mask,
                    "inference_scale": inference_scale,
                    "tile_id": (
                        "full"
                        if inference_scale == "full"
                        else f"x{window.x0}_y{window.y0}_w{window.width}_h{window.height}"
                    ),
                }
            )
    return detections, edge_drops


def _class_name_from_settings(class_index: int, settings: Settings) -> str:
    if 0 <= class_index < len(settings.yolo_classes):
        return settings.yolo_classes[class_index]
    return f"class-{class_index}"


def _prediction_confidence(settings: Settings) -> float:
    thresholds = [settings.yolo_confidence, *settings.yolo_class_confidence.values()]
    return min(_bounded_confidence(value) for value in thresholds)


def _class_confidence(class_name: str, settings: Settings) -> float:
    value = settings.yolo_class_confidence.get(class_name, settings.yolo_confidence)
    return _bounded_confidence(value)


def _bounded_confidence(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _geometry_from_prediction(
    idx: int,
    mask_arrays: Any,
    local_bbox_px: list[float],
    window: TileWindow,
    page_size: tuple[int, int],
    dpi: int,
    *,
    retain_mask: bool,
) -> tuple[list[list[float]], list[float], np.ndarray | None]:
    if idx < len(mask_arrays):
        mask = np.asarray(mask_arrays[idx])
        mask = _resize_mask(mask, (window.width, window.height))
        polygons = mask_to_polygons(mask, dpi)
        if polygons:
            offset_pdf = px_to_pdf_point([window.x0, window.y0], dpi)
            polygon_pdf = [
                [point[0] + offset_pdf[0], point[1] + offset_pdf[1]] for point in polygons[0]
            ]
            geometry_bbox_px = project_bbox_from_tile(mask_bbox_px(mask), window)
            full_page_mask = mask if retain_mask and window == TileWindow(0, 0, *page_size) else None
            return polygon_pdf, geometry_bbox_px, full_page_mask

    bbox_px = project_bbox_from_tile(local_bbox_px, window)
    bbox_pdf = px_to_pdf_bbox(bbox_px, dpi)
    return rect_polygon(bbox_pdf), bbox_px, None


def _resize_mask(mask: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    width, height = image_size
    arr = (mask > 0.5).astype(np.uint8) * 255
    if arr.shape[:2] == (height, width):
        return arr
    try:
        import cv2

        return cv2.resize(arr, (width, height), interpolation=cv2.INTER_NEAREST)
    except Exception:
        return np.asarray(Image.fromarray(arr).resize((width, height), Image.Resampling.NEAREST))
