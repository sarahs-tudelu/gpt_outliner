from __future__ import annotations

import os
import tempfile
import time
import uuid
from functools import lru_cache
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
from PIL import Image

from ..config import Settings
from .coordinates import bbox_area, bbox_from_polygon, bbox_iou, px_to_pdf_bbox
from .masks import mask_bbox_px, mask_to_polygons


DEFAULT_REFINEMENT_MIN_IOU = 0.08
DEFAULT_REFINEMENT_MAX_AREA_RATIO = 6.0


def _get_hf_token(settings: Settings) -> str | None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if token:
        return token
    if not settings.hf_secret_name:
        return None
    try:
        import boto3

        client = boto3.client("secretsmanager", region_name=settings.aws_region)
        response = client.get_secret_value(SecretId=settings.hf_secret_name)
        secret = response.get("SecretString")
        if not secret:
            return None
        if secret.strip().startswith("{"):
            import json

            parsed = json.loads(secret)
            return parsed.get("token") or parsed.get("HF_TOKEN")
        return secret
    except Exception:
        return None


@lru_cache(maxsize=1)
def _load_sam3(model_id: str, token: str | None):
    import torch
    from transformers import Sam3Model, Sam3Processor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = {"token": token} if token else {}
    model = Sam3Model.from_pretrained(model_id, **kwargs).to(device)
    processor = Sam3Processor.from_pretrained(model_id, **kwargs)
    model.eval()
    return model, processor, device


def run_sam3_segmentation(
    image: Image.Image,
    bundle: dict[str, Any],
    prompts: list[str],
    exemplar_metadata: dict[str, Any] | None,
    settings: Settings,
    geometry_boxes_px: list[list[float]] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    logs: list[str] = []
    if not settings.sam3_enabled:
        return [], ["SAM 3 disabled; using deterministic geometry candidates only."]

    token = _get_hf_token(settings)
    if not token:
        return [], ["SAM 3 enabled but no Hugging Face token was available from env or Secrets Manager."]

    if settings.sam3_model_id == "facebook/sam3.1":
        return _run_meta_sam31_segmentation(image, bundle, prompts, exemplar_metadata, settings, geometry_boxes_px)

    try:
        import torch
    except Exception as exc:
        return [], [f"SAM 3 unavailable because PyTorch import failed: {exc}"]

    try:
        model, processor, device = _load_sam3(settings.sam3_model_id, token)
    except Exception as exc:
        return [], [f"SAM 3 model load failed: {exc}"]

    all_candidates: list[dict[str, Any]] = []
    dpi = int(bundle["dpi"])
    text_prompts = prompts or settings.default_prompts
    boxes = []
    labels = []
    if exemplar_metadata:
        boxes.extend(exemplar_metadata.get("boxes_px", []))
        labels.extend([1] * len(exemplar_metadata.get("boxes_px", [])))
        boxes.extend(exemplar_metadata.get("negative_boxes_px", []))
        labels.extend([0] * len(exemplar_metadata.get("negative_boxes_px", [])))
        if boxes:
            logs.append(
                f"SAM 3 using {len(exemplar_metadata.get('boxes_px', []))} positive and "
                f"{len(exemplar_metadata.get('negative_boxes_px', []))} negative exemplar box prompt(s)."
            )
    if geometry_boxes_px:
        boxes.extend(geometry_boxes_px)
        labels.extend([1] * len(geometry_boxes_px))
        logs.append(f"SAM 3 using {len(geometry_boxes_px)} hybrid vector box prompt(s).")

    prompt_batches: list[dict[str, Any]] = []
    for prompt in text_prompts:
        prompt_batches.append({"text": prompt, "boxes": boxes, "labels": labels})
    if boxes and not text_prompts:
        prompt_batches.append({"text": None, "boxes": boxes, "labels": labels})

    for batch in prompt_batches:
        try:
            kwargs: dict[str, Any] = {
                "images": image,
                "return_tensors": "pt",
            }
            if batch["text"]:
                kwargs["text"] = batch["text"]
            if batch["boxes"]:
                kwargs["input_boxes"] = [batch["boxes"]]
                kwargs["input_boxes_labels"] = [batch["labels"]]
            inputs = processor(**kwargs).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            results = processor.post_process_instance_segmentation(
                outputs,
                threshold=settings.sam3_threshold,
                mask_threshold=settings.sam3_mask_threshold,
                target_sizes=inputs.get("original_sizes").tolist(),
            )[0]
        except Exception as exc:
            logs.append(f"SAM 3 inference failed for prompt {batch['text']!r}: {exc}")
            continue

        masks = results.get("masks", [])
        scores = results.get("scores", [])
        for idx, mask in enumerate(masks):
            score = float(scores[idx].item() if hasattr(scores[idx], "item") else scores[idx])
            polygons = mask_to_polygons(mask.detach().cpu().numpy() if hasattr(mask, "detach") else mask, dpi)
            if not polygons:
                continue
            polygon = polygons[0]
            bbox_px = mask_bbox_px(mask.detach().cpu().numpy() if hasattr(mask, "detach") else mask)
            bbox_pdf = px_to_pdf_bbox(bbox_px, dpi)
            all_candidates.append(
                {
                    "id": "",
                    "source": "sam3",
                    "polygon_pdf": polygon,
                    "bbox_pdf": bbox_pdf or bbox_from_polygon(polygon),
                    "bbox_px": bbox_px,
                    "score": score,
                    "sam_score": score,
                    "vector_geometry_score": 0.0,
                    "prompts_used": [batch["text"]] if batch["text"] else ["exemplar"],
                    "mask": mask.detach().cpu().numpy() if hasattr(mask, "detach") else mask,
                }
            )

    logs.append(f"SAM 3 returned {len(all_candidates)} candidate masks.")
    return all_candidates, logs


def refine_candidates_with_sam(
    vision_candidates: list[dict[str, Any]],
    sam_candidates: list[dict[str, Any]],
    min_iou: float = DEFAULT_REFINEMENT_MIN_IOU,
    max_area_ratio: float = DEFAULT_REFINEMENT_MAX_AREA_RATIO,
) -> tuple[list[dict[str, Any]], list[str]]:
    if not vision_candidates:
        return [], ["SAM 3 refinement skipped because no YOLO canopy assemblies were available."]
    if not sam_candidates:
        return vision_candidates, [
            f"SAM 3 refinement skipped because SAM returned no masks for {len(vision_candidates)} YOLO canopy candidate(s)."
        ]

    refined: list[dict[str, Any]] = []
    used_sam_indexes: set[int] = set()
    refined_count = 0
    for candidate in vision_candidates:
        match = _best_sam_refinement_match(
            candidate,
            sam_candidates,
            used_sam_indexes,
            min_iou=min_iou,
            max_area_ratio=max_area_ratio,
        )
        if match is None:
            refined.append(candidate)
            continue
        sam_idx, sam_candidate, overlap = match
        used_sam_indexes.add(sam_idx)
        refined.append(_apply_sam_refinement(candidate, sam_candidate, overlap))
        refined_count += 1

    logs = [
        (
            "SAM 3 refinement updated "
            f"{refined_count}/{len(vision_candidates)} YOLO canopy candidate mask(s); "
            f"{len(sam_candidates) - len(used_sam_indexes)} unmatched SAM mask(s) were left out of the merge."
        )
    ]
    return refined, logs


def _best_sam_refinement_match(
    candidate: dict[str, Any],
    sam_candidates: list[dict[str, Any]],
    used_sam_indexes: set[int],
    min_iou: float,
    max_area_ratio: float,
) -> tuple[int, dict[str, Any], float] | None:
    candidate_bbox = candidate.get("bbox_pdf") or bbox_from_polygon(candidate["polygon_pdf"])
    candidate_area = bbox_area(candidate_bbox)
    if candidate_area <= 0:
        return None

    best: tuple[float, int, dict[str, Any], float] | None = None
    for idx, sam_candidate in enumerate(sam_candidates):
        if idx in used_sam_indexes:
            continue
        sam_bbox = sam_candidate.get("bbox_pdf") or bbox_from_polygon(sam_candidate["polygon_pdf"])
        sam_area = bbox_area(sam_bbox)
        if sam_area <= 0:
            continue
        overlap = bbox_iou(candidate_bbox, sam_bbox)
        center_match = _center_in_bbox(_bbox_center(sam_bbox), candidate_bbox) or _center_in_bbox(
            _bbox_center(candidate_bbox),
            sam_bbox,
        )
        area_ratio = max(candidate_area / sam_area, sam_area / candidate_area)
        if overlap < min_iou and not center_match:
            continue
        if area_ratio > max_area_ratio and overlap < 0.35:
            continue
        sam_score = float(sam_candidate.get("sam_score") or sam_candidate.get("score") or 0.0)
        ranking = overlap + min(sam_score, 1.0) * 0.15 - max(0.0, area_ratio - 1.0) * 0.02
        if best is None or ranking > best[0]:
            best = (ranking, idx, sam_candidate, overlap)

    if best is None:
        return None
    return best[1], best[2], best[3]


def _apply_sam_refinement(
    candidate: dict[str, Any],
    sam_candidate: dict[str, Any],
    overlap: float,
) -> dict[str, Any]:
    sam_score = float(sam_candidate.get("sam_score") or sam_candidate.get("score") or 0.0)
    refined = {**candidate}
    refined["polygon_pdf"] = sam_candidate["polygon_pdf"]
    refined["bbox_pdf"] = sam_candidate.get("bbox_pdf") or bbox_from_polygon(sam_candidate["polygon_pdf"])
    refined["bbox_px"] = sam_candidate.get("bbox_px", candidate.get("bbox_px"))
    refined["sam_score"] = sam_score
    refined["mask"] = None
    refined["prompts_used"] = _merge_prompt_lists(candidate.get("prompts_used", []), sam_candidate.get("prompts_used", []))
    diagnostics = dict(candidate.get("assembly_diagnostics") or {})
    diagnostics.update(
        {
            "sam3_refined": True,
            "sam3_refine_iou": round(overlap, 3),
            "sam3_refine_score": round(sam_score, 3),
            "sam3_refine_source": sam_candidate.get("source", "sam3"),
        }
    )
    refined["assembly_diagnostics"] = diagnostics
    return refined


def _merge_prompt_lists(left: list[Any], right: list[Any]) -> list[str]:
    merged: list[str] = []
    for value in [*left, *right]:
        text = str(value)
        if text and text not in merged:
            merged.append(text)
    return merged


def _bbox_center(bbox: list[float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _center_in_bbox(center: tuple[float, float], bbox: list[float]) -> bool:
    return bbox[0] <= center[0] <= bbox[2] and bbox[1] <= center[1] <= bbox[3]


@lru_cache(maxsize=1)
def _load_meta_sam31(threshold: float):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("SAM 3.1 requires CUDA in the official Meta package; no CUDA device is visible.")
    from sam3.model_builder import build_sam3_predictor

    predictor = build_sam3_predictor(
        version="sam3.1",
        compile=False,
        warm_up=False,
        use_fa3=False,
        use_rope_real=False,
        default_output_prob_thresh=threshold,
    )
    _patch_sam31_start_session(predictor)
    return predictor


def _patch_sam31_start_session(predictor: Any) -> None:
    def start_session(
        self: Any,
        resource_path: str,
        session_id: str | None = None,
        offload_video_to_cpu: bool = False,
        offload_state_to_cpu: bool = False,
    ) -> dict[str, str]:
        import inspect

        init_kwargs: dict[str, Any] = {
            "resource_path": resource_path,
            "offload_video_to_cpu": offload_video_to_cpu,
            "offload_state_to_cpu": offload_state_to_cpu,
        }
        if hasattr(self, "async_loading_frames"):
            init_kwargs["async_loading_frames"] = self.async_loading_frames
        if hasattr(self, "video_loader_type"):
            init_kwargs["video_loader_type"] = self.video_loader_type

        valid_params = set(inspect.signature(self.model.init_state).parameters)
        filtered_kwargs = {key: value for key, value in init_kwargs.items() if key in valid_params}
        inference_state = self.model.init_state(**filtered_kwargs)

        if not session_id:
            session_id = str(uuid.uuid4())
        self._all_inference_states[session_id] = {
            "state": inference_state,
            "session_id": session_id,
            "start_time": time.time(),
            "last_use_time": time.time(),
        }
        return {"session_id": session_id}

    predictor.start_session = MethodType(start_session, predictor)


def _run_meta_sam31_segmentation(
    image: Image.Image,
    bundle: dict[str, Any],
    prompts: list[str],
    exemplar_metadata: dict[str, Any] | None,
    settings: Settings,
    geometry_boxes_px: list[list[float]] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    logs: list[str] = []
    try:
        predictor = _load_meta_sam31(settings.sam3_threshold)
    except Exception as exc:
        return [], [f"SAM 3.1 model load failed: {exc}"]

    width, height = image.size
    boxes_xywh, box_labels = _normalized_box_prompts(
        exemplar_metadata,
        width,
        height,
        positive_boxes_px=geometry_boxes_px,
    )
    exemplar_positive_count = len(exemplar_metadata.get("boxes_px", [])) if exemplar_metadata else 0
    exemplar_negative_count = len(exemplar_metadata.get("negative_boxes_px", [])) if exemplar_metadata else 0
    if exemplar_positive_count or exemplar_negative_count:
        logs.append(
            f"SAM 3.1 using {exemplar_positive_count} positive and "
            f"{exemplar_negative_count} negative exemplar box prompt(s)."
        )
    if geometry_boxes_px:
        logs.append(f"SAM 3.1 included {len(geometry_boxes_px)} hybrid vector box prompt(s).")

    all_candidates: list[dict[str, Any]] = []
    text_prompts = prompts or settings.default_prompts
    prompts_to_run: list[str] = []
    if boxes_xywh:
        prompts_to_run.append("visual")
    for prompt in text_prompts:
        if prompt and prompt not in prompts_to_run:
            prompts_to_run.append(prompt)
    with tempfile.TemporaryDirectory(prefix="canopy-sam31-") as tmp:
        frame_dir = Path(tmp)
        frame_path = frame_dir / "00000.jpg"
        image.convert("RGB").save(frame_path, "JPEG", quality=95)
        try:
            session = predictor.handle_request({"type": "start_session", "resource_path": str(frame_dir)})
            session_id = session["session_id"]
        except Exception as exc:
            return [], [f"SAM 3.1 session start failed: {exc}"]

        try:
            for prompt in prompts_to_run or ["visual"]:
                try:
                    response = predictor.handle_request(
                        {
                            "type": "add_prompt",
                            "session_id": session_id,
                            "frame_index": 0,
                            "text": prompt if prompt else None,
                            "bounding_boxes": boxes_xywh or None,
                            "bounding_box_labels": box_labels or None,
                            "output_prob_thresh": settings.sam3_threshold,
                            "rel_coordinates": True,
                        }
                    )
                except Exception as exc:
                    logs.append(f"SAM 3.1 inference failed for prompt {prompt!r}: {exc}")
                    continue
                outputs = response.get("outputs", {})
                prompt_candidates = _sam31_outputs_to_candidates(outputs, prompt, bundle)
                logs.append(
                    f"SAM 3.1 prompt {prompt!r} raw_masks={_output_count(outputs.get('out_binary_masks'))} "
                    f"candidate_masks={len(prompt_candidates)}."
                )
                all_candidates.extend(prompt_candidates)
        finally:
            try:
                predictor.handle_request({"type": "close_session", "session_id": session_id})
            except Exception:
                pass

    logs.append(f"SAM 3.1 returned {len(all_candidates)} candidate masks.")
    return all_candidates, logs


def _normalized_box_prompts(
    exemplar_metadata: dict[str, Any] | None,
    width: int,
    height: int,
    positive_boxes_px: list[list[float]] | None = None,
) -> tuple[list[list[float]], list[int]]:
    boxes: list[list[float]] = []
    labels: list[int] = []
    if positive_boxes_px:
        _extend_normalized_boxes(boxes, labels, positive_boxes_px, 1, width, height)
    if exemplar_metadata:
        _extend_normalized_boxes(boxes, labels, exemplar_metadata.get("boxes_px", []), 1, width, height)
        _extend_normalized_boxes(boxes, labels, exemplar_metadata.get("negative_boxes_px", []), 0, width, height)
    return boxes, labels


def _extend_normalized_boxes(
    boxes: list[list[float]],
    labels: list[int],
    source_boxes_px: list[list[float]],
    label: int,
    width: int,
    height: int,
) -> None:
    for x0, y0, x1, y1 in source_boxes_px:
        nx0 = max(0.0, min(1.0, float(x0) / max(width, 1)))
        ny0 = max(0.0, min(1.0, float(y0) / max(height, 1)))
        nx1 = max(0.0, min(1.0, float(x1) / max(width, 1)))
        ny1 = max(0.0, min(1.0, float(y1) / max(height, 1)))
        bx0, bx1 = sorted([nx0, nx1])
        by0, by1 = sorted([ny0, ny1])
        if bx1 <= bx0 or by1 <= by0:
            continue
        boxes.append([bx0, by0, bx1 - bx0, by1 - by0])
        labels.append(label)


def _sam31_outputs_to_candidates(outputs: dict[str, Any], prompt: str | None, bundle: dict[str, Any]) -> list[dict[str, Any]]:
    masks = outputs.get("out_binary_masks", [])
    scores = outputs.get("out_probs", [])
    dpi = int(bundle["dpi"])
    candidates: list[dict[str, Any]] = []
    for idx, mask in enumerate(masks):
        score = float(scores[idx].item() if hasattr(scores[idx], "item") else scores[idx]) if len(scores) > idx else 0.0
        mask_arr = _mask_to_numpy_2d(mask)
        polygons = mask_to_polygons(mask_arr, dpi)
        if not polygons:
            continue
        polygon = polygons[0]
        bbox_px = mask_bbox_px(mask_arr)
        bbox_pdf = px_to_pdf_bbox(bbox_px, dpi)
        candidates.append(
            {
                "id": "",
                "source": "sam3.1",
                "polygon_pdf": polygon,
                "bbox_pdf": bbox_pdf or bbox_from_polygon(polygon),
                "bbox_px": bbox_px,
                "score": score,
                "sam_score": score,
                "vector_geometry_score": 0.0,
                "prompts_used": [prompt] if prompt else ["exemplar"],
                "mask": mask_arr,
            }
        )
    return candidates


def _output_count(value: Any) -> int:
    try:
        return len(value) if value is not None else 0
    except TypeError:
        return 0


def _mask_to_numpy_2d(mask: Any) -> np.ndarray:
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    arr = np.asarray(mask)
    arr = np.squeeze(arr)
    if arr.ndim > 2:
        arr = arr.reshape((-1, *arr.shape[-2:]))[0]
    return arr
