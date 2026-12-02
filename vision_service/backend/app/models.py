from typing import Any, Literal

from pydantic import BaseModel, Field


SegmentationMode = Literal[
    "vision_yolo",
    "hybrid_vision_sam3",
    "sam3_text",
    "sam3_exemplar",
    "hybrid_vector_sam3",
    "geometry_only",
]
ExemplarCoordinateSpace = Literal["image_px", "pdf_points"]
# ``auto`` routes each rendered page to the elevation or plan detector family from
# its sheet text. Plan pages never run the elevation assembly rules.
ViewFamily = Literal["auto", "elevation", "plan"]
ModelFamily = Literal["elevation_v2", "plan_v1"]

# ``projection_candidate`` is a plan-view projection outline whose canopy identity
# was not resolved on its own page. It is never counted as a canopy.
SupportClass = Literal["canopy", "projection_candidate"]


class ExemplarMetadata(BaseModel):
    boxes_px: list[list[float]] = Field(default_factory=list)
    negative_boxes_px: list[list[float]] = Field(default_factory=list)
    pdf_key: str | None = None
    geojson_key: str | None = None
    rendered_image_key: str | None = None
    page_number: int = 1
    coordinate_space: ExemplarCoordinateSpace = "image_px"
    rendered_image_width: int | None = None
    rendered_image_height: int | None = None
    notes: str | None = None


class ModelValidationEvidence(BaseModel):
    evidence_uri: str
    validated_at: str | None = None
    break_glass: bool | None = None


class YoloInferenceProfile(BaseModel):
    """Checkpoint-scoped inference settings selected during validation."""

    label: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    class_confidence: dict[str, float] = Field(default_factory=dict)
    iou: float | None = Field(default=None, ge=0.0, le=1.0)
    tile_merge_iou: float | None = Field(default=None, ge=0.0, le=1.0)
    tile_merge_ios: float | None = Field(default=None, ge=0.0, le=1.0)
    class_page_nms: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    end2end: bool | None = None
    imgsz: int | None = Field(default=None, ge=32)
    tile_imgsz: int | None = Field(default=None, ge=32)
    max_det: int | None = Field(default=None, ge=1)
    view_policy: Literal["grid", "drawing_text_anchors_1280_2560_with_full_context_and_grid_fallback"] | None = None
    tile_batch: int | None = Field(default=None, ge=1)
    render_dpi: int | None = Field(default=None, ge=72, le=400)


class ModelReference(BaseModel):
    """An immutable, job-scoped reference to a trained YOLO checkpoint."""

    bucket: str
    key: str
    uri: str
    etag: str
    size: int
    sha256: str | None = None
    run_name: str | None = None
    uploaded_at: str | None = None
    channel: str | None = None
    family: ModelFamily | None = None
    requires_review: bool = False
    validation: ModelValidationEvidence | None = None
    inference: YoloInferenceProfile | None = None


def calibrated_render_dpi(dpi: int, sam_mode: str, reference: ModelReference | None) -> int:
    """Keep the raster scale used to qualify a checkpoint across job entry points."""
    profile = reference.inference if reference else None
    if sam_mode in {"vision_yolo", "hybrid_vision_sam3"} and profile and profile.render_dpi is not None:
        return profile.render_dpi
    return dpi


class JobConfig(BaseModel):
    job_id: str
    pdf_key: str
    page_number: int = 1
    dpi: int = 200
    sam_mode: SegmentationMode = "geometry_only"
    view_family: ViewFamily = "auto"
    text_prompts: list[str] = Field(default_factory=list)
    exemplar_metadata: ExemplarMetadata | None = None
    model_reference: ModelReference | None = None
    document_id: str | None = None
    document_context_key: str | None = None
    document_context: dict[str, Any] | None = None


class JobRecord(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    progress: int = 0
    stage: str = "queued"
    config: JobConfig
    artifacts: dict[str, str] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    logs: list[str] = Field(default_factory=list)
    created_at: str
    updated_at: str


class CorrectionItem(BaseModel):
    feature_id: str
    class_label: SupportClass | None = None
    confidence: float | None = None
    needs_review: bool | None = None
    delete: bool = False
    polygon_pdf: list[list[float]] | None = None


class CorrectionRequest(BaseModel):
    corrections: list[CorrectionItem]
    note: str | None = None


class ModelWeightSelectionRequest(BaseModel):
    mode: Literal["auto_latest", "pinned"] = "auto_latest"
    key: str | None = None


class DetectionDiagnostics(BaseModel):
    hanger_rods_detected: int = 0
    posts_detected: int = 0
    wall_score: float = 0.0
    support_conflict_score: float = 0.0
    sam_mask_score: float = 0.0
    vector_geometry_score: float = 0.0
    needs_review: bool = False
    support_lines: list[dict[str, Any]] = Field(default_factory=list)


class DocumentPageInput(BaseModel):
    """One page's outliner result plus the sheet metadata VECTRIM already knows."""

    page_number: int = Field(ge=1)
    view_family: Literal["auto", "elevation", "plan", "mixed", "other"] = "auto"
    sheet_code: str | None = None
    sheet_title: str | None = None
    faces: list[str] = Field(default_factory=list)
    level: str | None = None
    features: list[dict[str, Any]] = Field(default_factory=list)


class DocumentComposeRequest(BaseModel):
    """Set-level join of per-page results; stateless and side-effect free."""

    document_id: str | None = None
    pages: list[DocumentPageInput]
