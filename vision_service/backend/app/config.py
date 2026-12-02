from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CANOPY_", env_file=".env", extra="ignore")

    aws_region: str = "us-east-1"
    project_tag: str = "CanopyDetector"
    data_dir: Path = Path("data")

    storage_backend: Literal["local", "s3"] = "local"
    state_backend: Literal["file", "dynamodb"] = "file"
    queue_backend: Literal["local", "sqs"] = "local"

    s3_bucket: str | None = None
    dynamodb_table: str | None = None
    geometry_queue_url: str | None = None
    sam_batch_enabled: bool = False
    sam_batch_job_queue: str | None = None
    sam_batch_job_definition: str | None = None
    sam_batch_quota_check_enabled: bool = True
    sam_batch_gpu_quota_code: str = "L-DB2E81BA"
    sam_batch_required_g_vcpus: int = 4
    hf_secret_name: str = "canopy-detector/huggingface-token"
    stale_job_seconds: int = 120

    run_inline: bool = False
    yolo_enabled: bool = False
    yolo_require_cuda: bool = False
    yolo_model_path: Path = Path("model/weights/canopy-yolo.pt")
    yolo_confidence: float = 0.35
    yolo_class_confidence: dict[str, float] = Field(
        default_factory=lambda: {
            "canopy-deck": 0.075,
            "hangar-rod": 0.075,
            "bolt-connection": 0.15,
        }
    )
    yolo_iou: float = 0.5
    # Plan-family detector. Plan pages never run the elevation weights; when no
    # plan checkpoint is configured the job fails visibly for review/retry.
    yolo_plan_model_path: Path | None = Path("model/weights/canopy-plan-r17-epoch12.pt")
    yolo_plan_class_confidence: dict[str, float] = Field(
        default_factory=lambda: {
            "projection_outline": 0.05,
            "projecting_member": 0.02,
            "column_symbol": 0.3,
            "footing_symbol": 0.02,
            "moment_flag": 0.02,
            "keynote_tag": 0.01,
            "slat_array": 0.3,
            "grid_bubble": 0.0005,
            "callout_bubble": 0.005,
        }
    )
    runpod_plan_model_key: str | None = None
    # Family used when sheet-text routing finds no plan or elevation evidence.
    view_family_default: Literal["elevation", "plan"] = "elevation"
    yolo_end2end: bool | None = None
    yolo_max_det: int = 300
    yolo_view_policy: Literal["grid", "drawing_text_anchors_1280_2560_with_full_context_and_grid_fallback"] = "drawing_text_anchors_1280_2560_with_full_context_and_grid_fallback"
    yolo_class_page_nms: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    yolo_imgsz: int = 1280
    yolo_tiling_enabled: bool = True
    yolo_tile_size: int = 2560
    yolo_tile_overlap: float = 0.25
    yolo_tile_imgsz: int = 2560
    yolo_tile_batch: int = 1
    yolo_tile_include_full_page: bool = True
    yolo_tile_merge_iou: float = 0.30
    yolo_tile_merge_ios: float = 0.80
    yolo_tile_edge_margin: float = 2.0
    yolo_tile_max_tiles: int = 64
    yolo_remote_enabled: bool = False
    yolo_checkpoint_bucket: str | None = None
    yolo_checkpoint_prefix: str = "training/yolo/checkpoints"
    yolo_checkpoint_latest_key: str | None = None
    yolo_checkpoint_active_key: str | None = None
    yolo_checkpoint_refresh_seconds: int = 60
    model_admin_token: str | None = None
    runpod_serverless_enabled: bool = False
    runpod_api_key: str | None = None
    runpod_endpoint_id: str | None = None
    runpod_model_key: str | None = None
    runpod_model_sha256: str | None = None
    runpod_model_size: int = 0
    runpod_model_catalog_enabled: bool = False
    runpod_require_cuda: bool = True
    runpod_timeout_seconds: int = 300
    runpod_queue_timeout_seconds: int = 90
    runpod_max_pdf_bytes: int = 14 * 1024 * 1024
    runpod_max_request_bytes: int = 10 * 1024 * 1024
    text_fallback_enabled: bool = True
    text_fallback_model: str = "gpt-5.6-luna"
    text_fallback_timeout_seconds: int = Field(default=60, ge=1, le=180)
    view_localization_enabled: bool = True
    view_localization_model: str = "gpt-6-luna"
    view_localization_concurrency: int = Field(default=3, ge=1, le=8)
    # Rule-based viewport split on native-vector pages (no model call). "shadow" records
    # the rule decision beside the vision result; "primary" skips the vision call when
    # the rules are confident and keeps it as the fallback for every other page.
    view_localization_native_mode: Literal["off", "shadow", "primary"] = "shadow"
    # "rules" never calls the vision model: single-family sheets route by title, confident
    # rule splits are used, and every other page runs both detectors full page for review.
    view_localization_mode: Literal["vision", "rules"] = "vision"
    # Native grid/callout/dimension evidence for document composition (no model calls).
    drawing_evidence_enabled: bool = True
    geometry_worker_concurrency: int = Field(default=4, ge=1, le=16)
    yolo_classes: list[str] = Field(
        default_factory=lambda: [
            "canopy",
        ]
    )

    sam3_enabled: bool = False
    sam3_model_id: str = "facebook/sam3"
    sam3_threshold: float = 0.5
    sam3_mask_threshold: float = 0.5
    sam3_refine_min_iou: float = 0.08
    sam3_refine_max_area_ratio: float = 6.0
    default_prompts: list[str] = Field(
        default_factory=lambda: ["canopy", "awning", "canopy roof", "metal canopy"]
    )

    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    @property
    def object_root(self) -> Path:
        return self.data_dir / "objects"

    @property
    def queue_root(self) -> Path:
        return self.data_dir / "queues"

    @property
    def state_path(self) -> Path:
        return self.data_dir / "jobs.json"


@lru_cache
def get_settings() -> Settings:
    return Settings()
