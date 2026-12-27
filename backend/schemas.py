"""Pydantic response schemas for the M3A FastAPI inference backend."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    supported_categories: list[str]
    loaded_categories: list[str]
    database_configured: bool = False


class ModelInfo(BaseModel):
    category: str
    status: str
    loaded: bool
    model_version: str | None = None
    threshold: float | None = None
    comparison_rule: str | None = None
    bank_sha256: str | None = None
    backbone_name: str | None = None
    backbone_weights: str | None = None
    image_size: int | None = None
    detail: str | None = None


class ModelsResponse(BaseModel):
    models: list[ModelInfo]


class InspectionResponse(BaseModel):
    inspection_id: int | None = None
    created_at: datetime | None = None
    category: str
    score: float
    threshold: float
    flagged: bool
    comparison_rule: str
    model_version: str
    image_size: list[int]
    patch_grid: list[int]
    heatmap_media_type: str = "image/png"
    heatmap_png_base64: str
    heatmap_norm_min: float
    heatmap_norm_max: float


class InspectionRecordResponse(BaseModel):
    id: int
    model_run_id: int
    model_version: str
    category: str
    score: float
    threshold: float
    flagged: bool
    comparison_rule: str
    image_size: list[int]
    patch_grid: list[int]
    created_at: datetime


class InspectionListResponse(BaseModel):
    items: list[InspectionRecordResponse]
    total: int
    limit: int
    offset: int
