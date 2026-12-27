"""Minimal FastAPI inference app (M3A): /health, /models, and POST /inspections."""

from __future__ import annotations

import base64
import io
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError

from backend.config import BackendSettings
from backend.heatmap import render_heatmap_png_bytes
from backend.registry import (
    ArtifactInvalidError,
    ArtifactNotFoundError,
    ModelRegistry,
    UnsupportedCategoryError,
)
from backend.schemas import HealthResponse, InspectionResponse, ModelInfo, ModelsResponse


def _decode_rgb_image(payload: bytes) -> Image.Image:
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    try:
        with Image.open(io.BytesIO(payload)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(payload)) as img:
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or unreadable image upload: {exc}") from exc


def create_app(
    settings: BackendSettings | None = None,
    registry: ModelRegistry | None = None,
) -> FastAPI:
    """Create the InspectFlow M3A FastAPI application with process-level model caching."""
    cfg = settings or BackendSettings.from_env()
    model_registry = registry or ModelRegistry(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if cfg.preload_models:
            model_registry.preload_all()
        yield

    app = FastAPI(
        title="InspectFlow Inference API",
        version="0.1.0",
        description="Minimal anomaly inspection inference API (M3A).",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.registry = model_registry

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        reg: ModelRegistry = request.app.state.registry
        status = "degraded" if reg.has_errors() else "ok"
        return HealthResponse(
            status=status,
            supported_categories=list(reg.settings.supported_categories),
            loaded_categories=reg.loaded_categories(),
        )

    @app.get("/models", response_model=ModelsResponse)
    def list_models(request: Request) -> ModelsResponse:
        reg: ModelRegistry = request.app.state.registry
        return ModelsResponse(models=[ModelInfo(**entry) for entry in reg.list_models()])

    @app.post("/inspections", response_model=InspectionResponse)
    async def create_inspection(
        request: Request,
        category: str = Form(..., description="Configured inspection category (e.g., bottle)."),
        image: UploadFile = File(..., description="Image file to inspect."),
    ) -> InspectionResponse:
        reg: ModelRegistry = request.app.state.registry
        app_cfg: BackendSettings = request.app.state.settings

        if not category or not category.strip():
            raise HTTPException(status_code=400, detail="Category must be a non-empty string.")

        # Validate category and load (or reuse cached) model before scoring.
        try:
            loaded = reg.get_model(category)
        except UnsupportedCategoryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ArtifactNotFoundError, ArtifactInvalidError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        payload = await image.read(app_cfg.max_upload_bytes + 1)
        if len(payload) > app_cfg.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded image exceeds max size of {app_cfg.max_upload_bytes} bytes.",
            )
        rgb_image = _decode_rgb_image(payload)

        result = loaded.scorer.score_image(rgb_image)
        score = float(result.image_score)
        flagged = loaded.is_flagged(score)
        heatmap_png, norm_min, norm_max = render_heatmap_png_bytes(
            result.heatmap,
            vmin=0.0,
            vmax=max(float(result.heatmap.max()), loaded.threshold),
        )

        return InspectionResponse(
            category=loaded.category,
            score=score,
            threshold=loaded.threshold,
            flagged=flagged,
            comparison_rule=loaded.comparison_rule,
            model_version=loaded.model_version,
            image_size=[int(result.original_size[0]), int(result.original_size[1])],
            patch_grid=[int(result.patch_grid[0]), int(result.patch_grid[1])],
            heatmap_media_type="image/png",
            heatmap_png_base64=base64.b64encode(heatmap_png).decode("ascii"),
            heatmap_norm_min=norm_min,
            heatmap_norm_max=norm_max,
        )

    return app


app = create_app()
