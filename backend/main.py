"""Minimal FastAPI inference app (M3A): /health, /models, and POST /inspections."""

from __future__ import annotations

import base64
import io
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from backend.config import BackendSettings
from backend.db import (
    Inspection,
    create_db_engine,
    create_session_factory,
    get_inspection_by_id,
    list_inspections,
    record_inspection,
)
from backend.heatmap import render_heatmap_png_bytes
from backend.registry import (
    ArtifactInvalidError,
    ArtifactNotFoundError,
    ModelRegistry,
    UnsupportedCategoryError,
)
from backend.schemas import (
    HealthResponse,
    InspectionListResponse,
    InspectionRecordResponse,
    InspectionResponse,
    ModelInfo,
    ModelsResponse,
)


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


def _inspection_to_response(row: Inspection) -> InspectionRecordResponse:
    return InspectionRecordResponse(
        id=row.id,
        model_run_id=row.model_run_id,
        model_version=row.model_version,
        category=row.category,
        score=float(row.score),
        threshold=float(row.threshold),
        flagged=bool(row.flagged),
        comparison_rule=row.comparison_rule,
        image_size=[int(row.image_height), int(row.image_width)],
        patch_grid=[int(row.patch_grid_h), int(row.patch_grid_w)],
        created_at=row.created_at,
    )


def create_app(
    settings: BackendSettings | None = None,
    registry: ModelRegistry | None = None,
    session_factory: sessionmaker[Session] | None = None,
) -> FastAPI:
    """Create the InspectFlow M3B FastAPI application with optional DB persistence."""
    cfg = settings or BackendSettings.from_env()
    model_registry = registry or ModelRegistry(cfg)
    owned_engine: Engine | None = None
    db_session_factory = session_factory
    if db_session_factory is None and cfg.database_url:
        owned_engine = create_db_engine(cfg.database_url)
        db_session_factory = create_session_factory(owned_engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if cfg.preload_models:
            model_registry.preload_all()
        try:
            yield
        finally:
            if owned_engine is not None:
                owned_engine.dispose()

    app = FastAPI(
        title="InspectFlow Inference API",
        version="0.1.0",
        description="Anomaly inspection inference API with persistence (M3B).",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.registry = model_registry
    app.state.session_factory = db_session_factory

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        reg: ModelRegistry = request.app.state.registry
        status = "degraded" if reg.has_errors() else "ok"
        return HealthResponse(
            status=status,
            supported_categories=list(reg.settings.supported_categories),
            loaded_categories=reg.loaded_categories(),
            database_configured=request.app.state.session_factory is not None,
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
        factory: sessionmaker[Session] | None = request.app.state.session_factory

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

        persisted_id: int | None = None
        persisted_at = None
        if factory is not None:
            bb = loaded.bank_metadata.get("backbone", {})
            try:
                with factory() as session:
                    saved = record_inspection(
                        session,
                        model_version=loaded.model_version,
                        category=loaded.category,
                        backbone_name=bb.get("name"),
                        backbone_weights=bb.get("weights"),
                        bank_sha256=loaded.bank_metadata.get("bank_sha256"),
                        score=score,
                        threshold=loaded.threshold,
                        flagged=flagged,
                        comparison_rule=loaded.comparison_rule,
                        image_size=(int(result.original_size[0]), int(result.original_size[1])),
                        patch_grid=(int(result.patch_grid[0]), int(result.patch_grid[1])),
                    )
                    persisted_id = saved.id
                    persisted_at = saved.created_at
            except SQLAlchemyError as exc:
                raise HTTPException(
                    status_code=503,
                    detail=f"Database unavailable while persisting inspection: {exc}",
                ) from exc

        return InspectionResponse(
            inspection_id=persisted_id,
            created_at=persisted_at,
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

    @app.get("/inspections", response_model=InspectionListResponse)
    def get_inspections(
        request: Request,
        limit: int = Query(default=20, ge=1, le=100, description="Max records per page."),
        offset: int = Query(default=0, ge=0, description="Number of newest records to skip."),
        category: str | None = Query(default=None, description="Optional category filter."),
    ) -> InspectionListResponse:
        factory: sessionmaker[Session] | None = request.app.state.session_factory
        if factory is None:
            raise HTTPException(
                status_code=503,
                detail="Database is not configured (set DATABASE_URL to enable inspection history).",
            )
        try:
            with factory() as session:
                rows, total = list_inspections(
                    session,
                    limit=limit,
                    offset=offset,
                    category=category,
                )
        except SQLAlchemyError as exc:
            raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc

        return InspectionListResponse(
            items=[_inspection_to_response(r) for r in rows],
            total=total,
            limit=limit,
            offset=offset,
        )

    @app.get("/inspections/{inspection_id}", response_model=InspectionRecordResponse)
    def get_inspection(
        request: Request,
        inspection_id: int,
    ) -> InspectionRecordResponse:
        factory: sessionmaker[Session] | None = request.app.state.session_factory
        if factory is None:
            raise HTTPException(
                status_code=503,
                detail="Database is not configured (set DATABASE_URL to enable inspection history).",
            )
        try:
            with factory() as session:
                row = get_inspection_by_id(session, inspection_id)
        except SQLAlchemyError as exc:
            raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc

        if row is None:
            raise HTTPException(
                status_code=404,
                detail=f"Inspection {inspection_id} not found.",
            )
        return _inspection_to_response(row)

    return app


app = create_app()
