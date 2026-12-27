"""SQLAlchemy ORM models and persistence helpers for InspectFlow (M3B).

Stores model run metadata and inspection results only; raw images and heatmaps
are intentionally excluded from the database in this milestone.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    create_engine,
    func,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

DEFAULT_DATABASE_URL = "postgresql+psycopg://inspectflow:inspectflow@localhost:5432/inspectflow"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for InspectFlow database models."""


class ModelRun(Base):
    """Unique (model_version, category) deployment/artifact configuration."""

    __tablename__ = "model_runs"
    __table_args__ = (
        UniqueConstraint("model_version", "category", name="uq_model_runs_version_category"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    backbone_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    backbone_weights: Mapped[str | None] = mapped_column(String(64), nullable=True)
    bank_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    comparison_rule: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        nullable=False,
    )

    inspections: Mapped[list[Inspection]] = relationship(back_populates="model_run")


class Inspection(Base):
    """Persisted metadata and decision outcome for a single successful inspection."""

    __tablename__ = "inspections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_run_id: Mapped[int] = mapped_column(
        ForeignKey("model_runs.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    model_version: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    flagged: Mapped[bool] = mapped_column(Boolean, nullable=False, index=True)
    comparison_rule: Mapped[str] = mapped_column(String(64), nullable=False)
    image_height: Mapped[int] = mapped_column(Integer, nullable=False)
    image_width: Mapped[int] = mapped_column(Integer, nullable=False)
    patch_grid_h: Mapped[int] = mapped_column(Integer, nullable=False)
    patch_grid_w: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        nullable=False,
        index=True,
    )

    model_run: Mapped[ModelRun] = relationship(back_populates="inspections")


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine tuned for PostgreSQL (or SQLite for local tests)."""
    connect_args: dict[str, Any] = {}
    kwargs: dict[str, Any] = {"future": True}
    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    else:
        kwargs["pool_pre_ping"] = True
    return create_engine(database_url, connect_args=connect_args, **kwargs)


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_or_create_model_run(
    session: Session,
    *,
    model_version: str,
    category: str,
    backbone_name: str | None,
    backbone_weights: str | None,
    bank_sha256: str | None,
    threshold: float,
    comparison_rule: str,
) -> ModelRun:
    """Fetch or insert the ``model_runs`` record for ``(model_version, category)``."""
    stmt = select(ModelRun).where(
        ModelRun.model_version == model_version,
        ModelRun.category == category,
    )
    existing = session.execute(stmt).scalar_one_or_none()
    if existing is not None:
        mismatches: list[str] = []
        if not math.isclose(float(existing.threshold), float(threshold), rel_tol=0.0, abs_tol=1e-12):
            mismatches.append(f"threshold {existing.threshold!r} != {float(threshold)!r}")
        if existing.comparison_rule != comparison_rule:
            mismatches.append(f"comparison_rule {existing.comparison_rule!r} != {comparison_rule!r}")
        if existing.bank_sha256 != bank_sha256:
            mismatches.append(f"bank_sha256 {existing.bank_sha256!r} != {bank_sha256!r}")
        if existing.backbone_name != backbone_name:
            mismatches.append(f"backbone_name {existing.backbone_name!r} != {backbone_name!r}")
        if existing.backbone_weights != backbone_weights:
            mismatches.append(f"backbone_weights {existing.backbone_weights!r} != {backbone_weights!r}")
        if mismatches:
            raise ValueError(
                f"Existing model_runs entry for ({model_version!r}, {category!r}) conflicts with "
                f"requested config: {'; '.join(mismatches)}."
            )
        return existing

    run = ModelRun(
        model_version=model_version,
        category=category,
        backbone_name=backbone_name,
        backbone_weights=backbone_weights,
        bank_sha256=bank_sha256,
        threshold=float(threshold),
        comparison_rule=comparison_rule,
    )
    session.add(run)
    try:
        session.flush()
        return run
    except IntegrityError:
        session.rollback()
        existing = session.execute(stmt).scalar_one()
        return existing


def record_inspection(
    session: Session,
    *,
    model_version: str,
    category: str,
    backbone_name: str | None,
    backbone_weights: str | None,
    bank_sha256: str | None,
    score: float,
    threshold: float,
    flagged: bool,
    comparison_rule: str,
    image_size: tuple[int, int],
    patch_grid: tuple[int, int],
) -> Inspection:
    """Persist a successful inspection result and its associated model run."""
    run = get_or_create_model_run(
        session,
        model_version=model_version,
        category=category,
        backbone_name=backbone_name,
        backbone_weights=backbone_weights,
        bank_sha256=bank_sha256,
        threshold=threshold,
        comparison_rule=comparison_rule,
    )
    inspection = Inspection(
        model_run_id=run.id,
        model_version=model_version,
        category=category,
        score=float(score),
        threshold=float(threshold),
        flagged=bool(flagged),
        comparison_rule=comparison_rule,
        image_height=int(image_size[0]),
        image_width=int(image_size[1]),
        patch_grid_h=int(patch_grid[0]),
        patch_grid_w=int(patch_grid[1]),
    )
    session.add(inspection)
    session.commit()
    session.refresh(inspection)
    return inspection


def list_inspections(
    session: Session,
    *,
    limit: int = 20,
    offset: int = 0,
    category: str | None = None,
) -> tuple[list[Inspection], int]:
    """Return a page of persisted inspections (newest first) and the total matching count."""
    base_query = select(Inspection)
    count_query = select(func.count(Inspection.id))
    if category is not None:
        normalized = category.strip().lower()
        base_query = base_query.where(Inspection.category == normalized)
        count_query = count_query.where(Inspection.category == normalized)

    total = int(session.execute(count_query).scalar_one())
    rows = list(
        session.execute(
            base_query.order_by(Inspection.created_at.desc(), Inspection.id.desc())
            .limit(limit)
            .offset(offset)
        ).scalars()
    )
    return rows, total


def get_inspection_by_id(session: Session, inspection_id: int) -> Inspection | None:
    """Fetch a single persisted inspection by integer primary key."""
    return session.get(Inspection, inspection_id)
