"""Opt-in integration tests against a dedicated local PostgreSQL test database (M5A).

Skipped automatically when ``TEST_POSTGRES_URL`` is unset so normal local runs and
existing SQLite tests continue to work without requiring Docker or PostgreSQL.

IMPORTANT: ``TEST_POSTGRES_URL`` must point to a dedicated empty test database because
this module runs Alembic ``downgrade base`` and ``upgrade head``.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import inspect as sa_inspect, select

from backend.config import BackendSettings
from backend.db import Inspection, ModelRun, create_db_engine, create_session_factory
from backend.main import create_app
from backend.registry import LoadedModel, ModelRegistry, build_model_version
from ml.scoring import ImageScoreResult

TEST_POSTGRES_URL = os.getenv("TEST_POSTGRES_URL", "").strip()

pytestmark = pytest.mark.skipif(
    not TEST_POSTGRES_URL,
    reason="TEST_POSTGRES_URL not set; skipping live PostgreSQL verification tests.",
)


class _MockScorer:
    def __init__(self, scores: list[float]) -> None:
        self._scores = list(scores)
        self.calls = 0

    def score_image(self, image: Image.Image) -> ImageScoreResult:
        score = self._scores[min(self.calls, len(self._scores) - 1)]
        self.calls += 1
        h, w = image.height, image.width
        patch_scores = np.full((2, 2), score, dtype=np.float32)
        heatmap = np.full((h, w), score, dtype=np.float32)
        return ImageScoreResult(
            image_score=float(score),
            patch_scores=patch_scores,
            heatmap=heatmap,
            patch_grid=(2, 2),
            original_size=(h, w),
        )


def _png_bytes(size: tuple[int, int] = (20, 14)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(120, 130, 140)).save(buf, format="PNG")
    return buf.getvalue()


def _run_alembic(db_url: str, action: str, revision: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", db_url)
    cfg = Config(str(Path("alembic.ini").resolve()))
    cfg.set_main_option("sqlalchemy.url", db_url)
    if action == "upgrade":
        command.upgrade(cfg, revision)
    elif action == "downgrade":
        command.downgrade(cfg, revision)
    else:
        raise ValueError(action)


def test_postgres_migrations_persistence_pagination_and_model_run_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not TEST_POSTGRES_URL.startswith("postgresql"):
        pytest.fail("TEST_POSTGRES_URL must be a PostgreSQL SQLAlchemy URL (postgresql+psycopg://...).")

    # Verify clean migration round-trip on the dedicated test DB
    _run_alembic(TEST_POSTGRES_URL, "downgrade", "base", monkeypatch)
    _run_alembic(TEST_POSTGRES_URL, "upgrade", "head", monkeypatch)

    engine = create_db_engine(TEST_POSTGRES_URL)
    try:
        inspector = sa_inspect(engine)
        assert {"model_runs", "inspections"}.issubset(set(inspector.get_table_names()))

        factory = create_session_factory(engine)
        settings = BackendSettings(
            supported_categories=("bottle",),
            preload_models=True,
            database_url=TEST_POSTGRES_URL,
        )
        scorer = _MockScorer([1.0, 1.5, 2.2, 3.1])
        bank_meta = {
            "bank_sha256": "2befeab0e335e7cc94eb873d6700ff824f1f8699f2abbb895e52d4ee177e43a0",
            "backbone": {"name": "resnet18", "weights": "IMAGENET1K_V1", "image_size": 224},
        }
        thr_meta = {
            "threshold_schema_version": 1,
            "threshold": 1.5,
            "comparison_rule": "score_gt_threshold",
        }
        registry = ModelRegistry(
            settings,
            loader=lambda category: LoadedModel(
                category=category,
                model_version=build_model_version(bank_meta, thr_meta),
                scorer=scorer,
                threshold=1.5,
                comparison_rule="score_gt_threshold",
                bank_metadata=bank_meta,
                threshold_metadata=thr_meta,
            ),
        )
        app = create_app(settings=settings, registry=registry, session_factory=factory)

        with TestClient(app) as client:
            assert client.get("/health").json()["database_configured"] is True

            ids: list[int] = []
            for idx in range(4):
                resp = client.post(
                    "/inspections",
                    data={"category": "bottle"},
                    files={"image": (f"pg_{idx}.png", _png_bytes(), "image/png")},
                )
                assert resp.status_code == 200
                ids.append(resp.json()["inspection_id"])

            # Verify single model_runs record reused across all 4 persisted inspections
            with factory() as session:
                runs = list(session.execute(select(ModelRun)).scalars())
                insps = list(session.execute(select(Inspection)).scalars())
                assert len(runs) == 1
                assert len(insps) == 4

            # Verify pagination newest-first
            p1 = client.get("/inspections", params={"limit": 2, "offset": 0}).json()
            assert p1["total"] == 4
            assert [item["id"] for item in p1["items"]] == [ids[3], ids[2]]
            assert p1["items"][0]["flagged"] is True

            p2 = client.get("/inspections", params={"limit": 2, "offset": 2}).json()
            assert p2["total"] == 4
            assert [item["id"] for item in p2["items"]] == [ids[1], ids[0]]
            assert p2["items"][0]["flagged"] is False

            # Verify retrieval by ID and missing 404
            detail = client.get(f"/inspections/{ids[2]}")
            assert detail.status_code == 200
            assert detail.json()["score"] == pytest.approx(2.2)
            assert client.get("/inspections/999999").status_code == 404
    finally:
        engine.dispose()
        _run_alembic(TEST_POSTGRES_URL, "downgrade", "base", monkeypatch)
