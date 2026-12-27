"""Focused persistence, pagination, and Alembic migration tests (M3B).

Uses temporary SQLite databases because PostgreSQL is not installed locally.
"""

from __future__ import annotations

import io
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


def _make_app_with_db(db_url: str, scores: list[float]):
    settings = BackendSettings(
        supported_categories=("bottle",),
        preload_models=True,
        database_url=db_url,
    )
    scorer = _MockScorer(scores)
    bank_meta = {
        "bank_sha256": "2befeab0e335e7cc94eb873d6700ff824f1f8699f2abbb895e52d4ee177e43a0",
        "backbone": {"name": "resnet18", "weights": "IMAGENET1K_V1", "image_size": 224},
    }
    thr_meta = {
        "threshold_schema_version": 1,
        "threshold": 1.5,
        "comparison_rule": "score_gt_threshold",
    }

    def loader(category: str) -> LoadedModel:
        return LoadedModel(
            category=category,
            model_version=build_model_version(bank_meta, thr_meta),
            scorer=scorer,
            threshold=1.5,
            comparison_rule="score_gt_threshold",
            bank_metadata=bank_meta,
            threshold_metadata=thr_meta,
        )

    registry = ModelRegistry(settings, loader=loader)
    engine = create_db_engine(db_url)
    factory = create_session_factory(engine)
    return create_app(settings=settings, registry=registry, session_factory=factory), engine, factory


def test_alembic_upgrade_downgrade_and_no_blob_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "migration_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    _run_alembic(db_url, "upgrade", "head", monkeypatch)
    engine = create_db_engine(db_url)
    try:
        inspector = sa_inspect(engine)
        tables = set(inspector.get_table_names())
        assert {"model_runs", "inspections"}.issubset(tables)

        insp_cols = {c["name"] for c in inspector.get_columns("inspections")}
        assert {
            "id",
            "model_run_id",
            "model_version",
            "category",
            "score",
            "threshold",
            "flagged",
            "comparison_rule",
            "image_height",
            "image_width",
            "patch_grid_h",
            "patch_grid_w",
            "created_at",
        } == insp_cols
        # Confirm no raw images or heatmaps are stored in the database
        forbidden = {"image", "image_bytes", "heatmap", "heatmap_png", "heatmap_png_base64"}
        assert insp_cols.isdisjoint(forbidden)
    finally:
        engine.dispose()

    _run_alembic(db_url, "downgrade", "base", monkeypatch)
    engine2 = create_db_engine(db_url)
    try:
        remaining = set(sa_inspect(engine2).get_table_names())
        assert "inspections" not in remaining
        assert "model_runs" not in remaining
    finally:
        engine2.dispose()


def test_persistence_retrieval_pagination_and_missing_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "api_history.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    _run_alembic(db_url, "upgrade", "head", monkeypatch)

    app, engine, factory = _make_app_with_db(db_url, scores=[1.1, 1.5, 2.4, 3.2])
    try:
        with TestClient(app) as client:
            assert client.get("/health").json()["database_configured"] is True

            # Persist 4 successful inspections
            created_ids: list[int] = []
            for idx in range(4):
                resp = client.post(
                    "/inspections",
                    data={"category": "bottle"},
                    files={"image": (f"img_{idx}.png", _png_bytes((20, 14)), "image/png")},
                )
                assert resp.status_code == 200
                body = resp.json()
                assert isinstance(body["inspection_id"], int)
                assert body["created_at"] is not None
                created_ids.append(body["inspection_id"])

            # Failed uploads must NOT create database rows
            assert (
                client.post(
                    "/inspections",
                    data={"category": "bottle"},
                    files={"image": ("bad.png", b"corrupt", "image/png")},
                ).status_code
                == 400
            )
            assert (
                client.post(
                    "/inspections",
                    data={"category": "cable"},
                    files={"image": ("ok.png", _png_bytes(), "image/png")},
                ).status_code
                == 404
            )

            # Exactly one model_runs row reused across all 4 inspections
            with factory() as session:
                runs = list(session.execute(select(ModelRun)).scalars())
                all_insps = list(session.execute(select(Inspection)).scalars())
                assert len(runs) == 1
                assert runs[0].category == "bottle"
                assert runs[0].model_version.startswith("resnet18-2befeab0e335-cfg")
                assert runs[0].model_version.endswith("-v1")
                assert all(i.model_version == runs[0].model_version for i in all_insps)
                assert len(all_insps) == 4

            # Pagination: newest-first ordering
            page1 = client.get("/inspections", params={"limit": 2, "offset": 0})
            assert page1.status_code == 200
            p1 = page1.json()
            assert p1["total"] == 4
            assert p1["limit"] == 2
            assert p1["offset"] == 0
            assert [item["id"] for item in p1["items"]] == [created_ids[3], created_ids[2]]
            assert p1["items"][0]["flagged"] is True
            assert p1["items"][0]["score"] == pytest.approx(3.2)
            assert "heatmap_png_base64" not in p1["items"][0]

            page2 = client.get("/inspections", params={"limit": 2, "offset": 2})
            assert page2.status_code == 200
            p2 = page2.json()
            assert p2["total"] == 4
            assert [item["id"] for item in p2["items"]] == [created_ids[1], created_ids[0]]
            assert p2["items"][0]["flagged"] is False  # score == threshold (1.5)
            assert p2["items"][1]["flagged"] is False  # score == 1.1

            # Past-the-end offset returns empty page with intact total
            page_empty = client.get("/inspections", params={"limit": 2, "offset": 10})
            assert page_empty.status_code == 200
            assert page_empty.json()["items"] == []
            assert page_empty.json()["total"] == 4

            # Category filter with no matching records
            filtered_empty = client.get("/inspections", params={"category": "cable"})
            assert filtered_empty.status_code == 200
            assert filtered_empty.json()["total"] == 0
            assert filtered_empty.json()["items"] == []

            # Fetch existing inspection by ID
            single = client.get(f"/inspections/{created_ids[2]}")
            assert single.status_code == 200
            s = single.json()
            assert s["id"] == created_ids[2]
            assert s["score"] == pytest.approx(2.4)
            assert s["threshold"] == pytest.approx(1.5)
            assert s["flagged"] is True
            assert s["image_size"] == [14, 20]
            assert s["patch_grid"] == [2, 2]
            assert "heatmap_png_base64" not in s

            # Missing record -> 404
            missing = client.get("/inspections/999999")
            assert missing.status_code == 404
            assert "not found" in missing.json()["detail"].lower()
    finally:
        engine.dispose()


def test_history_endpoints_return_503_when_database_unconfigured() -> None:
    app = create_app(settings=BackendSettings(preload_models=False, database_url=None))
    with TestClient(app) as client:
        assert client.get("/inspections").status_code == 503
        assert client.get("/inspections/1").status_code == 503
