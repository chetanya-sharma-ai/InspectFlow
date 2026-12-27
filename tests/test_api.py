"""Focused FastAPI backend tests using a mock scorer (M3A)."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import BackendSettings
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
        patch_scores = np.full((2, 2), score * 0.5, dtype=np.float32)
        patch_scores[0, 1] = score
        heatmap = np.full((h, w), score * 0.5, dtype=np.float32)
        heatmap[: max(1, h // 2), w // 2 :] = score
        return ImageScoreResult(
            image_score=float(score),
            patch_scores=patch_scores,
            heatmap=heatmap,
            patch_grid=(2, 2),
            original_size=(h, w),
        )


def _png_bytes(size: tuple[int, int] = (24, 16), color: tuple[int, int, int] = (120, 130, 140)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_mock_registry(
    settings: BackendSettings,
    scores: list[float],
) -> tuple[ModelRegistry, dict[str, int], _MockScorer]:
    load_counts = {"count": 0}
    scorer = _MockScorer(scores)
    bank_meta = {
        "bank_sha256": "2befeab0e335e7cc94eb873d6700ff824f1f8699f2abbb895e52d4ee177e43a0",
        "backbone": {
            "name": "resnet18",
            "weights": "IMAGENET1K_V1",
            "image_size": 224,
        },
    }
    thr_meta = {
        "threshold_schema_version": 1,
        "threshold": 1.5,
        "comparison_rule": "score_gt_threshold",
    }

    def fake_loader(category: str) -> LoadedModel:
        load_counts["count"] += 1
        return LoadedModel(
            category=category,
            model_version=build_model_version(bank_meta, thr_meta),
            scorer=scorer,
            threshold=1.5,
            comparison_rule="score_gt_threshold",
            bank_metadata=bank_meta,
            threshold_metadata=thr_meta,
        )

    return ModelRegistry(settings, loader=fake_loader), load_counts, scorer


def test_health_models_and_inspections_with_mock_scorer() -> None:
    settings = BackendSettings(supported_categories=("bottle",), preload_models=True)
    registry, load_counts, scorer = _make_mock_registry(settings, scores=[2.25, 1.5, 0.9])
    app = create_app(settings=settings, registry=registry)

    with TestClient(app) as client:
        # Model loaded exactly once at startup
        assert load_counts["count"] == 1

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ok",
            "supported_categories": ["bottle"],
            "loaded_categories": ["bottle"],
            "database_configured": False,
        }

        models = client.get("/models")
        assert models.status_code == 200
        items = models.json()["models"]
        assert len(items) == 1
        assert items[0]["category"] == "bottle"
        assert items[0]["status"] == "ready"
        assert items[0]["loaded"] is True
        assert items[0]["threshold"] == 1.5
        assert items[0]["comparison_rule"] == "score_gt_threshold"
        assert items[0]["model_version"].startswith("resnet18-2befeab0e335-cfg")
        assert items[0]["model_version"].endswith("-v1")
        expected_version = items[0]["model_version"]
        assert items[0]["backbone_weights"] == "IMAGENET1K_V1"

        # 1) Score strictly above threshold -> flagged=True + valid PNG heatmap
        resp_flag = client.post(
            "/inspections",
            data={"category": "bottle"},
            files={"image": ("sample.png", _png_bytes((24, 16)), "image/png")},
        )
        assert resp_flag.status_code == 200
        body = resp_flag.json()
        assert body["category"] == "bottle"
        assert body["score"] == 2.25
        assert body["threshold"] == 1.5
        assert body["flagged"] is True
        assert body["comparison_rule"] == "score_gt_threshold"
        assert body["model_version"] == expected_version
        assert body["image_size"] == [16, 24]
        assert body["patch_grid"] == [2, 2]
        assert body["heatmap_media_type"] == "image/png"

        png_raw = base64.b64decode(body["heatmap_png_base64"])
        with Image.open(io.BytesIO(png_raw)) as hm_img:
            assert hm_img.format == "PNG"
            assert hm_img.size == (24, 16)
            assert hm_img.mode == "RGB"

        # 2) Score equal to threshold -> flagged=False (strict > rule)
        resp_eq = client.post(
            "/inspections",
            data={"category": "bottle"},
            files={"image": ("eq.png", _png_bytes((20, 20)), "image/png")},
        )
        assert resp_eq.status_code == 200
        assert resp_eq.json()["flagged"] is False

        # 3) Score below threshold -> flagged=False
        resp_low = client.post(
            "/inspections",
            data={"category": "bottle"},
            files={"image": ("low.png", _png_bytes((20, 20)), "image/png")},
        )
        assert resp_low.status_code == 200
        assert resp_low.json()["flagged"] is False

        # Still loaded only once across all requests
        assert load_counts["count"] == 1
        assert scorer.calls == 3


def test_inspection_error_handling_invalid_image_and_category() -> None:
    settings = BackendSettings(
        supported_categories=("bottle",),
        max_upload_bytes=1024,
        preload_models=True,
    )
    registry, _, scorer = _make_mock_registry(settings, scores=[1.0])
    app = create_app(settings=settings, registry=registry)

    with TestClient(app) as client:
        # Unsupported category -> 404
        r_cat = client.post(
            "/inspections",
            data={"category": "cable"},
            files={"image": ("ok.png", _png_bytes(), "image/png")},
        )
        assert r_cat.status_code == 404
        assert "Unsupported category" in r_cat.json()["detail"]

        # Blank category -> 400
        r_blank = client.post(
            "/inspections",
            data={"category": "   "},
            files={"image": ("ok.png", _png_bytes(), "image/png")},
        )
        assert r_blank.status_code == 400

        # Empty upload -> 400
        r_empty = client.post(
            "/inspections",
            data={"category": "bottle"},
            files={"image": ("empty.png", b"", "image/png")},
        )
        assert r_empty.status_code == 400
        assert "empty" in r_empty.json()["detail"].lower()

        # Corrupt / non-image bytes -> 400
        r_bad = client.post(
            "/inspections",
            data={"category": "bottle"},
            files={"image": ("bad.png", b"not-a-real-image", "image/png")},
        )
        assert r_bad.status_code == 400
        assert "invalid" in r_bad.json()["detail"].lower()

        # Oversized upload -> 413
        r_big = client.post(
            "/inspections",
            data={"category": "bottle"},
            files={"image": ("big.png", b"\x00" * 2048, "image/png")},
        )
        assert r_big.status_code == 413

        assert scorer.calls == 0


def test_missing_artifacts_return_503_and_degraded_health(tmp_path: Path) -> None:
    settings = BackendSettings(
        artifacts_root=tmp_path / "empty_artifacts",
        supported_categories=("bottle",),
        preload_models=True,
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["loaded_categories"] == []

        models = client.get("/models")
        assert models.status_code == 200
        item = models.json()["models"][0]
        assert item["status"] == "error"
        assert item["loaded"] is False
        assert "Missing required model artifacts" in item["detail"]

        resp = client.post(
            "/inspections",
            data={"category": "bottle"},
            files={"image": ("sample.png", _png_bytes(), "image/png")},
        )
        assert resp.status_code == 503
        assert "Missing required model artifacts" in resp.json()["detail"]


def test_missing_artifacts_without_preload_report_missing_status(tmp_path: Path) -> None:
    settings = BackendSettings(
        artifacts_root=tmp_path / "empty_artifacts",
        supported_categories=("bottle",),
        preload_models=False,
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        models = client.get("/models")
        assert models.status_code == 200
        assert models.json()["models"][0]["status"] == "missing_artifacts"
