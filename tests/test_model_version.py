"""Focused tests for fingerprinted model version identity and model_runs reuse (M7)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from backend.db import (
    Base,
    Inspection,
    ModelRun,
    create_db_engine,
    create_session_factory,
    get_or_create_model_run,
    record_inspection,
)
from backend.registry import build_model_version


def _base_metadata() -> tuple[dict[str, Any], dict[str, Any]]:
    backbone = {
        "name": "resnet18",
        "weights": "IMAGENET1K_V1",
        "layers": ["layer2", "layer3"],
        "frozen": True,
        "image_size": 224,
        "resize_mode": "bilinear_no_crop",
        "pool_kernel_size": 3,
        "align_mode": "bilinear",
        "align_target": "layer2",
        "embedding_dim": 384,
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
    }
    bank_meta = {
        "bank_sha256": "2befeab0e335e7cc94eb873d6700ff824f1f8699f2abbb895e52d4ee177e43a0",
        "backbone": backbone,
    }
    thr_meta = {
        "threshold_schema_version": 1,
        "threshold": 1.595413,
        "quantile": 0.99,
        "quantile_method": "linear",
        "comparison_rule": "score_gt_threshold",
        "calibration": {
            "sample_ids": ["bottle/train/good/002", "bottle/train/good/003"],
        },
        "scoring_config": {
            "backbone": copy.deepcopy(backbone),
            "distance_metric": "exact_euclidean",
            "image_score_aggregation": "max_patch_distance",
            "heatmap_upsampling": "bilinear_align_corners_false",
            "query_chunk_size": 256,
            "bank_chunk_size": 4096,
        },
    }
    return bank_meta, thr_meta


def test_model_version_deterministic_and_invariant_to_execution_tiling() -> None:
    bank_a, thr_a = _base_metadata()
    bank_b, thr_b = _base_metadata()

    # Different chunk tiling, reordered sample IDs, and int/float equivalent quantile
    thr_b["scoring_config"]["query_chunk_size"] = 64
    thr_b["scoring_config"]["bank_chunk_size"] = 1024
    thr_b["calibration"]["sample_ids"] = list(reversed(thr_b["calibration"]["sample_ids"]))
    thr_a["threshold"] = 1
    thr_b["threshold"] = 1.0

    ver_a = build_model_version(bank_a, thr_a)
    ver_b = build_model_version(bank_b, thr_b)
    assert ver_a == ver_b
    assert ver_a.startswith("resnet18-2befeab0e335-cfg")
    assert ver_a.endswith("-v1")
    assert len(ver_a) <= 128


@pytest.mark.parametrize(
    "mutator",
    [
        lambda b, t: t.__setitem__("threshold", 1.595414),
        lambda b, t: t.__setitem__("quantile", 0.95),
        lambda b, t: t.__setitem__("quantile_method", "higher"),
        lambda b, t: t.__setitem__("comparison_rule", "score_gte_threshold"),
        lambda b, t: t["calibration"].__setitem__("sample_ids", ["bottle/train/good/002", "bottle/train/good/005"]),
        lambda b, t: b.__setitem__("bank_sha256", "2befeab0e335" + "f" * 52),
        lambda b, t: t["scoring_config"]["backbone"].__setitem__("image_size", 256),
        lambda b, t: t["scoring_config"]["backbone"].__setitem__("pool_kernel_size", 5),
        lambda b, t: t["scoring_config"].__setitem__("distance_metric", "cosine"),
        lambda b, t: t["scoring_config"].__setitem__("image_score_aggregation", "mean_patch_distance"),
        lambda b, t: t["scoring_config"].__setitem__("heatmap_upsampling", "nearest"),
    ],
)
def test_model_version_changes_on_threshold_or_scoring_config_change(mutator) -> None:
    bank_base, thr_base = _base_metadata()
    bank_mod, thr_mod = _base_metadata()
    mutator(bank_mod, thr_mod)

    assert build_model_version(bank_base, thr_base) != build_model_version(bank_mod, thr_mod)


def test_model_run_reuse_new_version_preserves_history_and_detects_conflicts(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{(tmp_path / 'runs.db').as_posix()}"
    engine = create_db_engine(db_url)
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)

    try:
        bank_meta, thr_v1 = _base_metadata()
        thr_v2 = copy.deepcopy(thr_v1)
        thr_v2["threshold"] = 1.45
        thr_v2["quantile"] = 0.95

        ver_1 = build_model_version(bank_meta, thr_v1)
        ver_2 = build_model_version(bank_meta, thr_v2)
        assert ver_1 != ver_2

        with factory() as session:
            # 1) Legacy row already in DB is preserved untouched
            legacy = get_or_create_model_run(
                session,
                model_version="resnet18-2befeab0e335-thr-v1",
                category="bottle",
                backbone_name="resnet18",
                backbone_weights="IMAGENET1K_V1",
                bank_sha256=bank_meta["bank_sha256"],
                threshold=1.595413,
                comparison_rule="score_gt_threshold",
            )
            session.commit()
            legacy_id = legacy.id

            # 2) Two inspections under ver_1 reuse one new model_runs row
            i1 = record_inspection(
                session,
                model_version=ver_1,
                category="bottle",
                backbone_name="resnet18",
                backbone_weights="IMAGENET1K_V1",
                bank_sha256=bank_meta["bank_sha256"],
                score=1.2,
                threshold=thr_v1["threshold"],
                flagged=False,
                comparison_rule="score_gt_threshold",
                image_size=(900, 900),
                patch_grid=(28, 28),
            )
            i2 = record_inspection(
                session,
                model_version=ver_1,
                category="bottle",
                backbone_name="resnet18",
                backbone_weights="IMAGENET1K_V1",
                bank_sha256=bank_meta["bank_sha256"],
                score=1.8,
                threshold=thr_v1["threshold"],
                flagged=True,
                comparison_rule="score_gt_threshold",
                image_size=(900, 900),
                patch_grid=(28, 28),
            )
            assert i1.model_run_id == i2.model_run_id
            assert i1.model_run_id != legacy_id

            # 3) Recalibrated threshold (ver_2) creates its own model_runs row without touching ver_1
            i3 = record_inspection(
                session,
                model_version=ver_2,
                category="bottle",
                backbone_name="resnet18",
                backbone_weights="IMAGENET1K_V1",
                bank_sha256=bank_meta["bank_sha256"],
                score=1.5,
                threshold=thr_v2["threshold"],
                flagged=True,
                comparison_rule="score_gt_threshold",
                image_size=(900, 900),
                patch_grid=(28, 28),
            )
            assert i3.model_run_id not in (legacy_id, i1.model_run_id)

            runs = list(session.execute(select(ModelRun)).scalars())
            insps = list(session.execute(select(Inspection)).scalars())
            assert len(runs) == 3
            assert len(insps) == 3

            # 4) Conflicting config reusing an existing (model_version, category) must fail loudly
            for kwargs, match in [
                ({"threshold": 1.99}, "threshold"),
                ({"comparison_rule": "score_gte_threshold"}, "comparison_rule"),
                ({"bank_sha256": "0" * 64}, "bank_sha256"),
                ({"backbone_name": "resnet50"}, "backbone_name"),
                ({"backbone_weights": "NONE"}, "backbone_weights"),
            ]:
                params = {
                    "model_version": ver_1,
                    "category": "bottle",
                    "backbone_name": "resnet18",
                    "backbone_weights": "IMAGENET1K_V1",
                    "bank_sha256": bank_meta["bank_sha256"],
                    "threshold": thr_v1["threshold"],
                    "comparison_rule": "score_gt_threshold",
                    **kwargs,
                }
                with pytest.raises(ValueError, match=match):
                    get_or_create_model_run(session, **params)
    finally:
        engine.dispose()
