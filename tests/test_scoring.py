"""Focused unit tests for exact Euclidean NN scoring and heatmap generation (M2B)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from ml.features import FeatureExtractorConfig, ResNet18FeatureExtractor
from ml.manifest import build_manifest, manifest_to_records
from ml.memory_bank import build_memory_bank, save_memory_bank
from ml.scoring import (
    AnomalyScorer,
    build_extractor_config_from_metadata,
    compute_nearest_neighbor_distances,
    upsample_patch_scores,
    validate_extractor_compatibility,
)


def test_known_exact_euclidean_nearest_neighbor_distances() -> None:
    bank = np.array(
        [
            [0.0, 0.0],
            [3.0, 4.0],
            [10.0, 0.0],
        ],
        dtype=np.float32,
    )
    queries = np.array(
        [
            [0.0, 0.0],   # exact match -> 0.0
            [3.0, 0.0],   # nearest [0,0] -> 3.0
            [6.0, 8.0],   # nearest [3,4] -> 5.0
            [10.0, -2.0], # nearest [10,0] -> 2.0
        ],
        dtype=np.float32,
    )

    dists = compute_nearest_neighbor_distances(queries, bank, query_chunk_size=2, bank_chunk_size=2)
    assert dists.shape == (4,)
    assert dists.dtype == np.float32
    assert np.allclose(dists, np.array([0.0, 3.0, 5.0, 2.0], dtype=np.float32), atol=1e-6)


def test_chunked_vs_unchunked_distance_agreement() -> None:
    rng = np.random.default_rng(7)
    bank = rng.normal(size=(73, 48)).astype(np.float32)
    queries = rng.normal(size=(37, 48)).astype(np.float32)
    # Include exact bank vectors to verify zero-distance precision without cancellation error.
    queries[0] = bank[11]
    queries[-1] = bank[-1]

    unchunked = compute_nearest_neighbor_distances(
        queries,
        bank,
        query_chunk_size=queries.shape[0],
        bank_chunk_size=bank.shape[0],
    )
    chunked = compute_nearest_neighbor_distances(
        queries,
        bank,
        query_chunk_size=5,
        bank_chunk_size=13,
    )

    assert unchunked.shape == chunked.shape == (37,)
    assert unchunked[0] == 0.0
    assert unchunked[-1] == 0.0
    assert np.allclose(chunked, unchunked, atol=1e-6, rtol=0.0)


@pytest.mark.parametrize(
    "queries,bank,kwargs,match",
    [
        (np.zeros((2, 4), dtype=np.float32), np.zeros((3, 5), dtype=np.float32), {}, "dimension mismatch"),
        (np.zeros((2, 4, 1), dtype=np.float32), np.zeros((3, 4), dtype=np.float32), {}, "2D"),
        (np.zeros((2, 4), dtype=np.float32), np.zeros((0, 4), dtype=np.float32), {}, "non-empty"),
        (np.array([[np.nan, 0.0]], dtype=np.float32), np.zeros((1, 2), dtype=np.float32), {}, "non-finite"),
        (np.zeros((2, 4), dtype=np.float32), np.zeros((3, 4), dtype=np.float32), {"query_chunk_size": 0}, "query_chunk_size"),
        (np.zeros((2, 4), dtype=np.float32), np.zeros((3, 4), dtype=np.float32), {"bank_chunk_size": 0}, "bank_chunk_size"),
    ],
)
def test_distance_computation_rejects_invalid_inputs(
    queries: np.ndarray,
    bank: np.ndarray,
    kwargs: dict[str, int],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        compute_nearest_neighbor_distances(queries, bank, **kwargs)


def test_heatmap_upsampling_spatial_alignment_and_shapes() -> None:
    # 2x2 grid with distinct quadrant values; output is non-square (H=8, W=12)
    grid = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ],
        dtype=np.float32,
    )
    heatmap = upsample_patch_scores(grid, output_size=(8, 12))
    assert heatmap.shape == (8, 12)
    assert heatmap.dtype == np.float32
    assert heatmap.flags["C_CONTIGUOUS"]

    # Corner regions preserve exact quadrant ordering (no transpose or flip)
    assert np.isclose(heatmap[0, 0], 1.0, atol=1e-6)
    assert np.isclose(heatmap[0, -1], 2.0, atol=1e-6)
    assert np.isclose(heatmap[-1, 0], 3.0, atol=1e-6)
    assert np.isclose(heatmap[-1, -1], 4.0, atol=1e-6)

    # Bilinear center with align_corners=False averages all four cells symmetrically
    center_mean = float(heatmap[3:5, 5:7].mean())
    assert np.isclose(center_mean, 2.5, atol=1e-5)

    # Horizontal monotonicity along top row, vertical monotonicity along left column
    assert np.all(np.diff(heatmap[0, :]) >= -1e-6)
    assert np.all(np.diff(heatmap[:, 0]) >= -1e-6)

    # Identity size preserves exact array
    same = upsample_patch_scores(grid, output_size=(2, 2))
    assert np.array_equal(same, grid)

    with pytest.raises(ValueError, match="2D array"):
        upsample_patch_scores(np.zeros((4,), dtype=np.float32), output_size=(8, 8))
    with pytest.raises(ValueError, match="output_size"):
        upsample_patch_scores(grid, output_size=(0, 8))


def test_scorer_from_bank_dir_and_config_compatibility(
    tmp_path: Path, make_mvtec_category: Callable[..., Path]
) -> None:
    dataset_root = make_mvtec_category(
        tmp_path / "data",
        category="bottle",
        n_train_good=4,
        n_test_good=1,
        defects={"broken_large": 1},
    )
    manifest = build_manifest(dataset_root, category="bottle", calibration_fraction=0.25, seed=42)
    fit_records = [r for r in manifest_to_records(manifest, dataset_root) if r.split == "fit"]

    torch.manual_seed(0)
    extractor = ResNet18FeatureExtractor(
        FeatureExtractorConfig(weights=None, image_size=64, pool_kernel_size=3)
    )
    bank_result = build_memory_bank(
        fit_records,
        extractor=extractor,
        batch_size=2,
        sampling_fraction=0.5,
        seed=42,
    )
    bank_dir = tmp_path / "memory_banks" / "bottle"
    save_memory_bank(bank_result, bank_dir)

    # Config reconstruction round-trips exact settings
    reconstructed = build_extractor_config_from_metadata(bank_result.metadata)
    assert reconstructed.weights == "NONE"
    assert reconstructed.image_size == 64
    assert reconstructed.pool_kernel_size == 3
    assert reconstructed.layers == ("layer2", "layer3")

    # Incompatible extractors must be rejected
    bad_size_extractor = ResNet18FeatureExtractor(
        FeatureExtractorConfig(weights=None, image_size=96, pool_kernel_size=3)
    )
    with pytest.raises(ValueError, match="image_size"):
        validate_extractor_compatibility(bad_size_extractor, bank_result.metadata)

    bad_pool_extractor = ResNet18FeatureExtractor(
        FeatureExtractorConfig(weights=None, image_size=64, pool_kernel_size=1)
    )
    with pytest.raises(ValueError, match="pool_kernel_size"):
        validate_extractor_compatibility(bad_pool_extractor, bank_result.metadata)

    bad_norm_extractor = ResNet18FeatureExtractor(
        FeatureExtractorConfig(weights=None, image_size=64, pool_kernel_size=3, mean=(0.5, 0.5, 0.5))
    )
    with pytest.raises(ValueError, match="normalization.mean"):
        validate_extractor_compatibility(bad_norm_extractor, bank_result.metadata)

    # Incompatible weights name rejected even without downloading weights
    fake_weights_meta = dict(bank_result.metadata)
    fake_weights_meta["backbone"] = dict(bank_result.metadata["backbone"], weights="IMAGENET1K_V1")
    with pytest.raises(ValueError, match="weights"):
        validate_extractor_compatibility(extractor, fake_weights_meta)

    # Score synthetic non-square image using existing load_memory_bank via from_bank_dir
    scorer = AnomalyScorer.from_bank_dir(
        bank_dir,
        extractor=extractor,
        query_chunk_size=16,
        bank_chunk_size=32,
    )
    query_img = Image.new("RGB", (50, 30), color=(210, 40, 40))  # W=50, H=30
    score_res = scorer.score_image(query_img)

    assert score_res.patch_grid == (8, 8)
    assert score_res.patch_scores.shape == (8, 8)
    assert score_res.patch_scores.dtype == np.float32
    assert score_res.original_size == (30, 50)  # (H, W)
    assert score_res.heatmap.shape == (30, 50)
    assert score_res.heatmap.dtype == np.float32
    assert np.isfinite(score_res.heatmap).all()
    assert score_res.image_score == pytest.approx(float(score_res.patch_scores.max()), abs=1e-7)
    assert score_res.image_score >= 0.0

    # Batch scoring agrees with single-image scoring
    batch_res = scorer.score_images([query_img, Image.new("RGB", (40, 40), color=(100, 100, 100))], batch_size=2)
    assert len(batch_res) == 2
    assert batch_res[0].heatmap.shape == (30, 50)
    assert batch_res[1].heatmap.shape == (40, 40)
    assert np.allclose(batch_res[0].patch_scores, score_res.patch_scores, atol=1e-6)
