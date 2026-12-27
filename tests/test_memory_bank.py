"""Focused unit tests for normal-only patch memory bank construction and persistence (M2A)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch

from ml.dataset import SampleRecord
from ml.features import FeatureExtractorConfig, ResNet18FeatureExtractor
from ml.manifest import build_manifest, manifest_to_records, save_manifest
from ml.memory_bank import (
    MEMORY_BANK_FILENAME,
    MEMORY_BANK_SCHEMA_VERSION,
    METADATA_FILENAME,
    build_memory_bank,
    load_memory_bank,
    main as memory_bank_main,
    save_memory_bank,
    subsample_memory_bank,
    validate_fit_records,
)


def _make_fit_record(tmp_path: Path, name: str = "000") -> SampleRecord:
    img_path = tmp_path / "train" / "good" / f"{name}.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    if not img_path.exists():
        from PIL import Image

        Image.new("RGB", (32, 32), color=(120, 120, 120)).save(img_path)
    return SampleRecord(
        sample_id=f"bottle/train/good/{name}",
        category="bottle",
        split="fit",
        label=0,
        defect_type="good",
        image_path=img_path,
        mask_path=None,
    )


def test_validate_fit_records_enforces_normal_only_fit(tmp_path: Path) -> None:
    good = _make_fit_record(tmp_path, "000")
    assert validate_fit_records([good]) == [good]

    with pytest.raises(ValueError, match="empty"):
        validate_fit_records([])

    cal = SampleRecord(
        sample_id="bottle/train/good/001",
        category="bottle",
        split="calibration",
        label=0,
        defect_type="good",
        image_path=good.image_path,
        mask_path=None,
    )
    with pytest.raises(ValueError, match="only 'fit'"):
        validate_fit_records([cal])

    anom_test = SampleRecord(
        sample_id="bottle/test/broken_large/000",
        category="bottle",
        split="test",
        label=1,
        defect_type="broken_large",
        image_path=good.image_path,
        mask_path=good.image_path,
    )
    with pytest.raises(ValueError, match="only 'fit'"):
        validate_fit_records([anom_test])

    with pytest.raises(ValueError, match="Duplicate sample_id"):
        validate_fit_records([good, good])


def test_subsample_memory_bank_is_deterministic_and_bounded() -> None:
    rng = np.random.default_rng(123)
    emb = rng.normal(size=(100, 16)).astype(np.float32)

    sub_a, idx_a = subsample_memory_bank(emb, sampling_fraction=0.2, seed=42)
    sub_b, idx_b = subsample_memory_bank(emb, sampling_fraction=0.2, seed=42)
    sub_c, idx_c = subsample_memory_bank(emb, sampling_fraction=0.2, seed=7)

    assert np.array_equal(idx_a, idx_b)
    assert np.array_equal(sub_a, sub_b)
    assert not np.array_equal(idx_a, idx_c)
    assert sub_a.shape == (20, 16)
    assert sub_a.dtype == np.float32
    assert sub_a.flags["C_CONTIGUOUS"]
    assert np.all(np.diff(idx_a) > 0)

    sub_cap, idx_cap = subsample_memory_bank(emb, sampling_fraction=0.5, max_samples=12, seed=42)
    assert sub_cap.shape == (12, 16)
    assert len(idx_cap) == 12

    with pytest.raises(ValueError, match="sampling_fraction"):
        subsample_memory_bank(emb, sampling_fraction=0.0)
    with pytest.raises(ValueError, match="max_samples"):
        subsample_memory_bank(emb, sampling_fraction=0.5, max_samples=0)


def test_build_save_and_load_memory_bank_round_trip(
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
    records = manifest_to_records(manifest, dataset_root)
    fit_records = [r for r in records if r.split == "fit"]
    non_fit_ids = {r.sample_id for r in records if r.split != "fit"}

    torch.manual_seed(0)
    extractor = ResNet18FeatureExtractor(
        FeatureExtractorConfig(weights=None, image_size=64, pool_kernel_size=3)
    )
    result = build_memory_bank(
        fit_records,
        extractor=extractor,
        batch_size=2,
        sampling_fraction=0.25,
        seed=99,
        category="bottle",
    )

    assert len(fit_records) == 3
    total_patches = 3 * 64  # 3 images * (8x8) grid at image_size=64
    expected_kept = round(total_patches * 0.25)
    assert result.embeddings.shape == (expected_kept, 384)
    assert result.embeddings.dtype == np.float32
    assert result.metadata["metadata_schema_version"] == MEMORY_BANK_SCHEMA_VERSION
    assert result.metadata["fit_split"]["normal_only"] is True
    assert result.metadata["fit_split"]["split_source"] == "fit"
    assert result.metadata["fit_split"]["patch_grid"] == [8, 8]
    assert result.metadata["sampling"]["num_total_patches"] == total_patches
    assert result.metadata["sampling"]["num_sampled_patches"] == expected_kept
    assert set(result.metadata["fit_split"]["sample_ids"]).isdisjoint(non_fit_ids)

    out_dir = tmp_path / "bank"
    bank_path, meta_path = save_memory_bank(result, out_dir)
    assert bank_path == out_dir / MEMORY_BANK_FILENAME
    assert meta_path == out_dir / METADATA_FILENAME

    loaded = load_memory_bank(out_dir)
    assert np.array_equal(loaded.embeddings, result.embeddings)
    assert loaded.metadata["bank_shape"] == [expected_kept, 384]
    assert loaded.metadata["bank_bytes"] == expected_kept * 384 * 4
    assert len(loaded.metadata["bank_sha256"]) == 64

    # Tampered schema version must fail validation
    bad_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bad_meta["metadata_schema_version"] = 999
    meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported memory bank metadata_schema_version"):
        load_memory_bank(out_dir)

    # Restore valid metadata and tamper with array bytes -> checksum mismatch
    save_memory_bank(result, out_dir)
    raw = bytearray(bank_path.read_bytes())
    raw[-1] ^= 0xFF
    bank_path.write_bytes(raw)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_memory_bank(out_dir)


def test_memory_bank_cli_uses_only_fit_split(
    tmp_path: Path, make_mvtec_category: Callable[..., Path]
) -> None:
    dataset_root = make_mvtec_category(
        tmp_path / "mvtec_ad",
        category="bottle",
        n_train_good=4,
        n_test_good=1,
        defects={"broken_large": 1},
    )
    manifest = build_manifest(dataset_root, category="bottle", calibration_fraction=0.25, seed=42)
    manifest_path = tmp_path / "manifests" / "bottle_manifest.json"
    save_manifest(manifest, manifest_path)
    out_dir = tmp_path / "memory_banks" / "bottle"

    exit_code = memory_bank_main(
        [
            "--manifest",
            str(manifest_path),
            "--dataset-root",
            str(dataset_root),
            "--output-dir",
            str(out_dir),
            "--weights",
            "NONE",
            "--image-size",
            "64",
            "--batch-size",
            "2",
            "--sampling-fraction",
            "0.25",
            "--seed",
            "42",
        ]
    )

    assert exit_code == 0
    loaded = load_memory_bank(out_dir)
    assert loaded.metadata["backbone"]["weights"] == "NONE"
    assert loaded.metadata["backbone"]["frozen"] is True
    assert loaded.metadata["fit_split"]["num_images"] == 3
    assert loaded.metadata["fit_split"]["split_source"] == "fit"
    assert loaded.metadata["manifest"]["summary"] == manifest["summary"]
    non_fit_ids = {s["sample_id"] for s in manifest["samples"] if s["split"] != "fit"}
    assert set(loaded.metadata["fit_split"]["sample_ids"]).isdisjoint(non_fit_ids)
