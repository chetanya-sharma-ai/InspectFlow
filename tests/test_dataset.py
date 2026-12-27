"""Unit tests for MVTec AD dataset loading and deterministic normal splitting."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from ml.dataset import MVTecDataset, build_dataset_records, split_normal_samples


def test_split_normal_samples_is_deterministic_and_disjoint() -> None:
    paths = [Path(f"img_{i:03d}.png") for i in range(10)]
    fit_a, cal_a = split_normal_samples(paths, calibration_fraction=0.2, seed=42)
    fit_b, cal_b = split_normal_samples(list(reversed(paths)), calibration_fraction=0.2, seed=42)
    fit_c, cal_c = split_normal_samples(paths, calibration_fraction=0.2, seed=7)

    assert fit_a == fit_b
    assert cal_a == cal_b
    assert set(fit_a).isdisjoint(set(cal_a))
    assert set(fit_a) | set(cal_a) == set(paths)
    assert len(fit_a) == 8
    assert len(cal_a) == 2
    assert (fit_a, cal_a) != (fit_c, cal_c)


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.2, 1.5])
def test_split_normal_samples_rejects_invalid_fraction(fraction: float) -> None:
    with pytest.raises(ValueError, match="calibration_fraction"):
        split_normal_samples([Path("000.png"), Path("001.png")], calibration_fraction=fraction)


def test_split_normal_samples_requires_two_images() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        split_normal_samples([Path("000.png")], calibration_fraction=0.2)


def test_build_dataset_records_isolates_official_test_set(
    tmp_path: Path, make_mvtec_category: Callable[..., Path]
) -> None:
    dataset_root = make_mvtec_category(
        tmp_path,
        category="bottle",
        n_train_good=10,
        n_test_good=2,
        defects={"broken_large": 2, "contamination": 1},
    )

    records = build_dataset_records(dataset_root, category="bottle", calibration_fraction=0.2, seed=42)
    dataset = MVTecDataset(records)

    fit_ds = dataset.filter_split("fit")
    cal_ds = dataset.filter_split("calibration")
    test_ds = dataset.filter_split("test")

    assert len(fit_ds) == 8
    assert len(cal_ds) == 2
    assert len(test_ds) == 5

    # fit and calibration strictly contain normal train/good samples
    for rec in fit_ds.records + cal_ds.records:
        assert rec.label == 0
        assert rec.defect_type == "good"
        assert rec.mask_path is None
        assert "train" in rec.image_path.parts

    # No overlap across splits
    fit_paths = {r.image_path for r in fit_ds.records}
    cal_paths = {r.image_path for r in cal_ds.records}
    test_paths = {r.image_path for r in test_ds.records}
    assert fit_paths.isdisjoint(cal_paths)
    assert fit_paths.isdisjoint(test_paths)
    assert cal_paths.isdisjoint(test_paths)

    # Check reading RGB images and grayscale masks
    sample_normal = fit_ds[0]
    assert sample_normal["image"].mode == "RGB"
    assert sample_normal["image"].size == (16, 16)
    assert sample_normal["mask"] is None

    anomalous = [i for i, r in enumerate(test_ds.records) if r.label == 1]
    assert len(anomalous) == 3
    sample_anom = test_ds[anomalous[0]]
    assert sample_anom["image"].mode == "RGB"
    assert sample_anom["mask"] is not None
    assert sample_anom["mask"].mode == "L"
    assert sample_anom["mask"].size == sample_anom["image"].size


def test_build_dataset_records_missing_mask_raises(
    tmp_path: Path, make_mvtec_category: Callable[..., Path]
) -> None:
    dataset_root = make_mvtec_category(
        tmp_path,
        category="bottle",
        n_train_good=4,
        n_test_good=1,
        defects={"broken_large": 1},
    )
    missing_mask = dataset_root / "bottle" / "ground_truth" / "broken_large" / "000_mask.png"
    missing_mask.unlink()

    with pytest.raises(FileNotFoundError, match="Missing ground-truth mask"):
        build_dataset_records(dataset_root, category="bottle")


def test_build_dataset_records_missing_category_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="category directory not found"):
        build_dataset_records(tmp_path, category="bottle")
