"""Unit tests for MVTec AD manifest creation, validation, serialization, and CLI."""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path

import pytest

from ml.dataset import MVTecDataset
from ml.manifest import (
    MANIFEST_SCHEMA_VERSION,
    build_manifest,
    load_manifest,
    main as manifest_main,
    manifest_to_records,
    save_manifest,
    validate_manifest,
    validate_manifest_files,
)


def test_manifest_round_trip_and_hydration(
    tmp_path: Path, make_mvtec_category: Callable[..., Path]
) -> None:
    dataset_root = make_mvtec_category(
        tmp_path / "data",
        category="bottle",
        n_train_good=10,
        n_test_good=2,
        defects={"broken_large": 2, "contamination": 1},
    )

    manifest = build_manifest(dataset_root, category="bottle", calibration_fraction=0.2, seed=42)
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest["category"] == "bottle"
    assert manifest["summary"] == {
        "total": 15,
        "fit": 8,
        "calibration": 2,
        "test": 5,
        "test_normal": 2,
        "test_anomalous": 3,
        "test_defect_types": {"broken_large": 2, "contamination": 1, "good": 2},
    }

    # All serialized paths must be POSIX relative paths
    for entry in manifest["samples"]:
        assert "\\" not in entry["image_relpath"]
        assert not Path(entry["image_relpath"]).is_absolute()
        if entry["mask_relpath"] is not None:
            assert "\\" not in entry["mask_relpath"]
            assert not Path(entry["mask_relpath"]).is_absolute()

    manifest_path = tmp_path / "artifacts" / "bottle_manifest.json"
    save_manifest(manifest, manifest_path)
    loaded = load_manifest(manifest_path)
    assert loaded == manifest

    validate_manifest_files(loaded, dataset_root)
    records = manifest_to_records(loaded, dataset_root)
    dataset = MVTecDataset(records)
    assert len(dataset.filter_split("fit")) == 8
    assert len(dataset.filter_split("calibration")) == 2
    assert len(dataset.filter_split("test")) == 5


def test_validate_manifest_rejects_anomaly_in_fit(
    tmp_path: Path, make_mvtec_category: Callable[..., Path]
) -> None:
    dataset_root = make_mvtec_category(tmp_path, category="bottle", n_train_good=4)
    manifest = build_manifest(dataset_root, category="bottle", calibration_fraction=0.25, seed=1)

    tampered = copy.deepcopy(manifest)
    fit_entry = next(s for s in tampered["samples"] if s["split"] == "fit")
    fit_entry["label"] = 1
    fit_entry["defect_type"] = "broken_large"

    with pytest.raises(ValueError, match="must contain only normal samples"):
        validate_manifest(tampered)


def test_validate_manifest_rejects_duplicate_sample_across_splits(
    tmp_path: Path, make_mvtec_category: Callable[..., Path]
) -> None:
    dataset_root = make_mvtec_category(tmp_path, category="bottle", n_train_good=4)
    manifest = build_manifest(dataset_root, category="bottle", calibration_fraction=0.25, seed=1)

    tampered = copy.deepcopy(manifest)
    fit_entry = next(s for s in tampered["samples"] if s["split"] == "fit")
    cal_entry = next(s for s in tampered["samples"] if s["split"] == "calibration")
    cal_entry["image_relpath"] = fit_entry["image_relpath"]

    with pytest.raises(ValueError, match="Duplicate image_relpath"):
        validate_manifest(tampered)


def test_manifest_cli_writes_file(
    tmp_path: Path, make_mvtec_category: Callable[..., Path]
) -> None:
    dataset_root = make_mvtec_category(tmp_path / "mvtec_ad", category="bottle", n_train_good=5)
    output_path = tmp_path / "out" / "bottle_manifest.json"

    exit_code = manifest_main(
        [
            "--dataset-root",
            str(dataset_root),
            "--category",
            "bottle",
            "--calibration-fraction",
            "0.2",
            "--seed",
            "99",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    assert output_path.is_file()
    loaded = load_manifest(output_path)
    assert loaded["split_config"]["seed"] == 99
    assert loaded["summary"]["fit"] == 4
    assert loaded["summary"]["calibration"] == 1
