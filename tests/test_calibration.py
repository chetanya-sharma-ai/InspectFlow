"""Focused synthetic unit tests for normal-only threshold calibration (M2C)."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from ml.calibration import (
    DEFAULT_QUANTILE,
    DEFAULT_QUANTILE_METHOD,
    FLAG_COMPARISON_RULE,
    THRESHOLD_SCHEMA_VERSION,
    calibrate_threshold,
    compute_threshold,
    load_threshold_metadata,
    save_threshold_metadata,
    summarize_scores,
    validate_calibration_records,
    validate_threshold_compatibility,
)
from ml.dataset import SampleRecord
from ml.features import FeatureExtractorConfig, ResNet18FeatureExtractor
from ml.manifest import build_manifest, manifest_to_records
from ml.memory_bank import build_memory_bank, load_memory_bank, save_memory_bank
from ml.scoring import AnomalyScorer


def _make_record(tmp_path: Path, split: str, name: str, label: int = 0, defect: str = "good") -> SampleRecord:
    img_path = tmp_path / split / defect / f"{name}.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    if not img_path.exists():
        Image.new("RGB", (32, 32), color=(120, 120, 120)).save(img_path)
    mask_path = img_path if label == 1 else None
    return SampleRecord(
        sample_id=f"bottle/{split}/{defect}/{name}",
        category="bottle",
        split=split,  # type: ignore[arg-type]
        label=label,
        defect_type=defect,
        image_path=img_path,
        mask_path=mask_path,
    )


def test_compute_threshold_quantile_and_validation() -> None:
    scores = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert DEFAULT_QUANTILE == 0.99
    assert DEFAULT_QUANTILE_METHOD == "linear"

    # Hyndman & Fan Type 7 linear interpolation: idx = q * (n - 1) = 0.99 * 4 = 3.96
    assert compute_threshold(scores, quantile=0.99, method="linear") == pytest.approx(4.96, abs=1e-9)
    assert compute_threshold(scores, quantile=0.50, method="linear") == pytest.approx(3.0, abs=1e-9)
    assert compute_threshold(scores, quantile=1.0, method="linear") == pytest.approx(5.0, abs=1e-9)
    assert compute_threshold(scores, quantile=0.99, method="higher") == pytest.approx(5.0, abs=1e-9)
    assert compute_threshold(scores, quantile=0.99, method="lower") == pytest.approx(4.0, abs=1e-9)

    summary = summarize_scores(scores)
    assert summary["min"] == pytest.approx(1.0)
    assert summary["p50"] == pytest.approx(3.0)
    assert summary["max"] == pytest.approx(5.0)
    assert summary["mean"] == pytest.approx(3.0)

    with pytest.raises(ValueError, match="non-empty"):
        compute_threshold([])
    with pytest.raises(ValueError, match="quantile"):
        compute_threshold(scores, quantile=0.0)
    with pytest.raises(ValueError, match="quantile"):
        compute_threshold(scores, quantile=1.1)
    with pytest.raises(ValueError, match="Unsupported quantile method"):
        compute_threshold(scores, quantile=0.95, method="invalid")
    with pytest.raises(ValueError, match="non-finite"):
        compute_threshold([1.0, float("nan")])


def test_validate_calibration_records_enforces_split_isolation(tmp_path: Path) -> None:
    cal_a = _make_record(tmp_path, "calibration", "000")
    fit_a = _make_record(tmp_path, "fit", "001")
    test_anom = _make_record(tmp_path, "test", "002", label=1, defect="broken_large")

    assert validate_calibration_records([cal_a]) == [cal_a]

    with pytest.raises(ValueError, match="empty"):
        validate_calibration_records([])
    with pytest.raises(ValueError, match="only 'calibration'"):
        validate_calibration_records([fit_a])
    with pytest.raises(ValueError, match="only 'calibration'"):
        validate_calibration_records([test_anom])
    with pytest.raises(ValueError, match="Duplicate sample_id"):
        validate_calibration_records([cal_a, cal_a])

    # Cross-split overlap against bank fit IDs
    fake_bank_meta = {"fit_split": {"sample_ids": [cal_a.sample_id]}}
    with pytest.raises(ValueError, match="overlap with memory bank fit"):
        validate_calibration_records([cal_a], bank_metadata=fake_bank_meta)

    # Cross-split overlap against manifest records sharing the same image path
    dup_path_fit = SampleRecord(
        sample_id="bottle/train/good/999",
        category="bottle",
        split="fit",
        label=0,
        defect_type="good",
        image_path=cal_a.image_path,
        mask_path=None,
    )
    with pytest.raises(ValueError, match="overlap with fit/test image paths"):
        validate_calibration_records([cal_a], all_manifest_records=[cal_a, dup_path_fit])


def test_calibrate_save_load_and_incompatible_metadata(
    tmp_path: Path, make_mvtec_category: Callable[..., Path]
) -> None:
    dataset_root = make_mvtec_category(
        tmp_path / "data",
        category="bottle",
        n_train_good=6,
        n_test_good=1,
        defects={"broken_large": 1},
    )
    manifest = build_manifest(dataset_root, category="bottle", calibration_fraction=0.5, seed=42)
    all_records = manifest_to_records(manifest, dataset_root)
    fit_records = [r for r in all_records if r.split == "fit"]
    cal_records = [r for r in all_records if r.split == "calibration"]
    non_cal_ids = {r.sample_id for r in all_records if r.split != "calibration"}

    torch.manual_seed(0)
    extractor = ResNet18FeatureExtractor(
        FeatureExtractorConfig(weights=None, image_size=64, pool_kernel_size=3)
    )
    bank_res = build_memory_bank(fit_records, extractor=extractor, batch_size=2, sampling_fraction=0.5, seed=42)
    bank_dir = tmp_path / "memory_banks" / "bottle"
    save_memory_bank(bank_res, bank_dir)

    loaded_bank = load_memory_bank(bank_dir)
    scorer = AnomalyScorer.from_bank_dir(bank_dir, extractor=extractor, query_chunk_size=16, bank_chunk_size=32)

    meta = calibrate_threshold(
        scorer,
        cal_records,
        quantile=0.99,
        quantile_method="linear",
        batch_size=2,
        all_manifest_records=all_records,
    )

    assert meta["threshold_schema_version"] == THRESHOLD_SCHEMA_VERSION
    assert meta["category"] == "bottle"
    assert meta["quantile"] == 0.99
    assert meta["quantile_method"] == "linear"
    assert meta["comparison_rule"] == FLAG_COMPARISON_RULE
    assert meta["calibration"]["split_source"] == "calibration"
    assert meta["calibration"]["normal_only"] is True
    assert meta["calibration"]["sample_count"] == len(cal_records) == 3
    assert set(meta["calibration"]["sample_ids"]).isdisjoint(non_cal_ids)
    assert meta["memory_bank"]["bank_sha256"] == loaded_bank.metadata["bank_sha256"]

    cal_scores = [p["image_score"] for p in meta["calibration"]["per_sample_scores"]]
    expected_thr = float(np.quantile(cal_scores, 0.99, method="linear"))
    assert meta["threshold"] == pytest.approx(expected_thr, abs=1e-9)

    out_path = tmp_path / "thresholds" / "bottle" / "threshold.json"
    save_threshold_metadata(meta, out_path)
    loaded = load_threshold_metadata(out_path, bank_metadata=loaded_bank.metadata, expected_category="bottle")
    assert loaded == meta

    # Reject incompatible bank checksum
    bad_checksum = copy.deepcopy(loaded)
    bad_checksum["memory_bank"]["bank_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="memory_bank.bank_sha256"):
        validate_threshold_compatibility(bad_checksum, loaded_bank.metadata)

    # Reject incompatible scoring config (backbone image_size and aggregation)
    bad_scoring = copy.deepcopy(loaded)
    bad_scoring["scoring_config"]["backbone"]["image_size"] = 224
    bad_scoring["scoring_config"]["image_score_aggregation"] = "mean_patch_distance"
    with pytest.raises(ValueError, match="image_score_aggregation.*backbone.image_size"):
        validate_threshold_compatibility(bad_scoring, loaded_bank.metadata)

    # Reject incompatible category
    bad_cat = copy.deepcopy(loaded)
    bad_cat["category"] = "cable"
    with pytest.raises(ValueError, match="category"):
        validate_threshold_compatibility(bad_cat, loaded_bank.metadata)

    # Reject unsupported schema version on load
    bad_schema = copy.deepcopy(loaded)
    bad_schema["threshold_schema_version"] = 999
    out_path.write_text(json.dumps(bad_schema), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported threshold_schema_version"):
        load_threshold_metadata(out_path)
