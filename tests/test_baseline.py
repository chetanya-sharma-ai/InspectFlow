"""Focused synthetic tests for the mean-image baseline and calibration (M2D-1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ml.baseline import (
    BASELINE_IMAGE_SCORE_RULE,
    BASELINE_SCHEMA_VERSION,
    calibrate_baseline_threshold,
    fit_mean_template,
    load_mean_template,
    save_mean_template,
    score_image_with_template,
)
from ml.dataset import SampleRecord


def _write_rgb(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path)
    return path


def test_fit_score_calibrate_and_round_trip_mean_baseline(tmp_path: Path) -> None:
    fit_a = SampleRecord(
        sample_id="bottle/train/good/000",
        category="bottle",
        split="fit",
        label=0,
        defect_type="good",
        image_path=_write_rgb(tmp_path / "train/good/000.png", (16, 12), (100, 100, 100)),
    )
    fit_b = SampleRecord(
        sample_id="bottle/train/good/001",
        category="bottle",
        split="fit",
        label=0,
        defect_type="good",
        image_path=_write_rgb(tmp_path / "train/good/001.png", (16, 12), (200, 100, 100)),
    )
    cal_a = SampleRecord(
        sample_id="bottle/train/good/002",
        category="bottle",
        split="calibration",
        label=0,
        defect_type="good",
        image_path=_write_rgb(tmp_path / "train/good/002.png", (16, 12), (150, 100, 100)),
    )
    cal_b = SampleRecord(
        sample_id="bottle/train/good/003",
        category="bottle",
        split="calibration",
        label=0,
        defect_type="good",
        image_path=_write_rgb(tmp_path / "train/good/003.png", (16, 12), (180, 100, 100)),
    )

    tpl_res = fit_mean_template([fit_a, fit_b], image_size=8)
    assert tpl_res.template.shape == (8, 8, 3)
    assert tpl_res.template.dtype == np.float32
    assert tpl_res.metadata["baseline_schema_version"] == BASELINE_SCHEMA_VERSION
    assert tpl_res.metadata["image_score_rule"] == BASELINE_IMAGE_SCORE_RULE
    assert tpl_res.metadata["fit_split"]["normal_only"] is True
    assert tpl_res.metadata["fit_split"]["split_source"] == "fit"
    # Mean RGB: ((100+200)/2, 100, 100) / 255
    expected_rgb = np.array([150.0 / 255.0, 100.0 / 255.0, 100.0 / 255.0], dtype=np.float32)
    assert np.allclose(tpl_res.template[0, 0], expected_rgb, atol=1e-5)

    # Known non-square image with bright anomaly in top-left quadrant
    query_arr = np.full((12, 16, 3), [150, 100, 100], dtype=np.uint8)
    query_arr[:4, :4] = [255, 100, 100]  # R diff = 105/255, mean RGB diff = 35/255
    query_img = Image.fromarray(query_arr, mode="RGB")
    score_res = score_image_with_template(query_img, tpl_res.template)
    assert score_res.original_size == (12, 16)
    assert score_res.anomaly_map.shape == (12, 16)
    assert score_res.template_error_map.shape == (8, 8)
    assert score_res.image_score == pytest.approx(float(score_res.template_error_map.max()), abs=1e-7)
    # Anomaly peak must sit in top-left quadrant, far above bottom-right quadrant
    assert score_res.anomaly_map[:4, :4].mean() > score_res.anomaly_map[8:, 12:].mean() + 0.05

    # Exact save/load + SHA-256 verification
    out_dir = tmp_path / "baseline"
    tpl_path, _ = save_mean_template(tpl_res, out_dir)
    loaded = load_mean_template(out_dir)
    assert np.array_equal(loaded.template, tpl_res.template)

    # Calibration uses only calibration records and produces expected quantile
    cal_meta = calibrate_baseline_threshold(
        loaded,
        [cal_a, cal_b],
        quantile=0.5,
        quantile_method="linear",
        all_manifest_records=[fit_a, fit_b, cal_a, cal_b],
    )
    assert cal_meta["calibration"]["sample_count"] == 2
    assert cal_meta["calibration"]["normal_only"] is True
    assert cal_meta["template_sha256"] == loaded.metadata["template_sha256"]
    # cal_a diff=0, cal_b R diff=30/255 -> mean RGB diff=10/255
    assert cal_meta["threshold"] == pytest.approx(5.0 / 255.0, abs=1e-4)

    # Split isolation rejections
    with pytest.raises(ValueError, match="only 'fit'"):
        fit_mean_template([cal_a], image_size=8)
    with pytest.raises(ValueError, match="only 'calibration'"):
        calibrate_baseline_threshold(loaded, [fit_a])

    # Tampered template fails checksum check
    raw = bytearray(tpl_path.read_bytes())
    raw[-1] ^= 0xFF
    tpl_path.write_bytes(raw)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_mean_template(out_dir)
