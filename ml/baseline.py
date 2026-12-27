"""Mean-image template baseline and normal-only calibration (M2D-1).

Provides a simple non-deep-learning reference baseline built strictly from normal
``fit`` images and calibrated strictly on normal ``calibration`` images.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from ml.calibration import (
    DEFAULT_QUANTILE,
    DEFAULT_QUANTILE_METHOD,
    FLAG_COMPARISON_EXPRESSION,
    FLAG_COMPARISON_RULE,
    compute_threshold,
    summarize_scores,
    validate_calibration_records,
)
from ml.dataset import SampleRecord
from ml.memory_bank import validate_fit_records
from ml.scoring import upsample_patch_scores

BASELINE_SCHEMA_VERSION = 1
TEMPLATE_FILENAME = "mean_template.npy"
BASELINE_METADATA_FILENAME = "metadata.json"
DEFAULT_BASELINE_IMAGE_SIZE = 224
PIXEL_MAP_RULE = "mean_channel_abs_diff_0_1"
BASELINE_IMAGE_SCORE_RULE = "max_pixel_mean_channel_abs_diff"


@dataclass(frozen=True)
class MeanTemplateResult:
    """In-memory mean-image template array and its versioned metadata."""

    template: np.ndarray  # (H, W, 3), float32 in [0.0, 1.0]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class BaselineScoreResult:
    """Absolute-difference baseline scoring output for a single image."""

    image_score: float
    anomaly_map: np.ndarray  # (H_orig, W_orig), float32
    template_error_map: np.ndarray  # (image_size, image_size), float32
    original_size: tuple[int, int]  # (H_orig, W_orig)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_resized_rgb_unit(image: Image.Image, image_size: int) -> np.ndarray:
    rgb = image.convert("RGB")
    if rgb.size != (image_size, image_size):
        rgb = rgb.resize((image_size, image_size), resample=Image.Resampling.BILINEAR)
    return np.asarray(rgb, dtype=np.float32) / 255.0


def fit_mean_template(
    fit_records: Sequence[SampleRecord],
    *,
    image_size: int = DEFAULT_BASELINE_IMAGE_SIZE,
    category: str | None = None,
) -> MeanTemplateResult:
    """Build a per-pixel mean RGB template in ``[0, 1]`` using only normal ``fit`` images."""
    if image_size < 1:
        raise ValueError(f"image_size must be >= 1; got {image_size}.")

    ordered_records = validate_fit_records(fit_records)
    categories = {r.category for r in ordered_records}
    if len(categories) != 1:
        raise ValueError(f"Expected fit records from a single category; got {sorted(categories)}.")
    resolved_category = category or next(iter(categories))

    accumulator = np.zeros((image_size, image_size, 3), dtype=np.float64)
    for rec in ordered_records:
        if not rec.image_path.is_file():
            raise FileNotFoundError(f"Fit image not found: {rec.image_path}")
        with Image.open(rec.image_path) as img:
            accumulator += _load_resized_rgb_unit(img, image_size)

    template = np.ascontiguousarray(accumulator / float(len(ordered_records)), dtype=np.float32)
    metadata: dict[str, Any] = {
        "artifact_type": "mean_image_baseline",
        "baseline_schema_version": BASELINE_SCHEMA_VERSION,
        "category": resolved_category,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "template_file": TEMPLATE_FILENAME,
        "template_dtype": "float32",
        "template_shape": [int(image_size), int(image_size), 3],
        "template_bytes": int(template.nbytes),
        "template_sha256": None,
        "image_size": int(image_size),
        "resize_mode": "bilinear_no_crop",
        "pixel_map_rule": PIXEL_MAP_RULE,
        "image_score_rule": BASELINE_IMAGE_SCORE_RULE,
        "fit_split": {
            "split_source": "fit",
            "normal_only": True,
            "num_images": len(ordered_records),
            "sample_ids": [r.sample_id for r in ordered_records],
        },
    }
    return MeanTemplateResult(template=template, metadata=metadata)


def score_image_with_template(
    image: Image.Image,
    template: np.ndarray,
) -> BaselineScoreResult:
    """Score an image by mean-channel absolute pixel difference from the mean template.

    Aggregation rule:
    - Resize RGB image (bilinear, no crop) to template ``(H, W)`` in ``[0.0, 1.0]``.
    - Compute per-pixel error map ``mean_c(|image - template|)`` over the 3 RGB channels.
    - Image-level anomaly score is ``max`` over all pixels of this template error map.
    - Upsample the error map back to original ``(H_orig, W_orig)`` via bilinear
      interpolation with ``align_corners=False`` for aligned pixel evaluation.
    """
    if template.ndim != 3 or template.shape[2] != 3 or template.shape[0] < 1 or template.shape[1] < 1:
        raise ValueError(f"template must have shape (H, W, 3); got {template.shape}.")
    if template.shape[0] != template.shape[1]:
        raise ValueError(f"template must be square in M2D-1; got shape {template.shape}.")
    if not np.isfinite(template).all():
        raise ValueError("template contains non-finite values.")

    image_size = int(template.shape[0])
    original_size = (image.height, image.width)
    arr = _load_resized_rgb_unit(image, image_size)
    tpl = np.asarray(template, dtype=np.float32)

    error_map = np.ascontiguousarray(np.abs(arr - tpl).mean(axis=2), dtype=np.float32)
    image_score = float(error_map.max())
    anomaly_map = upsample_patch_scores(error_map, output_size=original_size)
    return BaselineScoreResult(
        image_score=image_score,
        anomaly_map=anomaly_map,
        template_error_map=error_map,
        original_size=original_size,
    )


def calibrate_baseline_threshold(
    template_result: MeanTemplateResult,
    calibration_records: Sequence[SampleRecord],
    *,
    quantile: float = DEFAULT_QUANTILE,
    quantile_method: str = DEFAULT_QUANTILE_METHOD,
    all_manifest_records: Sequence[SampleRecord] | None = None,
) -> dict[str, Any]:
    """Calibrate the mean-image baseline threshold strictly on normal ``calibration`` images."""
    ordered_records = validate_calibration_records(
        calibration_records,
        all_manifest_records=all_manifest_records,
        bank_metadata=template_result.metadata,
    )
    categories = {r.category for r in ordered_records}
    if len(categories) != 1:
        raise ValueError(f"Expected calibration records from one category; got {sorted(categories)}.")
    category = next(iter(categories))
    if category != template_result.metadata["category"]:
        raise ValueError(
            f"Calibration category {category!r} does not match baseline category "
            f"{template_result.metadata['category']!r}."
        )

    per_sample_scores: list[dict[str, Any]] = []
    score_values: list[float] = []
    for rec in ordered_records:
        if not rec.image_path.is_file():
            raise FileNotFoundError(f"Calibration image not found: {rec.image_path}")
        with Image.open(rec.image_path) as img:
            res = score_image_with_template(img, template_result.template)
        score_values.append(float(res.image_score))
        per_sample_scores.append(
            {
                "sample_id": rec.sample_id,
                "image_score": float(res.image_score),
            }
        )

    threshold = compute_threshold(score_values, quantile=quantile, method=quantile_method)
    return {
        "artifact_type": "baseline_threshold_calibration",
        "baseline_schema_version": BASELINE_SCHEMA_VERSION,
        "category": category,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "threshold": threshold,
        "quantile": float(quantile),
        "quantile_method": quantile_method,
        "comparison_rule": FLAG_COMPARISON_RULE,
        "comparison_expression": FLAG_COMPARISON_EXPRESSION,
        "image_score_rule": BASELINE_IMAGE_SCORE_RULE,
        "pixel_map_rule": PIXEL_MAP_RULE,
        "image_size": int(template_result.metadata["image_size"]),
        "template_sha256": template_result.metadata["template_sha256"],
        "calibration": {
            "split_source": "calibration",
            "normal_only": True,
            "sample_count": len(ordered_records),
            "sample_ids": [r.sample_id for r in ordered_records],
            "scores_summary": summarize_scores(score_values),
            "per_sample_scores": per_sample_scores,
        },
    }


def save_mean_template(result: MeanTemplateResult, output_dir: str | Path) -> tuple[Path, Path]:
    """Save the mean-image template array and versioned metadata JSON."""
    template = np.ascontiguousarray(result.template, dtype=np.float32)
    if template.ndim != 3 or template.shape[2] != 3:
        raise ValueError(f"Expected template shape (H, W, 3); got {template.shape}.")
    if not np.isfinite(template).all():
        raise ValueError("Mean template contains non-finite values.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tpl_path = out_dir / TEMPLATE_FILENAME
    meta_path = out_dir / BASELINE_METADATA_FILENAME

    with tpl_path.open("wb") as f:
        np.save(f, template, allow_pickle=False)

    metadata = dict(result.metadata)
    metadata["template_file"] = TEMPLATE_FILENAME
    metadata["template_dtype"] = "float32"
    metadata["template_shape"] = [int(d) for d in template.shape]
    metadata["template_bytes"] = int(template.nbytes)
    metadata["template_sha256"] = _sha256_file(tpl_path)
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return tpl_path, meta_path


def load_mean_template(template_dir: str | Path) -> MeanTemplateResult:
    """Load and SHA-256 verify a saved mean-image baseline template."""
    directory = Path(template_dir)
    meta_path = directory / BASELINE_METADATA_FILENAME
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError(f"Expected JSON object in baseline metadata: {meta_path}")
    if metadata.get("baseline_schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported baseline_schema_version {metadata.get('baseline_schema_version')!r}; "
            f"expected {BASELINE_SCHEMA_VERSION}."
        )
    if metadata.get("fit_split", {}).get("split_source") != "fit" or metadata.get("fit_split", {}).get("normal_only") is not True:
        raise ValueError("Baseline metadata must declare normal-only 'fit' split source.")

    tpl_path = directory / metadata["template_file"]
    if not tpl_path.is_file():
        raise FileNotFoundError(f"Baseline template file not found: {tpl_path}")
    actual_sha = _sha256_file(tpl_path)
    if actual_sha != metadata["template_sha256"]:
        raise ValueError(
            f"Baseline template checksum mismatch: expected {metadata['template_sha256']}, "
            f"got {actual_sha}."
        )
    template = np.load(tpl_path, allow_pickle=False)
    if template.dtype != np.float32 or list(template.shape) != metadata["template_shape"]:
        raise ValueError("Loaded baseline template dtype or shape does not match metadata.")
    return MeanTemplateResult(template=template, metadata=metadata)
