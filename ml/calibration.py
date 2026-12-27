"""Normal-only anomaly threshold calibration using the held-out calibration split (M2C).

Never reads or scores official ``test/`` images. No evaluation metrics or serving logic live here.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from ml.dataset import DEFAULT_CATEGORY, SampleRecord
from ml.manifest import load_manifest, manifest_to_records
from ml.memory_bank import validate_memory_bank_metadata
from ml.scoring import AnomalyScorer

THRESHOLD_SCHEMA_VERSION = 1
THRESHOLD_FILENAME = "threshold.json"
DEFAULT_QUANTILE = 0.99
DEFAULT_QUANTILE_METHOD = "linear"
SUPPORTED_QUANTILE_METHODS: tuple[str, ...] = (
    "linear",
    "lower",
    "higher",
    "midpoint",
    "nearest",
)
FLAG_COMPARISON_RULE = "score_gt_threshold"
FLAG_COMPARISON_EXPRESSION = "image_score > threshold"
DISTANCE_METRIC = "exact_euclidean"
IMAGE_SCORE_AGGREGATION = "max_patch_distance"
HEATMAP_UPSAMPLING = "bilinear_align_corners_false"


def validate_calibration_records(
    calibration_records: Sequence[SampleRecord],
    *,
    all_manifest_records: Sequence[SampleRecord] | None = None,
    bank_metadata: dict[str, Any] | None = None,
) -> list[SampleRecord]:
    """Ensure calibration records are non-empty, normal-only, unique, and disjoint from fit/test."""
    if not calibration_records:
        raise ValueError("Cannot calibrate threshold from an empty calibration record sequence.")

    seen_ids: set[str] = set()
    seen_paths: set[Path] = set()
    validated: list[SampleRecord] = []

    for rec in calibration_records:
        if rec.split != "calibration":
            raise ValueError(
                f"Threshold calibration must use only 'calibration' records; "
                f"got split={rec.split!r} for sample {rec.sample_id!r}."
            )
        if rec.label != 0 or rec.defect_type != "good" or rec.mask_path is not None:
            raise ValueError(
                f"Threshold calibration must use only normal ('good') images without masks; "
                f"violated by sample {rec.sample_id!r}."
            )
        resolved = rec.image_path.resolve()
        if rec.sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id in calibration records: {rec.sample_id!r}.")
        if resolved in seen_paths:
            raise ValueError(f"Duplicate image path in calibration records: {resolved}.")
        seen_ids.add(rec.sample_id)
        seen_paths.add(resolved)
        validated.append(rec)

    if all_manifest_records is not None:
        non_cal_ids = {r.sample_id for r in all_manifest_records if r.split != "calibration"}
        non_cal_paths = {r.image_path.resolve() for r in all_manifest_records if r.split != "calibration"}
        id_overlap = seen_ids & non_cal_ids
        path_overlap = seen_paths & non_cal_paths
        if id_overlap:
            raise ValueError(
                f"Calibration records overlap with fit/test sample IDs: {sorted(id_overlap)[:5]}."
            )
        if path_overlap:
            raise ValueError(
                f"Calibration records overlap with fit/test image paths: {len(path_overlap)} conflict(s)."
            )

    if bank_metadata is not None:
        fit_ids = set(bank_metadata.get("fit_split", {}).get("sample_ids", []))
        fit_overlap = seen_ids & fit_ids
        if fit_overlap:
            raise ValueError(
                f"Calibration records overlap with memory bank fit sample IDs: {sorted(fit_overlap)[:5]}."
            )

    return sorted(validated, key=lambda r: r.sample_id)


def compute_threshold(
    scores: Sequence[float] | np.ndarray,
    *,
    quantile: float = DEFAULT_QUANTILE,
    method: str = DEFAULT_QUANTILE_METHOD,
) -> float:
    """Compute a scalar anomaly threshold via ``numpy.quantile(scores, quantile, method=method)``.

    With the default ``method="linear"`` (Hyndman & Fan Type 7), the quantile linearly
    interpolates between adjacent sorted calibration scores. Flag rule: an image is
    flagged anomalous strictly when ``image_score > threshold``.
    """
    if not (0.0 < quantile <= 1.0):
        raise ValueError(f"quantile must be in (0, 1]; got {quantile}.")
    if method not in SUPPORTED_QUANTILE_METHODS:
        raise ValueError(
            f"Unsupported quantile method {method!r}; expected one of {SUPPORTED_QUANTILE_METHODS}."
        )

    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError(f"scores must be a non-empty 1D sequence; got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("scores contain non-finite values.")

    return float(np.quantile(arr, quantile, method=method))


def summarize_scores(scores: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Return descriptive statistics for a non-empty 1D sequence of image scores."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError(f"scores must be a non-empty 1D sequence; got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("scores contain non-finite values.")

    return {
        "min": float(arr.min()),
        "p50": float(np.quantile(arr, 0.50, method="linear")),
        "p90": float(np.quantile(arr, 0.90, method="linear")),
        "p95": float(np.quantile(arr, 0.95, method="linear")),
        "p99": float(np.quantile(arr, 0.99, method="linear")),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
    }


def calibrate_threshold(
    scorer: AnomalyScorer,
    calibration_records: Sequence[SampleRecord],
    *,
    quantile: float = DEFAULT_QUANTILE,
    quantile_method: str = DEFAULT_QUANTILE_METHOD,
    batch_size: int = 8,
    all_manifest_records: Sequence[SampleRecord] | None = None,
    manifest_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score normal-only calibration images with ``scorer`` and return threshold metadata."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1; got {batch_size}.")

    ordered_records = validate_calibration_records(
        calibration_records,
        all_manifest_records=all_manifest_records,
        bank_metadata=scorer.metadata,
    )
    categories = {r.category for r in ordered_records}
    if len(categories) != 1:
        raise ValueError(f"Expected calibration records from one category; got {sorted(categories)}.")
    category = next(iter(categories))
    bank_category = scorer.metadata["category"]
    if category != bank_category:
        raise ValueError(
            f"Calibration category {category!r} does not match memory bank category {bank_category!r}."
        )

    # Verify all calibration files exist before scoring.
    for rec in ordered_records:
        if not rec.image_path.is_file():
            raise FileNotFoundError(f"Calibration image not found: {rec.image_path}")

    per_sample_scores: list[dict[str, Any]] = []
    score_values: list[float] = []

    for start in range(0, len(ordered_records), batch_size):
        batch_records = ordered_records[start : start + batch_size]
        batch_images: list[Image.Image] = []
        for rec in batch_records:
            with Image.open(rec.image_path) as img:
                batch_images.append(img.convert("RGB"))
        results = scorer.score_images(batch_images, batch_size=len(batch_images))
        for rec, res in zip(batch_records, results):
            score_values.append(float(res.image_score))
            per_sample_scores.append(
                {
                    "sample_id": rec.sample_id,
                    "image_score": float(res.image_score),
                }
            )

    threshold = compute_threshold(score_values, quantile=quantile, method=quantile_method)
    bank_meta = scorer.metadata

    metadata: dict[str, Any] = {
        "artifact_type": "threshold_calibration",
        "threshold_schema_version": THRESHOLD_SCHEMA_VERSION,
        "category": category,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "threshold": threshold,
        "quantile": float(quantile),
        "quantile_method": quantile_method,
        "comparison_rule": FLAG_COMPARISON_RULE,
        "comparison_expression": FLAG_COMPARISON_EXPRESSION,
        "calibration": {
            "split_source": "calibration",
            "normal_only": True,
            "sample_count": len(ordered_records),
            "sample_ids": [r.sample_id for r in ordered_records],
            "scores_summary": summarize_scores(score_values),
            "per_sample_scores": per_sample_scores,
        },
        "memory_bank": {
            "metadata_schema_version": bank_meta["metadata_schema_version"],
            "bank_sha256": bank_meta["bank_sha256"],
            "bank_shape": list(bank_meta["bank_shape"]),
            "bank_dtype": bank_meta["bank_dtype"],
            "bank_bytes": int(bank_meta["bank_bytes"]),
            "fit_sample_count": int(bank_meta["fit_split"]["num_images"]),
            "sampling": dict(bank_meta["sampling"]),
        },
        "scoring_config": {
            "backbone": dict(bank_meta["backbone"]),
            "distance_metric": DISTANCE_METRIC,
            "image_score_aggregation": IMAGE_SCORE_AGGREGATION,
            "heatmap_upsampling": HEATMAP_UPSAMPLING,
            "query_chunk_size": int(scorer.query_chunk_size),
            "bank_chunk_size": int(scorer.bank_chunk_size),
        },
        "manifest": manifest_info,
    }
    validate_threshold_metadata(metadata)
    return metadata


def validate_threshold_metadata(metadata: dict[str, Any]) -> None:
    """Validate versioned threshold calibration metadata schema and invariants."""
    required_keys = {
        "artifact_type",
        "threshold_schema_version",
        "category",
        "threshold",
        "quantile",
        "quantile_method",
        "comparison_rule",
        "calibration",
        "memory_bank",
        "scoring_config",
    }
    missing = required_keys - set(metadata.keys())
    if missing:
        raise ValueError(f"Threshold metadata is missing required keys: {sorted(missing)}.")
    if metadata["artifact_type"] != "threshold_calibration":
        raise ValueError(
            f"Unexpected artifact_type {metadata['artifact_type']!r}; expected 'threshold_calibration'."
        )
    if metadata["threshold_schema_version"] != THRESHOLD_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported threshold_schema_version {metadata['threshold_schema_version']!r}; "
            f"expected {THRESHOLD_SCHEMA_VERSION}."
        )
    if not isinstance(metadata["threshold"], (int, float)) or not math.isfinite(metadata["threshold"]):
        raise ValueError(f"Invalid threshold value: {metadata['threshold']!r}.")
    if not (0.0 < float(metadata["quantile"]) <= 1.0):
        raise ValueError(f"Invalid quantile value: {metadata['quantile']!r}.")
    if metadata["quantile_method"] not in SUPPORTED_QUANTILE_METHODS:
        raise ValueError(f"Unsupported quantile_method: {metadata['quantile_method']!r}.")
    if metadata["comparison_rule"] != FLAG_COMPARISON_RULE:
        raise ValueError(
            f"Unsupported comparison_rule {metadata['comparison_rule']!r}; "
            f"expected {FLAG_COMPARISON_RULE!r}."
        )

    cal = metadata["calibration"]
    if cal.get("split_source") != "calibration" or cal.get("normal_only") is not True:
        raise ValueError("Threshold metadata must declare normal-only 'calibration' split source.")
    sample_count = cal.get("sample_count")
    sample_ids = cal.get("sample_ids")
    if not isinstance(sample_count, int) or sample_count < 1:
        raise ValueError(f"Invalid calibration sample_count: {sample_count!r}.")
    if not isinstance(sample_ids, list) or len(sample_ids) != sample_count:
        raise ValueError("calibration.sample_ids length must match calibration.sample_count.")
    if len(set(sample_ids)) != sample_count:
        raise ValueError("calibration.sample_ids must contain unique IDs.")

    bank_ref = metadata["memory_bank"]
    if not bank_ref.get("bank_sha256"):
        raise ValueError("Threshold metadata memory_bank.bank_sha256 must be non-empty.")

    scoring_cfg = metadata["scoring_config"]
    if "backbone" not in scoring_cfg:
        raise ValueError("Threshold metadata scoring_config is missing 'backbone'.")


def validate_threshold_compatibility(
    threshold_metadata: dict[str, Any],
    bank_metadata: dict[str, Any],
    *,
    expected_category: str | None = None,
) -> None:
    """Reject a threshold artifact incompatible with the given memory bank or scoring config."""
    validate_threshold_metadata(threshold_metadata)
    validate_memory_bank_metadata(bank_metadata)

    mismatches: list[str] = []

    if threshold_metadata["category"] != bank_metadata["category"]:
        mismatches.append(
            f"category: threshold={threshold_metadata['category']!r} vs bank={bank_metadata['category']!r}"
        )
    if expected_category is not None and threshold_metadata["category"] != expected_category:
        mismatches.append(
            f"expected_category: threshold={threshold_metadata['category']!r} vs expected={expected_category!r}"
        )

    t_bank = threshold_metadata["memory_bank"]
    for key in ("bank_sha256", "bank_shape", "bank_dtype", "bank_bytes"):
        if t_bank.get(key) != bank_metadata.get(key):
            mismatches.append(f"memory_bank.{key}: threshold={t_bank.get(key)!r} vs bank={bank_metadata.get(key)!r}")

    t_scoring = threshold_metadata["scoring_config"]
    if t_scoring.get("distance_metric") != DISTANCE_METRIC:
        mismatches.append(
            f"distance_metric: threshold={t_scoring.get('distance_metric')!r} vs expected={DISTANCE_METRIC!r}"
        )
    if t_scoring.get("image_score_aggregation") != IMAGE_SCORE_AGGREGATION:
        mismatches.append(
            f"image_score_aggregation: threshold={t_scoring.get('image_score_aggregation')!r} "
            f"vs expected={IMAGE_SCORE_AGGREGATION!r}"
        )
    if t_scoring.get("heatmap_upsampling") != HEATMAP_UPSAMPLING:
        mismatches.append(
            f"heatmap_upsampling: threshold={t_scoring.get('heatmap_upsampling')!r} "
            f"vs expected={HEATMAP_UPSAMPLING!r}"
        )

    t_bb = t_scoring.get("backbone", {})
    b_bb = bank_metadata.get("backbone", {})
    for key in (
        "name",
        "weights",
        "layers",
        "image_size",
        "resize_mode",
        "pool_kernel_size",
        "align_mode",
        "align_target",
        "embedding_dim",
    ):
        if t_bb.get(key) != b_bb.get(key):
            mismatches.append(f"backbone.{key}: threshold={t_bb.get(key)!r} vs bank={b_bb.get(key)!r}")

    t_norm = t_bb.get("normalization", {})
    b_norm = b_bb.get("normalization", {})
    for field in ("mean", "std"):
        t_vals = t_norm.get(field, [])
        b_vals = b_norm.get(field, [])
        if len(t_vals) != len(b_vals) or not all(
            math.isclose(float(t), float(b), rel_tol=0.0, abs_tol=1e-6)
            for t, b in zip(t_vals, b_vals)
        ):
            mismatches.append(f"backbone.normalization.{field}: threshold={t_vals!r} vs bank={b_vals!r}")

    if mismatches:
        raise ValueError(
            "Incompatible threshold metadata and memory bank / scoring configuration: "
            + "; ".join(mismatches)
        )


def save_threshold_metadata(metadata: dict[str, Any], output_path: str | Path) -> Path:
    """Validate and write threshold calibration metadata as UTF-8 JSON."""
    validate_threshold_metadata(metadata)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return out


def load_threshold_metadata(
    threshold_path: str | Path,
    *,
    bank_metadata: dict[str, Any] | None = None,
    expected_category: str | None = None,
) -> dict[str, Any]:
    """Load, validate, and optionally verify compatibility of threshold metadata JSON."""
    path = Path(threshold_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in threshold metadata file: {path}")
    validate_threshold_metadata(data)
    if bank_metadata is not None:
        validate_threshold_compatibility(data, bank_metadata, expected_category=expected_category)
    elif expected_category is not None and data["category"] != expected_category:
        raise ValueError(
            f"Threshold category {data['category']!r} does not match expected {expected_category!r}."
        )
    return data


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate a normal-only anomaly threshold using the manifest calibration split."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(f"artifacts/manifests/{DEFAULT_CATEGORY}_manifest.json"),
        help="Path to the validated dataset manifest JSON.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/mvtec_ad"),
        help="Root directory referenced by manifest relative paths.",
    )
    parser.add_argument(
        "--bank-dir",
        type=Path,
        default=Path(f"artifacts/memory_banks/{DEFAULT_CATEGORY}"),
        help="Directory containing memory_bank.npy and metadata.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Output threshold JSON path (default: artifacts/thresholds/<category>/{THRESHOLD_FILENAME}).",
    )
    parser.add_argument(
        "--quantile",
        type=float,
        default=DEFAULT_QUANTILE,
        help=f"Calibration score quantile in (0, 1] (default: {DEFAULT_QUANTILE}).",
    )
    parser.add_argument(
        "--quantile-method",
        type=str,
        default=DEFAULT_QUANTILE_METHOD,
        choices=SUPPORTED_QUANTILE_METHODS,
        help=f"NumPy quantile interpolation method (default: {DEFAULT_QUANTILE_METHOD}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for calibration scoring (default: 8).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device (default: cpu).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest = load_manifest(args.manifest)
    category = manifest["category"]
    all_records = manifest_to_records(manifest, args.dataset_root)
    calibration_records = [r for r in all_records if r.split == "calibration"]

    scorer = AnomalyScorer.from_bank_dir(args.bank_dir, device=args.device)
    manifest_info = {
        "schema_version": manifest["schema_version"],
        "dataset_name": manifest["dataset_name"],
        "category": category,
        "split_config": manifest["split_config"],
        "summary": manifest["summary"],
        "manifest_file": args.manifest.name,
    }

    metadata = calibrate_threshold(
        scorer,
        calibration_records,
        quantile=args.quantile,
        quantile_method=args.quantile_method,
        batch_size=args.batch_size,
        all_manifest_records=all_records,
        manifest_info=manifest_info,
    )

    output_path = args.output or Path(f"artifacts/thresholds/{category}/{THRESHOLD_FILENAME}")
    saved_path = save_threshold_metadata(metadata, output_path)
    summary = metadata["calibration"]["scores_summary"]
    print(
        f"Saved threshold calibration to {saved_path} "
        f"(category={category}, samples={metadata['calibration']['sample_count']}, "
        f"quantile={metadata['quantile']} [{metadata['quantile_method']}], "
        f"threshold={metadata['threshold']:.6f}, "
        f"min={summary['min']:.6f}, median={summary['p50']:.6f}, max={summary['max']:.6f}, "
        f"rule='{metadata['comparison_expression']}')"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
