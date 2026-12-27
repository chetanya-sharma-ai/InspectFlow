"""Evaluation metrics and artifact persistence for anomaly detectors (M2D-1).

Provides exact tie-safe implementations of image-level AUROC, average precision,
precision/recall/F1, false-positive rate, and aligned pixel-level AUROC.
Missing-class cases return ``None`` instead of fabricating scores.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ml.calibration import FLAG_COMPARISON_RULE
from ml.dataset import SampleRecord

EVALUATION_SCHEMA_VERSION = 1
EVALUATION_SUMMARY_FILENAME = "evaluation.json"
EVALUATION_PREDICTIONS_FILENAME = "predictions.json"


def _validate_binary_inputs(
    y_true: Sequence[int] | np.ndarray,
    values: Sequence[float | int] | np.ndarray,
    *,
    value_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(y_true)
    arr = np.asarray(values, dtype=np.float64)
    if labels.ndim != 1 or arr.ndim != 1:
        raise ValueError(f"y_true and {value_name} must be 1D sequences.")
    if labels.size < 1:
        raise ValueError("Evaluation inputs must be non-empty.")
    if labels.shape[0] != arr.shape[0]:
        raise ValueError(
            f"Length mismatch: y_true has {labels.shape[0]}, {value_name} has {arr.shape[0]}."
        )
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("y_true must contain only binary values {0, 1}.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{value_name} contains non-finite values.")
    return labels.astype(np.int8, copy=False), arr


def compute_roc_auc(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
) -> float | None:
    """Compute exact tie-safe ROC AUROC (identical to trapezoidal ROC integration).

    Returns ``None`` when fewer than two classes (0 and 1) are present.
    """
    labels, scores = _validate_binary_inputs(y_true, y_score, value_name="y_score")
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None

    desc_order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[desc_order]
    sorted_labels = labels[desc_order]

    # Identify end index of each distinct score group to handle ties exactly.
    distinct_idx = np.flatnonzero(np.diff(sorted_scores))
    threshold_idxs = np.concatenate((distinct_idx, np.array([sorted_labels.size - 1])))

    tps = np.cumsum(sorted_labels, dtype=np.float64)[threshold_idxs]
    fps = (threshold_idxs + 1).astype(np.float64) - tps

    tpr = np.concatenate(([0.0], tps / float(n_pos)))
    fpr = np.concatenate(([0.0], fps / float(n_neg)))
    auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))
    return max(0.0, min(1.0, auc))


def compute_average_precision(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
) -> float | None:
    """Compute exact tie-safe average precision (step-wise PR integral).

    Returns ``None`` when fewer than two classes (0 and 1) are present.
    """
    labels, scores = _validate_binary_inputs(y_true, y_score, value_name="y_score")
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None

    desc_order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[desc_order]
    sorted_labels = labels[desc_order]

    distinct_idx = np.flatnonzero(np.diff(sorted_scores))
    threshold_idxs = np.concatenate((distinct_idx, np.array([sorted_labels.size - 1])))

    tps = np.cumsum(sorted_labels, dtype=np.float64)[threshold_idxs]
    counts = (threshold_idxs + 1).astype(np.float64)

    precisions = tps / counts
    recalls = tps / float(n_pos)
    prev_recalls = np.concatenate(([0.0], recalls[:-1]))
    ap = float(np.sum((recalls - prev_recalls) * precisions))
    return max(0.0, min(1.0, ap))


def compute_binary_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
) -> dict[str, int | float | None]:
    """Compute confusion counts, precision, recall, F1, and false-positive rate.

    Undefined denominators return ``None`` rather than raising or returning 0.0.
    """
    labels, preds_raw = _validate_binary_inputs(y_true, y_pred, value_name="y_pred")
    if not np.isin(preds_raw, [0.0, 1.0]).all():
        raise ValueError("y_pred must contain only binary values {0, 1}.")
    preds = preds_raw.astype(np.int8, copy=False)

    tp = int(np.sum((labels == 1) & (preds == 1)))
    fp = int(np.sum((labels == 0) & (preds == 1)))
    tn = int(np.sum((labels == 0) & (preds == 0)))
    fn = int(np.sum((labels == 1) & (preds == 0)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    f1_denom = 2 * tp + fp + fn
    f1 = float(2 * tp / f1_denom) if f1_denom > 0 else None
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
    }


def compute_pixel_auroc(
    masks: Sequence[np.ndarray],
    anomaly_maps: Sequence[np.ndarray],
) -> float | None:
    """Compute exact tie-safe pixel-level AUROC across aligned 2D masks and anomaly maps.

    Non-zero mask pixels are treated as anomalous (``1``), zero pixels as normal (``0``).
    Uses exact streaming Mann-Whitney U (storing only the minority class sorted in
    ``float32`` and streaming the majority class per image) so full-resolution evaluation
    stays memory-bounded while remaining mathematically identical to trapezoidal ROC AUC.
    Returns ``None`` if all pixels share a single class.
    """
    if not masks or not anomaly_maps:
        raise ValueError("masks and anomaly_maps must be non-empty sequences.")
    if len(masks) != len(anomaly_maps):
        raise ValueError(
            f"Length mismatch: got {len(masks)} masks and {len(anomaly_maps)} anomaly_maps."
        )

    n_pos = 0
    n_neg = 0
    for idx, (mask, amap) in enumerate(zip(masks, anomaly_maps)):
        if mask.ndim != 2 or amap.ndim != 2:
            raise ValueError(
                f"Entry {idx} mask and anomaly_map must both be 2D; "
                f"got {mask.shape} and {amap.shape}."
            )
        if mask.shape != amap.shape:
            raise ValueError(
                f"Spatial alignment mismatch at entry {idx}: "
                f"mask shape {mask.shape} != anomaly_map shape {amap.shape}."
            )
        if not np.isfinite(amap).all():
            raise ValueError(f"anomaly_map at entry {idx} contains non-finite values.")
        if np.any(mask < 0):
            raise ValueError(f"mask at entry {idx} contains negative values.")

        pos_count = int(np.count_nonzero(mask > 0))
        n_pos += pos_count
        n_neg += int(mask.size) - pos_count

    if n_pos == 0 or n_neg == 0:
        return None

    # Store the smaller class sorted in memory; stream the larger class image by image.
    store_positive = n_pos <= n_neg
    minority_chunks: list[np.ndarray] = []
    for mask, amap in zip(masks, anomaly_maps):
        scores_flat = np.asarray(amap, dtype=np.float32).ravel()
        pos_mask = (mask > 0).ravel()
        selected = scores_flat[pos_mask] if store_positive else scores_flat[~pos_mask]
        if selected.size:
            minority_chunks.append(selected)

    minority_sorted = np.concatenate(minority_chunks)
    minority_sorted.sort()
    del minority_chunks
    n_min = int(minority_sorted.size)

    # Accumulate 2 * U in Python int (arbitrary precision, zero float cancellation).
    twice_u = 0
    for mask, amap in zip(masks, anomaly_maps):
        scores_flat = np.asarray(amap, dtype=np.float32).ravel()
        pos_mask = (mask > 0).ravel()
        streamed = scores_flat[~pos_mask] if store_positive else scores_flat[pos_mask]
        if streamed.size == 0:
            continue
        left = np.searchsorted(minority_sorted, streamed, side="left")
        right = np.searchsorted(minority_sorted, streamed, side="right")
        if store_positive:
            # P(pos > neg) + 0.5 * P(pos == neg)
            twice_u += 2 * int(np.sum(n_min - right, dtype=np.int64))
            twice_u += int(np.sum(right - left, dtype=np.int64))
        else:
            # P(pos > neg) + 0.5 * P(pos == neg) where minority=neg, streamed=pos
            twice_u += 2 * int(np.sum(left, dtype=np.int64))
            twice_u += int(np.sum(right - left, dtype=np.int64))

    auc = float(twice_u) / float(2 * n_pos * n_neg)
    return max(0.0, min(1.0, auc))


def evaluate_predictions(
    records: Sequence[SampleRecord],
    image_scores: Sequence[float],
    threshold: float,
    *,
    anomaly_maps: Sequence[np.ndarray] | None = None,
    masks: Sequence[np.ndarray] | None = None,
    comparison_rule: str = FLAG_COMPARISON_RULE,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute image-level (and optional pixel-level) evaluation report and predictions."""
    if not records:
        raise ValueError("records must be non-empty.")
    if len(records) != len(image_scores):
        raise ValueError(
            f"Length mismatch: got {len(records)} records and {len(image_scores)} image_scores."
        )
    if not math.isfinite(threshold):
        raise ValueError(f"threshold must be finite; got {threshold!r}.")
    if comparison_rule != FLAG_COMPARISON_RULE:
        raise ValueError(
            f"Unsupported comparison_rule {comparison_rule!r}; expected {FLAG_COMPARISON_RULE!r}."
        )
    if (anomaly_maps is None) != (masks is None):
        raise ValueError("Provide both anomaly_maps and masks, or neither.")

    seen_ids: set[str] = set()
    for rec in records:
        if rec.sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id in evaluation records: {rec.sample_id!r}.")
        seen_ids.add(rec.sample_id)

    y_true = [int(r.label) for r in records]
    scores = [float(s) for s in image_scores]
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("image_scores contains non-finite values.")
    y_pred = [1 if s > threshold else 0 for s in scores]

    auroc = compute_roc_auc(y_true, scores)
    ap = compute_average_precision(y_true, scores)
    clf = compute_binary_classification_metrics(y_true, y_pred)
    pixel_auroc: float | None = None
    if anomaly_maps is not None and masks is not None:
        pixel_auroc = compute_pixel_auroc(masks, anomaly_maps)

    per_sample_predictions = [
        {
            "sample_id": rec.sample_id,
            "split": rec.split,
            "label": int(rec.label),
            "defect_type": rec.defect_type,
            "image_score": score,
            "predicted_label": pred,
            "is_correct": bool(pred == rec.label),
        }
        for rec, score, pred in zip(records, scores, y_pred)
    ]

    return {
        "artifact_type": "evaluation_report",
        "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": dict(config) if config is not None else {},
        "threshold": float(threshold),
        "comparison_rule": comparison_rule,
        "metrics": {
            "sample_count": len(records),
            "num_normal": sum(1 for y in y_true if y == 0),
            "num_anomalous": sum(1 for y in y_true if y == 1),
            "num_predicted_anomalous": sum(y_pred),
            "image_auroc": auroc,
            "average_precision": ap,
            "pixel_auroc": pixel_auroc,
            **clf,
        },
        "predictions": per_sample_predictions,
    }


def save_evaluation_artifacts(
    report: dict[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Save evaluation config/metrics summary and per-sample predictions as UTF-8 JSON."""
    if report.get("evaluation_schema_version") != EVALUATION_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported evaluation_schema_version {report.get('evaluation_schema_version')!r}; "
            f"expected {EVALUATION_SCHEMA_VERSION}."
        )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_payload = {
        "artifact_type": "evaluation_summary",
        "evaluation_schema_version": report["evaluation_schema_version"],
        "created_at_utc": report["created_at_utc"],
        "config": report["config"],
        "threshold": report["threshold"],
        "comparison_rule": report["comparison_rule"],
        "metrics": report["metrics"],
        "predictions_file": EVALUATION_PREDICTIONS_FILENAME,
    }
    predictions_payload = {
        "artifact_type": "evaluation_predictions",
        "evaluation_schema_version": report["evaluation_schema_version"],
        "created_at_utc": report["created_at_utc"],
        "threshold": report["threshold"],
        "comparison_rule": report["comparison_rule"],
        "predictions": report["predictions"],
    }

    summary_path = out_dir / EVALUATION_SUMMARY_FILENAME
    predictions_path = out_dir / EVALUATION_PREDICTIONS_FILENAME
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    predictions_path.write_text(json.dumps(predictions_payload, indent=2) + "\n", encoding="utf-8")
    return summary_path, predictions_path


def load_evaluation_artifacts(output_dir: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load saved evaluation summary and predictions JSON files and verify schema version."""
    directory = Path(output_dir)
    summary = json.loads((directory / EVALUATION_SUMMARY_FILENAME).read_text(encoding="utf-8"))
    predictions = json.loads((directory / EVALUATION_PREDICTIONS_FILENAME).read_text(encoding="utf-8"))
    if summary.get("evaluation_schema_version") != EVALUATION_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported evaluation_schema_version in summary: "
            f"{summary.get('evaluation_schema_version')!r}."
        )
    if predictions.get("evaluation_schema_version") != EVALUATION_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported evaluation_schema_version in predictions: "
            f"{predictions.get('evaluation_schema_version')!r}."
        )
    return summary, predictions
