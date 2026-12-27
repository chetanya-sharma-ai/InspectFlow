"""Focused synthetic tests for evaluation metrics and artifact persistence (M2D-1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml.dataset import SampleRecord
from ml.evaluation import (
    EVALUATION_PREDICTIONS_FILENAME,
    EVALUATION_SCHEMA_VERSION,
    EVALUATION_SUMMARY_FILENAME,
    compute_average_precision,
    compute_binary_classification_metrics,
    compute_pixel_auroc,
    compute_roc_auc,
    evaluate_predictions,
    load_evaluation_artifacts,
    save_evaluation_artifacts,
)


def test_roc_auc_and_average_precision_known_values() -> None:
    y_true = [0, 0, 1, 1]
    assert compute_roc_auc(y_true, [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert compute_average_precision(y_true, [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert compute_roc_auc(y_true, [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    assert compute_roc_auc(y_true, [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)

    # Hand-calculated partial ranking:
    # sorted desc by score: (0.9, y=1), (0.8, y=0), (0.7, y=1), (0.1, y=0)
    # ROC pairs: (0,0), (0,0.5), (0.5,0.5), (0.5,1), (1,1) -> AUC = 0.75
    # AP: (0.5-0)*1.0 + (1.0-0.5)*(2/3) = 0.5 + 1/3 = 5/6
    y_partial = [1, 0, 1, 0]
    s_partial = [0.9, 0.8, 0.7, 0.1]
    assert compute_roc_auc(y_partial, s_partial) == pytest.approx(0.75, abs=1e-9)
    assert compute_average_precision(y_partial, s_partial) == pytest.approx(5.0 / 6.0, abs=1e-9)

    # Tied ranking: (0.8, y=1), (0.8, y=0), (0.2, y=1), (0.2, y=0)
    # ROC points at unique thresholds: (0,0), (0.5,0.5), (1,1) -> AUC = 0.5
    # AP: (0.5-0)*0.5 + (1.0-0.5)*0.5 = 0.5
    assert compute_roc_auc([1, 0, 1, 0], [0.8, 0.8, 0.2, 0.2]) == pytest.approx(0.5, abs=1e-9)
    assert compute_average_precision([1, 0, 1, 0], [0.8, 0.8, 0.2, 0.2]) == pytest.approx(0.5, abs=1e-9)


def test_binary_classification_metrics_and_missing_classes() -> None:
    metrics = compute_binary_classification_metrics(
        y_true=[0, 0, 0, 1, 1],
        y_pred=[0, 0, 1, 1, 0],
    )
    assert metrics == {
        "tp": 1,
        "fp": 1,
        "tn": 2,
        "fn": 1,
        "precision": pytest.approx(0.5),
        "recall": pytest.approx(0.5),
        "f1": pytest.approx(0.5),
        "fpr": pytest.approx(1.0 / 3.0),
    }

    # Missing positive class
    assert compute_roc_auc([0, 0, 0], [0.1, 0.2, 0.3]) is None
    assert compute_average_precision([0, 0, 0], [0.1, 0.2, 0.3]) is None
    all_neg = compute_binary_classification_metrics([0, 0, 0], [0, 0, 1])
    assert all_neg["precision"] == pytest.approx(0.0)
    assert all_neg["recall"] is None
    assert all_neg["f1"] == pytest.approx(0.0)
    assert all_neg["fpr"] == pytest.approx(1.0 / 3.0)

    # Missing negative class
    assert compute_roc_auc([1, 1], [0.7, 0.9]) is None
    assert compute_average_precision([1, 1], [0.7, 0.9]) is None
    all_pos = compute_binary_classification_metrics([1, 1], [1, 0])
    assert all_pos["precision"] == pytest.approx(1.0)
    assert all_pos["recall"] == pytest.approx(0.5)
    assert all_pos["fpr"] is None

    # No positive predictions at all
    no_preds = compute_binary_classification_metrics([0, 1], [0, 0])
    assert no_preds["precision"] is None
    assert no_preds["recall"] == pytest.approx(0.0)
    assert no_preds["f1"] == pytest.approx(0.0)
    assert no_preds["fpr"] == pytest.approx(0.0)


def test_pixel_auroc_alignment_and_edge_cases() -> None:
    mask_normal = np.zeros((2, 2), dtype=np.uint8)
    amap_normal = np.array([[0.1, 0.2], [0.1, 0.2]], dtype=np.float32)
    mask_anom = np.array([[0, 255], [0, 255]], dtype=np.uint8)
    amap_anom = np.array([[0.2, 0.9], [0.3, 0.8]], dtype=np.float32)

    assert compute_pixel_auroc([mask_normal, mask_anom], [amap_normal, amap_anom]) == pytest.approx(1.0)

    # All-normal masks -> undefined (None)
    assert compute_pixel_auroc([mask_normal], [amap_normal]) is None

    # Exact agreement with compute_roc_auc including ties and majority-positive branch
    rng = np.random.default_rng(123)
    m_rand_sparse = (rng.random((12, 10)) < 0.2).astype(np.uint8) * 255
    m_rand_dense = (rng.random((12, 10)) < 0.8).astype(np.uint8)
    s_rand = np.round(rng.normal(size=(12, 10)), 1).astype(np.float32)  # force ties
    for m_case in (m_rand_sparse, m_rand_dense):
        expected = compute_roc_auc((m_case > 0).astype(np.int8).ravel(), s_rand.ravel())
        actual = compute_pixel_auroc([m_case], [s_rand])
        assert actual == pytest.approx(expected, abs=1e-9)

    # Misaligned shape must raise
    with pytest.raises(ValueError, match="Spatial alignment mismatch"):
        compute_pixel_auroc([np.zeros((2, 3), dtype=np.uint8)], [amap_normal])


def test_evaluate_predictions_save_and_load_round_trip(tmp_path: Path) -> None:
    records = [
        SampleRecord("bottle/test/good/000", "bottle", "test", 0, "good", tmp_path / "g0.png"),
        SampleRecord("bottle/test/good/001", "bottle", "test", 0, "good", tmp_path / "g1.png"),
        SampleRecord("bottle/test/broken/000", "bottle", "test", 1, "broken", tmp_path / "b0.png", tmp_path / "m0.png"),
        SampleRecord("bottle/test/broken/001", "bottle", "test", 1, "broken", tmp_path / "b1.png", tmp_path / "m1.png"),
    ]
    scores = [0.2, 0.6, 0.8, 0.4]
    masks = [
        np.zeros((2, 2), dtype=np.uint8),
        np.zeros((2, 2), dtype=np.uint8),
        np.array([[255, 0], [0, 0]], dtype=np.uint8),
        np.array([[0, 255], [0, 0]], dtype=np.uint8),
    ]
    amaps = [
        np.full((2, 2), 0.1, dtype=np.float32),
        np.full((2, 2), 0.2, dtype=np.float32),
        np.array([[0.9, 0.1], [0.1, 0.1]], dtype=np.float32),
        np.array([[0.1, 0.9], [0.1, 0.1]], dtype=np.float32),
    ]

    report = evaluate_predictions(
        records,
        scores,
        threshold=0.5,
        anomaly_maps=amaps,
        masks=masks,
        config={"model": "synthetic_baseline", "category": "bottle"},
    )

    assert report["evaluation_schema_version"] == EVALUATION_SCHEMA_VERSION
    m = report["metrics"]
    assert m["sample_count"] == 4
    assert m["image_auroc"] == pytest.approx(0.75)
    assert m["average_precision"] == pytest.approx(5.0 / 6.0)
    assert m["pixel_auroc"] == pytest.approx(1.0)
    assert m["tp"] == 1 and m["fp"] == 1 and m["tn"] == 1 and m["fn"] == 1
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)
    assert m["fpr"] == pytest.approx(0.5)

    out_dir = tmp_path / "artifacts" / "evaluations" / "bottle_baseline"
    summary_path, pred_path = save_evaluation_artifacts(report, out_dir)
    assert summary_path == out_dir / EVALUATION_SUMMARY_FILENAME
    assert pred_path == out_dir / EVALUATION_PREDICTIONS_FILENAME

    summary, preds = load_evaluation_artifacts(out_dir)
    assert summary["config"] == {"model": "synthetic_baseline", "category": "bottle"}
    assert summary["metrics"] == m
    assert len(preds["predictions"]) == 4
    assert preds["predictions"][0]["predicted_label"] == 0
    assert preds["predictions"][2]["predicted_label"] == 1

    # Invalid schema version rejected
    bad = json.loads(summary_path.read_text(encoding="utf-8"))
    bad["evaluation_schema_version"] = 999
    summary_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported evaluation_schema_version"):
        load_evaluation_artifacts(out_dir)
