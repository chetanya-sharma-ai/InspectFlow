"""Dataset manifest creation, validation, and serialization for MVTec AD."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from ml.dataset import (
    DEFAULT_CATEGORY,
    VALID_SPLITS,
    SampleRecord,
    build_dataset_records,
)

MANIFEST_SCHEMA_VERSION = 1
DATASET_NAME = "mvtec_ad"
SPLIT_STRATEGY = "deterministic_random_normal_only"


def _to_posix_relpath(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def build_manifest(
    dataset_root: str | Path,
    category: str = DEFAULT_CATEGORY,
    calibration_fraction: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a JSON-serializable manifest with deterministic relative POSIX paths."""
    root = Path(dataset_root).resolve()
    records = build_dataset_records(
        dataset_root=root,
        category=category,
        calibration_fraction=calibration_fraction,
        seed=seed,
    )

    split_counts = Counter(r.split for r in records)
    test_defect_counts = Counter(r.defect_type for r in records if r.split == "test")

    samples = [
        {
            "sample_id": r.sample_id,
            "category": r.category,
            "split": r.split,
            "label": r.label,
            "defect_type": r.defect_type,
            "image_relpath": _to_posix_relpath(r.image_path, root),
            "mask_relpath": _to_posix_relpath(r.mask_path, root) if r.mask_path else None,
        }
        for r in records
    ]

    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "dataset_name": DATASET_NAME,
        "category": category,
        "split_config": {
            "strategy": SPLIT_STRATEGY,
            "calibration_fraction": calibration_fraction,
            "seed": seed,
        },
        "summary": {
            "total": len(records),
            "fit": split_counts["fit"],
            "calibration": split_counts["calibration"],
            "test": split_counts["test"],
            "test_normal": sum(1 for r in records if r.split == "test" and r.label == 0),
            "test_anomalous": sum(1 for r in records if r.split == "test" and r.label == 1),
            "test_defect_types": dict(sorted(test_defect_counts.items())),
        },
        "samples": samples,
    }
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: dict[str, Any]) -> None:
    """Validate manifest schema, split isolation, and normal-only invariants."""
    required_top_keys = {
        "schema_version",
        "dataset_name",
        "category",
        "split_config",
        "summary",
        "samples",
    }
    missing = required_top_keys - set(manifest.keys())
    if missing:
        raise ValueError(f"Manifest is missing required keys: {sorted(missing)}")

    if manifest["schema_version"] != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported manifest schema_version {manifest['schema_version']!r}; "
            f"expected {MANIFEST_SCHEMA_VERSION}."
        )

    samples = manifest["samples"]
    if not isinstance(samples, list) or not samples:
        raise ValueError("Manifest 'samples' must be a non-empty list.")

    seen_ids: set[str] = set()
    seen_images: set[str] = set()
    required_sample_keys = {
        "sample_id",
        "category",
        "split",
        "label",
        "defect_type",
        "image_relpath",
        "mask_relpath",
    }

    split_counts: Counter[str] = Counter()
    for idx, entry in enumerate(samples):
        if not isinstance(entry, dict):
            raise ValueError(f"Sample entry at index {idx} must be a dict.")
        missing_sample = required_sample_keys - set(entry.keys())
        if missing_sample:
            raise ValueError(f"Sample {idx} is missing required keys: {sorted(missing_sample)}")

        split = entry["split"]
        label = entry["label"]
        defect_type = entry["defect_type"]
        sample_id = entry["sample_id"]
        image_relpath = entry["image_relpath"]
        mask_relpath = entry["mask_relpath"]

        if split not in VALID_SPLITS:
            raise ValueError(f"Sample {sample_id!r} has invalid split {split!r}.")
        if label not in (0, 1):
            raise ValueError(f"Sample {sample_id!r} has invalid label {label!r}.")
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id detected across manifest: {sample_id!r}")
        if image_relpath in seen_images:
            raise ValueError(f"Duplicate image_relpath detected across manifest: {image_relpath!r}")

        if split in ("fit", "calibration"):
            if label != 0 or defect_type != "good" or mask_relpath is not None:
                raise ValueError(
                    f"Split {split!r} must contain only normal samples without masks; "
                    f"violated by {sample_id!r}."
                )
        elif label == 1 and mask_relpath is None:
            raise ValueError(
                f"Anomalous test sample {sample_id!r} must specify a mask_relpath."
            )
        elif label == 0 and mask_relpath is not None:
            raise ValueError(
                f"Normal sample {sample_id!r} must not specify a mask_relpath."
            )

        seen_ids.add(sample_id)
        seen_images.add(image_relpath)
        split_counts[split] += 1

    for required_split in VALID_SPLITS:
        if split_counts[required_split] < 1:
            raise ValueError(f"Manifest must contain at least one sample in split {required_split!r}.")


def validate_manifest_files(manifest: dict[str, Any], dataset_root: str | Path) -> None:
    """Ensure every image and mask referenced by `manifest` exists under `dataset_root`."""
    validate_manifest(manifest)
    root = Path(dataset_root).resolve()
    for entry in manifest["samples"]:
        image_path = root / Path(entry["image_relpath"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Referenced image not found: {image_path}")
        if entry["mask_relpath"] is not None:
            mask_path = root / Path(entry["mask_relpath"])
            if not mask_path.is_file():
                raise FileNotFoundError(f"Referenced mask not found: {mask_path}")


def save_manifest(manifest: dict[str, Any], output_path: str | Path) -> Path:
    """Validate and write a manifest dict as UTF-8 JSON."""
    validate_manifest(manifest)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out


def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Read and validate a manifest JSON file."""
    path = Path(manifest_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in manifest file: {path}")
    validate_manifest(data)
    return data


def manifest_to_records(manifest: dict[str, Any], dataset_root: str | Path) -> list[SampleRecord]:
    """Hydrate validated manifest entries into SampleRecord instances pointing into `dataset_root`."""
    validate_manifest(manifest)
    root = Path(dataset_root).resolve()
    records: list[SampleRecord] = []
    for entry in manifest["samples"]:
        mask_path = (
            root / Path(entry["mask_relpath"]) if entry["mask_relpath"] is not None else None
        )
        records.append(
            SampleRecord(
                sample_id=entry["sample_id"],
                category=entry["category"],
                split=entry["split"],
                label=entry["label"],
                defect_type=entry["defect_type"],
                image_path=root / Path(entry["image_relpath"]),
                mask_path=mask_path,
            )
        )
    return records


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and save a deterministic MVTec AD dataset manifest."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/mvtec_ad"),
        help="Path to the root directory containing MVTec AD category folders.",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=DEFAULT_CATEGORY,
        help="MVTec AD category name (default: bottle).",
    )
    parser.add_argument(
        "--calibration-fraction",
        type=float,
        default=0.2,
        help="Fraction of train/good images reserved for calibration (default: 0.2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the deterministic fit/calibration split (default: 42).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output manifest JSON path (default: artifacts/manifests/<category>_manifest.json).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    output_path = args.output or Path(f"artifacts/manifests/{args.category}_manifest.json")
    manifest = build_manifest(
        dataset_root=args.dataset_root,
        category=args.category,
        calibration_fraction=args.calibration_fraction,
        seed=args.seed,
    )
    saved_path = save_manifest(manifest, output_path)
    summary = manifest["summary"]
    print(
        f"Saved manifest to {saved_path} "
        f"(fit={summary['fit']}, calibration={summary['calibration']}, "
        f"test={summary['test']} [normal={summary['test_normal']}, "
        f"anomalous={summary['test_anomalous']}])"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
