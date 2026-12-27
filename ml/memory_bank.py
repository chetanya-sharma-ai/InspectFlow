"""Normal-only patch memory bank construction, deterministic subsampling, and persistence (M2A)."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torchvision
from PIL import Image

from ml.dataset import DEFAULT_CATEGORY, SampleRecord
from ml.features import DEFAULT_WEIGHTS, FeatureExtractorConfig, ResNet18FeatureExtractor
from ml.manifest import load_manifest, manifest_to_records, validate_manifest_files

MEMORY_BANK_SCHEMA_VERSION = 1
MEMORY_BANK_FILENAME = "memory_bank.npy"
METADATA_FILENAME = "metadata.json"
SAMPLING_STRATEGY = "deterministic_random_without_replacement"


@dataclass(frozen=True)
class MemoryBankResult:
    """In-memory patch bank array together with its versioned metadata."""

    embeddings: np.ndarray
    metadata: dict[str, Any]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_fit_records(records: Sequence[SampleRecord]) -> list[SampleRecord]:
    """Ensure every record belongs strictly to the normal-only ``fit`` split with no duplicates."""
    if not records:
        raise ValueError("Cannot build memory bank from an empty record sequence.")

    seen_ids: set[str] = set()
    seen_paths: set[Path] = set()
    validated: list[SampleRecord] = []
    for rec in records:
        if rec.split != "fit":
            raise ValueError(
                f"Memory bank must use only 'fit' records; got split={rec.split!r} "
                f"for sample {rec.sample_id!r}."
            )
        if rec.label != 0 or rec.defect_type != "good" or rec.mask_path is not None:
            raise ValueError(
                f"Memory bank must use only normal ('good') images without masks; "
                f"violated by sample {rec.sample_id!r}."
            )
        resolved = rec.image_path.resolve()
        if rec.sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id in fit records: {rec.sample_id!r}.")
        if resolved in seen_paths:
            raise ValueError(f"Duplicate image path in fit records: {resolved}.")
        seen_ids.add(rec.sample_id)
        seen_paths.add(resolved)
        validated.append(rec)

    return sorted(validated, key=lambda r: r.sample_id)


def subsample_memory_bank(
    embeddings: np.ndarray,
    *,
    sampling_fraction: float = 0.1,
    max_samples: int | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically subsample patch embeddings without replacement.

    Returns:
        subsampled: contiguous float32 array of shape ``(K, C)``.
        indices: sorted int64 array of length ``K`` indexing into ``embeddings``.
    """
    if embeddings.ndim != 2 or embeddings.shape[0] < 1 or embeddings.shape[1] < 1:
        raise ValueError(
            f"embeddings must be a non-empty 2D array (N, C); got shape {embeddings.shape}."
        )
    if not (0.0 < sampling_fraction <= 1.0):
        raise ValueError(
            f"sampling_fraction must be in (0, 1]; got {sampling_fraction}."
        )
    if max_samples is not None and max_samples < 1:
        raise ValueError(f"max_samples must be >= 1 when specified; got {max_samples}.")

    total = embeddings.shape[0]
    target = max(1, min(total, round(total * sampling_fraction)))
    if max_samples is not None:
        target = min(target, max_samples)

    if target == total:
        indices = np.arange(total, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(total, size=target, replace=False).astype(np.int64))

    subsampled = np.ascontiguousarray(embeddings[indices], dtype=np.float32)
    return subsampled, indices


def build_memory_bank(
    fit_records: Sequence[SampleRecord],
    *,
    extractor: ResNet18FeatureExtractor | None = None,
    extractor_config: FeatureExtractorConfig | None = None,
    batch_size: int = 8,
    sampling_fraction: float = 0.1,
    max_samples: int | None = None,
    seed: int = 42,
    category: str | None = None,
    manifest_info: dict[str, Any] | None = None,
) -> MemoryBankResult:
    """Extract patch embeddings from normal ``fit`` images and build a subsampled memory bank."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1; got {batch_size}.")

    ordered_records = validate_fit_records(fit_records)
    categories = {r.category for r in ordered_records}
    if len(categories) != 1:
        raise ValueError(f"Expected records from a single category; got {sorted(categories)}.")
    resolved_category = category or next(iter(categories))

    if extractor is not None and extractor_config is not None:
        raise ValueError("Pass either extractor or extractor_config, not both.")
    model = extractor or ResNet18FeatureExtractor(extractor_config or FeatureExtractorConfig())

    per_batch_embeddings: list[np.ndarray] = []
    patch_grid: tuple[int, int] | None = None

    for start in range(0, len(ordered_records), batch_size):
        batch_records = ordered_records[start : start + batch_size]
        batch_images: list[Image.Image] = []
        for rec in batch_records:
            with Image.open(rec.image_path) as img:
                batch_images.append(img.convert("RGB"))
        emb_tensor, grid = model.extract_from_images(batch_images, batch_size=len(batch_images))
        if patch_grid is None:
            patch_grid = grid
        elif grid != patch_grid:
            raise ValueError(f"Inconsistent patch grid: {grid} vs {patch_grid}.")
        flat = emb_tensor.reshape(-1, emb_tensor.shape[-1]).numpy().astype(np.float32, copy=False)
        per_batch_embeddings.append(flat)

    assert patch_grid is not None
    all_patches = np.ascontiguousarray(np.concatenate(per_batch_embeddings, axis=0), dtype=np.float32)
    bank, _ = subsample_memory_bank(
        all_patches,
        sampling_fraction=sampling_fraction,
        max_samples=max_samples,
        seed=seed,
    )

    h_p, w_p = patch_grid
    embedding_dim = int(bank.shape[1])
    num_images = len(ordered_records)
    num_total_patches = int(all_patches.shape[0])
    num_sampled_patches = int(bank.shape[0])

    metadata: dict[str, Any] = {
        "artifact_type": "memory_bank",
        "metadata_schema_version": MEMORY_BANK_SCHEMA_VERSION,
        "category": resolved_category,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "bank_file": MEMORY_BANK_FILENAME,
        "bank_dtype": "float32",
        "bank_shape": [num_sampled_patches, embedding_dim],
        "bank_bytes": int(bank.nbytes),
        "bank_sha256": None,
        "backbone": model.metadata(),
        "sampling": {
            "strategy": SAMPLING_STRATEGY,
            "sampling_fraction": sampling_fraction,
            "max_samples": max_samples,
            "seed": seed,
            "num_total_patches": num_total_patches,
            "num_sampled_patches": num_sampled_patches,
        },
        "fit_split": {
            "split_source": "fit",
            "normal_only": True,
            "num_images": num_images,
            "patch_grid": [h_p, w_p],
            "patches_per_image": h_p * w_p,
            "embedding_dim": embedding_dim,
            "sample_ids": [r.sample_id for r in ordered_records],
        },
        "manifest": manifest_info,
        "environment": {
            "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
            "numpy_version": np.__version__,
        },
    }
    return MemoryBankResult(embeddings=bank, metadata=metadata)


def validate_memory_bank_metadata(metadata: dict[str, Any]) -> None:
    """Validate versioned memory bank metadata schema and invariants."""
    required_keys = {
        "artifact_type",
        "metadata_schema_version",
        "category",
        "bank_file",
        "bank_dtype",
        "bank_shape",
        "bank_bytes",
        "bank_sha256",
        "backbone",
        "sampling",
        "fit_split",
    }
    missing = required_keys - set(metadata.keys())
    if missing:
        raise ValueError(f"Memory bank metadata is missing required keys: {sorted(missing)}.")
    if metadata["artifact_type"] != "memory_bank":
        raise ValueError(
            f"Unexpected artifact_type {metadata['artifact_type']!r}; expected 'memory_bank'."
        )
    if metadata["metadata_schema_version"] != MEMORY_BANK_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported memory bank metadata_schema_version "
            f"{metadata['metadata_schema_version']!r}; expected {MEMORY_BANK_SCHEMA_VERSION}."
        )
    fit_split = metadata["fit_split"]
    if fit_split.get("split_source") != "fit" or fit_split.get("normal_only") is not True:
        raise ValueError("Memory bank metadata must declare normal-only 'fit' split source.")
    shape = metadata["bank_shape"]
    if not (isinstance(shape, list) and len(shape) == 2 and all(isinstance(d, int) and d > 0 for d in shape)):
        raise ValueError(f"Invalid bank_shape in metadata: {shape!r}.")
    if metadata["bank_dtype"] != "float32":
        raise ValueError(f"Unsupported bank_dtype {metadata['bank_dtype']!r}; expected 'float32'.")


def save_memory_bank(result: MemoryBankResult, output_dir: str | Path) -> tuple[Path, Path]:
    """Save the float32 memory bank array (.npy) and versioned metadata JSON."""
    bank = np.ascontiguousarray(result.embeddings, dtype=np.float32)
    if bank.ndim != 2 or bank.shape[0] < 1 or bank.shape[1] < 1:
        raise ValueError(f"Expected non-empty 2D memory bank array; got shape {bank.shape}.")
    if not np.isfinite(bank).all():
        raise ValueError("Memory bank contains non-finite values.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bank_path = out_dir / MEMORY_BANK_FILENAME
    meta_path = out_dir / METADATA_FILENAME

    with bank_path.open("wb") as f:
        np.save(f, bank, allow_pickle=False)

    metadata = dict(result.metadata)
    metadata["bank_file"] = MEMORY_BANK_FILENAME
    metadata["bank_dtype"] = "float32"
    metadata["bank_shape"] = [int(bank.shape[0]), int(bank.shape[1])]
    metadata["bank_bytes"] = int(bank.nbytes)
    metadata["bank_sha256"] = _sha256_file(bank_path)
    validate_memory_bank_metadata(metadata)

    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return bank_path, meta_path


def load_memory_bank(bank_dir: str | Path) -> MemoryBankResult:
    """Load and integrity-verify a saved memory bank and its metadata."""
    directory = Path(bank_dir)
    meta_path = directory / METADATA_FILENAME
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError(f"Expected JSON object in metadata file: {meta_path}")
    validate_memory_bank_metadata(metadata)

    bank_path = directory / metadata["bank_file"]
    if not bank_path.is_file():
        raise FileNotFoundError(f"Memory bank file not found: {bank_path}")

    actual_sha = _sha256_file(bank_path)
    if actual_sha != metadata["bank_sha256"]:
        raise ValueError(
            f"Memory bank checksum mismatch for {bank_path}: "
            f"expected {metadata['bank_sha256']}, got {actual_sha}."
        )

    bank = np.load(bank_path, allow_pickle=False)
    if bank.dtype != np.float32:
        raise ValueError(f"Expected float32 memory bank array; got {bank.dtype}.")
    if list(bank.shape) != metadata["bank_shape"]:
        raise ValueError(
            f"Memory bank shape mismatch: array has {list(bank.shape)}, "
            f"metadata declares {metadata['bank_shape']}."
        )
    if int(bank.nbytes) != metadata["bank_bytes"]:
        raise ValueError(
            f"Memory bank byte size mismatch: array has {bank.nbytes}, "
            f"metadata declares {metadata['bank_bytes']}."
        )
    return MemoryBankResult(embeddings=bank, metadata=metadata)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and save a normal-only ResNet-18 patch memory bank from a validated manifest."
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
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: artifacts/memory_banks/<category>).",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=DEFAULT_WEIGHTS.name,
        help=f"Explicit torchvision ResNet18_Weights name or NONE (default: {DEFAULT_WEIGHTS.name}).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Input square resize dimension (default: 224).",
    )
    parser.add_argument(
        "--pool-kernel-size",
        type=int,
        default=3,
        help="Odd kernel size for local average pooling (default: 3; 1 disables).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for feature extraction (default: 8).",
    )
    parser.add_argument(
        "--sampling-fraction",
        type=float,
        default=0.1,
        help="Fraction of fit patches kept by deterministic random subsampling (default: 0.1).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional upper cap on sampled patches kept in the memory bank.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic subsampling (default: 42).",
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
    validate_manifest_files(manifest, args.dataset_root)

    category = manifest["category"]
    all_records = manifest_to_records(manifest, args.dataset_root)
    fit_records = [r for r in all_records if r.split == "fit"]

    # Double-check isolation against calibration and test splits.
    non_fit_ids = {r.sample_id for r in all_records if r.split != "fit"}
    if any(r.sample_id in non_fit_ids for r in fit_records):
        raise ValueError("Overlap detected between fit split and calibration/test splits.")

    config = FeatureExtractorConfig(
        weights=args.weights,
        image_size=args.image_size,
        pool_kernel_size=args.pool_kernel_size,
        device=args.device,
    )
    manifest_info = {
        "schema_version": manifest["schema_version"],
        "dataset_name": manifest["dataset_name"],
        "category": category,
        "split_config": manifest["split_config"],
        "summary": manifest["summary"],
        "manifest_file": args.manifest.name,
    }

    result = build_memory_bank(
        fit_records,
        extractor_config=config,
        batch_size=args.batch_size,
        sampling_fraction=args.sampling_fraction,
        max_samples=args.max_samples,
        seed=args.seed,
        category=category,
        manifest_info=manifest_info,
    )

    output_dir = args.output_dir or Path(f"artifacts/memory_banks/{category}")
    bank_path, meta_path = save_memory_bank(result, output_dir)
    meta = result.metadata
    print(
        f"Saved memory bank to {bank_path} and metadata to {meta_path} "
        f"(shape={tuple(meta['bank_shape'])}, dtype={meta['bank_dtype']}, "
        f"bytes={meta['bank_bytes']}, fit_images={meta['fit_split']['num_images']}, "
        f"weights={meta['backbone']['weights']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
