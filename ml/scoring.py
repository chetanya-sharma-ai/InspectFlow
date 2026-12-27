"""Exact Euclidean nearest-neighbor anomaly scoring and heatmap generation (M2B).

No threshold calibration, evaluation metrics, or online serving logic lives here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ml.features import (
    FeatureExtractorConfig,
    ResNet18FeatureExtractor,
    preprocess_images,
)
from ml.memory_bank import load_memory_bank, validate_memory_bank_metadata

DEFAULT_QUERY_CHUNK_SIZE = 256
DEFAULT_BANK_CHUNK_SIZE = 4096


@dataclass(frozen=True)
class ImageScoreResult:
    """Anomaly scoring outputs for a single image (raw exact Euclidean distances)."""

    image_score: float
    patch_scores: np.ndarray  # (H_p, W_p), float32
    heatmap: np.ndarray  # (H_orig, W_orig), float32
    patch_grid: tuple[int, int]  # (H_p, W_p)
    original_size: tuple[int, int]  # (H_orig, W_orig)


def _as_2d_float32_tensor(
    array: np.ndarray | torch.Tensor,
    *,
    name: str,
) -> torch.Tensor:
    if isinstance(array, np.ndarray):
        if array.ndim != 2:
            raise ValueError(f"{name} must be a 2D array (N, C); got shape {array.shape}.")
        tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
    elif isinstance(array, torch.Tensor):
        if array.ndim != 2:
            raise ValueError(f"{name} must be a 2D tensor (N, C); got shape {tuple(array.shape)}.")
        tensor = array.detach().to(dtype=torch.float32).contiguous()
    else:
        raise TypeError(f"{name} must be a numpy.ndarray or torch.Tensor; got {type(array).__name__}.")

    if tensor.shape[0] < 1 or tensor.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty; got shape {tuple(tensor.shape)}.")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains non-finite values.")
    return tensor


@torch.inference_mode()
def compute_nearest_neighbor_distances(
    query_embeddings: np.ndarray | torch.Tensor,
    memory_bank: np.ndarray | torch.Tensor,
    *,
    query_chunk_size: int = DEFAULT_QUERY_CHUNK_SIZE,
    bank_chunk_size: int = DEFAULT_BANK_CHUNK_SIZE,
) -> np.ndarray:
    """Compute exact minimum Euclidean distance from each query embedding to the memory bank.

    Uses ``torch.cdist`` with ``compute_mode="donot_use_mm_for_euclid_dist"`` over
    query/bank chunks so distances avoid quadratic-expansion cancellation and peak
    memory stays bounded by ``O(query_chunk_size * bank_chunk_size)``.

    Returns:
        Contiguous ``float32`` NumPy array of shape ``(N_query,)``.
    """
    if query_chunk_size < 1:
        raise ValueError(f"query_chunk_size must be >= 1; got {query_chunk_size}.")
    if bank_chunk_size < 1:
        raise ValueError(f"bank_chunk_size must be >= 1; got {bank_chunk_size}.")

    queries = _as_2d_float32_tensor(query_embeddings, name="query_embeddings")
    bank = _as_2d_float32_tensor(memory_bank, name="memory_bank")

    if queries.shape[1] != bank.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: query_embeddings has C={queries.shape[1]}, "
            f"memory_bank has C={bank.shape[1]}."
        )

    device = bank.device
    if queries.device != device:
        queries = queries.to(device=device)

    n_query = queries.shape[0]
    n_bank = bank.shape[0]
    result = torch.empty((n_query,), dtype=torch.float32, device=device)

    for q_start in range(0, n_query, query_chunk_size):
        q_end = min(q_start + query_chunk_size, n_query)
        q_chunk = queries[q_start:q_end]
        min_dists = torch.full((q_end - q_start,), float("inf"), dtype=torch.float32, device=device)

        for b_start in range(0, n_bank, bank_chunk_size):
            b_end = min(b_start + bank_chunk_size, n_bank)
            b_chunk = bank[b_start:b_end]
            dists = torch.cdist(
                q_chunk,
                b_chunk,
                p=2.0,
                compute_mode="donot_use_mm_for_euclid_dist",
            )
            chunk_mins = dists.min(dim=1).values
            min_dists = torch.minimum(min_dists, chunk_mins)

        result[q_start:q_end] = min_dists

    return np.ascontiguousarray(result.cpu().numpy(), dtype=np.float32)


def upsample_patch_scores(
    patch_scores: np.ndarray,
    output_size: tuple[int, int],
) -> np.ndarray:
    """Bilinearly upsample a ``(H_p, W_p)`` patch score grid to ``(H_out, W_out)``.

    Uses ``align_corners=False`` to match the feature alignment convention in
    ``ml.features`` so each patch spans a uniform spatial cell without corner shift.
    """
    if patch_scores.ndim != 2 or patch_scores.shape[0] < 1 or patch_scores.shape[1] < 1:
        raise ValueError(
            f"patch_scores must be a non-empty 2D array (H_p, W_p); got shape {patch_scores.shape}."
        )
    if len(output_size) != 2 or output_size[0] < 1 or output_size[1] < 1:
        raise ValueError(
            f"output_size must be a (height, width) tuple of positive ints; got {output_size!r}."
        )
    if not np.isfinite(patch_scores).all():
        raise ValueError("patch_scores contains non-finite values.")

    out_h, out_w = int(output_size[0]), int(output_size[1])
    grid_t = torch.from_numpy(np.ascontiguousarray(patch_scores, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
    if (patch_scores.shape[0], patch_scores.shape[1]) == (out_h, out_w):
        heatmap = grid_t
    else:
        heatmap = F.interpolate(
            grid_t,
            size=(out_h, out_w),
            mode="bilinear",
            align_corners=False,
        )
    return np.ascontiguousarray(heatmap.squeeze(0).squeeze(0).numpy(), dtype=np.float32)


def build_extractor_config_from_metadata(
    metadata: dict[str, Any],
    *,
    device: str = "cpu",
) -> FeatureExtractorConfig:
    """Reconstruct a compatible ``FeatureExtractorConfig`` from saved bank metadata."""
    validate_memory_bank_metadata(metadata)
    backbone = metadata["backbone"]
    required = {
        "name",
        "weights",
        "layers",
        "image_size",
        "pool_kernel_size",
        "embedding_dim",
        "normalization",
    }
    missing = required - set(backbone.keys())
    if missing:
        raise ValueError(f"Memory bank backbone metadata missing keys: {sorted(missing)}.")
    if backbone["name"] != "resnet18":
        raise ValueError(f"Unsupported backbone {backbone['name']!r}; expected 'resnet18'.")
    if backbone.get("resize_mode", "bilinear_no_crop") != "bilinear_no_crop":
        raise ValueError(f"Incompatible resize_mode {backbone.get('resize_mode')!r}; expected 'bilinear_no_crop'.")
    if backbone.get("align_mode", "bilinear") != "bilinear":
        raise ValueError(f"Incompatible align_mode {backbone.get('align_mode')!r}; expected 'bilinear'.")
    if backbone.get("align_target", "layer2") != "layer2":
        raise ValueError(f"Incompatible align_target {backbone.get('align_target')!r}; expected 'layer2'.")
    if int(backbone["embedding_dim"]) != int(metadata["bank_shape"][1]):
        raise ValueError(
            f"Incompatible embedding_dim: backbone={backbone['embedding_dim']}, "
            f"bank_shape[1]={metadata['bank_shape'][1]}."
        )

    norm = backbone["normalization"]
    mean = tuple(float(x) for x in norm["mean"])
    std = tuple(float(x) for x in norm["std"])
    return FeatureExtractorConfig(
        weights=backbone["weights"],
        layers=tuple(backbone["layers"]),
        image_size=int(backbone["image_size"]),
        pool_kernel_size=int(backbone["pool_kernel_size"]),
        mean=mean,  # type: ignore[arg-type]
        std=std,  # type: ignore[arg-type]
        device=device,
    )


def validate_extractor_compatibility(
    extractor: ResNet18FeatureExtractor,
    metadata: dict[str, Any],
) -> None:
    """Reject any feature extractor configuration incompatible with the saved memory bank."""
    validate_memory_bank_metadata(metadata)
    bank_meta = metadata["backbone"]
    ext_meta = extractor.metadata()

    mismatches: list[str] = []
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
        if key in bank_meta and ext_meta[key] != bank_meta[key]:
            mismatches.append(f"{key}: extractor={ext_meta[key]!r} vs bank={bank_meta[key]!r}")

    if int(ext_meta["embedding_dim"]) != int(metadata["bank_shape"][1]):
        mismatches.append(
            f"embedding_dim vs bank_shape[1]: extractor={ext_meta['embedding_dim']} "
            f"vs bank_shape[1]={metadata['bank_shape'][1]}"
        )

    if "normalization" in bank_meta:
        bank_norm = bank_meta["normalization"]
        ext_norm = ext_meta["normalization"]
        for field in ("mean", "std"):
            b_vals = bank_norm[field]
            e_vals = ext_norm[field]
            if len(b_vals) != len(e_vals) or not all(
                math.isclose(float(e), float(b), rel_tol=0.0, abs_tol=1e-6)
                for e, b in zip(e_vals, b_vals)
            ):
                mismatches.append(f"normalization.{field}: extractor={e_vals!r} vs bank={b_vals!r}")

    if mismatches:
        raise ValueError(
            "Incompatible feature extractor and memory bank configuration: "
            + "; ".join(mismatches)
        )


class AnomalyScorer:
    """Exact nearest-neighbor patch anomaly scorer backed by a verified memory bank."""

    def __init__(
        self,
        memory_bank: np.ndarray,
        metadata: dict[str, Any],
        extractor: ResNet18FeatureExtractor,
        *,
        query_chunk_size: int = DEFAULT_QUERY_CHUNK_SIZE,
        bank_chunk_size: int = DEFAULT_BANK_CHUNK_SIZE,
    ) -> None:
        if query_chunk_size < 1:
            raise ValueError(f"query_chunk_size must be >= 1; got {query_chunk_size}.")
        if bank_chunk_size < 1:
            raise ValueError(f"bank_chunk_size must be >= 1; got {bank_chunk_size}.")

        validate_extractor_compatibility(extractor, metadata)
        bank_tensor = _as_2d_float32_tensor(memory_bank, name="memory_bank")
        if list(bank_tensor.shape) != list(metadata["bank_shape"]):
            raise ValueError(
                f"memory_bank shape {list(bank_tensor.shape)} does not match metadata "
                f"bank_shape {metadata['bank_shape']}."
            )

        self.metadata = metadata
        self.extractor = extractor
        self.memory_bank = bank_tensor.to(device=extractor.device)
        self.query_chunk_size = query_chunk_size
        self.bank_chunk_size = bank_chunk_size
        self.expected_patch_grid: tuple[int, int] | None = None
        if "patch_grid" in metadata["fit_split"]:
            pg = metadata["fit_split"]["patch_grid"]
            self.expected_patch_grid = (int(pg[0]), int(pg[1]))

    @classmethod
    def from_bank_dir(
        cls,
        bank_dir: str | Path,
        *,
        extractor: ResNet18FeatureExtractor | None = None,
        device: str = "cpu",
        query_chunk_size: int = DEFAULT_QUERY_CHUNK_SIZE,
        bank_chunk_size: int = DEFAULT_BANK_CHUNK_SIZE,
    ) -> AnomalyScorer:
        """Load a saved versioned memory bank via ``load_memory_bank`` and build a scorer."""
        bank_result = load_memory_bank(bank_dir)
        if extractor is None:
            config = build_extractor_config_from_metadata(bank_result.metadata, device=device)
            resolved_extractor = ResNet18FeatureExtractor(config)
        else:
            validate_extractor_compatibility(extractor, bank_result.metadata)
            resolved_extractor = extractor
        return cls(
            memory_bank=bank_result.embeddings,
            metadata=bank_result.metadata,
            extractor=resolved_extractor,
            query_chunk_size=query_chunk_size,
            bank_chunk_size=bank_chunk_size,
        )

    def _score_patch_tensor(
        self,
        patch_embeddings: torch.Tensor,
        patch_grid: tuple[int, int],
        original_size: tuple[int, int],
    ) -> ImageScoreResult:
        h_p, w_p = patch_grid
        if self.expected_patch_grid is not None and patch_grid != self.expected_patch_grid:
            raise ValueError(
                f"Patch grid mismatch: extractor produced {patch_grid}, "
                f"memory bank expects {self.expected_patch_grid}."
            )
        if patch_embeddings.ndim != 2 or patch_embeddings.shape[0] != h_p * w_p:
            raise ValueError(
                f"Expected patch embeddings of shape ({h_p * w_p}, C); "
                f"got {tuple(patch_embeddings.shape)}."
            )

        distances = compute_nearest_neighbor_distances(
            patch_embeddings,
            self.memory_bank,
            query_chunk_size=self.query_chunk_size,
            bank_chunk_size=self.bank_chunk_size,
        )
        patch_scores = np.ascontiguousarray(distances.reshape(h_p, w_p), dtype=np.float32)
        image_score = float(patch_scores.max())
        heatmap = upsample_patch_scores(patch_scores, output_size=original_size)
        return ImageScoreResult(
            image_score=image_score,
            patch_scores=patch_scores,
            heatmap=heatmap,
            patch_grid=patch_grid,
            original_size=original_size,
        )

    @torch.inference_mode()
    def score_image(self, image: Image.Image) -> ImageScoreResult:
        """Score a single PIL image and return patch grid, max score, and aligned heatmap."""
        return self.score_images([image], batch_size=1)[0]

    @torch.inference_mode()
    def score_images(
        self,
        images: Sequence[Image.Image],
        *,
        batch_size: int = 8,
    ) -> list[ImageScoreResult]:
        """Score a sequence of PIL images using batched feature extraction and chunked NN."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1; got {batch_size}.")
        if not images:
            raise ValueError("images must be a non-empty sequence.")

        cfg = self.extractor.config
        results: list[ImageScoreResult] = []
        for start in range(0, len(images), batch_size):
            batch_images = images[start : start + batch_size]
            original_sizes = [(img.height, img.width) for img in batch_images]
            batch_tensor = preprocess_images(
                batch_images,
                image_size=cfg.image_size,
                mean=cfg.mean,
                std=cfg.std,
            )
            embeddings, patch_grid = self.extractor(batch_tensor)
            for idx, orig_size in enumerate(original_sizes):
                results.append(self._score_patch_tensor(embeddings[idx], patch_grid, orig_size))
        return results
