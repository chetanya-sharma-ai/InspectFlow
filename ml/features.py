"""Frozen ResNet-18 multi-layer patch embedding extraction for InspectFlow (M2A).

Extracts intermediate ``layer2`` and ``layer3`` feature maps, applies local
neighborhood average pooling, aligns spatial resolutions to ``layer2``, and
flattens them into per-image patch embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from torchvision.models import ResNet18_Weights

DEFAULT_WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
DEFAULT_LAYERS: tuple[str, ...] = ("layer2", "layer3")
SUPPORTED_LAYERS: tuple[str, ...] = ("layer2", "layer3")
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class FeatureExtractorConfig:
    """Configuration for frozen ResNet-18 patch embedding extraction."""

    weights: ResNet18_Weights | str | None = DEFAULT_WEIGHTS
    layers: tuple[str, ...] = DEFAULT_LAYERS
    image_size: int = 224
    pool_kernel_size: int = 3
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.image_size < 32:
            raise ValueError(f"image_size must be >= 32; got {self.image_size}.")
        if self.pool_kernel_size < 1 or self.pool_kernel_size % 2 == 0:
            raise ValueError(
                f"pool_kernel_size must be a positive odd integer; got {self.pool_kernel_size}."
            )
        if tuple(self.layers) != SUPPORTED_LAYERS:
            raise ValueError(
                f"Only layers={SUPPORTED_LAYERS!r} are supported in M2A; got {self.layers!r}."
            )
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("mean and std must each have length 3 (RGB).")
        if any(s <= 0.0 for s in self.std):
            raise ValueError(f"std values must be strictly positive; got {self.std!r}.")


def resolve_resnet18_weights(
    weights: ResNet18_Weights | str | None,
) -> tuple[ResNet18_Weights | None, str]:
    """Resolve an explicit torchvision ResNet-18 weights specifier and its label."""
    if weights is None:
        return None, "NONE"
    if isinstance(weights, ResNet18_Weights):
        return weights, weights.name
    if isinstance(weights, str):
        key = weights.strip().upper()
        if key == "NONE":
            return None, "NONE"
        try:
            resolved = ResNet18_Weights[key]
        except KeyError as exc:
            valid = ", ".join([w.name for w in ResNet18_Weights] + ["NONE"])
            raise ValueError(
                f"Unknown ResNet18 weights {weights!r}; expected one of: {valid}."
            ) from exc
        return resolved, resolved.name
    raise TypeError(
        f"weights must be a ResNet18_Weights enum, str, or None; got {type(weights).__name__}."
    )


def preprocess_images(
    images: Sequence[Image.Image],
    *,
    image_size: int = 224,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Convert PIL images into a normalized ``(B, 3, H, W)`` float32 tensor.

    Uses direct bilinear resize (no center crop) so edge anomalies remain visible.
    """
    if not images:
        raise ValueError("images must be a non-empty sequence.")

    tensors: list[torch.Tensor] = []
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    for img in images:
        rgb = img.convert("RGB")
        if rgb.size != (image_size, image_size):
            rgb = rgb.resize((image_size, image_size), resample=Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        tensor = (tensor - mean_t) / std_t
        tensors.append(tensor)

    return torch.stack(tensors, dim=0)


class ResNet18FeatureExtractor(nn.Module):
    """Frozen torchvision ResNet-18 extracting pooled, aligned ``layer2`` + ``layer3`` patches."""

    def __init__(self, config: FeatureExtractorConfig | None = None) -> None:
        super().__init__()
        self.config = config or FeatureExtractorConfig()
        resolved_weights, weights_name = resolve_resnet18_weights(self.config.weights)
        self.weights_name = weights_name
        self.device = torch.device(self.config.device)

        backbone = models.resnet18(weights=resolved_weights)
        backbone.eval()
        for param in backbone.parameters():
            param.requires_grad_(False)

        # Keep only layers required up through layer3 (skips layer4 and fc).
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
        )
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        self.to(self.device)
        self.eval()

    def train(self, mode: bool = True) -> ResNet18FeatureExtractor:
        """Keep the frozen feature extractor permanently in evaluation mode."""
        super().train(False)
        return self

    def _pool(self, feature_map: torch.Tensor) -> torch.Tensor:
        k = self.config.pool_kernel_size
        if k == 1:
            return feature_map
        return F.avg_pool2d(feature_map, kernel_size=k, stride=1, padding=k // 2)

    @torch.inference_mode()
    def extract_feature_maps(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run the frozen backbone and return raw ``layer2`` and ``layer3`` feature maps."""
        if batch.ndim != 4 or batch.shape[1] != 3:
            raise ValueError(
                f"Expected input tensor of shape (B, 3, H, W); got {tuple(batch.shape)}."
            )
        x = batch.to(device=self.device, dtype=torch.float32)
        h = self.stem(x)
        f2 = self.layer2(h)
        f3 = self.layer3(f2)
        return {"layer2": f2, "layer3": f3}

    @torch.inference_mode()
    def forward(self, batch: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """Extract pooled, aligned, concatenated patch embeddings.

        Returns:
            embeddings: float32 tensor of shape ``(B, H_p * W_p, C)`` where
                ``C = C_layer2 + C_layer3 = 128 + 256 = 384``.
            patch_grid: spatial ``(H_p, W_p)`` grid matching ``layer2`` resolution.
        """
        maps = self.extract_feature_maps(batch)
        f2 = self._pool(maps["layer2"])
        f3 = self._pool(maps["layer3"])

        target_h, target_w = f2.shape[-2], f2.shape[-1]
        if (f3.shape[-2], f3.shape[-1]) != (target_h, target_w):
            f3 = F.interpolate(
                f3,
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
            )

        concat = torch.cat([f2, f3], dim=1)  # (B, 384, target_h, target_w)
        bsz, channels, h_p, w_p = concat.shape
        embeddings = concat.permute(0, 2, 3, 1).contiguous().view(bsz, h_p * w_p, channels)
        if not torch.isfinite(embeddings).all():
            raise ValueError("Extracted patch embeddings contain non-finite values.")
        return embeddings, (h_p, w_p)

    @torch.inference_mode()
    def extract_from_images(
        self,
        images: Sequence[Image.Image],
        batch_size: int = 8,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        """Preprocess and extract patch embeddings for a sequence of PIL images."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1; got {batch_size}.")
        if not images:
            raise ValueError("images must be a non-empty sequence.")

        chunks: list[torch.Tensor] = []
        patch_grid: tuple[int, int] | None = None
        for start in range(0, len(images), batch_size):
            batch_images = images[start : start + batch_size]
            batch_tensor = preprocess_images(
                batch_images,
                image_size=self.config.image_size,
                mean=self.config.mean,
                std=self.config.std,
            )
            emb, grid = self.forward(batch_tensor)
            if patch_grid is None:
                patch_grid = grid
            elif grid != patch_grid:
                raise ValueError(f"Inconsistent patch grid across batches: {grid} vs {patch_grid}.")
            chunks.append(emb.cpu())

        assert patch_grid is not None
        return torch.cat(chunks, dim=0), patch_grid

    def metadata(self) -> dict[str, object]:
        """Return a JSON-serializable description of this extractor configuration."""
        return {
            "name": "resnet18",
            "weights": self.weights_name,
            "layers": list(self.config.layers),
            "frozen": True,
            "image_size": self.config.image_size,
            "resize_mode": "bilinear_no_crop",
            "pool_kernel_size": self.config.pool_kernel_size,
            "align_mode": "bilinear",
            "align_target": "layer2",
            "embedding_dim": 384,
            "normalization": {
                "mean": list(self.config.mean),
                "std": list(self.config.std),
            },
        }
