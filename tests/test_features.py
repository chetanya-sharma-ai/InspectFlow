"""Focused unit tests for frozen ResNet-18 patch feature extraction (M2A)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights

from ml.features import (
    DEFAULT_WEIGHTS,
    FeatureExtractorConfig,
    ResNet18FeatureExtractor,
    preprocess_images,
    resolve_resnet18_weights,
)


def _make_textured_image(size: tuple[int, int] = (64, 64), seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_default_weights_are_explicit_enum() -> None:
    assert DEFAULT_WEIGHTS is ResNet18_Weights.IMAGENET1K_V1
    cfg = FeatureExtractorConfig()
    assert cfg.weights is ResNet18_Weights.IMAGENET1K_V1
    assert cfg.layers == ("layer2", "layer3")
    assert cfg.image_size == 224
    assert cfg.pool_kernel_size == 3


def test_resolve_resnet18_weights() -> None:
    w_enum, name_enum = resolve_resnet18_weights(ResNet18_Weights.IMAGENET1K_V1)
    assert w_enum is ResNet18_Weights.IMAGENET1K_V1
    assert name_enum == "IMAGENET1K_V1"

    w_str, name_str = resolve_resnet18_weights("imagenet1k_v1")
    assert w_str is ResNet18_Weights.IMAGENET1K_V1
    assert name_str == "IMAGENET1K_V1"

    w_none, name_none = resolve_resnet18_weights(None)
    assert w_none is None
    assert name_none == "NONE"

    with pytest.raises(ValueError, match="Unknown ResNet18 weights"):
        resolve_resnet18_weights("NOT_A_REAL_WEIGHT")

    with pytest.raises(TypeError, match="ResNet18_Weights"):
        resolve_resnet18_weights(123)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"image_size": 16}, "image_size"),
        ({"pool_kernel_size": 2}, "odd integer"),
        ({"pool_kernel_size": 0}, "odd integer"),
        ({"layers": ("layer1", "layer2")}, "Only layers="),
        ({"std": (0.2, 0.0, 0.2)}, "strictly positive"),
    ],
)
def test_feature_extractor_config_validation(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        FeatureExtractorConfig(**kwargs)  # type: ignore[arg-type]


def test_preprocess_images_resizes_and_normalizes() -> None:
    img = Image.new("L", (40, 30), color=128)
    batch = preprocess_images([img], image_size=64)
    assert batch.shape == (1, 3, 64, 64)
    assert batch.dtype == torch.float32
    assert torch.isfinite(batch).all()


def test_extractor_is_frozen_and_stays_eval() -> None:
    extractor = ResNet18FeatureExtractor(FeatureExtractorConfig(weights=None, image_size=64))
    assert not extractor.training
    assert all(not p.requires_grad for p in extractor.parameters())

    extractor.train(True)
    assert not extractor.training
    assert all(not m.training for m in extractor.modules())


def test_extract_feature_maps_and_aligned_patches_64() -> None:
    torch.manual_seed(0)
    extractor = ResNet18FeatureExtractor(
        FeatureExtractorConfig(weights=None, image_size=64, pool_kernel_size=3)
    )
    images = [_make_textured_image((80, 64), seed=1), _make_textured_image((64, 64), seed=2)]
    batch = preprocess_images(images, image_size=64)

    maps = extractor.extract_feature_maps(batch)
    assert set(maps.keys()) == {"layer2", "layer3"}
    assert maps["layer2"].shape == (2, 128, 8, 8)
    assert maps["layer3"].shape == (2, 256, 4, 4)

    embeddings, grid = extractor(batch)
    assert grid == (8, 8)
    assert embeddings.shape == (2, 64, 384)
    assert embeddings.dtype == torch.float32
    assert torch.isfinite(embeddings).all()

    from_imgs, grid_imgs = extractor.extract_from_images(images, batch_size=1)
    assert grid_imgs == (8, 8)
    assert from_imgs.shape == (2, 64, 384)
    assert torch.allclose(embeddings, from_imgs, atol=1e-6)


def test_pooling_changes_embeddings_preserving_grid() -> None:
    torch.manual_seed(7)
    base_extractor = ResNet18FeatureExtractor(
        FeatureExtractorConfig(weights=None, image_size=64, pool_kernel_size=1)
    )
    pooled_extractor = ResNet18FeatureExtractor(
        FeatureExtractorConfig(weights=None, image_size=64, pool_kernel_size=3)
    )
    pooled_extractor.load_state_dict(base_extractor.state_dict())

    batch = preprocess_images([_make_textured_image((64, 64), seed=3)], image_size=64)
    emb_unpooled, grid_a = base_extractor(batch)
    emb_pooled, grid_b = pooled_extractor(batch)

    assert grid_a == grid_b == (8, 8)
    assert emb_unpooled.shape == emb_pooled.shape == (1, 64, 384)
    assert not torch.allclose(emb_unpooled, emb_pooled)


def test_default_224_tensor_shapes() -> None:
    torch.manual_seed(0)
    extractor = ResNet18FeatureExtractor(
        FeatureExtractorConfig(weights=None, image_size=224, pool_kernel_size=3)
    )
    x = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
    maps = extractor.extract_feature_maps(x)
    assert maps["layer2"].shape == (1, 128, 28, 28)
    assert maps["layer3"].shape == (1, 256, 14, 14)

    emb, grid = extractor(x)
    assert grid == (28, 28)
    assert emb.shape == (1, 784, 384)
