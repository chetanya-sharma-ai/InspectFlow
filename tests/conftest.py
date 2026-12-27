"""Shared synthetic MVTec AD fixture helpers for M1 tests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image


def write_rgb_image(path: Path, size: tuple[int, int] = (16, 16), color: tuple[int, int, int] = (128, 128, 128)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path)


def write_mask_image(path: Path, size: tuple[int, int] = (16, 16), value: int = 255) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, color=value).save(path)


def create_synthetic_mvtec_category(
    root: Path,
    category: str = "bottle",
    n_train_good: int = 10,
    n_test_good: int = 2,
    defects: dict[str, int] | None = None,
) -> Path:
    """Create a minimal MVTec AD directory tree with real tiny PNG images and masks."""
    if defects is None:
        defects = {"broken_large": 2, "contamination": 1}

    cat_dir = root / category
    for i in range(n_train_good):
        write_rgb_image(cat_dir / "train" / "good" / f"{i:03d}.png", color=(100 + i, 100, 100))

    for i in range(n_test_good):
        write_rgb_image(cat_dir / "test" / "good" / f"{i:03d}.png", color=(110, 110 + i, 110))

    for defect_type, count in defects.items():
        for i in range(count):
            write_rgb_image(
                cat_dir / "test" / defect_type / f"{i:03d}.png",
                color=(200, 50 + i, 50),
            )
            write_mask_image(
                cat_dir / "ground_truth" / defect_type / f"{i:03d}_mask.png",
                value=255,
            )

    return root


@pytest.fixture
def make_mvtec_category() -> Callable[..., Path]:
    """Return a factory that writes a synthetic MVTec AD category under a given root."""
    return create_synthetic_mvtec_category
