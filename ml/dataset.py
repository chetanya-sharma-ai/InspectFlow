"""MVTec AD dataset loader with deterministic normal-only fit/calibration splitting.

Keeps the official test set strictly isolated for final evaluation only.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

from PIL import Image

SplitName = Literal["fit", "calibration", "test"]

DEFAULT_CATEGORY = "bottle"
VALID_SPLITS: tuple[SplitName, ...] = ("fit", "calibration", "test")
SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


@dataclass(frozen=True)
class SampleRecord:
    """Metadata describing a single MVTec AD image and optional ground-truth mask."""

    sample_id: str
    category: str
    split: SplitName
    label: int  # 0 = normal ("good"), 1 = anomalous
    defect_type: str
    image_path: Path
    mask_path: Path | None = None

    def __post_init__(self) -> None:
        if self.split not in VALID_SPLITS:
            raise ValueError(f"Invalid split {self.split!r}; expected one of {VALID_SPLITS}.")
        if self.label not in (0, 1):
            raise ValueError(f"Invalid label {self.label!r}; expected 0 (normal) or 1 (anomalous).")
        if self.split in ("fit", "calibration") and (self.label != 0 or self.defect_type != "good"):
            raise ValueError(
                f"Split {self.split!r} must contain only normal ('good') samples; "
                f"got label={self.label}, defect_type={self.defect_type!r}."
            )
        if self.label == 0 and self.mask_path is not None:
            raise ValueError("Normal samples must not have a ground-truth mask path.")


class MVTecDataset:
    """Lightweight image/mask reader backed by a list of SampleRecord entries."""

    def __init__(self, records: Sequence[SampleRecord]) -> None:
        self.records: list[SampleRecord] = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[index]
        return {
            "record": record,
            "image": self.load_image(index),
            "mask": self.load_mask(index),
        }

    def load_image(self, index: int) -> Image.Image:
        """Load the image at `index` as an RGB PIL Image."""
        record = self.records[index]
        with Image.open(record.image_path) as img:
            return img.convert("RGB")

    def load_mask(self, index: int) -> Image.Image | None:
        """Load the ground-truth anomaly mask as a grayscale ('L') PIL Image, if present."""
        record = self.records[index]
        if record.mask_path is None:
            return None
        with Image.open(record.mask_path) as mask:
            return mask.convert("L")

    def filter_split(self, split: SplitName) -> MVTecDataset:
        """Return a view containing only records belonging to the given split."""
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split {split!r}; expected one of {VALID_SPLITS}.")
        return MVTecDataset([r for r in self.records if r.split == split])


def _list_images(directory: Path) -> list[Path]:
    """Return sorted image files directly inside `directory`."""
    images = [
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    return sorted(images, key=lambda p: p.as_posix())


def _find_ground_truth_mask(ground_truth_dir: Path, defect_type: str, image_path: Path) -> Path:
    """Locate the matching `<stem>_mask.<ext>` file for a defective test image."""
    defect_gt_dir = ground_truth_dir / defect_type
    if not defect_gt_dir.is_dir():
        raise FileNotFoundError(
            f"Missing ground-truth directory for defect {defect_type!r}: {defect_gt_dir}"
        )

    expected_stem = f"{image_path.stem}_mask"
    for ext in SUPPORTED_IMAGE_EXTENSIONS:
        candidate = defect_gt_dir / f"{expected_stem}{ext}"
        if candidate.is_file():
            return candidate
    for candidate in sorted(defect_gt_dir.iterdir(), key=lambda p: p.as_posix()):
        if (
            candidate.is_file()
            and candidate.stem == expected_stem
            and candidate.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ):
            return candidate

    raise FileNotFoundError(
        f"Missing ground-truth mask for {image_path} in {defect_gt_dir} "
        f"(expected {expected_stem}.png)."
    )


def _make_sample_id(category: str, subset: str, defect_type: str, image_path: Path) -> str:
    return f"{category}/{subset}/{defect_type}/{image_path.stem}"


def split_normal_samples(
    normal_paths: Sequence[Path],
    calibration_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[Path], list[Path]]:
    """Deterministically split normal training images into disjoint fit and calibration lists.

    Inputs are sorted before shuffling so filesystem traversal order never affects the split.
    """
    if not (0.0 < calibration_fraction < 1.0):
        raise ValueError(
            f"calibration_fraction must be strictly between 0 and 1; got {calibration_fraction}."
        )

    ordered = sorted((Path(p) for p in normal_paths), key=lambda p: p.as_posix())
    if len(ordered) < 2:
        raise ValueError(
            f"Need at least 2 normal training images to create fit and calibration splits; "
            f"got {len(ordered)}."
        )

    rng = random.Random(seed)
    shuffled = list(ordered)
    rng.shuffle(shuffled)

    n_cal = round(len(shuffled) * calibration_fraction)
    n_cal = max(1, min(len(shuffled) - 1, n_cal))

    calibration_paths = sorted(shuffled[:n_cal], key=lambda p: p.as_posix())
    fit_paths = sorted(shuffled[n_cal:], key=lambda p: p.as_posix())
    return fit_paths, calibration_paths


def build_dataset_records(
    dataset_root: str | Path,
    category: str = DEFAULT_CATEGORY,
    calibration_fraction: float = 0.2,
    seed: int = 42,
) -> list[SampleRecord]:
    """Discover an MVTec AD category and build fit, calibration, and test records.

    Expected layout:
        <dataset_root>/<category>/
            train/good/*.png
            test/good/*.png
            test/<defect_type>/*.png
            ground_truth/<defect_type>/*_mask.png
    """
    root = Path(dataset_root).resolve()
    category_dir = root / category
    if not category_dir.is_dir():
        raise FileNotFoundError(
            f"MVTec AD category directory not found: {category_dir}. "
            f"Place the extracted '{category}' category there before running."
        )

    train_good_dir = category_dir / "train" / "good"
    if not train_good_dir.is_dir():
        raise FileNotFoundError(f"Missing normal training directory: {train_good_dir}")

    normal_train_paths = _list_images(train_good_dir)
    fit_paths, calibration_paths = split_normal_samples(
        normal_train_paths,
        calibration_fraction=calibration_fraction,
        seed=seed,
    )

    records: list[SampleRecord] = []
    for path in fit_paths:
        records.append(
            SampleRecord(
                sample_id=_make_sample_id(category, "train", "good", path),
                category=category,
                split="fit",
                label=0,
                defect_type="good",
                image_path=path,
                mask_path=None,
            )
        )

    for path in calibration_paths:
        records.append(
            SampleRecord(
                sample_id=_make_sample_id(category, "train", "good", path),
                category=category,
                split="calibration",
                label=0,
                defect_type="good",
                image_path=path,
                mask_path=None,
            )
        )

    test_dir = category_dir / "test"
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Missing official test directory: {test_dir}")

    ground_truth_dir = category_dir / "ground_truth"
    defect_dirs = sorted(
        (d for d in test_dir.iterdir() if d.is_dir()),
        key=lambda d: d.name,
    )
    if not defect_dirs:
        raise FileNotFoundError(f"No class subdirectories found under test directory: {test_dir}")

    test_count = 0
    for defect_dir in defect_dirs:
        defect_type = defect_dir.name
        images = _list_images(defect_dir)
        for image_path in images:
            test_count += 1
            if defect_type == "good":
                label = 0
                mask_path = None
            else:
                label = 1
                mask_path = _find_ground_truth_mask(ground_truth_dir, defect_type, image_path)

            records.append(
                SampleRecord(
                    sample_id=_make_sample_id(category, "test", defect_type, image_path),
                    category=category,
                    split="test",
                    label=label,
                    defect_type=defect_type,
                    image_path=image_path,
                    mask_path=mask_path,
                )
            )

    if test_count == 0:
        raise ValueError(f"No test images found under: {test_dir}")

    return records
