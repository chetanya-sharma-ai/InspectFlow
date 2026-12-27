"""Thread-safe load-once model registry wrapping existing M2 ML artifacts."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.config import BackendSettings
from ml.calibration import load_threshold_metadata
from ml.memory_bank import MEMORY_BANK_FILENAME, METADATA_FILENAME
from ml.scoring import AnomalyScorer


class UnsupportedCategoryError(ValueError):
    """Raised when an inspection requests a category not configured in the backend."""


class ArtifactNotFoundError(RuntimeError):
    """Raised when required memory bank or threshold artifact files are missing."""


class ArtifactInvalidError(RuntimeError):
    """Raised when artifact metadata or checksums are corrupt or incompatible."""


@dataclass(frozen=True)
class LoadedModel:
    """In-memory scorer and validated calibrated threshold for one category."""

    category: str
    model_version: str
    scorer: Any
    threshold: float
    comparison_rule: str
    bank_metadata: dict[str, Any]
    threshold_metadata: dict[str, Any]

    def is_flagged(self, score: float) -> bool:
        if self.comparison_rule == "score_gt_threshold":
            return float(score) > self.threshold
        raise ValueError(f"Unsupported comparison_rule: {self.comparison_rule!r}.")


def build_model_version(bank_metadata: dict[str, Any], threshold_metadata: dict[str, Any]) -> str:
    """Construct a deterministic identifier from backbone name, bank checksum, and schema."""
    backbone_name = str(bank_metadata.get("backbone", {}).get("name", "unknown"))
    sha_prefix = str(bank_metadata.get("bank_sha256", ""))[:12] or "nosha"
    thr_ver = threshold_metadata.get("threshold_schema_version", 1)
    return f"{backbone_name}-{sha_prefix}-thr-v{thr_ver}"


class ModelRegistry:
    """Loads each category's scorer and calibrated threshold at most once per process."""

    def __init__(
        self,
        settings: BackendSettings,
        *,
        loader: Callable[[str], LoadedModel] | None = None,
    ) -> None:
        self.settings = settings
        self._loader = loader or self._default_load_model
        self._lock = threading.Lock()
        self._cache: dict[str, LoadedModel] = {}
        self._errors: dict[str, str] = {}

    def _validate_supported(self, category: str) -> str:
        normalized = category.strip().lower()
        if normalized not in self.settings.supported_categories:
            supported = ", ".join(self.settings.supported_categories)
            raise UnsupportedCategoryError(
                f"Unsupported category {category!r}. Supported categories: {supported}."
            )
        return normalized

    def _default_load_model(self, category: str) -> LoadedModel:
        bank_dir = self.settings.bank_dir(category)
        bank_file = bank_dir / MEMORY_BANK_FILENAME
        bank_meta_file = bank_dir / METADATA_FILENAME
        thr_file = self.settings.threshold_path(category)

        missing: list[Path] = [
            p for p in (bank_file, bank_meta_file, thr_file) if not p.is_file()
        ]
        if missing:
            missing_str = ", ".join(str(p) for p in missing)
            raise ArtifactNotFoundError(
                f"Missing required model artifacts for category {category!r}: {missing_str}."
            )

        try:
            scorer = AnomalyScorer.from_bank_dir(bank_dir, device=self.settings.device)
            thr_meta = load_threshold_metadata(
                thr_file,
                bank_metadata=scorer.metadata,
                expected_category=category,
            )
        except FileNotFoundError as exc:
            raise ArtifactNotFoundError(str(exc)) from exc
        except (ValueError, KeyError, json.JSONDecodeError, OSError) as exc:
            raise ArtifactInvalidError(
                f"Invalid or incompatible artifacts for category {category!r}: {exc}"
            ) from exc

        return LoadedModel(
            category=category,
            model_version=build_model_version(scorer.metadata, thr_meta),
            scorer=scorer,
            threshold=float(thr_meta["threshold"]),
            comparison_rule=str(thr_meta["comparison_rule"]),
            bank_metadata=scorer.metadata,
            threshold_metadata=thr_meta,
        )

    def get_model(self, category: str) -> LoadedModel:
        normalized = self._validate_supported(category)
        with self._lock:
            if normalized in self._cache:
                return self._cache[normalized]
            try:
                loaded = self._loader(normalized)
            except Exception as exc:
                self._errors[normalized] = str(exc)
                raise
            self._cache[normalized] = loaded
            self._errors.pop(normalized, None)
            return loaded

    def preload_all(self) -> None:
        """Best-effort preload of supported categories; errors are recorded for /health & /models."""
        for category in self.settings.supported_categories:
            try:
                self.get_model(category)
            except (ArtifactNotFoundError, ArtifactInvalidError):
                continue

    def loaded_categories(self) -> list[str]:
        with self._lock:
            return sorted(self._cache.keys())

    def has_errors(self) -> bool:
        with self._lock:
            return bool(self._errors)

    def list_models(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        with self._lock:
            cached = dict(self._cache)
            errors = dict(self._errors)

        for category in self.settings.supported_categories:
            if category in cached:
                m = cached[category]
                bb = m.bank_metadata.get("backbone", {})
                entries.append(
                    {
                        "category": category,
                        "status": "ready",
                        "loaded": True,
                        "model_version": m.model_version,
                        "threshold": m.threshold,
                        "comparison_rule": m.comparison_rule,
                        "bank_sha256": m.bank_metadata.get("bank_sha256"),
                        "backbone_name": bb.get("name"),
                        "backbone_weights": bb.get("weights"),
                        "image_size": bb.get("image_size"),
                        "detail": None,
                    }
                )
            elif category in errors:
                entries.append(
                    {
                        "category": category,
                        "status": "error",
                        "loaded": False,
                        "model_version": None,
                        "threshold": None,
                        "comparison_rule": None,
                        "bank_sha256": None,
                        "backbone_name": None,
                        "backbone_weights": None,
                        "image_size": None,
                        "detail": errors[category],
                    }
                )
            else:
                bank_ok = (
                    (self.settings.bank_dir(category) / MEMORY_BANK_FILENAME).is_file()
                    and (self.settings.bank_dir(category) / METADATA_FILENAME).is_file()
                    and self.settings.threshold_path(category).is_file()
                )
                entries.append(
                    {
                        "category": category,
                        "status": "available" if bank_ok else "missing_artifacts",
                        "loaded": False,
                        "model_version": None,
                        "threshold": None,
                        "comparison_rule": None,
                        "bank_sha256": None,
                        "backbone_name": None,
                        "backbone_weights": None,
                        "image_size": None,
                        "detail": None if bank_ok else "Required model or threshold artifact files not found.",
                    }
                )
        return entries
