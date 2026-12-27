"""Environment-friendly configuration for the M3A FastAPI inference backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SUPPORTED_CATEGORIES: tuple[str, ...] = ("bottle",)
DEFAULT_MAX_UPLOAD_BYTES: int = 20 * 1024 * 1024  # 20 MiB


@dataclass(frozen=True)
class BackendSettings:
    """Paths and runtime limits for offline-trained artifact inference."""

    artifacts_root: Path = Path("artifacts")
    supported_categories: tuple[str, ...] = DEFAULT_SUPPORTED_CATEGORIES
    device: str = "cpu"
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
    preload_models: bool = True
    database_url: str | None = None

    def bank_dir(self, category: str) -> Path:
        return self.artifacts_root / "memory_banks" / category

    def threshold_path(self, category: str) -> Path:
        return self.artifacts_root / "thresholds" / category / "threshold.json"

    @classmethod
    def from_env(cls) -> BackendSettings:
        raw_root = os.getenv("INSPECTFLOW_ARTIFACTS_ROOT", "artifacts")
        raw_cats = os.getenv("INSPECTFLOW_CATEGORIES", "bottle")
        categories = tuple(c.strip() for c in raw_cats.split(",") if c.strip())
        if not categories:
            categories = DEFAULT_SUPPORTED_CATEGORIES
        device = os.getenv("INSPECTFLOW_DEVICE", "cpu").strip() or "cpu"
        max_bytes = int(os.getenv("INSPECTFLOW_MAX_UPLOAD_BYTES", str(DEFAULT_MAX_UPLOAD_BYTES)))
        preload = os.getenv("INSPECTFLOW_PRELOAD_MODELS", "1").strip().lower() not in (
            "0",
            "false",
            "no",
        )
        raw_db_url = os.getenv("DATABASE_URL")
        database_url = raw_db_url.strip() if raw_db_url and raw_db_url.strip() else None
        return cls(
            artifacts_root=Path(raw_root),
            supported_categories=categories,
            device=device,
            max_upload_bytes=max_bytes,
            preload_models=preload,
            database_url=database_url,
        )
