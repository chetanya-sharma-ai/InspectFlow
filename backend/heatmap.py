"""Lightweight PNG heatmap renderer for anomaly maps (NumPy + Pillow only)."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

# Four-stop high-contrast scientific ramp: dark blue -> cyan -> yellow -> red.
_STOPS = np.array([0.0, 0.35, 0.70, 1.0], dtype=np.float32)
_COLORS = np.array(
    [
        [16.0, 32.0, 96.0],
        [0.0, 180.0, 216.0],
        [255.0, 214.0, 10.0],
        [220.0, 38.0, 38.0],
    ],
    dtype=np.float32,
)


def render_heatmap_png_bytes(
    heatmap: np.ndarray,
    *,
    vmin: float = 0.0,
    vmax: float | None = None,
    min_vmax: float = 1e-6,
) -> tuple[bytes, float, float]:
    """Colorize a 2D float anomaly map into PNG bytes.

    Returns ``(png_bytes, norm_min, norm_max)``. When ``vmax`` is omitted,
    scales linearly over ``[vmin, max(heatmap.max(), vmin + min_vmax)]``.
    """
    if heatmap.ndim != 2 or heatmap.shape[0] < 1 or heatmap.shape[1] < 1:
        raise ValueError(f"Expected non-empty 2D heatmap; got shape {heatmap.shape}.")
    if not np.isfinite(heatmap).all():
        raise ValueError("Heatmap contains non-finite values.")

    arr = np.asarray(heatmap, dtype=np.float32)
    norm_min = float(vmin)
    raw_max = float(arr.max()) if vmax is None else float(vmax)
    norm_max = max(raw_max, norm_min + float(min_vmax))

    normalized = np.clip((arr - norm_min) / (norm_max - norm_min), 0.0, 1.0)
    rgb = np.empty((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
    for ch in range(3):
        rgb[:, :, ch] = np.clip(
            np.round(np.interp(normalized, _STOPS, _COLORS[:, ch])),
            0.0,
            255.0,
        ).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue(), norm_min, norm_max
