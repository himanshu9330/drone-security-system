"""Deterministic HSV flame and low-saturation smoke heuristic (cheap second opinion)."""

from __future__ import annotations

from typing import Optional
import numpy as np

from droneguard.config import HazardHeuristicConfig
from droneguard.schema import ObservedObject


def _rgb_to_hsv_arrays(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert uint8 RGB image (H, W, 3) to H (0..360), S (0..1), V (0..1)."""
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cmax = np.max(arr, axis=-1)
    cmin = np.min(arr, axis=-1)
    diff = cmax - cmin

    h = np.zeros_like(cmax)
    mask = diff > 1e-6

    r_mask = mask & (cmax == r)
    g_mask = mask & (cmax == g)
    b_mask = mask & (cmax == b)

    h[r_mask] = (60.0 * ((g[r_mask] - b[r_mask]) / diff[r_mask])) % 360.0
    h[g_mask] = (60.0 * ((b[g_mask] - r[g_mask]) / diff[g_mask]) + 120.0) % 360.0
    h[b_mask] = (60.0 * ((r[b_mask] - g[b_mask]) / diff[b_mask]) + 240.0) % 360.0

    s = np.where(cmax > 1e-6, diff / np.where(cmax > 1e-6, cmax, 1.0), 0.0)
    v = cmax
    return h, s, v


def detect_hazards_heuristic(
    image: np.ndarray,
    cfg: Optional[HazardHeuristicConfig] = None,
    is_bgr: bool = False,
) -> list[ObservedObject]:
    """Detect flame or large low-saturation smoke regions from pixel HSV statistics.

    Returns ObservedObject entries with source='heuristic' and confidence <= 0.5.
    A small orange vest or marker will NOT trigger the flame mask because of
    minimum area and brightness thresholds.
    """
    if image.size == 0:
        return []

    h_cfg = cfg if cfg is not None else HazardHeuristicConfig()
    rgb = image[..., ::-1] if is_bgr else image
    h_arr, s_arr, v_arr = _rgb_to_hsv_arrays(rgb)
    total_pixels = float(h_arr.size)

    # Flame: bright, highly saturated red/orange-yellow region covering >= flame_min_fraction
    flame_mask = (
        ((h_arr <= h_cfg.flame_max_hue) | (h_arr >= 340.0))
        & (s_arr >= h_cfg.flame_min_sat)
        & (v_arr >= h_cfg.flame_min_val)
    )
    flame_frac = float(np.sum(flame_mask)) / total_pixels

    # Smoke: large low-saturation, mid-brightness grey haze region
    smoke_mask = (
        (s_arr <= h_cfg.smoke_max_sat)
        & (v_arr >= h_cfg.smoke_min_val)
        & (v_arr <= h_cfg.smoke_max_val)
    )
    smoke_frac = float(np.sum(smoke_mask)) / total_pixels

    detected: list[ObservedObject] = []
    if flame_frac >= h_cfg.flame_min_fraction:
        conf = min(h_cfg.max_confidence, round(0.35 + flame_frac, 3))
        detected.append(
            ObservedObject(
                label="fire",
                zone="unknown",
                confidence=conf,
                source="heuristic",
                activity=f"flame_mask={flame_frac:.2%}",
            )
        )
    if smoke_frac >= h_cfg.smoke_min_fraction:
        conf = min(h_cfg.max_confidence, round(0.30 + smoke_frac * 0.5, 3))
        detected.append(
            ObservedObject(
                label="smoke",
                zone="unknown",
                confidence=conf,
                source="heuristic",
                activity=f"smoke_mask={smoke_frac:.2%}",
            )
        )
    return detected
