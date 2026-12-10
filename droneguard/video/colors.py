"""Deterministic dominant color estimation in HSV for detected object crops."""

from __future__ import annotations

from typing import Optional
import numpy as np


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


def _classify_hsv_pixel(h: float, s: float, v: float) -> str:
    """Map a single (H 0..360, S 0..1, V 0..1) tuple to text_parser color vocabulary."""
    if v < 0.22:
        return "black"
    if s < 0.22:
        if v > 0.78:
            return "white"
        if v > 0.58:
            return "silver"
        return "grey"

    if h < 15.0 or h >= 340.0:
        return "red"
    if h < 40.0:
        return "orange"
    if h < 70.0:
        return "yellow"
    if h < 165.0:
        return "green"
    if h < 260.0:
        return "blue"
    return "red"


def estimate_dominant_color(
    image: np.ndarray,
    bbox_norm: Optional[list[float]] = None,
    is_bgr: bool = False,
    label: Optional[str] = None,
) -> str:
    """Estimate dominant color name from a bounding box crop.

    For 'person', uses the upper 50% (torso/jacket region) with slight horizontal inset.
    For vehicles/other objects, uses the central 50% crop.
    """
    if image.size == 0:
        return "grey"

    h_img, w_img = image.shape[:2]
    if bbox_norm is not None:
        x1 = max(0, min(w_img - 1, int(bbox_norm[0] * w_img)))
        y1 = max(0, min(h_img - 1, int(bbox_norm[1] * h_img)))
        x2 = max(x1 + 1, min(w_img, int(bbox_norm[2] * w_img)))
        y2 = max(y1 + 1, min(h_img, int(bbox_norm[3] * h_img)))
    else:
        x1, y1, x2, y2 = 0, 0, w_img, h_img

    bw = x2 - x1
    bh = y2 - y1
    cx1 = x1 + bw // 4
    cx2 = max(cx1 + 1, x2 - bw // 4)
    if label == "person":
        cy1 = y1
        cy2 = max(cy1 + 1, y1 + bh // 2)
    else:
        cy1 = y1 + bh // 4
        cy2 = max(cy1 + 1, y2 - bh // 4)

    crop = image[cy1:cy2, cx1:cx2]
    if is_bgr:
        crop = crop[..., ::-1]

    h_arr, s_arr, v_arr = _rgb_to_hsv_arrays(crop)
    med_h = float(np.median(h_arr))
    med_s = float(np.median(s_arr))
    med_v = float(np.median(v_arr))
    return _classify_hsv_pixel(med_h, med_s, med_v)
