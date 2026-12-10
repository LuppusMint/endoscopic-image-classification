"""Endoscopic image RGB loading, FOV border cropping, and frame geometry diagnostics."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.core.config import CANONICAL_IMG_SIZE, FOV_BLACK_THRESHOLD, FOV_INSET_RATIO


def load_rgb_image(path: Path | str) -> np.ndarray:
    """Load an image from disk strictly in RGB uint8 channel order."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Unable to read image file: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def crop_endoscopic_fov(
    img_rgb: np.ndarray,
    black_threshold: int = FOV_BLACK_THRESHOLD,
    inset_ratio: float = FOV_INSET_RATIO,
    out_size: int = CANONICAL_IMG_SIZE,
) -> np.ndarray:
    """Detect non-black optical viewport, inset corners, center-square crop, and resize.

    Eliminates black framing borders and aspect-ratio acquisition shortcuts while preserving
    central mucosal morphology.
    """
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {img_rgb.shape}")

    h, w = img_rgb.shape[:2]
    fg_mask = img_rgb.max(axis=2) >= black_threshold
    ys, xs = np.nonzero(fg_mask)

    if len(ys) == 0 or len(xs) == 0:
        y0, y1, x0, x1 = 0, h, 0, w
    else:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1

    # Inset margins to remove rounded dark corners inside the active bounding box
    box_h = max(y1 - y0, 1)
    box_w = max(x1 - x0, 1)
    dy = int(round(box_h * inset_ratio))
    dx = int(round(box_w * inset_ratio))
    if box_h - 2 * dy >= 16 and box_w - 2 * dx >= 16:
        y0 += dy
        y1 -= dy
        x0 += dx
        x1 -= dx

    # Largest centered square inside the trimmed mucosal box
    crop_h = max(y1 - y0, 1)
    crop_w = max(x1 - x0, 1)
    side = min(crop_h, crop_w)
    cy = y0 + (crop_h - side) // 2
    cx = x0 + (crop_w - side) // 2
    square = img_rgb[cy : cy + side, cx : cx + side]

    if out_size > 0 and (square.shape[0] != out_size or square.shape[1] != out_size):
        return cv2.resize(square, (out_size, out_size), interpolation=cv2.INTER_CUBIC)
    return square


def compute_frame_geometry_features(
    img_rgb: np.ndarray,
    black_threshold: int = FOV_BLACK_THRESHOLD,
) -> np.ndarray:
    """Extract pure metadata/border confounding vector [width, height, aspect_ratio, black_frac]."""
    h, w = img_rgb.shape[:2]
    black_frac = float((img_rgb.max(axis=2) < black_threshold).mean())
    aspect = float(w) / max(float(h), 1.0)
    return np.array([float(w), float(h), aspect, black_frac], dtype=np.float32)


def compute_border_black_fraction(
    img_rgb: np.ndarray,
    black_threshold: int = FOV_BLACK_THRESHOLD,
) -> float:
    """Return fraction of pixels below black_threshold across the frame."""
    return float((img_rgb.max(axis=2) < black_threshold).mean())
