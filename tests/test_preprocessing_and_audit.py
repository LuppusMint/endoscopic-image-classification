"""Unit tests for FOV border cropping, RGB geometry, perceptual dHash, and group splits."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from src.data.audit import cluster_dhash_components, compute_dhash_64
from src.data.preprocessing import (
    compute_border_black_fraction,
    compute_frame_geometry_features,
    crop_endoscopic_fov,
)


def test_fov_crop_removes_synthetic_black_border() -> None:
    # Create 549x510 synthetic frame with 30px pure-black perimeter and bright mucosal core
    img = np.zeros((510, 549, 3), dtype=np.uint8)
    img[40:470, 50:500, 0] = 200
    img[40:470, 50:500, 1] = 110
    img[40:470, 50:500, 2] = 95

    raw_bf = compute_border_black_fraction(img)
    assert raw_bf > 0.25

    cropped = crop_endoscopic_fov(img, black_threshold=15, inset_ratio=0.08, out_size=256)
    assert cropped.shape == (256, 256, 3)
    assert compute_border_black_fraction(cropped) == 0.0

    geom = compute_frame_geometry_features(cropped)
    assert np.allclose(geom[:3], [256.0, 256.0, 1.0])


def test_dhash_clustering_and_leak_free_group_kfold() -> None:
    rng = np.random.default_rng(7)
    base = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
    near_copy = np.clip(base.astype(np.int16) + rng.integers(-2, 3, size=base.shape), 0, 255).astype(np.uint8)
    distinct = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)

    h1 = compute_dhash_64(base)
    h2 = compute_dhash_64(near_copy)
    h3 = compute_dhash_64(distinct)

    groups = cluster_dhash_components(np.array([h1, h2, h3, h1], dtype=np.uint64), max_hamming=4)
    assert groups[0] == groups[1] == groups[3]

    # Verify StratifiedGroupKFold never separates grouped items
    all_groups = np.repeat(np.arange(15), 2)
    y = np.tile(np.array([0, 1, 2]), 10)
    sgkf = StratifiedGroupKFold(n_splits=5)
    for tr_idx, va_idx in sgkf.split(np.zeros(len(y)), y, groups=all_groups):
        assert set(all_groups[tr_idx]).isdisjoint(set(all_groups[va_idx]))
