"""Unit tests for corrected CIE LAB/HSV color pyramids, filterbank textons, and HOG."""

from __future__ import annotations

import numpy as np

from src.features.classical import (
    FilterbankTextonExtractor,
    extract_color_pyramid_features,
    extract_hog_features,
)


def test_color_pyramid_distinguishes_red_vs_blue_rgb_order() -> None:
    red_img = np.zeros((128, 128, 3), dtype=np.uint8)
    red_img[..., 0] = 220
    red_img[..., 1] = 30
    red_img[..., 2] = 30

    blue_img = np.zeros((128, 128, 3), dtype=np.uint8)
    blue_img[..., 0] = 30
    blue_img[..., 1] = 30
    blue_img[..., 2] = 220

    f_red = extract_color_pyramid_features(red_img, bins_per_channel=8, levels=(1, 2))
    f_blue = extract_color_pyramid_features(blue_img, bins_per_channel=8, levels=(1, 2))
    assert f_red.shape == f_blue.shape
    assert np.all(np.isfinite(f_red))
    # True RGB -> LAB b*/a* and HSV H channels differ markedly between pure red and pure blue
    assert np.linalg.norm(f_red - f_blue) > 1.0


def test_filterbank_texton_and_hog_descriptors() -> None:
    rng = np.random.default_rng(42)
    imgs = [rng.integers(20, 230, size=(256, 256, 3), dtype=np.uint8) for _ in range(6)]
    ext = FilterbankTextonExtractor(n_textons=8, levels=(1, 2), sample_stride=8)
    ext.fit_dictionary(imgs[:4])
    mat = ext.transform_batch(imgs[4:])

    # 1 + 4 = 5 spatial pyramid patches x 8 textons = 40 features; each patch histogram sums to 1
    assert mat.shape == (2, 40)
    assert np.all(np.isfinite(mat))
    for p_idx in range(5):
        patch_sums = mat[:, p_idx * 8 : (p_idx + 1) * 8].sum(axis=1)
        assert np.allclose(patch_sums, 1.0, atol=1e-5)

    hog_vec = extract_hog_features(imgs[0], img_size=256)
    assert hog_vec.ndim == 1 and len(hog_vec) > 100
    assert np.all(np.isfinite(hog_vec))
