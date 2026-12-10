"""Refactored classical biomedical image descriptors with verified RGB channel ordering."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import loadmat
from skimage.feature import hog
from sklearn.cluster import MiniBatchKMeans

from src.core.config import CANONICAL_IMG_SIZE, FILTERBANK_PATH, RANDOM_SEED


def _spatial_grid_slices(height: int, width: int, levels: tuple[int, ...] = (1, 2)) -> list[tuple[slice, slice]]:
    slices: list[tuple[slice, slice]] = []
    for grid in levels:
        hs = np.linspace(0, height, grid + 1, dtype=int)
        ws = np.linspace(0, width, grid + 1, dtype=int)
        for r in range(grid):
            for c in range(grid):
                slices.append((slice(hs[r], hs[r + 1]), slice(ws[c], ws[c + 1])))
    return slices


def extract_color_pyramid_features(
    img_rgb: np.ndarray,
    bins_per_channel: int = 12,
    levels: tuple[int, ...] = (1, 2),
) -> np.ndarray:
    """Extract true CIE LAB + HSV spatial pyramid histograms and channel moments from an RGB image."""
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {img_rgb.shape}")

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h, w = img_rgb.shape[:2]
    patches = _spatial_grid_slices(h, w, levels=levels)

    feats: list[np.ndarray] = []
    for space_img in (lab, hsv):
        for rs, cs in patches:
            patch = space_img[rs, cs]
            for ch in range(3):
                vals = patch[..., ch].ravel()
                hist = np.histogram(vals, bins=bins_per_channel, range=(0, 256))[0].astype(np.float32)
                hist /= max(float(hist.sum()), 1.0)
                feats.append(hist)
            ch_float = patch.reshape(-1, 3).astype(np.float32) / 255.0
            feats.append(ch_float.mean(axis=0))
            feats.append(ch_float.std(axis=0))
    return np.concatenate(feats).astype(np.float32, copy=False)


class FilterbankTextonExtractor:
    """Multi-scale filterbank convolution + K-Means texton spatial pyramid descriptor."""

    def __init__(
        self,
        filterbank_path: Path = FILTERBANK_PATH,
        n_textons: int = 40,
        levels: tuple[int, ...] = (1, 2),
        sample_stride: int = 4,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.filterbank_path = Path(filterbank_path)
        self.n_textons = int(n_textons)
        self.levels = levels
        self.sample_stride = int(sample_stride)
        self.random_state = int(random_state)

        fb = np.asarray(loadmat(self.filterbank_path)["filterbank"], dtype=np.float32)
        # Shape: (out_channels, 1, kH, kW)
        self.kernels_ = torch.from_numpy(fb).permute(2, 0, 1).unsqueeze(1).contiguous()
        self.kmeans_: MiniBatchKMeans | None = None

    def compute_filter_responses(self, img_rgb: np.ndarray) -> np.ndarray:
        """Convolve grayscale frame with fixed filterbank returning (H, W, F) float32 responses."""
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        ten = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0)
        pad_h = self.kernels_.shape[2] // 2
        pad_w = self.kernels_.shape[3] // 2
        with torch.no_grad():
            padded = F.pad(ten, (pad_w, pad_w, pad_h, pad_h), mode="reflect")
            conv = F.conv2d(padded, self.kernels_)
        return conv[0].permute(1, 2, 0).numpy().astype(np.float32, copy=False)

    def fit_dictionary(self, train_rgb_images: list[np.ndarray]) -> "FilterbankTextonExtractor":
        """Fit texton dictionary strictly on training frames using strided spatial sampling."""
        sampled_pixels: list[np.ndarray] = []
        s = self.sample_stride
        for img_rgb in train_rgb_images:
            resp = self.compute_filter_responses(img_rgb)
            sub = resp[::s, ::s, :].reshape(-1, resp.shape[2])
            sampled_pixels.append(sub)
        X_pix = np.vstack(sampled_pixels)
        self.kmeans_ = MiniBatchKMeans(
            n_clusters=self.n_textons,
            batch_size=2048,
            n_init=5,
            random_state=self.random_state,
        ).fit(X_pix)
        return self

    def transform_single(self, img_rgb: np.ndarray) -> np.ndarray:
        """Map one RGB image onto normalized spatial-pyramid texton histograms."""
        if self.kmeans_ is None:
            raise RuntimeError("FilterbankTextonExtractor must be fit before transform_single.")
        resp = self.compute_filter_responses(img_rgb)
        h, w, f = resp.shape
        texton_ids = self.kmeans_.predict(resp.reshape(-1, f)).reshape(h, w)
        slices = _spatial_grid_slices(h, w, levels=self.levels)
        parts: list[np.ndarray] = []
        for rs, cs in slices:
            patch_ids = texton_ids[rs, cs].ravel()
            # Full inclusive upper bound range=(0, n_textons) avoids dropping final cluster
            hist = np.histogram(patch_ids, bins=self.n_textons, range=(0, self.n_textons))[0].astype(np.float32)
            hist /= max(float(hist.sum()), 1.0)
            parts.append(hist)
        return np.concatenate(parts).astype(np.float32, copy=False)

    def transform_batch(self, rgb_images: list[np.ndarray]) -> np.ndarray:
        return np.vstack([self.transform_single(im) for im in rgb_images]).astype(np.float32, copy=False)


def extract_hog_features(
    img_rgb: np.ndarray,
    img_size: int = CANONICAL_IMG_SIZE,
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (32, 32),
    cells_per_block: tuple[int, int] = (3, 3),
) -> np.ndarray:
    """Extract normalized Histogram of Oriented Gradients shape descriptor from RGB image."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    if gray.shape[0] != img_size or gray.shape[1] != img_size:
        gray = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
    vec = hog(
        gray,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        feature_vector=True,
    )
    return vec.astype(np.float32, copy=False)


def extract_classical_feature_suite(
    train_rgb: list[np.ndarray],
    valid_rgb: list[np.ndarray],
    test_rgb: list[np.ndarray],
    train_labels: np.ndarray,
    texton_fit_per_class: int = 50,
) -> dict[str, dict[str, np.ndarray]]:
    """Extract LAB/HSV color pyramid, filterbank texton, HOG, and concatenated feature blocks."""
    rng = np.random.default_rng(RANDOM_SEED)
    fit_indices: list[int] = []
    for cls_id in np.unique(train_labels):
        cls_idx = np.flatnonzero(train_labels == cls_id)
        take = min(texton_fit_per_class, len(cls_idx))
        chosen = rng.choice(cls_idx, size=take, replace=False)
        fit_indices.extend(chosen.tolist())

    texton_ext = FilterbankTextonExtractor().fit_dictionary([train_rgb[i] for i in fit_indices])

    def _run_split(imgs: list[np.ndarray]) -> dict[str, np.ndarray]:
        color_mat = np.vstack([extract_color_pyramid_features(im) for im in imgs]).astype(np.float32)
        texton_mat = texton_ext.transform_batch(imgs).astype(np.float32)
        hog_mat = np.vstack([extract_hog_features(im) for im in imgs]).astype(np.float32)
        combined = np.hstack([color_mat, texton_mat, hog_mat]).astype(np.float32)
        return {
            "color": color_mat,
            "texton": texton_mat,
            "hog": hog_mat,
            "all": combined,
        }

    return {
        "train": _run_split(train_rgb),
        "valid": _run_split(valid_rgb),
        "test": _run_split(test_rgb),
    }
