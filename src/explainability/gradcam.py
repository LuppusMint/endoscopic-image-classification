"""Cohort-level Grad-CAM attribution and border-shortcut energy quantification."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import kruskal, mannwhitneyu

from src.core.config import CLASSES, IMAGENET_MEAN, IMAGENET_STD
from src.models.backbones import build_legacy_efficientnet_b0


class GradCAMExtractor:
    """Single-layer Grad-CAM extractor compatible with timm CNNs (conv_head target)."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        del module, inp
        self._activations = out
        if out.requires_grad:
            out.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad

    def compute_batch_cam(
        self,
        x: torch.Tensor,
        target_classes: torch.Tensor | None = None,
        out_size: tuple[int, int] = (256, 256),
    ) -> np.ndarray:
        """Compute normalized positive Grad-CAM saliency maps of shape (B, out_H, out_W)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if target_classes is None:
            target_classes = torch.argmax(logits, dim=1)

        selected = logits.gather(1, target_classes.view(-1, 1)).sum()
        selected.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks failed to capture activations/gradients.")

        weights = torch.mean(self._gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self._activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam_up = F.interpolate(cam, size=out_size, mode="bilinear", align_corners=False).squeeze(1)

        cam_np = cam_up.detach().cpu().numpy().astype(np.float32)
        max_vals = np.maximum(cam_np.reshape(len(cam_np), -1).max(axis=1), 1e-8)
        return cam_np / max_vals[:, None, None]

    def close(self) -> None:
        self._fwd_handle.remove()


def compute_border_attribution_ratio(cam_map: np.ndarray, border_frac: float = 0.10) -> float:
    """Compute share of positive Grad-CAM saliency falling inside the outer perimeter ring."""
    h, w = cam_map.shape
    dh = max(1, int(round(h * border_frac)))
    dw = max(1, int(round(w * border_frac)))
    mask = np.ones((h, w), dtype=bool)
    mask[dh : h - dh, dw : w - dw] = False
    tot = float(cam_map.sum())
    if tot <= 1e-8:
        return 0.0
    return float(cam_map[mask].sum() / tot)


def compute_cohort_gradcam_statistics(
    images_rgb: list[np.ndarray],
    y_true: np.ndarray,
    checkpoint_paths: Iterable[Path],
    img_size: int = 256,
    batch_size: int = 16,
    heatmap_grid: int = 32,
    device: str = "cpu",
) -> dict[str, Any]:
    """Compute ensemble-averaged cohort heatmaps (no raw imagery retained) and border ratios."""
    ckpt_list = list(checkpoint_paths)
    n_imgs = len(images_rgb)
    n_folds = len(ckpt_list)
    dev = torch.device(device)

    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1).to(dev)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1).to(dev)

    arr = np.empty((n_imgs, img_size, img_size, 3), dtype=np.float32)
    for idx, im in enumerate(images_rgb):
        resized = im if (im.shape[0] == img_size and im.shape[1] == img_size) else cv2.resize(
            im, (img_size, img_size), interpolation=cv2.INTER_CUBIC
        )
        arr[idx] = resized.astype(np.float32) / 255.0
    x_all = (torch.from_numpy(arr).permute(0, 3, 1, 2).to(dev) - mean) / std

    cam_accum = np.zeros((n_imgs, heatmap_grid, heatmap_grid), dtype=np.float64)
    bar_accum = np.zeros(n_imgs, dtype=np.float64)

    for ckpt in ckpt_list:
        model = build_legacy_efficientnet_b0(num_classes=4, pretrained=False).to(dev)
        model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
        extractor = GradCAMExtractor(model, target_layer=model.conv_head)
        try:
            for s in range(0, n_imgs, batch_size):
                e = min(s + batch_size, n_imgs)
                xb = x_all[s:e]
                cam_full = extractor.compute_batch_cam(xb, out_size=(img_size, img_size))
                for k_i in range(e - s):
                    bar_accum[s + k_i] += compute_border_attribution_ratio(cam_full[k_i]) / float(n_folds)
                    small = cv2.resize(cam_full[k_i], (heatmap_grid, heatmap_grid), interpolation=cv2.INTER_AREA)
                    cam_accum[s + k_i] += small / float(n_folds)
        finally:
            extractor.close()

    per_class_heatmaps: dict[str, list[list[float]]] = {}
    per_class_bar: dict[str, dict[str, float]] = {}
    for c_idx, c_name in enumerate(CLASSES):
        cmask = y_true == c_idx
        mean_map = cam_accum[cmask].mean(axis=0)
        # Normalize mean class surface cleanly for cross-class comparison
        per_class_heatmaps[c_name] = np.round(mean_map, 5).tolist()
        bars_c = bar_accum[cmask]
        per_class_bar[c_name] = {
            "n": int(cmask.sum()),
            "bar_mean": float(bars_c.mean()),
            "bar_std": float(bars_c.std()),
            "bar_median": float(np.median(bars_c)),
            "bar_p90": float(np.quantile(bars_c, 0.90)),
        }

    # Hypothesis tests: does Border Attribution Ratio differ across classes (Polyp Normal vs others)?
    groups = [bar_accum[y_true == c_i] for c_i in range(len(CLASSES))]
    kw_stat, kw_p = kruskal(*groups)
    pn_idx = CLASSES.index("Polyp Normal")
    other_bars = bar_accum[y_true != pn_idx]
    pn_bars = bar_accum[y_true == pn_idx]
    mw_stat, mw_p = mannwhitneyu(pn_bars, other_bars, alternative="two-sided")

    return {
        "heatmap_grid": heatmap_grid,
        "overall_bar_mean": float(bar_accum.mean()),
        "overall_bar_std": float(bar_accum.std()),
        "kruskal_stat": float(kw_stat),
        "kruskal_p_value": float(kw_p),
        "polyp_normal_vs_others_mannwhitney_u": float(mw_stat),
        "polyp_normal_vs_others_p_value": float(mw_p),
        "per_class_bar": per_class_bar,
        "per_class_mean_heatmaps": per_class_heatmaps,
    }
