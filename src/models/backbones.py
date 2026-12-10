"""Vision backbone loaders, TTA inference, and frozen foundation feature extractors."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn

from src.core.config import IMAGENET_MEAN, IMAGENET_STD


def _rgb_batch_to_tensor(images_rgb: list[np.ndarray], img_size: int) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    arr = np.empty((len(images_rgb), img_size, img_size, 3), dtype=np.float32)
    for idx, im in enumerate(images_rgb):
        resized = im if (im.shape[0] == img_size and im.shape[1] == img_size) else cv2.resize(
            im, (img_size, img_size), interpolation=cv2.INTER_CUBIC
        )
        arr[idx] = resized.astype(np.float32) / 255.0
    ten = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    return (ten - mean) / std


def build_legacy_efficientnet_b0(num_classes: int = 4, pretrained: bool = False) -> nn.Module:
    """Reconstruct exact EfficientNet-B0 classifier head architecture used in saved checkpoints."""
    model = timm.create_model("efficientnet_b0", pretrained=pretrained)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_classes))
    return model


def _forward_legacy_logits_and_emb(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    feats = model.forward_features(x)
    pooled = model.forward_head(feats, pre_logits=True)
    logits = model.classifier(pooled)
    return logits, pooled


def run_legacy_checkpoint_inference(
    images_rgb: list[np.ndarray],
    checkpoint_paths: Iterable[Path],
    img_size: int = 256,
    batch_size: int = 32,
    device: str = "cpu",
    use_tta: bool = True,
) -> dict[str, np.ndarray]:
    """Run deterministic inference across fold checkpoints returning no-TTA and 5-pass TTA outputs."""
    ckpt_list = list(checkpoint_paths)
    n_imgs = len(images_rgb)
    n_folds = len(ckpt_list)
    n_classes = 4

    logits_no_tta_folds = np.zeros((n_folds, n_imgs, n_classes), dtype=np.float32)
    logits_tta_folds = np.zeros((n_folds, n_imgs, n_classes), dtype=np.float32)
    probs_tta_folds = np.zeros((n_folds, n_imgs, n_classes), dtype=np.float32)
    emb_folds = np.zeros((n_imgs, 1280), dtype=np.float32)

    dev = torch.device(device)
    for f_idx, ckpt in enumerate(ckpt_list):
        model = build_legacy_efficientnet_b0(num_classes=n_classes, pretrained=False).to(dev)
        state = torch.load(ckpt, map_location=dev, weights_only=True)
        model.load_state_dict(state)
        model.eval()

        with torch.no_grad():
            for s in range(0, n_imgs, batch_size):
                e = min(s + batch_size, n_imgs)
                x = _rgb_batch_to_tensor(images_rgb[s:e], img_size=img_size).to(dev)

                views = (
                    [
                        x,
                        torch.flip(x, dims=[3]),
                        torch.flip(x, dims=[2]),
                        torch.rot90(x, k=1, dims=[2, 3]),
                        torch.flip(x, dims=[2, 3]),
                    ]
                    if use_tta
                    else [x]
                )
                view_logits = []
                for v_i, x_v in enumerate(views):
                    lg, emb = _forward_legacy_logits_and_emb(model, x_v)
                    view_logits.append(lg)
                    if v_i == 0:
                        logits_no_tta_folds[f_idx, s:e] = lg.cpu().numpy()
                        emb_folds[s:e] += emb.cpu().numpy() / float(n_folds)

                stacked_logits = torch.stack(view_logits, dim=0)
                logits_tta_folds[f_idx, s:e] = stacked_logits.mean(dim=0).cpu().numpy()
                probs_tta_folds[f_idx, s:e] = torch.softmax(stacked_logits, dim=2).mean(dim=0).cpu().numpy()

    return {
        "logits_no_tta_folds": logits_no_tta_folds,
        "logits_tta_folds": logits_tta_folds,
        "probs_tta_folds": probs_tta_folds,
        "logits_no_tta_mean": logits_no_tta_folds.mean(axis=0),
        "logits_tta_mean": logits_tta_folds.mean(axis=0),
        "probs_tta_mean": probs_tta_folds.mean(axis=0),
        "embeddings_mean": emb_folds,
    }


def extract_frozen_timm_embeddings(
    model_name: str,
    images_rgb: list[np.ndarray],
    img_size: int = 224,
    batch_size: int = 32,
    use_hflip_tta: bool = True,
    device: str = "cpu",
) -> np.ndarray:
    """Extract L2-normalized frozen ImageNet/DINOv2 embeddings from timm backbone."""
    dev = torch.device(device)
    create_kwargs = {"pretrained": True, "num_classes": 0}
    if "dinov2" in model_name or "vit" in model_name:
        create_kwargs["img_size"] = img_size
        create_kwargs["dynamic_img_size"] = True

    model = timm.create_model(model_name, **create_kwargs).to(dev)
    model.eval()

    n_imgs = len(images_rgb)
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, n_imgs, batch_size):
            e = min(s + batch_size, n_imgs)
            x = _rgb_batch_to_tensor(images_rgb[s:e], img_size=img_size).to(dev)
            feat = model(x)
            if use_hflip_tta:
                feat = 0.5 * (feat + model(torch.flip(x, dims=[3])))
            feat = torch.nn.functional.normalize(feat, p=2, dim=1)
            outputs.append(feat.cpu().numpy().astype(np.float32))

    return np.vstack(outputs).astype(np.float32, copy=False)
