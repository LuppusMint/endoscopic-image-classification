"""Forensic data audit: resolution shortcuts, perceptual dHash clustering, and group splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.core.config import (
    CLASS_TO_IDX,
    CLASSES,
    DATASET_DIR,
    DHASH_HAMMING_THRESHOLD,
    N_FOLDS,
    RANDOM_SEED,
)
from src.core.provenance import compute_sha256
from src.data.preprocessing import compute_border_black_fraction, crop_endoscopic_fov, load_rgb_image

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compute_dhash_64(img_rgb: np.ndarray) -> int:
    """Compute 64-bit horizontal difference perceptual hash on an RGB frame."""
    gray = cv2.resize(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (gray[:, :-1] > gray[:, 1:]).astype(np.uint64).ravel()
    val = np.uint64(0)
    for b in bits:
        val = (val << np.uint64(1)) | b
    return int(val)


def cluster_dhash_components(
    dhashes: np.ndarray,
    max_hamming: int = DHASH_HAMMING_THRESHOLD,
) -> np.ndarray:
    """Cluster 64-bit perceptual hashes into connected components via Hamming threshold."""
    n = len(dhashes)
    hashes = np.asarray(dhashes, dtype=np.uint64)
    parent = np.arange(n, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    chunk = 256
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        xor_mat = hashes[s:e, None] ^ hashes[None, :]
        dists = _POPCOUNT_LUT[xor_mat.view(np.uint8).reshape(e - s, n, 8)].sum(axis=2)
        rows, cols = np.nonzero(dists <= max_hamming)
        for r_loc, c in zip(rows.tolist(), cols.tolist()):
            g_i = s + r_loc
            if g_i < c:
                union(g_i, c)

    roots = np.array([find(i) for i in range(n)], dtype=np.int32)
    _, compact = np.unique(roots, return_inverse=True)
    return compact.astype(np.int32)


@dataclass
class ForensicAuditResult:
    """Runtime dataset splits, clean perceptual groups, and strictly aggregate summaries."""

    train_paths: list[Path]
    train_labels: np.ndarray
    train_groups: np.ndarray
    train_group_folds: np.ndarray
    valid_paths: list[Path]
    valid_labels: np.ndarray
    valid_clean_mask: np.ndarray
    test_paths: list[Path]
    raw_meta_train: np.ndarray
    raw_meta_valid: np.ndarray
    post_meta_train: np.ndarray
    post_meta_valid: np.ndarray
    resolution_crosstab: pd.DataFrame
    border_stats_df: pd.DataFrame
    summary: dict[str, Any]


def run_forensic_dataset_audit(dataset_dir: Path = DATASET_DIR) -> ForensicAuditResult:
    """Audit all train, valid, and test images for shortcuts, SHA/dHash duplicates, and fold leakage."""
    train_df = pd.read_csv(dataset_dir / "train" / "train.csv")
    valid_df = pd.read_csv(dataset_dir / "valid" / "valid.csv")
    test_paths = sorted((dataset_dir / "test").glob("*.jpg"), key=lambda p: p.name)

    train_paths = [dataset_dir / "train" / f for f in train_df["Images"].tolist()]
    valid_paths = [dataset_dir / "valid" / f for f in valid_df["Images"].tolist()]
    train_labels = np.array([CLASS_TO_IDX[lbl] for lbl in train_df["Labels"].tolist()], dtype=np.int64)
    valid_labels = np.array([CLASS_TO_IDX[lbl] for lbl in valid_df["Labels"].tolist()], dtype=np.int64)

    all_paths = train_paths + valid_paths + test_paths
    n_tr, n_va, n_te = len(train_paths), len(valid_paths), len(test_paths)
    split_tags = (["train"] * n_tr) + (["valid"] * n_va) + (["test"] * n_te)

    shas: list[str] = []
    dhashes = np.zeros(len(all_paths), dtype=np.uint64)
    raw_meta = np.zeros((len(all_paths), 4), dtype=np.float32)
    post_meta = np.zeros((len(all_paths), 4), dtype=np.float32)
    res_labels: list[str] = []

    for idx, p in enumerate(all_paths):
        shas.append(compute_sha256(p))
        img_rgb = load_rgb_image(p)
        h, w = img_rgb.shape[:2]
        res_labels.append(f"{w}x{h}")
        dhashes[idx] = compute_dhash_64(img_rgb)
        raw_bf = compute_border_black_fraction(img_rgb)
        raw_meta[idx] = [float(w), float(h), float(w) / max(float(h), 1.0), raw_bf]

        cropped = crop_endoscopic_fov(img_rgb)
        post_bf = compute_border_black_fraction(cropped)
        post_meta[idx] = [256.0, 256.0, 1.0, post_bf]

    # Exact SHA-256 duplicates
    sha_series = pd.Series(shas)
    sha_split_map: dict[str, list[str]] = {}
    for sha_val, sp in zip(shas, split_tags):
        sha_split_map.setdefault(sha_val, []).append(sp)
    dup_sha_groups = {k: v for k, v in sha_split_map.items() if len(v) > 1}

    # Exact dHash and Hamming <= 4 near-duplicate clustering across all splits
    exact_groups = cluster_dhash_components(dhashes, max_hamming=0)
    near_groups = cluster_dhash_components(dhashes, max_hamming=DHASH_HAMMING_THRESHOLD)

    train_groups = near_groups[:n_tr]
    valid_groups = near_groups[n_tr : n_tr + n_va]
    train_group_set = set(train_groups.tolist())
    valid_clean_mask = np.array([g not in train_group_set for g in valid_groups.tolist()], dtype=bool)

    # Quantify leakage in legacy StratifiedKFold vs clean StratifiedGroupKFold
    legacy_skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    legacy_folds = np.full(n_tr, -1, dtype=np.int32)
    for f, (_, va_i) in enumerate(legacy_skf.split(np.zeros(n_tr), train_labels)):
        legacy_folds[va_i] = f

    train_exact = exact_groups[:n_tr]
    exact_counts = pd.Series(train_exact).value_counts()
    dup_exact_ids = exact_counts[exact_counts > 1].index.tolist()
    legacy_exact_cross = sum(1 for gid in dup_exact_ids if len(set(legacy_folds[train_exact == gid])) > 1)

    near_counts = pd.Series(train_groups).value_counts()
    dup_near_ids = near_counts[near_counts > 1].index.tolist()
    legacy_near_cross = sum(1 for gid in dup_near_ids if len(set(legacy_folds[train_groups == gid])) > 1)

    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    clean_folds = np.full(n_tr, -1, dtype=np.int32)
    for f, (_, va_i) in enumerate(sgkf.split(np.zeros(n_tr), train_labels, groups=train_groups)):
        clean_folds[va_i] = f
    clean_near_cross = sum(1 for gid in dup_near_ids if len(set(clean_folds[train_groups == gid])) > 1)
    assert clean_near_cross == 0

    # Resolution x Class contingency (train + valid combined and per split)
    ct_train = pd.crosstab(
        pd.Series([CLASSES[y] for y in train_labels], name="Class"),
        pd.Series(res_labels[:n_tr], name="Resolution"),
    )
    chi2_tr, p_tr, dof_tr, _ = chi2_contingency(ct_train.to_numpy())
    n_tr_tot = int(ct_train.to_numpy().sum())
    min_dim = max(min(ct_train.shape) - 1, 1)
    cramers_v_tr = float(np.sqrt(chi2_tr / (n_tr_tot * min_dim)))

    ct_valid = pd.crosstab(
        pd.Series([CLASSES[y] for y in valid_labels], name="Class"),
        pd.Series(res_labels[n_tr : n_tr + n_va], name="Resolution"),
    )
    chi2_va, p_va, _, _ = chi2_contingency(ct_valid.to_numpy())
    cramers_v_va = float(np.sqrt(chi2_va / (int(ct_valid.to_numpy().sum()) * max(min(ct_valid.shape) - 1, 1))))

    ct_out = ct_train.reset_index().melt(id_vars="Class", var_name="Resolution", value_name="Train_Count")
    va_melt = ct_valid.reset_index().melt(id_vars="Class", var_name="Resolution", value_name="Valid_Count")
    resolution_crosstab = ct_out.merge(va_melt, on=["Class", "Resolution"], how="outer").fillna(0)
    resolution_crosstab["Train_Count"] = resolution_crosstab["Train_Count"].astype(int)
    resolution_crosstab["Valid_Count"] = resolution_crosstab["Valid_Count"].astype(int)

    # Pre-crop vs Post-crop border black_frac statistics by class
    border_rows = []
    for sp_name, y_vec, rm, pm in (
        ("train", train_labels, raw_meta[:n_tr], post_meta[:n_tr]),
        ("valid", valid_labels, raw_meta[n_tr : n_tr + n_va], post_meta[n_tr : n_tr + n_va]),
    ):
        for c_idx, c_name in enumerate(CLASSES):
            mask = y_vec == c_idx
            border_rows.append(
                {
                    "split": sp_name,
                    "class": c_name,
                    "n": int(mask.sum()),
                    "raw_black_frac_mean": float(rm[mask, 3].mean()),
                    "raw_black_frac_std": float(rm[mask, 3].std()),
                    "post_crop_black_frac_mean": float(pm[mask, 3].mean()),
                    "post_crop_black_frac_std": float(pm[mask, 3].std()),
                }
            )
    border_stats_df = pd.DataFrame(border_rows)

    # Cross-split near-duplicate counts
    near_split_map: dict[int, set[str]] = {}
    for gid, sp in zip(near_groups.tolist(), split_tags):
        near_split_map.setdefault(int(gid), set()).add(sp)

    summary = {
        "counts": {
            "n_train": n_tr,
            "n_valid": n_va,
            "n_valid_clean_deduplicated": int(valid_clean_mask.sum()),
            "n_valid_near_dup_with_train": int((~valid_clean_mask).sum()),
            "n_test": n_te,
            "n_total": len(all_paths),
        },
        "class_distribution": {
            "train": {CLASSES[i]: int((train_labels == i).sum()) for i in range(len(CLASSES))},
            "valid": {CLASSES[i]: int((valid_labels == i).sum()) for i in range(len(CLASSES))},
        },
        "resolution_shortcut_test": {
            "train_chi2": float(chi2_tr),
            "train_dof": int(dof_tr),
            "train_p_value": float(p_tr),
            "train_cramers_v": cramers_v_tr,
            "valid_chi2": float(chi2_va),
            "valid_p_value": float(p_va),
            "valid_cramers_v": cramers_v_va,
            "polyp_normal_549x510_train_pct": float(
                ct_train.loc["Polyp Normal", "549x510"] / max(ct_train.loc["Polyp Normal"].sum(), 1) * 100.0
            ),
            "polyp_normal_549x510_valid_pct": float(
                ct_valid.loc["Polyp Normal", "549x510"] / max(ct_valid.loc["Polyp Normal"].sum(), 1) * 100.0
            ),
        },
        "duplicate_audit": {
            "unique_sha256_count": int(sha_series.nunique()),
            "exact_sha256_dup_groups": len(dup_sha_groups),
            "exact_sha256_cross_train_valid": sum(1 for s in dup_sha_groups.values() if "train" in s and "valid" in s),
            "exact_sha256_cross_train_test": sum(1 for s in dup_sha_groups.values() if "train" in s and "test" in s),
            "dhash_threshold_hamming": DHASH_HAMMING_THRESHOLD,
            "near_dup_groups_within_train": len(dup_near_ids),
            "near_dup_groups_cross_train_valid": sum(1 for s in near_split_map.values() if {"train", "valid"}.issubset(s)),
            "near_dup_groups_cross_train_test": sum(1 for s in near_split_map.values() if {"train", "test"}.issubset(s)),
            "legacy_skf_exact_dup_cross_fold_groups": int(legacy_exact_cross),
            "legacy_skf_near_dup_cross_fold_groups": int(legacy_near_cross),
            "clean_sgkf_near_dup_cross_fold_groups": int(clean_near_cross),
        },
    }

    return ForensicAuditResult(
        train_paths=train_paths,
        train_labels=train_labels,
        train_groups=train_groups,
        train_group_folds=clean_folds,
        valid_paths=valid_paths,
        valid_labels=valid_labels,
        valid_clean_mask=valid_clean_mask,
        test_paths=test_paths,
        raw_meta_train=raw_meta[:n_tr],
        raw_meta_valid=raw_meta[n_tr : n_tr + n_va],
        post_meta_train=post_meta[:n_tr],
        post_meta_valid=post_meta[n_tr : n_tr + n_va],
        resolution_crosstab=resolution_crosstab,
        border_stats_df=border_stats_df,
        summary=summary,
    )
