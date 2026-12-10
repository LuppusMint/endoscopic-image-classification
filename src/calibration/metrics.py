"""Multi-class, calibration, hierarchical clinical, and paired statistical metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.core.config import CLASSES, LOWER_GI_CLASSES, PATHOLOGY_CLASSES, RANDOM_SEED, UPPER_GI_CLASSES


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Compute top-label Expected Calibration Error (ECE) over equal-width confidence bins."""
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    n = max(len(y_true), 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / float(n)) * abs(float(acc[in_bin].mean()) - float(conf[in_bin].mean()))
    return float(ece)


def compute_multiclass_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute multi-class Brier score sum_c (p_c - y_c)^2 averaged across samples."""
    n_classes = probs.shape[1]
    onehot = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs.astype(np.float64) - onehot) ** 2, axis=1)))


def compute_reliability_bins(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    """Compute bin-wise confidence, empirical accuracy, and counts for reliability diagrams."""
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    rows: list[dict[str, float]] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        in_bin = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        cnt = int(in_bin.sum())
        rows.append(
            {
                "bin_low": lo,
                "bin_high": hi,
                "count": float(cnt),
                "mean_conf": float(conf[in_bin].mean()) if cnt > 0 else 0.5 * (lo + hi),
                "empirical_acc": float(acc[in_bin].mean()) if cnt > 0 else float("nan"),
            }
        )
    return rows


def evaluate_multiclass_predictions(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Compute comprehensive multi-class, calibration, hierarchical GI, and screening metrics."""
    probs_safe = np.clip(probs.astype(np.float64), 1e-12, 1.0)
    probs_safe /= probs_safe.sum(axis=1, keepdims=True)
    preds = np.argmax(probs_safe, axis=1)
    n_classes = probs_safe.shape[1]

    cm = confusion_matrix(y_true, preds, labels=list(range(n_classes)))
    prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(
        y_true, preds, labels=list(range(n_classes)), zero_division=0
    )

    onehot = np.eye(n_classes, dtype=np.float64)[y_true]
    roc_ovr = float(roc_auc_score(onehot, probs_safe, multi_class="ovr", average="macro"))
    pr_ovr = float(average_precision_score(onehot, probs_safe, average="macro"))

    # Hierarchical anatomical compartment decomposition
    true_lower = np.isin(y_true, LOWER_GI_CLASSES)
    pred_lower = np.isin(preds, LOWER_GI_CLASSES)
    site_acc = float(np.mean(true_lower == pred_lower))

    errors = preds != y_true
    n_errors = int(errors.sum())
    intra_site_err = int(np.sum(errors & (true_lower == pred_lower)))
    cross_site_err = n_errors - intra_site_err

    # Binary pathology screening: Abnormal = {Gerd, Polyp} vs Normal
    y_abn = np.isin(y_true, PATHOLOGY_CLASSES).astype(int)
    p_abn = probs_safe[:, list(PATHOLOGY_CLASSES)].sum(axis=1)
    pred_abn = (p_abn >= 0.5).astype(int)
    tp = int(np.sum((y_abn == 1) & (pred_abn == 1)))
    fn = int(np.sum((y_abn == 1) & (pred_abn == 0)))
    tn = int(np.sum((y_abn == 0) & (pred_abn == 0)))
    fp = int(np.sum((y_abn == 0) & (pred_abn == 1)))

    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)

    per_class = {}
    for c_idx, c_name in enumerate(CLASSES):
        per_class[c_name] = {
            "precision": float(prec_c[c_idx]),
            "recall": float(rec_c[c_idx]),
            "f1": float(f1_c[c_idx]),
            "support": int(sup_c[c_idx]),
            "roc_auc": float(roc_auc_score(onehot[:, c_idx], probs_safe[:, c_idx])),
            "pr_auc": float(average_precision_score(onehot[:, c_idx], probs_safe[:, c_idx])),
        }

    return {
        "f1_macro": float(f1_score(y_true, preds, average="macro")),
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "cohen_kappa": float(cohen_kappa_score(y_true, preds)),
        "mcc": float(matthews_corrcoef(y_true, preds)),
        "nll": float(log_loss(y_true, probs_safe, labels=list(range(n_classes)))),
        "brier_score": compute_multiclass_brier(y_true, probs_safe),
        "ece_15": compute_ece(y_true, probs_safe, n_bins=15),
        "roc_auc_ovr": roc_ovr,
        "pr_auc_ovr": pr_ovr,
        "site_accuracy": site_acc,
        "n_errors": n_errors,
        "intra_site_errors": intra_site_err,
        "cross_site_errors": cross_site_err,
        "pathology_sensitivity": float(sens),
        "pathology_specificity": float(spec),
        "pathology_ppv": float(ppv),
        "pathology_npv": float(npv),
        "pathology_roc_auc": float(roc_auc_score(y_abn, p_abn)),
        "pathology_pr_auc": float(average_precision_score(y_abn, p_abn)),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "upper_gi_labels": list(UPPER_GI_CLASSES),
    }


def bootstrap_f1_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = RANDOM_SEED,
) -> tuple[float, float, float]:
    """Compute F1-macro point estimate and percentile bootstrap 95% CI."""
    preds = np.argmax(probs, axis=1)
    point = float(f1_score(y_true, preds, average="macro"))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[b] = float(f1_score(y_true[idx], preds[idx], average="macro", zero_division=0))
    return point, float(np.quantile(boot, alpha / 2.0)), float(np.quantile(boot, 1.0 - alpha / 2.0))


def holm_bonferroni_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Apply step-down Holm-Bonferroni multiple-hypothesis p-value adjustment."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p, kind="stable")
    adj_sorted = np.empty(m, dtype=np.float64)
    run_max = 0.0
    for r, idx in enumerate(order):
        val = min(1.0, p[idx] * float(m - r))
        run_max = max(run_max, val)
        adj_sorted[r] = run_max
    out = np.empty(m, dtype=np.float64)
    out[order] = adj_sorted
    return out


def stuart_maxwell_test(preds_a: np.ndarray, preds_b: np.ndarray, n_classes: int = 4) -> dict[str, float]:
    """Compute Stuart-Maxwell chi-square test of marginal homogeneity between two classifiers."""
    mat = confusion_matrix(preds_a, preds_b, labels=list(range(n_classes))).astype(np.float64)
    row_sum = mat.sum(axis=1)
    col_sum = mat.sum(axis=0)
    d = (row_sum - col_sum)[:-1]
    s_mat = mat + mat.T
    cov = np.diag(row_sum + col_sum) - s_mat
    cov_red = cov[:-1, :-1]
    if np.linalg.matrix_rank(cov_red) < n_classes - 1:
        stat = float(d @ np.linalg.pinv(cov_red) @ d)
    else:
        stat = float(d @ np.linalg.solve(cov_red, d))
    p_val = float(chi2.sf(max(stat, 0.0), df=n_classes - 1))
    return {"stuart_maxwell_stat": stat, "stuart_maxwell_p": p_val}


def paired_model_comparison(
    ref_name: str,
    ref_probs: np.ndarray,
    baselines: dict[str, np.ndarray],
    y_true: np.ndarray,
    n_boot: int = 2000,
    seed: int = RANDOM_SEED,
) -> list[dict[str, Any]]:
    """Run paired bootstrap F1-macro difference, exact McNemar test, and Holm-Bonferroni correction."""
    ref_preds = np.argmax(ref_probs, axis=1)
    ref_correct = ref_preds == y_true
    ref_f1 = float(f1_score(y_true, ref_preds, average="macro"))
    n = len(y_true)
    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n, size=(n_boot, n))

    rows: list[dict[str, Any]] = []
    mcnemar_ps: list[float] = []
    f1_ps: list[float] = []

    for base_name, base_probs in baselines.items():
        base_preds = np.argmax(base_probs, axis=1)
        base_correct = base_preds == y_true
        base_f1 = float(f1_score(y_true, base_preds, average="macro"))

        n10 = int(np.sum(ref_correct & (~base_correct)))  # Ref right, Base wrong
        n01 = int(np.sum((~ref_correct) & base_correct))  # Ref wrong, Base right
        n_disc = n10 + n01
        p_mc = float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0

        diffs = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            idx = boot_indices[b]
            f1_r = float(f1_score(y_true[idx], ref_preds[idx], average="macro", zero_division=0))
            f1_b = float(f1_score(y_true[idx], base_preds[idx], average="macro", zero_division=0))
            diffs[b] = f1_r - f1_b

        delta_f1 = ref_f1 - base_f1
        ci_lo = float(np.quantile(diffs, 0.025))
        ci_hi = float(np.quantile(diffs, 0.975))
        p_f1 = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
        p_f1 = min(1.0, max(p_f1, 1.0 / float(n_boot)))

        sm = stuart_maxwell_test(ref_preds, base_preds, n_classes=ref_probs.shape[1])
        mcnemar_ps.append(p_mc)
        f1_ps.append(p_f1)
        rows.append(
            {
                "reference": ref_name,
                "baseline": base_name,
                "delta_f1_macro": delta_f1,
                "delta_f1_ci95_low": ci_lo,
                "delta_f1_ci95_high": ci_hi,
                "mcnemar_ref_right_base_wrong": n10,
                "mcnemar_ref_wrong_base_right": n01,
                "mcnemar_p_raw": p_mc,
                "bootstrap_f1_p_raw": p_f1,
                **sm,
            }
        )

    adj_mc = holm_bonferroni_adjust(mcnemar_ps)
    adj_f1 = holm_bonferroni_adjust(f1_ps)
    for row, pm, pf in zip(rows, adj_mc, adj_f1):
        row["mcnemar_p_holm"] = float(pm)
        row["bootstrap_f1_p_holm"] = float(pf)
    return rows
