"""Bayesian asymmetric clinical risk minimization and entropy-guided selective triage."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from src.core.config import CLASS_TO_IDX, CLINICAL_COST_MATRIX, PATHOLOGY_CLASSES


def bayes_minimum_risk_predict(
    probs: np.ndarray,
    cost_matrix: np.ndarray = CLINICAL_COST_MATRIX,
) -> tuple[np.ndarray, np.ndarray]:
    """Select y_hat = argmin_k sum_c C_{c, k} p_c(x) and return expected risks."""
    expected_risk = probs.astype(np.float64) @ cost_matrix.astype(np.float64)
    preds = np.argmin(expected_risk, axis=1).astype(np.int64)
    return preds, expected_risk


def evaluate_clinical_cost_decision(
    y_true: np.ndarray,
    probs: np.ndarray,
    cost_matrix: np.ndarray = CLINICAL_COST_MATRIX,
) -> list[dict[str, float | str]]:
    """Compare standard MAP argmax against Bayesian minimum-risk clinical thresholding."""
    map_preds = np.argmax(probs, axis=1)
    bayes_preds, _ = bayes_minimum_risk_predict(probs, cost_matrix=cost_matrix)

    rows = []
    for name, preds in (("MAP_Argmax", map_preds), ("Bayes_MinRisk", bayes_preds)):
        tot_cost = float(np.sum(cost_matrix[y_true, preds]))
        mean_cost = float(tot_cost / max(len(y_true), 1))
        polyp_idx = CLASS_TO_IDX["Polyp"]
        gerd_idx = CLASS_TO_IDX["Gerd"]
        polyp_rec = float(np.mean(preds[y_true == polyp_idx] == polyp_idx))
        gerd_rec = float(np.mean(preds[y_true == gerd_idx] == gerd_idx))

        y_abn = np.isin(y_true, PATHOLOGY_CLASSES)
        p_abn = np.isin(preds, PATHOLOGY_CLASSES)
        path_sens = float(np.mean(p_abn[y_abn])) if y_abn.any() else 0.0
        path_spec = float(np.mean(~p_abn[~y_abn])) if (~y_abn).any() else 0.0

        rows.append(
            {
                "decision_rule": name,
                "total_clinical_cost": tot_cost,
                "mean_clinical_cost": mean_cost,
                "f1_macro": float(f1_score(y_true, preds, average="macro")),
                "accuracy": float(accuracy_score(y_true, preds)),
                "polyp_recall": polyp_rec,
                "gerd_recall": gerd_rec,
                "pathology_sensitivity": path_sens,
                "pathology_specificity": path_spec,
            }
        )
    return rows


def compute_predictive_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute Shannon predictive entropy H(p) in nats for uncertainty deferral ranking."""
    p = np.clip(probs.astype(np.float64), 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def compute_risk_coverage_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    coverages: tuple[float, ...] = (1.0, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50),
) -> dict[str, Any]:
    """Compute selective accuracy, F1-macro, pathology sensitivity, and AURC over entropy deferral."""
    entropy = compute_predictive_entropy(probs)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true).astype(np.float64)
    order = np.argsort(entropy, kind="mergesort")  # Lowest entropy = highest certainty first
    sorted_correct = correct[order]
    n = len(y_true)

    # Fine grid for exact Area Under the Risk-Coverage Curve (AURC)
    k_grid = np.arange(1, n + 1)
    cum_err = np.cumsum(1.0 - sorted_correct) / k_grid
    aurc = float(np.mean(cum_err))

    rows: list[dict[str, float]] = []
    for cov in coverages:
        k = max(1, min(n, int(round(cov * n))))
        sel_idx = order[:k]
        y_sel = y_true[sel_idx]
        p_sel = preds[sel_idx]
        err = float(1.0 - np.mean(y_sel == p_sel))
        f1m = float(f1_score(y_sel, p_sel, average="macro", zero_division=0))

        y_abn = np.isin(y_sel, PATHOLOGY_CLASSES)
        p_abn = np.isin(p_sel, PATHOLOGY_CLASSES)
        sens = float(np.mean(p_abn[y_abn])) if y_abn.any() else 0.0

        rows.append(
            {
                "coverage": float(k / n),
                "deferral_rate": float(1.0 - k / n),
                "n_automated": float(k),
                "entropy_cutoff": float(entropy[sel_idx[-1]]),
                "selective_error": err,
                "selective_accuracy": float(1.0 - err),
                "selective_f1_macro": f1m,
                "selective_pathology_sensitivity": sens,
            }
        )

    return {"aurc": aurc, "curve": rows}
