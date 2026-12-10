"""Leak-free StratifiedGroupKFold linear/kernel/GBDT probes and multimodal logit stackers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import lightgbm as lgb
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.core.config import RANDOM_SEED


@dataclass
class ProbeResult:
    """Out-of-fold, validation, and unlabeled test logits/probabilities for one model."""

    name: str
    family: str
    best_param: dict[str, Any]
    oof_logits: np.ndarray
    oof_probs: np.ndarray
    valid_logits: np.ndarray
    valid_probs: np.ndarray
    test_logits: np.ndarray
    test_probs: np.ndarray


def probs_to_centered_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Map probability simplex vectors to centered log-probabilities."""
    clipped = np.clip(probs.astype(np.float64), eps, 1.0 - eps)
    log_p = np.log(clipped)
    return (log_p - log_p.mean(axis=1, keepdims=True)).astype(np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64) - np.max(logits.astype(np.float64), axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.sum(e, axis=1, keepdims=True)).astype(np.float32)


def run_group_cv_probe(
    name: str,
    family: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    fold_ids: np.ndarray,
    X_valid: np.ndarray,
    X_test: np.ndarray,
    param_grid: list[dict[str, Any]],
    estimator_builder: Callable[[dict[str, Any]], Any],
) -> ProbeResult:
    """Fit and select probe hyperparameters strictly on StratifiedGroupKFold OOF F1-macro."""
    n_classes = int(y_train.max()) + 1
    unique_folds = sorted(int(f) for f in np.unique(fold_ids))

    best_f1 = -1.0
    best_cfg: dict[str, Any] = param_grid[0]
    best_oof_logits = np.zeros((len(y_train), n_classes), dtype=np.float32)
    best_valid_logits = np.zeros((len(X_valid), n_classes), dtype=np.float32)
    best_test_logits = np.zeros((len(X_test), n_classes), dtype=np.float32)

    for cfg in param_grid:
        oof_l = np.zeros((len(y_train), n_classes), dtype=np.float32)
        valid_l = np.zeros((len(X_valid), n_classes), dtype=np.float32)
        test_l = np.zeros((len(X_test), n_classes), dtype=np.float32)

        for fold in unique_folds:
            val_mask = fold_ids == fold
            tr_mask = ~val_mask
            est = estimator_builder(cfg)
            est.fit(X_train[tr_mask], y_train[tr_mask])

            if hasattr(est, "decision_function") and not isinstance(est, Pipeline):
                oof_l[val_mask] = est.decision_function(X_train[val_mask])
                valid_l += est.decision_function(X_valid) / float(len(unique_folds))
                test_l += est.decision_function(X_test) / float(len(unique_folds))
            elif hasattr(est, "predict_proba"):
                oof_l[val_mask] = probs_to_centered_logits(est.predict_proba(X_train[val_mask]))
                valid_l += probs_to_centered_logits(est.predict_proba(X_valid)) / float(len(unique_folds))
                test_l += probs_to_centered_logits(est.predict_proba(X_test)) / float(len(unique_folds))
            else:
                raise TypeError(f"Unsupported estimator interface: {type(est)}")

        preds = np.argmax(oof_l, axis=1)
        oof_f1 = float(f1_score(y_train, preds, average="macro"))
        if oof_f1 > best_f1:
            best_f1 = oof_f1
            best_cfg = cfg
            best_oof_logits = oof_l
            best_valid_logits = valid_l
            best_test_logits = test_l

    return ProbeResult(
        name=name,
        family=family,
        best_param=best_cfg,
        oof_logits=best_oof_logits,
        oof_probs=_softmax(best_oof_logits),
        valid_logits=best_valid_logits,
        valid_probs=_softmax(best_valid_logits),
        test_logits=best_test_logits,
        test_probs=_softmax(best_test_logits),
    )


def make_logreg_pipeline(cfg: dict[str, Any]) -> Pipeline:
    """L2-regularized multinomial logistic probe with optional PCA compression."""
    steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]
    if cfg.get("pca_dim"):
        steps.append(("pca", PCA(n_components=int(cfg["pca_dim"]), random_state=RANDOM_SEED)))
        steps.append(("post_scaler", StandardScaler()))
    steps.append(
        (
            "clf",
            LogisticRegression(
                C=float(cfg["C"]),
                max_iter=2000,
                class_weight=cfg.get("class_weight"),
                random_state=RANDOM_SEED,
            ),
        )
    )
    return Pipeline(steps)


def make_rbf_svm_pipeline(cfg: dict[str, Any]) -> Pipeline:
    """RBF-kernel SVM with Platt probability calibration inside fold."""
    steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]
    if cfg.get("pca_dim"):
        steps.append(("pca", PCA(n_components=int(cfg["pca_dim"]), random_state=RANDOM_SEED)))
        steps.append(("post_scaler", StandardScaler()))
    steps.append(
        (
            "clf",
            SVC(
                C=float(cfg["C"]),
                kernel="rbf",
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=RANDOM_SEED,
            ),
        )
    )
    return Pipeline(steps)


def make_lgbm_classifier(cfg: dict[str, Any]) -> Pipeline:
    """Regularized LightGBM gradient boosted decision trees for classical feature fusion."""
    steps: list[tuple[str, Any]] = []
    if cfg.get("pca_dim"):
        steps.append(("scaler", StandardScaler()))
        steps.append(("pca", PCA(n_components=int(cfg["pca_dim"]), random_state=RANDOM_SEED)))
    steps.append(
        (
            "clf",
            lgb.LGBMClassifier(
                n_estimators=int(cfg.get("n_estimators", 300)),
                learning_rate=float(cfg.get("learning_rate", 0.04)),
                num_leaves=int(cfg.get("num_leaves", 23)),
                subsample_for_bin=5000,
                min_child_samples=int(cfg.get("min_child_samples", 20)),
                colsample_bytree=0.7,
                subsample=0.8,
                subsample_freq=1,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=RANDOM_SEED,
                n_jobs=4,
                verbose=-1,
            ),
        )
    )
    return Pipeline(steps)
