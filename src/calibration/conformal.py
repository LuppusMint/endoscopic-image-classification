"""Distribution-free Split Conformal Prediction (LAC and APS) for clinical set-valued triage."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.core.config import CLASSES, PATHOLOGY_CLASSES, RANDOM_SEED


def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        raise ValueError("Calibration score array must be non-empty.")
    q_level = float(np.ceil((n + 1) * (1.0 - alpha)) / float(n))
    if q_level >= 1.0:
        return float(np.max(scores))
    return float(np.quantile(scores, q_level, method="higher"))


class SplitConformalClassifier:
    """Split Conformal wrapper supporting LAC (1 - p_y) and APS (Romano et al., 2020)."""

    def __init__(self, method: str = "aps", randomized: bool = False, seed: int = RANDOM_SEED) -> None:
        if method not in ("lac", "aps"):
            raise ValueError(f"Unsupported conformal method: {method}")
        self.method = method
        self.randomized = bool(randomized)
        self.seed = int(seed)
        self.cal_scores_: np.ndarray = np.empty(0, dtype=np.float64)

    def _compute_scores(self, probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        p = np.clip(probs.astype(np.float64), 0.0, 1.0)
        p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        n = len(y_true)
        if self.method == "lac":
            return 1.0 - p[np.arange(n), y_true]

        rng = np.random.default_rng(self.seed)
        scores = np.empty(n, dtype=np.float64)
        for i in range(n):
            order = np.argsort(-p[i], kind="mergesort")
            sorted_p = p[i, order]
            rank_y = int(np.flatnonzero(order == y_true[i])[0])
            cum_mass = float(sorted_p[: rank_y + 1].sum())
            u = float(rng.uniform(0.0, 1.0)) if self.randomized else 0.0
            scores[i] = cum_mass - u * float(sorted_p[rank_y])
        return scores

    def fit(self, cal_probs: np.ndarray, cal_y: np.ndarray) -> "SplitConformalClassifier":
        self.cal_scores_ = self._compute_scores(cal_probs, cal_y)
        return self

    def predict_sets(self, test_probs: np.ndarray, alpha: float = 0.10) -> tuple[list[list[int]], float]:
        """Generate prediction sets C_alpha(x) guaranteeing marginal P(Y in C) >= 1 - alpha."""
        if self.cal_scores_.size == 0:
            raise RuntimeError("SplitConformalClassifier must be fit before predict_sets.")
        q_hat = _finite_sample_quantile(self.cal_scores_, alpha=alpha)
        p = np.clip(test_probs.astype(np.float64), 0.0, 1.0)
        p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-12)

        sets: list[list[int]] = []
        if self.method == "lac":
            for i in range(len(p)):
                cands = np.flatnonzero((1.0 - p[i]) <= q_hat).tolist()
                if not cands:
                    cands = [int(np.argmax(p[i]))]
                sets.append([int(c) for c in cands])
            return sets, q_hat

        rng = np.random.default_rng(self.seed + 1)
        for i in range(len(p)):
            order = np.argsort(-p[i], kind="mergesort")
            sorted_p = p[i, order]
            cum = np.cumsum(sorted_p)
            u = float(rng.uniform(0.0, 1.0)) if self.randomized else 0.0
            chosen: list[int] = []
            for j in range(len(order)):
                prev_cum = float(cum[j - 1]) if j > 0 else 0.0
                if prev_cum + (1.0 - u) * float(sorted_p[j]) <= q_hat:
                    chosen.append(int(order[j]))
                elif not chosen:
                    chosen.append(int(order[j]))
                    break
                else:
                    # Boundary inclusion in deterministic APS ensures conservative finite-sample guarantee
                    if prev_cum <= q_hat and not self.randomized:
                        chosen.append(int(order[j]))
                    break
            sets.append(chosen)
        return sets, q_hat

    def evaluate_alphas(
        self,
        test_probs: np.ndarray,
        test_y: np.ndarray,
        alphas: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20),
    ) -> list[dict[str, Any]]:
        """Evaluate empirical coverage, set size, singleton rate, and pathology coverage across alphas."""
        rows: list[dict[str, Any]] = []
        for alpha in alphas:
            pred_sets, q_hat = self.predict_sets(test_probs, alpha=alpha)
            covered = np.array([int(y) in s for y, s in zip(test_y, pred_sets)], dtype=bool)
            sizes = np.array([len(s) for s in pred_sets], dtype=np.float64)
            path_mask = np.isin(test_y, PATHOLOGY_CLASSES)

            class_cov = {}
            for c_idx, c_name in enumerate(CLASSES):
                cmask = test_y == c_idx
                class_cov[f"cov_{c_name}"] = float(covered[cmask].mean()) if cmask.any() else 0.0

            rows.append(
                {
                    "method": self.method.upper(),
                    "alpha": float(alpha),
                    "target_coverage": float(1.0 - alpha),
                    "q_hat": float(q_hat),
                    "empirical_coverage": float(covered.mean()),
                    "pathology_coverage": float(covered[path_mask].mean()) if path_mask.any() else 0.0,
                    "mean_set_size": float(sizes.mean()),
                    "singleton_rate": float(np.mean(sizes == 1.0)),
                    "ambiguous_rate_ge2": float(np.mean(sizes >= 2.0)),
                    **class_cov,
                }
            )
        return rows
