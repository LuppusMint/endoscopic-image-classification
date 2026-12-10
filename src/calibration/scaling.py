"""Post-hoc multi-class probability calibration (Temperature and Vector Scaling)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import log_loss


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64) - np.max(logits.astype(np.float64), axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


class TemperatureScaler:
    """Single-parameter Guo et al. (2017) temperature scaling minimizing OOF NLL."""

    def __init__(self, bounds: tuple[float, float] = (0.1, 10.0)) -> None:
        self.bounds = bounds
        self.temperature_: float = 1.0

    def fit(self, logits: np.ndarray, y_true: np.ndarray) -> "TemperatureScaler":
        logits_64 = np.asarray(logits, dtype=np.float64)
        n_classes = logits_64.shape[1]

        def nll_fn(temp: float) -> float:
            probs = _softmax(logits_64 / temp)
            return float(log_loss(y_true, probs, labels=list(range(n_classes))))

        res = minimize_scalar(nll_fn, bounds=self.bounds, method="bounded")
        self.temperature_ = float(res.x)
        return self

    def transform_logits(self, logits: np.ndarray) -> np.ndarray:
        return (np.asarray(logits, dtype=np.float64) / self.temperature_).astype(np.float64)

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return _softmax(self.transform_logits(logits))


class VectorScaler:
    """Regularized diagonal vector temperature + bias scaling w * z + b."""

    def __init__(self, l2_reg: float = 1e-2) -> None:
        self.l2_reg = float(l2_reg)
        self.weights_: np.ndarray = np.empty(0, dtype=np.float64)
        self.bias_: np.ndarray = np.empty(0, dtype=np.float64)

    def fit(self, logits: np.ndarray, y_true: np.ndarray) -> "VectorScaler":
        z = np.asarray(logits, dtype=np.float64)
        n, k = z.shape
        onehot = np.eye(k, dtype=np.float64)[y_true]
        x0 = np.concatenate([np.ones(k, dtype=np.float64), np.zeros(k, dtype=np.float64)])

        def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:k]
            b = params[k:]
            scaled = z * w[None, :] + b[None, :]
            p = _softmax(scaled)
            nll = -np.sum(onehot * np.log(np.clip(p, 1e-12, 1.0))) / float(n)
            reg = 0.5 * self.l2_reg * float(np.sum((w - 1.0) ** 2) + np.sum(b ** 2))
            diff = (p - onehot) / float(n)
            grad_w = np.sum(diff * z, axis=0) + self.l2_reg * (w - 1.0)
            grad_b = np.sum(diff, axis=0) + self.l2_reg * b
            return float(nll + reg), np.concatenate([grad_w, grad_b])

        res = minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B")
        self.weights_ = res.x[:k].copy()
        self.bias_ = res.x[k:].copy()
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        z = np.asarray(logits, dtype=np.float64)
        return _softmax(z * self.weights_[None, :] + self.bias_[None, :])
