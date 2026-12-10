"""Tests for Bayesian asymmetric clinical cost triage, Risk-Coverage AURC, and Grad-CAM."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.calibration.triage import (
    bayes_minimum_risk_predict,
    compute_risk_coverage_curve,
    evaluate_clinical_cost_decision,
)
from src.core.config import CLINICAL_COST_MATRIX
from src.explainability.gradcam import GradCAMExtractor, compute_border_attribution_ratio


def test_bayes_minimum_risk_reduces_asymmetric_clinical_cost() -> None:
    rng = np.random.default_rng(99)
    n = 1500
    probs = rng.dirichlet(np.array([1.2, 1.2, 1.2, 1.2]), size=n)
    # Sample labels from the calibrated posterior distribution so Bayes' theorem applies
    cdf = np.cumsum(probs, axis=1)
    u = rng.random((n, 1))
    y = np.argmax(cdf >= u, axis=1).astype(np.int64)

    preds, risk = bayes_minimum_risk_predict(probs, CLINICAL_COST_MATRIX)
    assert risk.shape == (n, 4)
    rows = {r["decision_rule"]: r for r in evaluate_clinical_cost_decision(y, probs, CLINICAL_COST_MATRIX)}
    assert rows["Bayes_MinRisk"]["mean_clinical_cost"] < rows["MAP_Argmax"]["mean_clinical_cost"]
    assert rows["Bayes_MinRisk"]["polyp_recall"] >= rows["MAP_Argmax"]["polyp_recall"]


def test_risk_coverage_monotonic_and_bounded_aurc() -> None:
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1], dtype=np.int64)
    # High-confidence predictions are accurate; low-confidence predictions are errors
    probs = np.array(
        [
            [0.95, 0.02, 0.02, 0.01],
            [0.02, 0.94, 0.02, 0.02],
            [0.01, 0.02, 0.95, 0.02],
            [0.01, 0.02, 0.02, 0.95],
            [0.90, 0.04, 0.03, 0.03],
            [0.03, 0.88, 0.05, 0.04],
            [0.04, 0.03, 0.89, 0.04],
            [0.05, 0.05, 0.05, 0.85],
            [0.25, 0.30, 0.25, 0.20],  # wrong (pred=1, true=0) with high entropy
            [0.32, 0.26, 0.22, 0.20],  # wrong (pred=0, true=1) with high entropy
        ],
        dtype=np.float64,
    )
    rc = compute_risk_coverage_curve(y, probs, coverages=(1.0, 0.80, 0.50))
    assert 0.0 <= rc["aurc"] <= 1.0
    by_cov = {round(r["coverage"], 2): r for r in rc["curve"]}
    assert by_cov[0.80]["selective_error"] == 0.0
    assert by_cov[1.00]["selective_error"] > 0.0


def test_gradcam_nonnegative_bounded_and_border_ratio() -> None:
    class TinyCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv_head = nn.Conv2d(3, 8, kernel_size=3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(8, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat = torch.relu(self.conv_head(x))
            return self.fc(self.pool(feat).flatten(1))

    model = TinyCNN()
    x = torch.randn(2, 3, 64, 64)
    cam_ext = GradCAMExtractor(model, target_layer=model.conv_head)
    try:
        cams = cam_ext.compute_batch_cam(x, out_size=(64, 64))
    finally:
        cam_ext.close()

    assert cams.shape == (2, 64, 64)
    assert np.all(cams >= 0.0) and np.all(cams <= 1.0 + 1e-6)

    # Pure border map must produce BAR = 1.0; pure center map must produce BAR = 0.0
    border_only = np.ones((100, 100), dtype=np.float32)
    border_only[10:90, 10:90] = 0.0
    center_only = np.zeros((100, 100), dtype=np.float32)
    center_only[25:75, 25:75] = 1.0
    assert np.isclose(compute_border_attribution_ratio(border_only, border_frac=0.10), 1.0)
    assert np.isclose(compute_border_attribution_ratio(center_only, border_frac=0.10), 0.0)
