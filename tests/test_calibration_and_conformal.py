"""Mathematical invariant tests for Temperature/Vector scaling, ECE, and Split Conformal."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss

from src.calibration.conformal import SplitConformalClassifier
from src.calibration.metrics import compute_ece, compute_multiclass_brier
from src.calibration.scaling import TemperatureScaler, VectorScaler, _softmax


def test_temperature_scaling_reduces_overconfident_nll_and_ece() -> None:
    rng = np.random.default_rng(11)
    y = rng.integers(0, 4, size=600)
    # Construct deliberately overconfident logits (scaled by 4.0) with realistic noise
    logits = rng.normal(0.0, 1.5, size=(600, 4))
    logits[np.arange(600), y] += 2.2
    overconfident_logits = logits * 4.0

    uncal_p = _softmax(overconfident_logits)
    ts = TemperatureScaler().fit(overconfident_logits[:300], y[:300])
    cal_p = ts.predict_proba(overconfident_logits[300:])

    nll_before = log_loss(y[300:], uncal_p[300:])
    nll_after = log_loss(y[300:], cal_p)
    ece_before = compute_ece(y[300:], uncal_p[300:])
    ece_after = compute_ece(y[300:], cal_p)

    assert ts.temperature_ > 2.0
    assert nll_after < nll_before
    assert ece_after < ece_before
    assert 0.0 <= ece_after <= 1.0
    assert compute_multiclass_brier(y[300:], cal_p) < compute_multiclass_brier(y[300:], uncal_p[300:])

    vs = VectorScaler(l2_reg=1e-2).fit(overconfident_logits[:300], y[:300])
    vs_p = vs.predict_proba(overconfident_logits[300:])
    assert vs_p.shape == (300, 4)
    assert np.allclose(vs_p.sum(axis=1), 1.0, atol=1e-6)


def test_split_conformal_achieves_finite_sample_coverage_and_monotonicity() -> None:
    rng = np.random.default_rng(21)
    n = 1000
    y = rng.integers(0, 4, size=n)
    logits = rng.normal(0.0, 1.0, size=(n, 4))
    logits[np.arange(n), y] += 1.6
    probs = _softmax(logits)

    cal_p, cal_y = probs[:500], y[:500]
    test_p, test_y = probs[500:], y[500:]

    for method, rand_flag in (("lac", False), ("aps", True)):
        sc = SplitConformalClassifier(method=method, randomized=rand_flag).fit(cal_p, cal_y)
        res = sc.evaluate_alphas(test_p, test_y, alphas=(0.05, 0.10, 0.20))
        # Lower alpha requires higher target coverage -> larger or equal prediction sets
        assert res[0]["mean_set_size"] >= res[1]["mean_set_size"] >= res[2]["mean_set_size"]
        assert res[1]["mean_set_size"] < 2.2
        for row in res:
            # Allow modest finite-sample fluctuation bound at n=500
            assert row["empirical_coverage"] >= row["target_coverage"] - 0.04
