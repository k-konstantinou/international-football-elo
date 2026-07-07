"""
Sanity tests for the evaluation metrics: perfect and worst-case predictions
behave as expected, and RPS respects ordinal distance.
"""

import numpy as np

from predictor_cs.metrics import log_loss, brier_score, rps, accuracy, evaluate_all, LABELS


# LABELS = ["A", "D", "H"]
def _onehot(label):
    return [1.0 if l == label else 0.0 for l in LABELS]


def test_perfect_predictions():
    y_true = ["H", "A", "D"]
    y_prob = np.array([_onehot("H"), _onehot("A"), _onehot("D")])
    assert accuracy(y_true, y_prob) == 1.0
    assert np.isclose(brier_score(y_true, y_prob), 0.0)
    assert np.isclose(rps(y_true, y_prob), 0.0)
    assert log_loss(y_true, y_prob) < 1e-6


def test_accuracy_half():
    y_true = ["H", "H"]
    y_prob = np.array([_onehot("H"), _onehot("A")])
    assert accuracy(y_true, y_prob) == 0.5


def test_rps_penalizes_distant_miss_more():
    """Predicting a home win when the truth is an away win (2 categories off)
    should score worse under RPS than when the truth is a draw (1 off)."""
    home_win_pred = np.array([_onehot("H")])
    rps_far = rps(["A"], home_win_pred)   # predicted H, actual A (far)
    rps_near = rps(["D"], home_win_pred)  # predicted H, actual D (near)
    assert rps_far > rps_near


def test_evaluate_all_keys():
    y_true = ["H", "A", "D", "H"]
    y_prob = np.array([_onehot("H"), _onehot("A"), _onehot("D"), _onehot("H")])
    out = evaluate_all(y_true, y_prob)
    for key in ["log_loss", "brier_score", "rps", "ece", "roc_auc_ovr", "accuracy", "n"]:
        assert key in out
    assert out["n"] == 4
