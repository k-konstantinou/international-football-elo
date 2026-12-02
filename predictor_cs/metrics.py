"""
Evaluation metrics for 3-outcome (home win / draw / away win) match
predictions.

Every function here is generic: it takes true labels and a predicted
probability matrix, regardless of which model produced the predictions.
That's deliberate -- these same metrics should work unchanged whether the
predictions come from raw Elo, a logistic regression on top of Elo, or
something more elaborate later.

Class order is fixed as ["A", "D", "H"] (away win, draw, home win)
throughout this module because it's the natural ordinal order by goal
difference, and RPS specifically depends on that ordering.
"""

import numpy as np
from sklearn.metrics import log_loss as sk_log_loss
from sklearn.metrics import roc_auc_score

LABELS = ["A", "D", "H"]


def _to_one_hot(y_true, labels=LABELS) -> np.ndarray:
    label_to_idx = {label: i for i, label in enumerate(labels)}
    idx = np.array([label_to_idx[y] for y in y_true])
    one_hot = np.zeros((len(y_true), len(labels)))
    one_hot[np.arange(len(y_true)), idx] = 1.0
    return one_hot


def log_loss(y_true, y_prob, labels=LABELS) -> float:
    """Multiclass log loss (cross-entropy). Lower is better."""
    # Clip floating-point noise (e.g. -5.6e-17) to [0, 1]: newer scikit-learn
    # versions reject any probability below zero.
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    return sk_log_loss(y_true, y_prob, labels=labels)


def brier_score(y_true, y_prob, labels=LABELS) -> float:
    """Multiclass Brier score: mean squared error vs. one-hot outcome.

    Lower is better. Less harsh than log loss on confident wrong calls
    (no infinite penalty for predicting 0% on the actual outcome).
    """
    one_hot = _to_one_hot(y_true, labels)
    y_prob = np.asarray(y_prob)
    return float(np.mean(np.sum((y_prob - one_hot) ** 2, axis=1)))


def rps(y_true, y_prob, labels=LABELS) -> float:
    """Ranked Probability Score for ordinal 3-class outcomes.

    Unlike Brier score, RPS accounts for the fact that "predicted home win,
    actual away win" is a worse miss than "predicted home win, actual
    draw" -- it penalizes based on cumulative probability mass across the
    ordered categories. Lower is better. Standard metric in football
    forecasting literature (e.g. evaluating Dixon-Coles style models).
    """
    one_hot = _to_one_hot(y_true, labels)
    y_prob = np.asarray(y_prob)
    cum_pred = np.cumsum(y_prob, axis=1)
    cum_actual = np.cumsum(one_hot, axis=1)
    r = len(labels)
    # Sum over the first r-1 cumulative categories; the last is always 1-1=0.
    per_sample = np.sum((cum_pred[:, :-1] - cum_actual[:, :-1]) ** 2, axis=1) / (r - 1)
    return float(np.mean(per_sample))


def ece(y_true, y_prob, labels=LABELS, n_bins: int = 10) -> float:
    """Expected Calibration Error, top-1 (argmax confidence) variant.

    Bins predictions by the model's confidence in its top choice, and
    measures the average gap between confidence and actual accuracy within
    each bin, weighted by bin size. Answers "when the model says 70%, does
    it actually win about 70% of the time?" Lower is better; 0 is perfect
    calibration.
    """
    y_prob = np.asarray(y_prob)
    confidences = np.max(y_prob, axis=1)
    predictions = np.array([labels[i] for i in np.argmax(y_prob, axis=1)])
    correct = (predictions == np.asarray(y_true)).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    total_gap = 0.0

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (confidences > lo) & (confidences <= hi) if lo > 0 else (
            (confidences >= lo) & (confidences <= hi)
        )
        if not np.any(in_bin):
            continue
        bin_confidence = confidences[in_bin].mean()
        bin_accuracy = correct[in_bin].mean()
        total_gap += (in_bin.sum() / n) * abs(bin_confidence - bin_accuracy)

    return float(total_gap)


def roc_auc_ovr(y_true, y_prob, labels=LABELS) -> float:
    """Macro-averaged one-vs-rest ROC-AUC across the 3 classes.

    Measures discrimination (ranking ability), not calibration -- a model
    can score well here while still being miscalibrated, which is why this
    is reported alongside log loss / Brier / ECE rather than instead of them.
    Returns NaN if a class is entirely absent from y_true (AUC undefined).
    """
    y_prob = np.asarray(y_prob)
    present = set(y_true)
    if len(present) < len(labels):
        return float("nan")
    one_hot = _to_one_hot(y_true, labels)
    return float(roc_auc_score(one_hot, y_prob, average="macro", multi_class="ovr"))


def accuracy(y_true, y_prob, labels=LABELS) -> float:
    """Plain top-1 accuracy. Intuitive but not a proper scoring rule --
    report alongside the others, don't optimize against it alone."""
    y_prob = np.asarray(y_prob)
    predictions = np.array([labels[i] for i in np.argmax(y_prob, axis=1)])
    return float(np.mean(predictions == np.asarray(y_true)))


def evaluate_all(y_true, y_prob, labels=LABELS, n_bins: int = 10) -> dict:
    """Convenience wrapper: compute every metric at once."""
    return {
        "log_loss": log_loss(y_true, y_prob, labels),
        "brier_score": brier_score(y_true, y_prob, labels),
        "rps": rps(y_true, y_prob, labels),
        "ece": ece(y_true, y_prob, labels, n_bins),
        "roc_auc_ovr": roc_auc_ovr(y_true, y_prob, labels),
        "accuracy": accuracy(y_true, y_prob, labels),
        "n": len(y_true),
    }
