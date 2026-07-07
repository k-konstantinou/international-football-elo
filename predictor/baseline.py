"""
Naive Elo-only probability baseline.

The Elo engine's `expected_home_score` is a single scalar (expected points
share: win=1, draw=0.5, loss=0), not a proper 3-way (home/draw/away)
probability distribution. This module turns it into one using the simplest
possible assumption -- a constant draw probability estimated from the
training fold -- so we have something to compute log loss / Brier / RPS
against and a floor for any future, more sophisticated model to beat.

This is intentionally naive: it ignores that draws are actually more
likely when teams are closely matched (small |elo_diff|) rather than a
fixed rate. Replacing this module with a real model (e.g. a multinomial
logistic regression on elo_diff, home advantage, etc.) is the natural next
step once this baseline is validated end-to-end.
"""

import numpy as np
import pandas as pd

DEFAULT_DRAW_RATE = 0.25  # rough historical fallback if a fold's training window is empty


def estimate_draw_rate(train_match_table: pd.DataFrame) -> float:
    if len(train_match_table) == 0:
        return DEFAULT_DRAW_RATE
    return float((train_match_table["result"] == "D").mean())


def add_naive_probabilities(match_table: pd.DataFrame, draw_rate: float) -> pd.DataFrame:
    """Attach p_away, p_draw, p_home columns derived from expected_home_score.

    expected_home_score = p_home + 0.5 * p_draw, so with p_draw fixed at
    `draw_rate`: p_home = expected_home_score - 0.5 * draw_rate, and
    p_away = 1 - p_home - p_draw. Clipped to keep valid probabilities in
    edge cases (extreme elo_diff pushing p_home outside [0, 1-draw_rate]).
    """
    out = match_table.copy()
    p_home = out["expected_home_score"] - 0.5 * draw_rate
    p_home = p_home.clip(lower=0.0, upper=1.0 - draw_rate)
    out["p_draw"] = draw_rate
    out["p_home"] = p_home
    out["p_away"] = 1.0 - out["p_home"] - out["p_draw"]
    return out


def probability_matrix(match_table_with_probs: pd.DataFrame) -> np.ndarray:
    """Return an (N, 3) array ordered [p_away, p_draw, p_home], matching
    metrics.LABELS = ["A", "D", "H"]."""
    return match_table_with_probs[["p_away", "p_draw", "p_home"]].to_numpy()
