"""
Validation metrics for the scoreline predictions themselves -- not just
the W/D/L probabilities collapsed from them. Answers a different question
than metrics.py: not "did we pick the right outcome category" but "how
good are the actual goal/scoreline predictions."
"""

import numpy as np
import pandas as pd

from predictor_cs.config import tournament_tier
from predictor_cs.scoreline import score_matrix, top_k_scorelines


def _clipped(value: int, max_goals: int) -> int:
    return int(min(value, max_goals))


def evaluate_scorelines(
    match_table: pd.DataFrame,
    model,
    max_goals: int,
    top_ks: tuple[int, ...] = (1, 3, 5),
) -> dict:
    """Evaluate scoreline predictions for every row in `match_table`
    (must have mu_home, mu_away, home_score, away_score, tournament
    columns).

    `model` is a fitted DixonColesModel -- passed rather than a bare rho
    scalar so each row can use its own tier-specific rho (see
    DixonColesModel.rho_for_tier) instead of one pooled value.

    Returns: mean negative log-likelihood of the actual scoreline, hit
    rate at each k in `top_ks` (was the actual scoreline in the model's
    top-k most likely?), and MAE/RMSE of expected vs. actual goals.
    """
    n = len(match_table)
    neg_log_probs = np.empty(n)
    hits = {k: np.zeros(n, dtype=bool) for k in top_ks}
    home_errors = np.empty(n)
    away_errors = np.empty(n)

    max_k = max(top_ks)

    for idx, row in enumerate(match_table.itertuples(index=False)):
        rho = model.rho_for_tier(tournament_tier(row.tournament))
        matrix = score_matrix(row.mu_home, row.mu_away, rho, max_goals)
        actual_home = _clipped(row.home_score, max_goals)
        actual_away = _clipped(row.away_score, max_goals)

        p_actual = matrix[actual_home, actual_away]
        neg_log_probs[idx] = -np.log(max(p_actual, 1e-12))

        top = top_k_scorelines(matrix, max_k)
        top_scorelines_by_k = [scoreline for scoreline, _ in top]
        for k in top_ks:
            hits[k][idx] = (actual_home, actual_away) in top_scorelines_by_k[:k]

        home_errors[idx] = row.home_score - row.mu_home
        away_errors[idx] = row.away_score - row.mu_away

    result = {
        "n": n,
        "mean_neg_log_likelihood": float(neg_log_probs.mean()),
        "home_goals_mae": float(np.abs(home_errors).mean()),
        "away_goals_mae": float(np.abs(away_errors).mean()),
        "home_goals_rmse": float(np.sqrt((home_errors ** 2).mean())),
        "away_goals_rmse": float(np.sqrt((away_errors ** 2).mean())),
    }
    for k in top_ks:
        result[f"hit_rate_top{k}"] = float(hits[k].mean())
    return result


def most_common_scoreline_baseline(
    train_match_table: pd.DataFrame, test_match_table: pd.DataFrame, max_goals: int
) -> float:
    """Hit-rate@1 for the naive baseline: always guess the single most
    frequent (clipped) scoreline seen in training data. Context for how
    much the model's per-match tailored prediction beats a fixed guess."""
    train_home = train_match_table["home_score"].clip(upper=max_goals).astype(int)
    train_away = train_match_table["away_score"].clip(upper=max_goals).astype(int)
    most_common = pd.Series(list(zip(train_home, train_away))).mode()[0]

    test_home = test_match_table["home_score"].clip(upper=max_goals).astype(int)
    test_away = test_match_table["away_score"].clip(upper=max_goals).astype(int)
    actual = list(zip(test_home, test_away))
    return float(np.mean([a == most_common for a in actual]))
