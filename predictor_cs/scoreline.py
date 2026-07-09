"""
Turns a pair of expected goals (mu_home, mu_away) into a full scoreline
probability matrix -- independent Poisson for each team's goal count,
with the Dixon-Coles low-score correlation correction applied to the four
cells where it matters (0-0, 1-0, 0-1, 1-1). This is what unlocks
correct-score / most-likely-scoreline output, not just W/D/L.
"""

import numpy as np
from scipy.stats import poisson


def dc_tau(i: int, j: int, mu_home: float, mu_away: float, rho: float) -> float:
    """Dixon-Coles correction factor for a given scoreline cell.
    1.0 (no correction) for any cell other than the four low-score ones.
    """
    if i == 0 and j == 0:
        return 1.0 - mu_home * mu_away * rho
    if i == 0 and j == 1:
        return 1.0 + mu_home * rho
    if i == 1 and j == 0:
        return 1.0 + mu_away * rho
    if i == 1 and j == 1:
        return 1.0 - rho
    return 1.0


def dc_tau_vec(
    home_scores: np.ndarray,
    away_scores: np.ndarray,
    mu_home: np.ndarray,
    mu_away: np.ndarray,
    rho: float,
) -> np.ndarray:
    """Vectorized `dc_tau` for arrays of actual (integer) scorelines --
    used when fitting rho by maximum likelihood over many matches at once.
    """
    tau = np.ones_like(mu_home, dtype=float)

    mask = (home_scores == 0) & (away_scores == 0)
    tau[mask] = 1.0 - mu_home[mask] * mu_away[mask] * rho

    mask = (home_scores == 0) & (away_scores == 1)
    tau[mask] = 1.0 + mu_home[mask] * rho

    mask = (home_scores == 1) & (away_scores == 0)
    tau[mask] = 1.0 + mu_away[mask] * rho

    mask = (home_scores == 1) & (away_scores == 1)
    tau[mask] = 1.0 - rho

    return tau


def score_matrix(mu_home: float, mu_away: float, rho: float, max_goals: int) -> np.ndarray:
    """Return a (max_goals+1, max_goals+1) matrix where cell [i, j] is
    P(home scores i, away scores j), normalized to sum to 1."""
    home_pmf = poisson.pmf(np.arange(max_goals + 1), mu_home)
    away_pmf = poisson.pmf(np.arange(max_goals + 1), mu_away)
    matrix = np.outer(home_pmf, away_pmf)

    for i in (0, 1):
        for j in (0, 1):
            tau = max(dc_tau(i, j, mu_home, mu_away, rho), 1e-6)
            matrix[i, j] *= tau

    return matrix / matrix.sum()


def outcome_probabilities(matrix: np.ndarray) -> tuple[float, float, float]:
    """Collapse a scoreline matrix to (p_home_win, p_draw, p_away_win)."""
    n = matrix.shape[0]
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    p_home = matrix[i > j].sum()
    p_draw = matrix[i == j].sum()
    p_away = matrix[i < j].sum()
    return float(p_home), float(p_draw), float(p_away)


def top_k_scorelines(matrix: np.ndarray, k: int = 3) -> list[tuple[tuple[int, int], float]]:
    """Return the `k` most likely (home_goals, away_goals) scorelines with
    their probabilities, most likely first."""
    flat_idx = np.argsort(matrix.ravel())[::-1][:k]
    n = matrix.shape[1]
    return [((int(idx // n), int(idx % n)), float(matrix.ravel()[idx])) for idx in flat_idx]
