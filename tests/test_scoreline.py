"""
Tests for the scoreline probability matrix and its collapses to W/D/L and
top-k scorelines.
"""

import numpy as np

from predictor_cs.scoreline import (
    score_matrix,
    outcome_probabilities,
    top_k_scorelines,
    dc_tau,
    score_grid,
)


def test_score_matrix_is_a_normalized_distribution():
    m = score_matrix(mu_home=1.5, mu_away=1.1, rho=-0.05, max_goals=8)
    assert m.shape == (9, 9)
    assert np.isclose(m.sum(), 1.0)
    assert (m >= 0).all()


def test_outcome_probabilities_sum_to_one():
    m = score_matrix(1.5, 1.1, -0.05, 8)
    p_home, p_draw, p_away = outcome_probabilities(m)
    assert np.isclose(p_home + p_draw + p_away, 1.0)
    assert all(0.0 <= p <= 1.0 for p in (p_home, p_draw, p_away))


def test_stronger_attack_raises_home_win_prob():
    weak = outcome_probabilities(score_matrix(1.0, 1.0, -0.05, 8))[0]
    strong = outcome_probabilities(score_matrix(2.5, 1.0, -0.05, 8))[0]
    assert strong > weak


def test_top_k_scorelines_sorted_and_sized():
    m = score_matrix(1.4, 1.2, -0.05, 8)
    top = top_k_scorelines(m, k=5)
    assert len(top) == 5
    probs = [p for _, p in top]
    assert probs == sorted(probs, reverse=True)
    # Each entry is ((home_goals, away_goals), prob).
    (h, a), p = top[0]
    assert isinstance(h, int) and isinstance(a, int)
    assert 0.0 <= p <= 1.0


def test_dc_tau_only_touches_low_score_cells():
    # Cells outside the four low-score ones are never corrected.
    assert dc_tau(3, 2, 1.5, 1.1, -0.05) == 1.0
    assert dc_tau(0, 0, 1.5, 1.1, -0.05) != 1.0


def test_score_grid_shape_and_labels():
    m = score_matrix(1.4, 1.2, -0.05, 8)
    grid = score_grid(m, size=6)
    assert grid["home_axis"] == list(range(7))
    assert grid["away_axis"] == list(range(7))
    assert len(grid["cells"]) == 49
    # A cell reports the probability of that exact scoreline.
    cell = next(c for c in grid["cells"] if c["home"] == 1 and c["away"] == 1)
    assert cell["prob"] == float(m[1, 1])


def test_score_grid_offsets_label_final_scores():
    """With offsets (an in-play grid), axes read as final scores starting at
    the current score, and cell [0,0] of the remaining matrix maps to the
    current score."""
    m = score_matrix(0.5, 0.4, 0.0, 8)
    grid = score_grid(m, home_offset=2, away_offset=1, size=6)
    assert grid["home_axis"][0] == 2
    assert grid["away_axis"][0] == 1
    cell = next(c for c in grid["cells"] if c["home"] == 2 and c["away"] == 1)
    assert cell["prob"] == float(m[0, 0])


def test_rho_zero_is_independent_poisson():
    """With rho=0 the matrix is a plain outer product of two Poisson pmfs."""
    from scipy.stats import poisson

    mu_h, mu_a, max_goals = 1.3, 0.9, 8
    m = score_matrix(mu_h, mu_a, 0.0, max_goals)
    expected = np.outer(
        poisson.pmf(np.arange(max_goals + 1), mu_h),
        poisson.pmf(np.arange(max_goals + 1), mu_a),
    )
    expected /= expected.sum()
    assert np.allclose(m, expected)
