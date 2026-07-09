"""
Tests for the in-play (live) prediction transform. These check
implementation correctness (the math does what the model claims); empirical
predictive validity is measured separately by validate_in_play.py.
"""

import numpy as np

from predictor_cs.scoreline import score_matrix, outcome_probabilities
from predictor_cs.in_play import in_play_outcome, remaining_fraction, project_outcome


def test_remaining_fraction_clamps():
    assert remaining_fraction(0) == 1.0
    assert remaining_fraction(45) == 0.5
    assert remaining_fraction(90) == 0.0
    assert remaining_fraction(120) == 0.0  # extra time -> treated as finished
    assert remaining_fraction(-5) == 1.0


def test_probabilities_normalized():
    r = in_play_outcome(1.5, 1.1, current_home=1, current_away=0, minutes_played=60)
    assert np.isclose(r.p_home_win + r.p_draw + r.p_away_win, 1.0)
    assert all(0.0 <= p <= 1.0 for p in (r.p_home_win, r.p_draw, r.p_away_win))


def test_kickoff_matches_independent_poisson_prematch():
    """At t=0 with score 0-0, the in-play outcome must equal the pre-match
    independent-Poisson (rho=0) prediction."""
    mu_h, mu_a = 1.6, 1.0
    r = in_play_outcome(mu_h, mu_a, 0, 0, minutes_played=0)
    p_home, p_draw, p_away = outcome_probabilities(score_matrix(mu_h, mu_a, 0.0, 8))
    assert np.isclose(r.p_home_win, p_home)
    assert np.isclose(r.p_draw, p_draw)
    assert np.isclose(r.p_away_win, p_away)


def test_full_time_is_certain():
    """At t=90 no goals remain, so the current score is the final result with
    certainty."""
    r = in_play_outcome(1.5, 1.1, current_home=2, current_away=1, minutes_played=90)
    assert np.isclose(r.p_home_win, 1.0)
    assert np.isclose(r.p_draw, 0.0)
    assert np.isclose(r.p_away_win, 0.0)
    # Most likely (only) final scoreline is the current one.
    (h, a), p = r.top_scorelines[0]
    assert (h, a) == (2, 1)
    assert np.isclose(p, 1.0)


def test_full_time_draw():
    r = in_play_outcome(1.5, 1.1, current_home=1, current_away=1, minutes_played=90)
    assert np.isclose(r.p_draw, 1.0)


def test_late_lead_dominates():
    """A 2-goal lead with 5 minutes left should be an overwhelming home
    win regardless of the opponent's nominal strength."""
    r = in_play_outcome(1.0, 2.0, current_home=2, current_away=0, minutes_played=85)
    assert r.p_home_win > 0.95


def test_expected_final_goals_include_current():
    r = in_play_outcome(2.0, 1.0, current_home=1, current_away=0, minutes_played=45)
    # Half the match left -> expect current + mu/2 more.
    assert np.isclose(r.expected_final_home, 1 + 2.0 * 0.5)
    assert np.isclose(r.expected_final_away, 0 + 1.0 * 0.5)


def test_more_time_left_means_more_uncertainty():
    """Same 1-0 lead is less safe with more time remaining."""
    early = in_play_outcome(1.3, 1.3, 1, 0, minutes_played=20)
    late = in_play_outcome(1.3, 1.3, 1, 0, minutes_played=80)
    assert late.p_home_win > early.p_home_win


def test_project_outcome_matches_in_play_outcome_via_remaining_fraction():
    """in_play_outcome must equal project_outcome fed the same
    remaining_fraction(t)-scaled mu -- regression guard for the
    project_outcome extraction (knockout.py reuses project_outcome
    directly for its extra-time-scaled remaining mu)."""
    mu_h, mu_a, t = 1.6, 1.0, 37
    frac = remaining_fraction(t)
    direct = in_play_outcome(mu_h, mu_a, 1, 0, t)
    extracted = project_outcome(mu_h * frac, mu_a * frac, 1, 0)
    assert np.isclose(direct.p_home_win, extracted.p_home_win)
    assert np.isclose(direct.p_draw, extracted.p_draw)
    assert np.isclose(direct.p_away_win, extracted.p_away_win)
    assert direct.top_scorelines == extracted.top_scorelines
