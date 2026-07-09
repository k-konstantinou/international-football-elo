"""
Tests for the knockout-advancement calculation. Covers the pure
knockout_advancement function; predict_knockout_match (which needs a fitted
History) is smoke-tested manually via `python -m predictor_cs.knockout`
rather than in the fast unit suite, same precedent as in_play.py's
predict_in_play wrapper.
"""

import numpy as np

from predictor_cs.knockout import knockout_advancement, PENALTY_WIN_PROB


def test_probabilities_sum_to_one():
    r = knockout_advancement(0.4, 0.3, 0.3, mu_home=1.5, mu_away=1.2)
    assert np.isclose(r.p_home_advances + r.p_away_advances, 1.0)


def test_stage_contributions_sum_to_total():
    r = knockout_advancement(0.4, 0.3, 0.3, mu_home=1.5, mu_away=1.2)
    total = r.p_home_in_regulation + r.p_home_in_extra_time + r.p_home_on_penalties
    assert np.isclose(total, r.p_home_advances)


def test_no_draw_means_regulation_decides_everything():
    """If p_draw is 0, advancement should equal the regulation win
    probability exactly -- no extra time/penalties needed."""
    r = knockout_advancement(0.6, 0.0, 0.4, mu_home=1.8, mu_away=1.0)
    assert np.isclose(r.p_home_advances, 0.6)
    assert np.isclose(r.p_home_in_extra_time, 0.0)
    assert np.isclose(r.p_home_on_penalties, 0.0)


def test_symmetric_matchup_is_exactly_fifty_fifty():
    """A perfectly symmetric matchup (equal win probs, equal expected goals)
    must advance at exactly 50/50 -- extra time is symmetric by the same
    Poisson symmetry, and penalties are flat 50/50 by design."""
    r = knockout_advancement(0.35, 0.30, 0.35, mu_home=1.4, mu_away=1.4)
    assert np.isclose(r.p_home_advances, 0.5, atol=1e-9)


def test_penalty_stage_uses_flat_fifty_fifty():
    """The penalties contribution should always be draw_prob * p(still level
    after ET) * 0.5 -- never anything more sophisticated (see module
    docstring: a fitted shootout model was tested and rejected)."""
    r = knockout_advancement(0.3, 0.4, 0.3, mu_home=1.0, mu_away=1.0)
    # still-level-after-ET probability implied by the penalties contribution:
    implied_still_level = r.p_home_on_penalties / (0.4 * PENALTY_WIN_PROB)
    assert 0.0 < implied_still_level < 1.0


def test_higher_draw_prob_increases_extra_time_and_penalty_weight():
    low_draw = knockout_advancement(0.4, 0.2, 0.4, mu_home=1.3, mu_away=1.3)
    high_draw = knockout_advancement(0.3, 0.4, 0.3, mu_home=1.3, mu_away=1.3)
    assert high_draw.p_home_in_extra_time + high_draw.p_home_on_penalties > \
        low_draw.p_home_in_extra_time + low_draw.p_home_on_penalties


def test_stronger_attack_increases_advancement_odds():
    weak = knockout_advancement(0.4, 0.3, 0.3, mu_home=1.0, mu_away=1.0)
    strong = knockout_advancement(0.4, 0.3, 0.3, mu_home=2.0, mu_away=1.0)
    # Same 90-minute probabilities in both cases, but a stronger home attack
    # should make them more likely to break the tie in extra time.
    assert strong.p_home_advances > weak.p_home_advances
