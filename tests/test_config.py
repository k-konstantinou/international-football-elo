"""
Tests for config.py's pure lookup/classification helpers: tournament tier
mapping, era weighting, goal-difference multiplier, and the COVID no-crowd
home-advantage scaling.
"""

import pandas as pd
import pytest

from predictor_cs.config import (
    EloConfig,
    margin_multiplier,
    tournament_tier,
    era_weight,
    home_advantage_scale,
    NO_CROWD_HOME_ADVANTAGE_SCALE,
)


def test_tournament_tier_known_strings():
    assert tournament_tier("FIFA World Cup") == "world_cup_finals"
    assert tournament_tier("FIFA World Cup qualification") == "qualifiers"
    assert tournament_tier("Friendly") == "friendly"
    assert tournament_tier("UEFA Euro") == "continental_finals"
    assert tournament_tier("UEFA Nations League") == "continental_finals"
    assert tournament_tier("Copa América") == "continental_finals"


def test_tournament_tier_qualifier_beats_continental():
    # A continental-competition qualifier must be a qualifier, not a final.
    assert tournament_tier("UEFA Euro qualification") == "qualifiers"


def test_tournament_tier_fallback():
    assert tournament_tier("Some Obscure Regional Trophy") == "minor_regional"


def test_era_weight_monotonic_and_bounds():
    assert era_weight(1850) == 0.01  # earliest bucket
    assert era_weight(2023) == 1.0  # modern full weight
    # Non-decreasing across time.
    years = [1850, 1910, 1940, 1960, 1980, 2000, 2010, 2017, 2022]
    weights = [era_weight(y) for y in years]
    assert weights == sorted(weights)
    assert all(0.0 < w <= 1.0 for w in weights)


def test_goal_diff_multiplier():
    cfg = EloConfig()
    assert cfg.goal_diff_multiplier(0) == 1.0
    assert cfg.goal_diff_multiplier(1) == 1.0
    assert cfg.goal_diff_multiplier(-1) == 1.0  # uses abs
    assert cfg.goal_diff_multiplier(2) == pytest.approx(1 + cfg.margin_a)
    assert cfg.goal_diff_multiplier(-4) == margin_multiplier(4, cfg.margin_a, cfg.margin_s)
    # Non-decreasing in the margin.
    vals = [cfg.goal_diff_multiplier(n) for n in range(12)]
    assert vals == sorted(vals)


def test_margin_multiplier_contains_world_football_elo_formula():
    # a=0.5, s=0.25 is exactly 1 / 1.5 / (11 + n) / 8.
    old = EloConfig(margin_a=0.5, margin_s=0.25)
    assert old.goal_diff_multiplier(2) == 1.5
    for n in range(3, 32):
        assert old.goal_diff_multiplier(n) == (11 + n) / 8.0
        assert old.goal_diff_multiplier(-n) == (11 + n) / 8.0


def test_margin_multiplier_off_when_a_is_zero():
    assert all(margin_multiplier(n, 0.0, 1.0) == 1.0 for n in range(-8, 9))


def test_elo_era_weight_off_by_default(make_matches):
    """Elo ignores era weighting unless use_era_weight is set: a 1960 match
    moves ratings exactly as much as a 2023 one."""
    from predictor_cs.elo import run_elo

    old_match = make_matches([("1960-06-01", "A", "B", 1, 0)])
    new_match = make_matches([("2023-06-01", "A", "B", 1, 0)])
    cfg = EloConfig()
    assert not cfg.use_era_weight
    assert run_elo(old_match, cfg).final_ratings["A"] == run_elo(new_match, cfg).final_ratings["A"]

    weighted = EloConfig(use_era_weight=True)
    gain_1960 = run_elo(old_match, weighted).final_ratings["A"] - weighted.initial_rating
    gain_2023 = run_elo(new_match, weighted).final_ratings["A"] - weighted.initial_rating
    assert gain_1960 == pytest.approx(gain_2023 * era_weight(1960))


def test_home_advantage_scale_covid_window():
    # Inside the no-crowd window -> scaled down.
    assert home_advantage_scale(pd.Timestamp("2020-06-01")) == NO_CROWD_HOME_ADVANTAGE_SCALE
    # Outside -> full strength.
    assert home_advantage_scale(pd.Timestamp("2019-06-01")) == 1.0
    assert home_advantage_scale(pd.Timestamp("2022-06-01")) == 1.0
