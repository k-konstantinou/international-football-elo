"""
Tests for config.py's pure lookup/classification helpers: tournament tier
mapping, era weighting, goal-difference multiplier, and the COVID no-crowd
home-advantage scaling.
"""

import pandas as pd

from predictor_cs.config import (
    EloConfig,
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
    assert cfg.goal_diff_multiplier(2) == 1.5
    assert cfg.goal_diff_multiplier(3) == (11 + 3) / 8.0
    assert cfg.goal_diff_multiplier(5) == (11 + 5) / 8.0


def test_home_advantage_scale_covid_window():
    # Inside the no-crowd window -> scaled down.
    assert home_advantage_scale(pd.Timestamp("2020-06-01")) == NO_CROWD_HOME_ADVANTAGE_SCALE
    # Outside -> full strength.
    assert home_advantage_scale(pd.Timestamp("2019-06-01")) == 1.0
    assert home_advantage_scale(pd.Timestamp("2022-06-01")) == 1.0
