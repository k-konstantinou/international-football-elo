"""
Tests for build_features -- especially the confederation-feature neutral
gating (a confed_*_home_adv feature must be zero on neutral-venue matches)
and correct tier one-hot encoding.
"""

import numpy as np
import pandas as pd

from predictor_cs.models.base import build_features
from predictor_cs.config import TOURNAMENT_TIER_REFERENCE


def _feature_input():
    """Minimal match_table with exactly the columns build_features reads."""
    return pd.DataFrame(
        [
            # Non-neutral qualifier hosted in Brazil (CONMEBOL).
            {
                "elo_diff": 50.0, "neutral": False,
                "home_form_winrate": 0.6, "away_form_winrate": 0.4,
                "h2h_home_winrate": 0.5,
                "home_rest_days": 10.0, "away_rest_days": 40.0,
                "mu_home": 1.6, "mu_away": 1.0,
                "tournament": "FIFA World Cup qualification", "country": "Brazil",
            },
            # Neutral-venue final hosted in Brazil (CONMEBOL).
            {
                "elo_diff": -20.0, "neutral": True,
                "home_form_winrate": 0.5, "away_form_winrate": 0.5,
                "h2h_home_winrate": 0.5,
                "home_rest_days": 5.0, "away_rest_days": 5.0,
                "mu_home": 1.2, "mu_away": 1.3,
                "tournament": "FIFA World Cup", "country": "Brazil",
            },
        ]
    )


def test_core_features_present_and_finite():
    X = build_features(_feature_input())
    for col in ["elo_diff", "home_advantage_active", "form_diff", "h2h_edge",
                "rest_diff", "mu_diff", "mu_sum"]:
        assert col in X.columns
    assert np.isfinite(X.to_numpy()).all()


def test_mu_features_computed():
    X = build_features(_feature_input())
    assert np.isclose(X.loc[0, "mu_diff"], 1.6 - 1.0)
    assert np.isclose(X.loc[0, "mu_sum"], 1.6 + 1.0)


def test_confederation_feature_gated_to_non_neutral():
    """The CONMEBOL home-advantage feature fires for the non-neutral match
    (row 0) but must be exactly 0 for the neutral one (row 1), even though
    both are hosted in Brazil."""
    X = build_features(_feature_input())
    assert "confed_CONMEBOL_home_adv" in X.columns
    assert X.loc[0, "confed_CONMEBOL_home_adv"] == 1.0
    assert X.loc[1, "confed_CONMEBOL_home_adv"] == 0.0


def test_tier_reference_category_dropped():
    X = build_features(_feature_input())
    assert f"tier_{TOURNAMENT_TIER_REFERENCE}" not in X.columns
    # Row 0 is a qualifier, row 1 a world cup final.
    assert X.loc[0, "tier_qualifiers"] == 1.0
    assert X.loc[1, "tier_world_cup_finals"] == 1.0
    assert X.loc[0, "tier_world_cup_finals"] == 0.0


def test_home_advantage_active_flag():
    X = build_features(_feature_input())
    assert X.loc[0, "home_advantage_active"] == 1.0  # non-neutral
    assert X.loc[1, "home_advantage_active"] == 0.0  # neutral
