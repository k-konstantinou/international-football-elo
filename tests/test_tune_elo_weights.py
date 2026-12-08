"""
Tests for tune_elo_weights.py: its parameterization must contain both the
previous (2026-07) and the adopted config exactly, and the fast single-pass
Elo used by the search must match elo.run_elo.
"""

import numpy as np
import pytest

import predictor_cs.elo as elo_module
from predictor_cs.config import EloConfig, era_weight, margin_multiplier
from predictor_cs.elo import run_elo
from predictor_cs.tune_elo_weights import (
    ADOPTED,
    PREVIOUS,
    EloWeightParams,
    elo_config_from,
    elo_era,
    fast_elo,
    k_factors_from,
    prepare,
    smooth_era_weight,
)


def test_margin_multiplier_anchor_and_shape():
    # One-goal margins (and draws) are the scale anchor: always 1.
    for a, s in [(0.0, 0.0), (1.2, 0.5), (0.3, 0.0)]:
        assert margin_multiplier(0, a, s) == 1.0
        assert margin_multiplier(-1, a, s) == 1.0
    # a=0 switches margin weighting off entirely.
    assert all(margin_multiplier(n, 0.0, 0.4) == 1.0 for n in range(10))
    # Non-decreasing in |margin| for a, s >= 0.
    vals = [margin_multiplier(n, 0.8, 0.3) for n in range(15)]
    assert vals == sorted(vals)


def test_smooth_era_weight():
    assert smooth_era_weight(2020, 0.2, 25) == 1.0
    assert smooth_era_weight(2026, 0.2, 25) == 1.0
    # One half-life before 2020 closes half the gap between floor and 1.
    assert smooth_era_weight(1995, 0.2, 25) == pytest.approx(0.2 + 0.8 * 0.5)
    assert smooth_era_weight(1970, 0.0, 25) == pytest.approx(0.25)
    # Approaches the floor in the distant past; monotone in year.
    assert smooth_era_weight(1000, 0.3, 10) == pytest.approx(0.3)
    years = list(range(1950, 2030, 5))
    w = [smooth_era_weight(y, 0.1, 20) for y in years]
    assert w == sorted(w)


def test_previous_params_reproduce_2026_07_config(sample_matches):
    july = EloConfig(
        home_advantage=128.07,
        k_factors={"world_cup_finals": 57.534, "continental_finals": 47.945,
                   "qualifiers": 38.356, "minor_regional": 28.767, "friendly": 19.178},
        margin_a=0.5,
        margin_s=0.25,
        use_era_weight=True,
    )
    for tier, k in k_factors_from(PREVIOUS).items():
        assert k == pytest.approx(july.k_factors[tier], rel=1e-4)
    stock = run_elo(sample_matches, july).match_table
    with elo_era(PREVIOUS):
        tuned = run_elo(sample_matches, elo_config_from(PREVIOUS)).match_table
    np.testing.assert_allclose(tuned["elo_diff"], stock["elo_diff"], rtol=1e-4)


def test_adopted_params_reproduce_config_defaults(sample_matches):
    cfg = EloConfig()
    assert ADOPTED.home_advantage == cfg.home_advantage
    assert (ADOPTED.margin_a, ADOPTED.margin_s) == (cfg.margin_a, cfg.margin_s)
    for tier in ["world_cup_finals", "continental_finals", "qualifiers", "minor_regional"]:
        assert k_factors_from(ADOPTED)[tier] == pytest.approx(cfg.k_factors[tier], abs=1e-9)
    stock = run_elo(sample_matches, cfg).match_table
    with elo_era(ADOPTED):
        tuned = run_elo(sample_matches, elo_config_from(ADOPTED)).match_table
    np.testing.assert_allclose(tuned["elo_diff"], stock["elo_diff"], atol=1e-9)


def test_elo_era_patches_only_while_active_and_restores():
    p = EloWeightParams(100, 40, 1.5, 1.25, 0.75, 0.5, 0.25, "smooth", 0.0, 10.0)
    assert elo_module.era_weight is era_weight
    with elo_era(p):
        assert elo_module.era_weight(2000) == pytest.approx(0.25)
    assert elo_module.era_weight is era_weight


@pytest.fixture
def sample_matches(make_matches):
    rows = []
    teams = ["A", "B", "C", "D", "Czechoslovakia", "Czech Republic"]
    rng = np.random.default_rng(0)
    dates = [f"{y}-0{m}-15" for y in range(1990, 1998) for m in range(1, 7)]
    tournaments = ["FIFA World Cup", "UEFA Euro", "FIFA World Cup qualification", "Baltic Cup"]
    for i, d in enumerate(dates):
        h, a = rng.choice(len(teams) - (1 if d < "1993-11-17" else 0), size=2, replace=False)
        rows.append((d, teams[h], teams[a], int(rng.integers(0, 6)), int(rng.integers(0, 4)),
                     {"tournament": tournaments[i % 4], "neutral": bool(i % 3 == 0)}))
    return make_matches(rows)


@pytest.mark.parametrize("params", [
    PREVIOUS,
    ADOPTED,
    EloWeightParams(90, 55, 2.0, 1.1, 0.6, 0.9, 0.1, "smooth", 0.1, 15.0),
])
def test_fast_elo_matches_run_elo(sample_matches, params):
    with elo_era(params):
        ref = run_elo(sample_matches, elo_config_from(params)).match_table
    diff, exp_home = fast_elo(prepare(sample_matches), params)
    np.testing.assert_allclose(diff, ref["elo_diff"], atol=1e-9)
    np.testing.assert_allclose(exp_home, ref["expected_home_score"], atol=1e-12)
