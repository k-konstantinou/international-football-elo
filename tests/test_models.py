"""
Tests for the shared reorder_proba helper and the Dixon-Coles model's
probability output (valid distribution, correct shape, tier-rho fallback).
"""

import numpy as np
import pandas as pd

from predictor_cs.config import AttackDefenseConfig
from predictor_cs.models.base import reorder_proba
from predictor_cs.models.dixon_coles import DixonColesModel, MIN_TIER_ROWS_FOR_OWN_RHO
from predictor_cs.metrics import LABELS


class _FakeClf:
    def __init__(self, classes):
        self.classes_ = list(classes)


def test_reorder_proba_identity_when_already_ordered():
    clf = _FakeClf(LABELS)  # ['A','D','H']
    proba = np.array([[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]])
    out = reorder_proba(clf, proba)
    assert np.array_equal(out, proba)


def test_reorder_proba_reorders_scrambled_columns():
    # sklearn hands back columns in classes_ order; here H, A, D.
    clf = _FakeClf(["H", "A", "D"])
    proba = np.array([[0.5, 0.2, 0.3]])  # H=0.5, A=0.2, D=0.3
    out = reorder_proba(clf, proba)
    # Expected LABELS order [A, D, H] -> [0.2, 0.3, 0.5]
    assert np.allclose(out, [[0.2, 0.3, 0.5]])


def _fit_table(n=400):
    """Synthetic training table with the columns DixonColesModel.fit reads,
    enough rows in one tier to trigger its own-rho fit."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2000-01-01"] * n),
            "home_team": ["A"] * n,
            "away_team": ["B"] * n,
            "mu_home": np.full(n, 1.5),
            "mu_away": np.full(n, 1.1),
            "tournament": ["FIFA World Cup qualification"] * n,
            "home_score": rng.poisson(1.5, n),
            "away_score": rng.poisson(1.1, n),
            "result": ["H"] * n,
        }
    )


def test_predict_proba_is_valid_distribution():
    cfg = AttackDefenseConfig()
    model = DixonColesModel(cfg)
    table = _fit_table()
    model.fit(table)
    probs = model.predict_proba(table)
    assert probs.shape == (len(table), 3)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert (probs >= 0).all()


def test_tier_rho_fallback_for_sparse_tier():
    """A tier with fewer than MIN_TIER_ROWS_FOR_OWN_RHO training rows should
    fall back to the global rho, not fit its own."""
    cfg = AttackDefenseConfig()
    model = DixonColesModel(cfg)
    model.fit(_fit_table(n=MIN_TIER_ROWS_FOR_OWN_RHO - 1))
    # No tier cleared the threshold -> no per-tier rho stored.
    assert model.rho_by_tier == {}
    # Fallback returns the global rho for any tier.
    assert model.rho_for_tier("world_cup_finals") == model.rho


def test_tier_rho_fitted_when_enough_rows():
    cfg = AttackDefenseConfig()
    model = DixonColesModel(cfg)
    model.fit(_fit_table(n=MIN_TIER_ROWS_FOR_OWN_RHO + 50))
    assert "qualifiers" in model.rho_by_tier
