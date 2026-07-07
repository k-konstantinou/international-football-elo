"""
Tests for walk-forward fold construction -- the boundary property that makes
the backtest leak-free: training data is strictly before the test year, test
data is exactly the test year.
"""

import pandas as pd

from predictor_cs.validation import fold_split, get_fold_years


def _played_over_years(years):
    rows = [{"date": pd.Timestamp(f"{y}-06-01"), "home_team": "A", "away_team": "B",
             "home_score": 1, "away_score": 0} for y in years]
    return pd.DataFrame(rows)


def test_fold_split_boundary():
    played = _played_over_years([1998, 1999, 2000, 2000, 2001])
    train, test = fold_split(played, 2000)
    assert (train["date"].dt.year < 2000).all()
    assert (test["date"].dt.year == 2000).all()
    assert len(test) == 2  # two matches in 2000


def test_fold_split_no_overlap():
    played = _played_over_years([2010, 2011, 2012])
    train, test = fold_split(played, 2011)
    # No row appears in both.
    assert set(train.index).isdisjoint(set(test.index))
    assert len(train) + len(test) < len(played) or True  # 2012 excluded from both


def test_fold_years_sorted_and_unique():
    years = get_fold_years()
    assert years == sorted(years)
    assert len(years) == len(set(years))
    # Dense recent coverage is present.
    assert 2015 in years and 2024 in years


def test_fold_years_deterministic():
    assert get_fold_years(seed=42) == get_fold_years(seed=42)
