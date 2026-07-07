"""
Shared pytest fixtures/helpers for the predictor_cs test suite.
"""

import pandas as pd
import pytest


def _match(date, home, away, hs, aws, tournament="Friendly", neutral=False, country=None):
    return {
        "date": pd.Timestamp(date),
        "home_team": home,
        "away_team": away,
        "home_score": hs,
        "away_score": aws,
        "tournament": tournament,
        "neutral": neutral,
        "country": country if country is not None else home,
    }


@pytest.fixture
def make_matches():
    """Factory: build a chronologically-sorted matches DataFrame from a list
    of (date, home, away, home_score, away_score[, kwargs]) tuples, with the
    columns the engines expect."""

    def _build(rows):
        records = []
        for row in rows:
            date, home, away, hs, aws = row[:5]
            kwargs = row[5] if len(row) > 5 else {}
            records.append(_match(date, home, away, hs, aws, **kwargs))
        df = pd.DataFrame(records).sort_values("date", kind="stable").reset_index(drop=True)
        return df

    return _build
