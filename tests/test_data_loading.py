"""
Tests for the data-loading/cleaning pipeline: friendlies and CONIFA excluded,
played/future split is by score presence.
"""

from predictor_cs.data_loading import load_clean_matches, load_results, drop_friendlies
from predictor_cs.config import FRIENDLY_TOURNAMENT_NAME


def test_friendlies_excluded_by_default():
    played, _future = load_clean_matches()
    assert (played["tournament"] != FRIENDLY_TOURNAMENT_NAME).all()


def test_friendlies_kept_when_requested():
    played_no_f, _ = load_clean_matches(exclude_friendlies=True)
    played_with_f, _ = load_clean_matches(exclude_friendlies=False)
    assert len(played_with_f) > len(played_no_f)
    assert (played_with_f["tournament"] == FRIENDLY_TOURNAMENT_NAME).any()


def test_no_conifa():
    played, future = load_clean_matches()
    for df in (played, future):
        assert not df["tournament"].str.contains("CONIFA", case=False).any()


def test_played_has_scores_future_does_not():
    played, future = load_clean_matches()
    assert played["home_score"].notna().all()
    assert played["away_score"].notna().all()
    if len(future) > 0:
        assert future["home_score"].isna().all() or future["away_score"].isna().all()


def test_drop_friendlies_helper():
    raw = load_results()
    dropped = drop_friendlies(raw)
    assert (dropped["tournament"] != FRIENDLY_TOURNAMENT_NAME).all()
    assert len(dropped) < len(raw)
