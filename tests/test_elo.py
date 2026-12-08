"""
Tests for the Elo engine -- most importantly the no-leakage guarantee
(every match's recorded rating is the PRE-match value), plus the core
rating math (zero-sum updates, home advantage, expected score).
"""

import pandas as pd

from predictor_cs.config import EloConfig
from predictor_cs.elo import run_elo, actual_score


def test_actual_score():
    assert actual_score(2, 0) == 1.0
    assert actual_score(0, 2) == 0.0
    assert actual_score(1, 1) == 0.5


def test_first_match_uses_initial_rating(make_matches):
    cfg = EloConfig()
    matches = make_matches([("2000-01-01", "A", "B", 1, 0)])
    result = run_elo(matches, cfg)
    row = result.match_table.iloc[0]
    # Both teams brand new -> their pre-match ratings are the initial rating.
    assert row["home_elo_pre"] == cfg.initial_rating
    assert row["away_elo_pre"] == cfg.initial_rating


def test_updates_are_zero_sum(make_matches):
    """A match moves the winner up by exactly what it moves the loser down --
    the two ratings' sum is conserved."""
    cfg = EloConfig()
    matches = make_matches([("2000-01-01", "A", "B", 3, 0)])
    result = run_elo(matches, cfg)
    assert result.final_ratings["A"] + result.final_ratings["B"] == 2 * cfg.initial_rating


def test_winner_gains_loser_loses(make_matches):
    cfg = EloConfig()
    matches = make_matches([("2000-01-01", "A", "B", 2, 0)])
    result = run_elo(matches, cfg)
    assert result.final_ratings["A"] > cfg.initial_rating
    assert result.final_ratings["B"] < cfg.initial_rating


def test_no_leakage_pre_match_rating_carries_forward(make_matches):
    """The crown-jewel property: a later match's pre-match rating equals the
    team's rating as of the end of its previous match -- never anything from
    the future. Verified by running the first match alone and checking the
    two-match run reuses exactly that ending rating for the second match."""
    cfg = EloConfig()
    first_only = make_matches([("2000-01-01", "A", "B", 1, 0)])
    after_first = run_elo(first_only, cfg).final_ratings["A"]

    two = make_matches(
        [
            ("2000-01-01", "A", "B", 1, 0),
            ("2000-02-01", "A", "C", 2, 2),
        ]
    )
    result = run_elo(two, cfg)
    second_match = result.match_table.iloc[1]
    assert second_match["home_team"] == "A"
    assert second_match["home_elo_pre"] == after_first


def test_home_advantage_raises_expected_score(make_matches):
    """Two equal, brand-new teams: home advantage should push the home
    team's expected score above 0.5 at a non-neutral venue, and leave it at
    exactly 0.5 at a neutral one."""
    cfg = EloConfig()
    non_neutral = make_matches([("2000-01-01", "A", "B", 0, 0, {"neutral": False})])
    neutral = make_matches([("2000-01-01", "A", "B", 0, 0, {"neutral": True})])

    exp_non_neutral = run_elo(non_neutral, cfg).match_table.iloc[0]["expected_home_score"]
    exp_neutral = run_elo(neutral, cfg).match_table.iloc[0]["expected_home_score"]

    assert exp_non_neutral > 0.5
    assert exp_neutral == 0.5


def test_result_column(make_matches):
    matches = make_matches(
        [
            ("2000-01-01", "A", "B", 2, 0),  # H
            ("2000-01-02", "C", "D", 0, 1),  # A
            ("2000-01-03", "E", "F", 1, 1),  # D
        ]
    )
    results = list(run_elo(matches, EloConfig()).match_table["result"])
    assert results == ["H", "A", "D"]


def test_initial_ratings_seed_carries_in(make_matches):
    """Passing initial_ratings should seed a team's starting rating instead
    of the default -- this is how walk-forward folds continue state."""
    cfg = EloConfig()
    matches = make_matches([("2000-01-01", "A", "B", 0, 0, {"neutral": True})])
    result = run_elo(matches, cfg, initial_ratings={"A": 1800.0})
    assert result.match_table.iloc[0]["home_elo_pre"] == 1800.0


def test_succession_override_not_reapplied_when_continuing(make_matches):
    """Continuing from a previous run's ratings must give the same ratings as
    one uninterrupted pass: an override whose cutoff was already crossed in
    the earlier run must not reset the successor again."""
    cfg = EloConfig()
    matches = make_matches([
        ("1990-05-01", "Czechoslovakia", "A", 3, 0),
        ("1994-05-01", "Czech Republic", "A", 4, 0),  # after the 1993-11-17 cutoff
        ("1995-05-01", "Czech Republic", "B", 5, 0),
        ("1996-05-01", "Czech Republic", "A", 0, 1),
    ])
    single = run_elo(matches, cfg).match_table

    first, rest = matches.iloc[:3], matches.iloc[3:].reset_index(drop=True)
    state = run_elo(first, cfg).final_ratings
    continued = run_elo(rest, cfg, initial_ratings=state).match_table

    assert continued["home_elo_pre"].iloc[0] == single["home_elo_pre"].iloc[3]
    # And the override itself still fires inside the slice that crosses it.
    assert single["home_elo_pre"].iloc[1] == run_elo(matches.iloc[:1], cfg).final_ratings["Czechoslovakia"]


def test_succession_override_applies_in_continuation_slice_that_crosses_cutoff(make_matches):
    cfg = EloConfig()
    matches = make_matches([
        ("1990-05-01", "Czechoslovakia", "A", 3, 0),
        ("1993-12-01", "Czech Republic", "A", 1, 1),
    ])
    single = run_elo(matches, cfg).match_table
    state = run_elo(matches.iloc[:1], cfg).final_ratings
    continued = run_elo(matches.iloc[1:].reset_index(drop=True), cfg, initial_ratings=state).match_table
    assert continued["home_elo_pre"].iloc[0] == single["home_elo_pre"].iloc[1] == state["Czechoslovakia"]
