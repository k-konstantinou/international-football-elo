"""
Walk-forward validation for the Elo engine (and, later, any model built on
top of it).

Each fold trains on an expanding window -- every match strictly before the
test year -- and evaluates only on matches within the test year, using
pre-match ratings continued from the training fold's final state. This
avoids the leakage a random train/test split would introduce on
time-ordered data.

Fold years: 3 randomly sampled years per decade (seed=42) from the 1970s
through the partial 2010-2014 decade, then every year from 2015 onward --
sparse coverage of the distant past, dense coverage of the recent era that
actually matters for live predictions.
"""

import random

import pandas as pd

from predictor_cs.config import (
    EloConfig,
    FormConfig,
    AttackDefenseConfig,
    DECADE_RANGES,
    DECADE_SAMPLE_SIZE,
    DENSE_YEARS_START,
    DENSE_YEARS_END,
    WALK_FORWARD_SEED,
)
from predictor_cs.features import run_features, FeatureResult


def get_fold_years(seed: int = WALK_FORWARD_SEED) -> list[int]:
    """Return the sorted list of test years used for walk-forward folds."""
    rng = random.Random(seed)
    years = []
    for start, end in DECADE_RANGES:
        years.extend(sorted(rng.sample(range(start, end + 1), DECADE_SAMPLE_SIZE)))
    years.extend(range(DENSE_YEARS_START, DENSE_YEARS_END + 1))
    return sorted(set(years))


def fold_split(played: pd.DataFrame, test_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expanding-window split: train = everything before test_year, test = that year."""
    train = played[played["date"].dt.year < test_year]
    test = played[played["date"].dt.year == test_year]
    return train, test


def run_fold(
    played: pd.DataFrame,
    elo_config: EloConfig,
    form_config: FormConfig,
    attack_defense_config: AttackDefenseConfig,
    test_year: int,
) -> tuple[FeatureResult, FeatureResult]:
    """Fit Elo + form/H2H/fatigue + attack/defense features on the expanding
    training window, then continue all three through the test year.

    Returns (train_result, test_result). `train_result` is exposed too --
    not just the test table -- so callers can derive fold-specific
    baselines (e.g. training-window draw rate) or fit a downstream model on
    `train_result.match_table` without leaking test-year information.
    """
    train, test = fold_split(played, test_year)
    train_result = run_features(train, elo_config, form_config, attack_defense_config)
    test_result = run_features(
        test,
        elo_config,
        form_config,
        attack_defense_config,
        elo_state=train_result.elo_state,
        form_state=train_result.form_state,
        attack_defense_state=train_result.attack_defense_state,
    )
    return train_result, test_result


def walk_forward_folds(
    played: pd.DataFrame,
    elo_config: EloConfig,
    form_config: FormConfig,
    attack_defense_config: AttackDefenseConfig,
    seed: int = WALK_FORWARD_SEED,
):
    """Yield (test_year, train_result, test_result) for every walk-forward fold.

    Skips years with no played matches in the test year (shouldn't happen
    for this dataset, but guarded against for reuse with other datasets).
    """
    for year in get_fold_years(seed):
        train_result, test_result = run_fold(
            played, elo_config, form_config, attack_defense_config, year
        )
        if len(test_result.match_table) == 0:
            continue
        yield year, train_result, test_result
