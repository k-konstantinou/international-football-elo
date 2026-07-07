"""
Loading and cleaning of the raw International Results dataset.

Keeps all data-quality decisions (what gets excluded and why) in one place,
so the rest of the pipeline can assume it's working with a clean, sorted,
fully-scored match table.
"""

import pandas as pd

from predictor_cs.config import (
    RESULTS_CSV,
    EXCLUDED_TOURNAMENT_PATTERN,
    FRIENDLY_TOURNAMENT_NAME,
    TRAINING_START_YEAR,
)


def load_results(path: str = RESULTS_CSV) -> pd.DataFrame:
    """Load the raw CSV with parsed dates, sorted chronologically."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date", kind="stable").reset_index(drop=True)
    return df


def split_played_and_future(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate matches with a real score from unplayed/future fixtures.

    Future fixtures (null home_score/away_score) can't be used for Elo
    fitting or validation -- there's no ground truth yet. They're returned
    separately so callers can still run inference on them.
    """
    is_played = df["home_score"].notna() & df["away_score"].notna()
    return df[is_played].copy(), df[~is_played].copy()


def drop_excluded_tournaments(df: pd.DataFrame) -> pd.DataFrame:
    """Drop matches from non-national-team exhibition competitions.

    Currently this is CONIFA fixtures: competitions between unrecognized
    regions/breakaway states (e.g. Abkhazia, Padania, Artsakh) that never
    play a FIFA-recognized national team, so they form a disconnected
    sub-graph that only adds noise.
    """
    is_excluded = df["tournament"].str.contains(EXCLUDED_TOURNAMENT_PATTERN)
    return df[~is_excluded].copy()


def drop_friendlies(df: pd.DataFrame) -> pd.DataFrame:
    """Drop friendly internationals entirely.

    Friendlies are systematically noisier than competitive fixtures --
    weakened/rotated lineups, no qualification or trophy stakes, players
    rested or given minutes rather than fielded to win. Backtesting showed
    they're both the single largest tier by match count and the worst
    predicted (lowest AUC/accuracy, highest log loss of any tier), dragging
    down every pooled metric. Dropping them at the source means Elo, the
    form/H2H engine, and attack/defense ratings never update off a
    friendly's result either, not just that friendlies are excluded from
    evaluation.
    """
    is_friendly = df["tournament"] == FRIENDLY_TOURNAMENT_NAME
    return df[~is_friendly].copy()


def drop_pre_start_year(df: pd.DataFrame, start_year: int = TRAINING_START_YEAR) -> pd.DataFrame:
    """Drop matches played before `start_year` (see config.TRAINING_START_YEAR):
    early international football is a different, sparse game and was already
    near-zero-weighted by the era schedule, so it's excluded outright."""
    return df[df["date"].dt.year >= start_year].copy()


def load_clean_matches(
    path: str = RESULTS_CSV,
    exclude_friendlies: bool = True,
    exclude_pre_start_year: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full loading pipeline: read, drop excluded tournaments, split future fixtures.

    Returns (played, future) -- `played` is ready for Elo fitting and
    backtesting; `future` holds fixtures with unknown outcomes for
    downstream inference.
    """
    df = load_results(path)
    df = drop_excluded_tournaments(df)
    if exclude_friendlies:
        df = drop_friendlies(df)
    if exclude_pre_start_year:
        df = drop_pre_start_year(df)
    played, future = split_played_and_future(df)
    return played, future
