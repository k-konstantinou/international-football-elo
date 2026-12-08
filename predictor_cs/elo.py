"""
Sequential Elo rating engine for international football results.

The engine processes matches in chronological order and, for each one,
records the PRE-match rating of both teams before updating them -- that
pre-match value is what's safe to use as a model feature, since it never
depends on the outcome being predicted or anything that happens later.

Designed to be called on arbitrary slices of the match table (see
validation.py), so the same function powers both "compute full history"
and "walk-forward backtest" use cases.
"""

from dataclasses import dataclass, field

import pandas as pd

from predictor_cs.config import EloConfig, tournament_tier, era_weight, home_advantage_scale


class RatingState(dict):
    """team -> rating dict that also remembers `as_of`, the date of the last
    match it includes. run_elo uses it, when continuing from saved ratings,
    to tell which succession overrides the earlier run already applied.
    Behaves as a plain dict everywhere else."""

    as_of: pd.Timestamp | None = None


@dataclass
class EloResult:
    # One row per input match, with pre-match ratings and derived fields
    # attached -- this is the feature table for downstream modeling.
    match_table: pd.DataFrame

    # team -> rating, as of the last match in the input (a RatingState,
    # whose `as_of` is that match's date).
    final_ratings: dict = field(default_factory=RatingState)

    # Optional: (date, team, opponent, rating_before, rating_after) rows,
    # one per team per match, for plotting/auditing a team's rating over
    # time. Only populated if `record_history=True` is passed to run_elo.
    history: list = field(default_factory=list)


def actual_score(home_score: float, away_score: float) -> float:
    if home_score > away_score:
        return 1.0
    if home_score < away_score:
        return 0.0
    return 0.5


def run_elo(
    matches: pd.DataFrame,
    config: EloConfig,
    initial_ratings: dict | None = None,
    record_history: bool = False,
) -> EloResult:
    """Run the Elo engine over `matches`, in order.

    `matches` must already be sorted chronologically and contain only
    played matches (real scores) -- see data_loading.load_clean_matches.

    `initial_ratings`, if given, seeds the rating dict instead of starting
    every team from `config.initial_rating`. This is how walk-forward
    validation carries a fold's trained ratings into its test year.
    """
    ratings = RatingState(initial_ratings or {})

    # Succession overrides, sorted by cutoff date, applied at most once
    # each as we cross their date during the chronological pass.
    pending_overrides = sorted(
        (
            (pd.Timestamp(cutoff), successor, predecessor)
            for successor, (predecessor, cutoff) in config.succession_overrides.items()
        ),
        key=lambda x: x[0],
    )
    # When continuing from a previous run's ratings (walk-forward test year,
    # predict_match, predict_future), every override whose cutoff that run
    # already crossed was applied there. Re-applying it would reset the
    # successor to the predecessor's long-frozen rating (e.g. Czech Republic
    # back to Czechoslovakia's 1993 rating) at the start of every slice.
    # An override is applied at the first match dated on/after its cutoff,
    # so the earlier run applied exactly those with cutoff <= its as_of. A
    # plain dict without as_of falls back to assuming it ran up to just
    # before this slice's first match.
    if initial_ratings:
        as_of = getattr(initial_ratings, "as_of", None)
        if as_of is not None:
            pending_overrides = [o for o in pending_overrides if o[0] > as_of]
        elif len(matches):
            first_date = matches["date"].iloc[0]
            pending_overrides = [o for o in pending_overrides if o[0] >= first_date]
    override_idx = 0

    rows = []
    history = []

    for row in matches.itertuples(index=False):
        # Apply any succession overrides whose cutoff has been reached.
        while (
            override_idx < len(pending_overrides)
            and pending_overrides[override_idx][0] <= row.date
        ):
            cutoff, successor, predecessor = pending_overrides[override_idx]
            if predecessor in ratings:
                ratings[successor] = ratings[predecessor]
            override_idx += 1

        home_pre = ratings.get(row.home_team, config.initial_rating)
        away_pre = ratings.get(row.away_team, config.initial_rating)

        home_adv = (
            0.0 if row.neutral else config.home_advantage * home_advantage_scale(row.date)
        )
        expected_home = 1.0 / (
            1.0 + 10 ** (-((home_pre + home_adv) - away_pre) / 400.0)
        )

        actual_home = actual_score(row.home_score, row.away_score)
        goal_diff = row.home_score - row.away_score
        multiplier = config.goal_diff_multiplier(goal_diff)
        k = config.k_factors[tournament_tier(row.tournament)]
        weight = era_weight(row.date.year) if config.use_era_weight else 1.0

        delta = k * multiplier * weight * (actual_home - expected_home)
        new_home = home_pre + delta
        new_away = away_pre - delta

        ratings[row.home_team] = new_home
        ratings[row.away_team] = new_away

        if actual_home == 1.0:
            result = "H"
        elif actual_home == 0.0:
            result = "A"
        else:
            result = "D"

        rows.append(
            {
                "date": row.date,
                "home_team": row.home_team,
                "away_team": row.away_team,
                "tournament": row.tournament,
                "neutral": row.neutral,
                "home_score": row.home_score,
                "away_score": row.away_score,
                "home_elo_pre": home_pre,
                "away_elo_pre": away_pre,
                "elo_diff": home_pre - away_pre,
                "expected_home_score": expected_home,
                "result": result,
            }
        )

        if record_history:
            history.append(
                {
                    "date": row.date,
                    "team": row.home_team,
                    "opponent": row.away_team,
                    "rating_before": home_pre,
                    "rating_after": new_home,
                }
            )
            history.append(
                {
                    "date": row.date,
                    "team": row.away_team,
                    "opponent": row.home_team,
                    "rating_before": away_pre,
                    "rating_after": new_away,
                }
            )

    match_table = pd.DataFrame(rows)
    ratings.as_of = (
        matches["date"].iloc[-1] if len(matches) else getattr(initial_ratings, "as_of", None)
    )
    return EloResult(match_table=match_table, final_ratings=ratings, history=history)
