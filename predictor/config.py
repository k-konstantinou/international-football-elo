"""
Central, tunable configuration for the Elo engine and backtest harness.

Nothing in the rest of the pipeline should hardcode a parameter that lives
here -- change a value in this file to re-run the whole pipeline with new
assumptions.
"""

from dataclasses import dataclass, field
import re


DATA_DIR = "/Users/kotsios/Desktop/wc"
RESULTS_CSV = f"{DATA_DIR}/International Results.csv"

# Rows whose `tournament` matches this are non-national-team exhibition
# competitions (CONIFA teams are unrecognized regions/breakaway states that
# only ever play each other) and are dropped entirely before Elo is computed.
EXCLUDED_TOURNAMENT_PATTERN = re.compile(r"CONIFA", re.IGNORECASE)


@dataclass(frozen=True)
class EloConfig:
    initial_rating: float = 1500.0

    # Added to the home team's rating before computing the expected score,
    # only for non-neutral-venue matches. Set to 0 to disable.
    home_advantage: float = 100.0

    # K-factor per tournament importance tier. `tournament_tier()` below
    # maps a raw tournament string to one of these keys.
    k_factors: dict = field(
        default_factory=lambda: {
            "world_cup_finals": 60.0,
            "continental_finals": 50.0,
            "qualifiers": 40.0,
            "minor_regional": 30.0,
            "friendly": 20.0,
        }
    )

    # Manual rating-succession overrides: when the KEY team plays its first
    # match, its starting rating is taken from the VALUE team's rating as of
    # a given cutoff date, instead of `initial_rating`. Chosen because the
    # raw data keeps these as distinct name strings rather than merging them
    # (unlike simple renames, which are already pre-merged in the source
    # CSV), but we still want continuity of footballing lineage.
    #
    # Format: successor -> (predecessor, cutoff_date)
    # The engine overwrites `rating[successor]` with `rating[predecessor]`
    # at `cutoff_date`, regardless of whether `successor` already has its
    # own rating history (see Serbia/Yugoslavia).
    succession_overrides: dict = field(
        default_factory=lambda: {
            "Czech Republic": ("Czechoslovakia", "1993-11-17"),
            "Serbia": ("Yugoslavia", "1992-03-25"),
        }
    )

    # Goal-difference multiplier breakpoints, standard World Football Elo
    # formula: 1 up to a 1-goal margin, 1.5 for a 2-goal margin, and
    # (11 + diff) / 8 beyond that.
    def goal_diff_multiplier(self, goal_diff: int) -> float:
        diff = abs(goal_diff)
        if diff <= 1:
            return 1.0
        if diff == 2:
            return 1.5
        return (11 + diff) / 8.0


# Era weight: how much a match's outcome counts toward rating changes,
# based on the YEAR it was played -- independent of either team's own match
# count. Old results are downweighted because they say little about a
# team's current strength (different eras of football, different squads,
# managers, tactics), regardless of how well-established the teams were at
# the time. Recent matches (2020+) count at full weight.
#
# Each entry is (year_exclusive_upper_bound, weight); the first entry whose
# bound a match's year is strictly less than applies.
ERA_WEIGHT_SCHEDULE = [
    (1900, 0.01),
    (1925, 0.05),
    (1950, 0.10),
    (1975, 0.25),
    (1990, 0.40),
    (2005, 0.60),
    (2015, 0.75),
    (2020, 0.90),
    (float("inf"), 1.00),
]


def era_weight(year: int) -> float:
    """Look up how much a match played in `year` counts toward rating changes."""
    for upper_bound, weight in ERA_WEIGHT_SCHEDULE:
        if year < upper_bound:
            return weight
    return 1.0  # unreachable: last bound is +inf


def tournament_tier(tournament: str) -> str:
    """Map a raw tournament string to a K-factor tier key."""
    t = tournament.lower()

    if tournament == "FIFA World Cup":
        return "world_cup_finals"

    if "world cup qualification" in t:
        return "qualifiers"

    is_major_final = bool(
        re.search(
            r"(euro|copa am[eé]rica|cup of nations|asian cup|gold cup|copa oro)",
            t,
        )
    )
    if is_major_final and "qualif" not in t and "nations league" not in t:
        return "continental_finals"

    if "qualif" in t:
        return "qualifiers"

    if t == "friendly":
        return "friendly"

    if "nations league" in t or "confederations cup" in t:
        return "continental_finals"

    return "minor_regional"


@dataclass(frozen=True)
class FormConfig:
    # Rolling window (in # of matches) for each team's own recent-form
    # win-rate feature. 10-15 is the sane range; 10 is the default -- easy
    # to retune without touching the engine.
    form_window: int = 10

    # Rolling window (in # of meetings) for head-to-head win-rate between
    # the two specific teams in a match, regardless of which one was home
    # in past meetings.
    h2h_window: int = 5

    # Fallback fatigue value (days) used when a team has no prior recorded
    # match to compute rest days from (their first-ever appearance).
    # Treated as "fully rested" rather than leaving it undefined.
    default_rest_days: float = 30.0


# --- Walk-forward validation fold years -------------------------------------
# 3 randomly sampled years per decade (seed=42) from the 1970s through the
# partial 2010-2014 decade, then every year from 2015 through the last full
# year of data. Each fold trains on an expanding window (all matches strictly
# before the test year) and evaluates on that year only.
WALK_FORWARD_SEED = 42
DECADE_RANGES = [(1970, 1979), (1980, 1989), (1990, 1999), (2000, 2009), (2010, 2014)]
DECADE_SAMPLE_SIZE = 3
DENSE_YEARS_START = 2015
DENSE_YEARS_END = 2025  # last full year of data; 2026 is in-progress/future
