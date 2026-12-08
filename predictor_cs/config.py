"""
Central, tunable configuration for the Elo engine and backtest harness.

Nothing in the rest of the pipeline should hardcode a parameter that lives
here -- change a value in this file to re-run the whole pipeline with new
assumptions.
"""

from dataclasses import dataclass, field
from pathlib import Path
import re

import pandas as pd


# Data folder (<repo root>/data), derived from this file's own location
# (predictor_cs/config.py -> parent is predictor_cs/, its parent is the repo
# root) so the pipeline works wherever the repo is cloned.
DATA_DIR = str(Path(__file__).resolve().parent.parent / "data")
RESULTS_CSV = f"{DATA_DIR}/International Results.csv"

# Rows whose `tournament` matches this are non-national-team exhibition
# competitions (CONIFA teams are unrecognized regions/breakaway states that
# only ever play each other) and are dropped entirely before Elo is computed.
EXCLUDED_TOURNAMENT_PATTERN = re.compile(r"CONIFA", re.IGNORECASE)

# Exact raw `tournament` value for friendlies -- dropped entirely by
# data_loading.load_clean_matches (see drop_friendlies) since they're both
# the largest single tier by match count and the worst-predicted (backtest
# showed lowest AUC/accuracy, highest log loss of any tier).
FRIENDLY_TOURNAMENT_NAME = "Friendly"

# Matches before this year are dropped from the dataset entirely. Pre-1950
# international football is a different game (far fewer teams, sparse
# schedules, primitive tactics) and was already downweighted to near-zero by
# the era schedule below; excluding it outright is cleaner than carrying
# ~5% of the data at 0.01-0.10 weight. Teams simply start accumulating Elo
# from 1950 instead of the 1870s.
TRAINING_START_YEAR = 1950

# Fixed category list for one-hot tier encoding in models/base.py --
# deliberately a fixed list (not derived from whatever tiers happen to
# appear in a given fold's data) so every fold produces the same feature
# columns. "friendly" is kept as its own one-hot column (always zero in
# training data, since friendlies are excluded) rather than folded into the
# reference category, so a hypothetical predict_match() call that still
# passes tournament="Friendly" gets a distinct (if unlearned/near-zero
# coefficient) column instead of silently colliding with the reference tier.
TOURNAMENT_TIERS = [
    "friendly",
    "minor_regional",
    "qualifiers",
    "continental_finals",
    "world_cup_finals",
]
# Dropped from the one-hot encoding as the reference category. NOT
# "friendly": since friendlies are excluded from training data entirely,
# every remaining row falls into one of the other 4 tiers, so their dummies
# would always sum to exactly 1 -- an implicit constant that trips up
# statsmodels' OrderedModel (it has no intercept and rejects any exact
# linear combination of exog columns that's constant). "minor_regional" is
# the catch-all tier (see tournament_tier's fallback return) and has been
# populated in essentially every decade, so it's a safe, always-varying
# reference category.
TOURNAMENT_TIER_REFERENCE = "minor_regional"

# Matches in this window were played behind closed doors or with heavily
# restricted attendance across most of international football (COVID-19),
# so the usual home_advantage assumption doesn't hold even when the match
# wasn't officially "neutral" -- there was no real crowd effect. Applied in
# elo.py and attack_defense.py by scaling the normal home-advantage term
# down for matches whose date falls in this range.
NO_CROWD_PERIOD_START = "2020-03-11"  # WHO pandemic declaration
NO_CROWD_PERIOD_END = "2021-06-01"  # rough date most federations lifted crowd caps
NO_CROWD_HOME_ADVANTAGE_SCALE = 0.15  # residual effect: not literally 0 (some behind-closed-doors matches still had limited/local crowds)


def margin_multiplier(goal_diff: int, a: float, s: float) -> float:
    """Goal-margin multiplier on the Elo update: 1 for a margin of 0 or 1
    (the scale anchor), 1 + a for a 2-goal margin, and 1 + a * (1 + s * (n - 1))
    for n >= 3. The standard World Football Elo formula (1 / 1.5 / (11 + n) / 8)
    is exactly a = 0.5, s = 0.25."""
    n = abs(goal_diff)
    if n <= 1:
        return 1.0
    if n == 2:
        return 1.0 + a
    return 1.0 + a * (1.0 + s * (n - 1))


@dataclass(frozen=True)
class EloConfig:
    # --- Tuning note (2026-12) for home_advantage, k_factors, margin_a/s and
    # use_era_weight ---------------------------------------------------------
    # Tuned jointly by predictor_cs.tune_elo_weights: 3,300 random-search +
    # local-refinement trials, scored on multinomial-logit walk-forward log
    # loss over the fold years <= 2019 only. Not on Dixon-Coles: it reads
    # only the attack/defense mu features, so no Elo parameter changes it
    # (and the web app's served probabilities are unaffected by these).
    # 2020-2026 was held out and scored once on the winner, then once more
    # on these exact (rounded, era-off) values. Holdout (5,015 matches, 7
    # folds), these values vs the previous config, paired block bootstrap
    # over folds (validate_config approach):
    #   multinomial logit  0.8580 -> 0.8539, 95% CI [-0.0061, -0.0021]
    #   ordinal logit      0.8598 -> 0.8547, 95% CI [-0.0065, -0.0038]
    #   average ensemble   0.8554 -> 0.8525, 95% CI [-0.0038, -0.0020]
    #   gradient boosting  0.8557 -> 0.8538, 95% CI [-0.0049, +0.0006] (n.s.)
    #   naive Elo baseline 1.123  -> 1.247  (worse: wider rating gaps push its
    #   fixed-draw-rate probabilities into clipping; RPS/accuracy improve)
    # Optimum is a plateau (top-10 trials within 0.00004). On the tuning
    # folds the era weighting mattered most (Elo prefers no discounting of
    # older matches); larger K and stronger blowout weighting helped only
    # together with it; home advantage barely mattered (64-91 all equal).
    # The winning era curve was 0.97-1.0 for every year, so era weighting
    # is simply switched off for Elo (same tuning-fold score).
    # Previous values: home_advantage 128.07, K 57.534/47.945/38.356/28.767/
    # 19.178, margin a=0.5 s=0.25, ERA_WEIGHT_SCHEDULE applied to Elo.

    initial_rating: float = 1500.0

    # Added to the home team's rating before computing the expected score,
    # only for non-neutral-venue matches. Set to 0 to disable.
    home_advantage: float = 84.28

    # K-factor per tournament importance tier. `tournament_tier()` below
    # maps a raw tournament string to one of these keys. Tuned as K for
    # qualifiers (54.83, which carries the overall scale) times a ratio per
    # tier: world_cup_finals 1.292, continental_finals 0.722,
    # minor_regional 0.944. "friendly" is unused (friendlies are excluded
    # from the data) and kept at 0.5 x qualifiers.
    k_factors: dict = field(
        default_factory=lambda: {
            "world_cup_finals": 70.83,
            "continental_finals": 39.61,
            "qualifiers": 54.83,
            "minor_regional": 51.75,
            "friendly": 27.41,
        }
    )

    # Goal-margin multiplier parameters (see margin_multiplier): gives
    # 1 / 1.35 / 2.38 / 2.90 / 3.42 for margins of 1 / 2 / 3 / 4 / 5 goals.
    margin_a: float = 0.35
    margin_s: float = 1.48

    # Whether the Elo update is scaled by era_weight(year). Off: tuning
    # found Elo does best counting every match since 1950 equally. The
    # attack/defense engine still uses ERA_WEIGHT_SCHEDULE regardless (it
    # becomes numerically unstable without it; see the 2026-07 era tests).
    use_era_weight: bool = False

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

    def goal_diff_multiplier(self, goal_diff: int) -> float:
        return margin_multiplier(goal_diff, self.margin_a, self.margin_s)


# Era weight: how much a match's outcome counts toward rating changes,
# based on the YEAR it was played -- independent of either team's own match
# count. Old results are downweighted because they say little about a
# team's current strength (different eras of football, different squads,
# managers, tactics), regardless of how well-established the teams were at
# the time. Recent matches (2020+) count at full weight.
#
# Used by the attack/defense engine always, and by the Elo engine only if
# EloConfig.use_era_weight is set (off by default since 2026-12).
#
# Each entry is (year_exclusive_upper_bound, weight); the first entry whose
# bound a match's year is strictly less than applies.
#
# The first three rows (pre-1950) are only ever reached if pre-1950 matches
# are loaded (load_clean_matches(exclude_pre_start_year=False)); by default
# those matches are dropped upstream (see TRAINING_START_YEAR), so in the
# default pipeline the effective floor is the 0.25 bucket for 1950-1974.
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


_NO_CROWD_START = pd.Timestamp(NO_CROWD_PERIOD_START)
_NO_CROWD_END = pd.Timestamp(NO_CROWD_PERIOD_END)


def home_advantage_scale(date) -> float:
    """1.0 normally; scaled down for matches played in empty/near-empty
    stadiums during the COVID-19 period, regardless of the `neutral` flag
    (a match can be technically non-neutral -- same country -- while still
    having no real crowd)."""
    if _NO_CROWD_START <= date <= _NO_CROWD_END:
        return NO_CROWD_HOME_ADVANTAGE_SCALE
    return 1.0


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
class AttackDefenseConfig:
    """Online-updated attack/defense strength ratings (a lightweight,
    Elo-like alternative to fitting a full Dixon-Coles Poisson regression
    from scratch each fold). Each team has a log-scale attack rating and
    defense rating instead of one overall Elo number, so a match's
    expected goals depend on the attacker's attack rating and the
    opponent's defense rating separately -- this is what makes correct
    score / expected-goals prediction possible at all, since a single
    overall strength number can't distinguish "wins by out-scoring" from
    "wins by shutting out."
    """

    initial_attack: float = 0.0  # log-scale; 0 = league-average attack
    initial_defense: float = 0.0  # log-scale; 0 = league-average defense

    # log(average goals per team per match), the shared baseline both
    # teams' expected goals are built on top of. Derived from this
    # dataset's actual average (~1.47 goals/team/match).
    base_log_rate: float = 0.384

    # Added to the home team's log-rate, only for non-neutral-venue
    # matches (mirrors EloConfig.home_advantage's neutral handling).
    # log(avg_home_goals / avg_away_goals) from this dataset (~1.756/1.179).
    home_advantage_log: float = 0.398

    # Learning rates for the online attack/defense update -- analogous to
    # Elo's K-factor, but tuned much smaller since raw goal counts are
    # noisier than win/draw/loss outcomes. Tuned values (were both 0.10);
    # see the tuning note on EloConfig.k_factors.
    k_attack: float = 0.07097
    k_defense: float = 0.06718

    # Dixon-Coles-style low-score correlation correction, applied only to
    # the (0,0), (1,0), (0,1), (1,1) scoreline cells to correct for
    # football's slight tendency toward more low-scoring draws than
    # independent Poisson predicts. 0 disables the correction.
    rho: float = -0.05

    # Truncation point for the scoreline probability matrix -- goal counts
    # above this are lumped into the last row/column rather than computed
    # individually (negligible probability mass beyond this in practice).
    max_goals: int = 8


@dataclass(frozen=True)
class FormConfig:
    # Rolling window (in # of matches) for each team's own recent-form
    # win-rate feature. Tuned value (was 10); see the tuning note on
    # EloConfig.k_factors.
    form_window: int = 13

    # Rolling window (in # of meetings) for head-to-head win-rate between
    # the two specific teams in a match, regardless of which one was home
    # in past meetings. Tuned value (was 5); see the same tuning note.
    h2h_window: int = 7

    # Fallback fatigue value (days) used when a team has no prior recorded
    # match to compute rest days from (their first-ever appearance).
    # Treated as "fully rested" rather than leaving it undefined.
    default_rest_days: float = 30.0


# --- Walk-forward validation fold years -------------------------------------
# 3 randomly sampled years per decade (seed=42) from the 1970s through the
# partial 2010-2014 decade, then every year from 2015 through the latest year
# with played matches (2026 is partial: Jan to mid-Nov, incl. the World Cup).
# Each fold trains on an expanding window (all matches strictly before the
# test year) and evaluates on that year only.
WALK_FORWARD_SEED = 42
DECADE_RANGES = [(1970, 1979), (1980, 1989), (1990, 1999), (2000, 2009), (2010, 2014)]
DECADE_SAMPLE_SIZE = 3
DENSE_YEARS_START = 2015
DENSE_YEARS_END = 2026  # partial year; bump when a new year of results lands
