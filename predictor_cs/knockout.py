"""
Knockout-stage advancement: from the Round of 16 onward, a draw isn't a
possible final outcome of the tie -- a level match goes to extra time, and
if still level, to a penalty shootout, until someone advances. This module
converts the normal 90-minute W/D/L prediction into P(team advances),
broken down by which stage actually settles it.

Three stages, in order:
1. Regulation (90 min): already computed by predict_match. If not a draw,
   that team advances -- no further step needed for that probability mass.
2. Extra time (30 more min, played in full if level after 90): reuses the
   same pre-match expected goals (mu_home, mu_away), scaled down to the
   30-minute window and thinned via scoreline.score_matrix/
   outcome_probabilities (already tested elsewhere) to collapse it to
   P(home scores more / away scores more / still level). The scaling is
   NOT a flat 30/90 time fraction -- that was tested (predictor_cs/
   validate_et_scaling.py) against 357 real reached-ET matches (1970-2025)
   via walk-forward + block-bootstrap and found significantly too high
   (95% CI on the log-loss difference excluded zero at every fraction from
   0.10-0.32). Teams that reach extra time score at roughly 13% of their
   full-match rate, not 33%: partly a selection effect (a match that's
   still level after 90 minutes was already lower-scoring than its
   pre-match mu implied) and partly extra time itself being played more
   cautiously than regulation (guarding against a loss before a shootout
   they may otherwise win). See ET_SCORING_FRACTION below.
3. Penalties (only if still level after step 2): a fitted shootout-strength
   model (predictor_cs.shootout, since deleted) was built and validated
   against International Shootouts.csv's 682 real shootouts -- across every
   k_factor tried (2 to 60), it never beat a flat 50/50 coin-flip baseline,
   matching published sports-science findings that elite shootouts are
   close to genuinely random at the team level. So this stage is modeled as
   an honest 50/50 rather than dressing up noise as signal.
"""

from dataclasses import dataclass

from predictor_cs.scoreline import score_matrix, outcome_probabilities
from predictor_cs.in_play import in_play_outcome, project_outcome, FULL_MATCH_MINUTES
from predictor_cs.predict_match import History, predict_match

EXTRA_TIME_MINUTES = 30
PENALTY_WIN_PROB = 0.5  # see module docstring, stage 3

# Fraction of full-match mu applied to ET's 30-minute window. NOT
# EXTRA_TIME_MINUTES/FULL_MATCH_MINUTES (1/3) -- that flat time-scaling was
# tested against real ET matches and rejected; 0.13 is the walk-forward +
# block-bootstrap-validated value (see module docstring, stage 2, and
# predictor_cs/validate_et_scaling.py).
ET_SCORING_FRACTION = 0.13


def remaining_et_fraction(minutes_played: float) -> float:
    """Fraction of ET's 30-minute window still to play (clamped to
    [0, 1]), scaled by ET_SCORING_FRACTION -- the multiplier to apply to
    full-match mu_home/mu_away to get the still-to-come goal rate for a
    live match already in extra time. Mirrors in_play.remaining_fraction,
    but for the ET window, with the validated ET scoring-rate discount
    baked in. `minutes_played` is the raw match clock, expected in
    (FULL_MATCH_MINUTES, FULL_MATCH_MINUTES + EXTRA_TIME_MINUTES].

    As minutes_played -> FULL_MATCH_MINUTES from above, this -> exactly
    ET_SCORING_FRACTION -- the same full-ET-window mu knockout_advancement
    already uses for any t <= FULL_MATCH_MINUTES (the whole ET period is
    still fully ahead), so live_knockout_advancement is continuous across
    the 90-minute boundary.
    """
    et_elapsed = minutes_played - FULL_MATCH_MINUTES
    frac = (EXTRA_TIME_MINUTES - et_elapsed) / EXTRA_TIME_MINUTES
    return ET_SCORING_FRACTION * float(min(1.0, max(0.0, frac)))


@dataclass
class KnockoutResult:
    p_home_advances: float
    p_away_advances: float
    # Contribution to p_home_advances from each stage (sums to p_home_advances).
    p_home_in_regulation: float
    p_home_in_extra_time: float
    p_home_on_penalties: float
    # For context: the underlying 90-minute prediction this was built from.
    p_home_win: float
    p_draw: float
    p_away_win: float


def knockout_advancement(
    p_home_win: float,
    p_draw: float,
    p_away_win: float,
    mu_home: float,
    mu_away: float,
    max_goals: int = 8,
) -> KnockoutResult:
    """Pure function version: takes an existing 90-minute prediction and
    expected goals, returns the advancement breakdown. Split out from
    predict_knockout_match so it's independently testable without needing a
    fitted History."""
    mu_et_home = mu_home * ET_SCORING_FRACTION
    mu_et_away = mu_away * ET_SCORING_FRACTION

    # rho=0: same reasoning as in_play.py -- the Dixon-Coles low-score
    # correlation correction is a full-match construct, not clearly valid
    # for a short extra-time-only window.
    et_matrix = score_matrix(mu_et_home, mu_et_away, rho=0.0, max_goals=max_goals)
    p_et_home, p_et_still_level, p_et_away = outcome_probabilities(et_matrix)

    p_home_in_regulation = p_home_win
    p_home_in_extra_time = p_draw * p_et_home
    p_home_on_penalties = p_draw * p_et_still_level * PENALTY_WIN_PROB

    p_home_advances = p_home_in_regulation + p_home_in_extra_time + p_home_on_penalties

    return KnockoutResult(
        p_home_advances=p_home_advances,
        p_away_advances=1.0 - p_home_advances,
        p_home_in_regulation=p_home_in_regulation,
        p_home_in_extra_time=p_home_in_extra_time,
        p_home_on_penalties=p_home_on_penalties,
        p_home_win=p_home_win,
        p_draw=p_draw,
        p_away_win=p_away_win,
    )


def live_knockout_advancement(
    mu_home: float,
    mu_away: float,
    current_home: int,
    current_away: int,
    minutes_played: float,
    max_goals: int = 8,
) -> KnockoutResult:
    """Live version of knockout_advancement: given the CURRENT score and
    minute (0-120, where >90 is extra time) of a knockout match in
    progress, returns the advancement breakdown.

    mu_home/mu_away are the PRE-match full-90-minute expected goals (same
    inputs as knockout_advancement/predict_knockout_match).

    minutes_played <= FULL_MATCH_MINUTES: the live in-play W/D/L
    (in_play_outcome) replaces the pre-match W/D/L, then ET and penalties
    are exactly knockout_advancement's existing math (the whole ET window
    is still fully ahead of any t <= 90) -- zero new probability math.

    FULL_MATCH_MINUTES < minutes_played <= FULL_MATCH_MINUTES +
    EXTRA_TIME_MINUTES: regulation is already over and level (that's the
    only way to be in extra time) -- what's left is the additional ET
    goals, scaled by remaining_et_fraction, projected onto the current
    score via project_outcome (NOT outcome_probabilities on the raw
    remaining-goals matrix -- the live score entering ET may already be
    unequal if a goal was scored earlier in ET, so the comparison must be
    current_home+i vs current_away+j, not i vs j). The still-level-at-120'
    probability is folded into the flat 50/50 penalty step. NOTE: in this
    branch, the p_home_win/p_draw/p_away_win fields on the returned
    KnockoutResult describe the PROJECTED state at end-of-ET (120'), not a
    pre-match/regulation forecast -- p_draw here means "still level at
    120', going to penalties." p_home_in_regulation is 0.0 (already known
    false -- we're live in ET).
    """
    if minutes_played <= FULL_MATCH_MINUTES:
        live = in_play_outcome(
            mu_home, mu_away, current_home, current_away, minutes_played,
            max_goals=max_goals,
        )
        return knockout_advancement(
            live.p_home_win, live.p_draw, live.p_away_win,
            mu_home, mu_away, max_goals=max_goals,
        )

    if minutes_played <= FULL_MATCH_MINUTES + EXTRA_TIME_MINUTES:
        et_fraction = remaining_et_fraction(minutes_played)
        projected = project_outcome(
            mu_home * et_fraction, mu_away * et_fraction,
            current_home, current_away, max_goals=max_goals,
        )
        p_home_on_penalties = projected.p_draw * PENALTY_WIN_PROB
        p_home_advances = projected.p_home_win + p_home_on_penalties

        return KnockoutResult(
            p_home_advances=p_home_advances,
            p_away_advances=1.0 - p_home_advances,
            p_home_in_regulation=0.0,
            p_home_in_extra_time=projected.p_home_win,
            p_home_on_penalties=p_home_on_penalties,
            p_home_win=projected.p_home_win,
            p_draw=projected.p_draw,
            p_away_win=projected.p_away_win,
        )

    raise ValueError(
        f"minutes_played={minutes_played} exceeds {FULL_MATCH_MINUTES + EXTRA_TIME_MINUTES} "
        "-- extra time is over by then, this function only handles a live match still in progress"
    )


def predict_live_knockout_match(
    history: History,
    home_team: str,
    away_team: str,
    date: str,
    current_home: int,
    current_away: int,
    minutes_played: float,
    neutral: bool = False,
    tournament: str = "FIFA World Cup",
    country: str | None = None,
) -> dict:
    """Live version of predict_knockout_match: given the CURRENT score and
    minute (0-120) of a knockout match in progress, returns the
    advancement breakdown updated for the live state, plus live context
    fields and a 0-120' advancement-probability curve (holding the
    current score fixed) for the frontend to plot."""
    pre = predict_match(
        history, home_team, away_team, date,
        neutral=neutral, tournament=tournament, country=country,
    )
    mu_home, mu_away = pre["expected_home_goals"], pre["expected_away_goals"]
    max_goals = history.attack_defense_config.max_goals

    result = live_knockout_advancement(
        mu_home, mu_away, current_home, current_away, minutes_played,
        max_goals=max_goals,
    )
    # Pre-match advancement, for a "kickoff" comparison band (mirrors
    # predict_in_play's pre_p_home_win/pre_p_draw/pre_p_away_win pattern).
    pre_result = knockout_advancement(
        pre["p_home_win"], pre["p_draw"], pre["p_away_win"],
        mu_home, mu_away, max_goals=max_goals,
    )

    # top_scorelines / expected-final-goals: reuse whichever phase's own
    # projected final-scoreline distribution is relevant to minutes_played
    # -- regulation-remaining if t<=90, ET-remaining-added-to-current-score
    # if t>90. NOT a fully joint distribution across both phases (a match
    # that could still go into ET from t<=90 doesn't get its post-90
    # scorelines folded in here) -- out of scope.
    if minutes_played <= FULL_MATCH_MINUTES:
        projected = in_play_outcome(
            mu_home, mu_away, current_home, current_away, minutes_played,
            max_goals=max_goals, top_k=5,
        )
    else:
        et_fraction = remaining_et_fraction(minutes_played)
        projected = project_outcome(
            mu_home * et_fraction, mu_away * et_fraction,
            current_home, current_away, max_goals=max_goals, top_k=5,
        )

    # Advancement-probability trajectory across the full 0-120' window at
    # this scoreline, mirroring predict_in_play's win_prob_curve. Mapped
    # onto the same p_home_win/p_draw/p_away_win keys (p_draw always 0)
    # so the frontend's existing curve-drawing code needs no new field
    # names, only an extended minute range.
    curve = []
    for t in range(0, FULL_MATCH_MINUTES + EXTRA_TIME_MINUTES + 1, 5):
        r = live_knockout_advancement(
            mu_home, mu_away, current_home, current_away, t,
            max_goals=max_goals,
        )
        curve.append({
            "minute": t,
            "p_home_win": r.p_home_advances,
            "p_draw": 0.0,
            "p_away_win": r.p_away_advances,
        })

    return {
        "home_team": home_team,
        "away_team": away_team,
        "date": date,
        "current_home": current_home,
        "current_away": current_away,
        "minutes_played": minutes_played,
        "home_elo": pre["home_elo"],
        "away_elo": pre["away_elo"],
        "expected_home_goals": mu_home,
        "expected_away_goals": mu_away,
        "expected_final_home": projected.expected_final_home,
        "expected_final_away": projected.expected_final_away,
        "p_home_win": result.p_home_win,
        "p_draw": result.p_draw,
        "p_away_win": result.p_away_win,
        "p_home_advances": result.p_home_advances,
        "p_away_advances": result.p_away_advances,
        "p_home_in_regulation": result.p_home_in_regulation,
        "p_home_in_extra_time": result.p_home_in_extra_time,
        "p_home_on_penalties": result.p_home_on_penalties,
        "pre_p_home_advances": pre_result.p_home_advances,
        "pre_p_away_advances": pre_result.p_away_advances,
        "top_scorelines": projected.top_scorelines,
        "win_prob_curve": curve,
    }


def predict_knockout_match(
    history: History,
    home_team: str,
    away_team: str,
    date: str,
    neutral: bool = False,
    tournament: str = "FIFA World Cup",
    country: str | None = None,
) -> dict:
    """Predict a knockout-stage matchup: who advances, and via which stage.
    Wraps predict_match's normal 90-minute prediction, then applies the
    extra-time/penalties breakdown."""
    pre = predict_match(
        history, home_team, away_team, date,
        neutral=neutral, tournament=tournament, country=country,
    )

    result = knockout_advancement(
        pre["p_home_win"], pre["p_draw"], pre["p_away_win"],
        pre["expected_home_goals"], pre["expected_away_goals"],
        max_goals=history.attack_defense_config.max_goals,
    )

    return {
        "home_team": home_team,
        "away_team": away_team,
        "date": date,
        "home_elo": pre["home_elo"],
        "away_elo": pre["away_elo"],
        "expected_home_goals": pre["expected_home_goals"],
        "expected_away_goals": pre["expected_away_goals"],
        "p_home_win": result.p_home_win,
        "p_draw": result.p_draw,
        "p_away_win": result.p_away_win,
        "p_home_advances": result.p_home_advances,
        "p_away_advances": result.p_away_advances,
        "p_home_in_regulation": result.p_home_in_regulation,
        "p_home_in_extra_time": result.p_home_in_extra_time,
        "p_home_on_penalties": result.p_home_on_penalties,
        "top_scorelines": pre["top_scorelines"],
    }
