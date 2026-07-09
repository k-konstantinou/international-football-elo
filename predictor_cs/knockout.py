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
   same pre-match expected goals (mu_home, mu_away), Poisson-thinned to the
   30-minute window via the identical math as in_play.py, then
   scoreline.score_matrix/outcome_probabilities (already tested elsewhere)
   collapse it to P(home scores more / away scores more / still level).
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
from predictor_cs.in_play import FULL_MATCH_MINUTES
from predictor_cs.predict_match import History, predict_match

EXTRA_TIME_MINUTES = 30
PENALTY_WIN_PROB = 0.5  # see module docstring, stage 3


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
    et_fraction = EXTRA_TIME_MINUTES / FULL_MATCH_MINUTES
    mu_et_home = mu_home * et_fraction
    mu_et_away = mu_away * et_fraction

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
