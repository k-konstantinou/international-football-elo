"""
In-play (live) prediction: update a match forecast given the current score
and minute, reusing the same pre-match expected goals the rest of the
pipeline produces.

The method is parameter-free given the pre-match mu_home/mu_away. Goals
follow a Poisson process over the 90 minutes, so the goals still to come in
the remaining time are Poisson(mu * minutes_remaining / 90) for each team,
independent of how many have already been scored (the memoryless property).
The final score is then the current score plus those remaining goals, and
the outcome/scoreline distribution follows directly.

Assumptions and their limits:
- Homogeneous scoring rate: goals are assumed equally likely per minute.
  Real matches score slightly more late on and teams change behavior by
  game state (a side 1-0 up often defends), which this first-order model
  does not capture. validate_in_play.py measures how much that matters.
- Independent Poisson for the remaining goals (rho=0): the Dixon-Coles
  low-score correlation correction is a full-match construct and isn't
  clearly valid for a partial remaining-goals distribution, so it's dropped
  here. At kickoff (t=0) this makes the in-play prediction equal the
  independent-Poisson pre-match prediction, not the rho-corrected one.
"""

from dataclasses import dataclass

from predictor_cs.scoreline import score_matrix

FULL_MATCH_MINUTES = 90


def remaining_fraction(minutes_played: float) -> float:
    """Fraction of the match still to play, clamped to [0, 1]. Minutes past
    90 (stoppage/extra time) are treated as effectively finished."""
    frac = (FULL_MATCH_MINUTES - minutes_played) / FULL_MATCH_MINUTES
    return float(min(1.0, max(0.0, frac)))


@dataclass
class InPlayResult:
    p_home_win: float
    p_draw: float
    p_away_win: float
    expected_final_home: float
    expected_final_away: float
    # (home_goals, away_goals) -> probability, most likely FINAL scorelines.
    top_scorelines: list


def project_outcome(
    mu_rem_home: float,
    mu_rem_away: float,
    current_home: int,
    current_away: int,
    max_goals: int = 8,
    top_k: int = 5,
) -> InPlayResult:
    """Project a final-outcome forecast given goals STILL TO COME
    (mu_rem_home/mu_rem_away, already time/rate-scaled by the caller) and
    the current score. Pure function with no notion of "90 minutes" --
    in_play_outcome (regulation) and knockout.py's live extra-time path
    both reduce to this after computing their own remaining-mu.
    """
    # Distribution of goals STILL TO COME for each side (independent Poisson,
    # rho=0). score_matrix normalizes and truncates at max_goals.
    remaining = score_matrix(mu_rem_home, mu_rem_away, rho=0.0, max_goals=max_goals)

    n = remaining.shape[0]
    p_home = p_draw = p_away = 0.0
    scoreline_probs = {}
    for i in range(n):  # additional home goals
        for j in range(n):  # additional away goals
            prob = remaining[i, j]
            final_home = current_home + i
            final_away = current_away + j
            if final_home > final_away:
                p_home += prob
            elif final_home < final_away:
                p_away += prob
            else:
                p_draw += prob
            scoreline_probs[(final_home, final_away)] = (
                scoreline_probs.get((final_home, final_away), 0.0) + prob
            )

    top = sorted(scoreline_probs.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

    return InPlayResult(
        p_home_win=float(p_home),
        p_draw=float(p_draw),
        p_away_win=float(p_away),
        expected_final_home=current_home + mu_rem_home,
        expected_final_away=current_away + mu_rem_away,
        top_scorelines=[((h, a), float(p)) for (h, a), p in top],
    )


def in_play_outcome(
    mu_home: float,
    mu_away: float,
    current_home: int,
    current_away: int,
    minutes_played: float,
    max_goals: int = 8,
    top_k: int = 5,
) -> InPlayResult:
    """Updated final-outcome forecast given the live score and minute.

    mu_home/mu_away are the PRE-match full-90-minute expected goals.
    """
    frac = remaining_fraction(minutes_played)
    return project_outcome(
        mu_home * frac, mu_away * frac, current_home, current_away,
        max_goals=max_goals, top_k=top_k,
    )


def predict_in_play(
    history,
    home_team: str,
    away_team: str,
    date: str,
    current_home: int,
    current_away: int,
    minutes_played: float,
    neutral: bool = False,
    tournament: str = "Friendly",
    country: str | None = None,
    top_k: int = 5,
) -> dict:
    """Live prediction wrapper: pull the pre-match expected goals from the
    normal predict_match path, then update for the current score/minute.
    Returns both the live forecast and the kickoff (pre-match) W/D/L, so a
    caller can show how the prediction has shifted."""
    from predictor_cs.predict_match import predict_match

    pre = predict_match(
        history, home_team, away_team, date,
        neutral=neutral, tournament=tournament, country=country, top_k=top_k,
    )

    mu_home, mu_away = pre["expected_home_goals"], pre["expected_away_goals"]
    max_goals = history.attack_defense_config.max_goals

    live = in_play_outcome(
        mu_home, mu_away, current_home, current_away, minutes_played,
        max_goals=max_goals, top_k=top_k,
    )

    # Win-probability trajectory: holding the current score fixed, how the
    # outcome probabilities would stand at each minute (a "confidence vs time
    # remaining at this scoreline" curve for the frontend to plot).
    curve = []
    for t in range(0, FULL_MATCH_MINUTES + 1, 5):
        r = in_play_outcome(mu_home, mu_away, current_home, current_away, t,
                            max_goals=max_goals, top_k=1)
        curve.append({
            "minute": t,
            "p_home_win": r.p_home_win,
            "p_draw": r.p_draw,
            "p_away_win": r.p_away_win,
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
        # Live (updated) forecast.
        "p_home_win": live.p_home_win,
        "p_draw": live.p_draw,
        "p_away_win": live.p_away_win,
        "expected_final_home": live.expected_final_home,
        "expected_final_away": live.expected_final_away,
        "top_scorelines": live.top_scorelines,
        "win_prob_curve": curve,
        # Kickoff forecast, for comparison.
        "pre_p_home_win": pre["p_home_win"],
        "pre_p_draw": pre["p_draw"],
        "pre_p_away_win": pre["p_away_win"],
    }
