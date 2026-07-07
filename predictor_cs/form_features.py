"""
Sequential engine for recency-based features: rolling form, head-to-head
history, and fatigue -- computed the same pre-match, no-leakage way Elo is.

Mirrors elo.py's pattern deliberately: `run_form_features` can be called on
an arbitrary chronological slice and accepts `initial_state` to continue
from a prior fold's ending state, so it plugs into the same walk-forward
folds without any special-casing.
"""

import copy
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from predictor_cs.config import FormConfig
from predictor_cs.elo import actual_score

NEUTRAL_RATE = 0.5  # assumed win-rate when a team/matchup has no prior history


@dataclass
class FormResult:
    # One row per input match: pre-match form/H2H/fatigue features.
    match_table: pd.DataFrame

    # Carries team_history, team_last_date, pair_history -- pass this back
    # in as `initial_state` to continue into the next fold/period.
    final_state: dict = field(default_factory=dict)


def _empty_state(config: FormConfig) -> dict:
    return {
        "team_history": {},  # team -> deque[float], most recent last
        "team_last_date": {},  # team -> last match Timestamp
        "pair_history": {},  # sorted (team_a, team_b) -> deque[float], from team_a's perspective
    }


def run_form_features(
    matches: pd.DataFrame,
    config: FormConfig,
    initial_state: dict | None = None,
) -> FormResult:
    # Deep-copied so the caller's state dict is never mutated -- callers
    # (e.g. predicting several independent hypothetical matchups off the
    # same frozen history) may reuse the same `initial_state` many times.
    state = copy.deepcopy(initial_state) if initial_state is not None else _empty_state(config)
    team_history: dict = state["team_history"]
    team_last_date: dict = state["team_last_date"]
    pair_history: dict = state["pair_history"]

    rows = []

    for row in matches.itertuples(index=False):
        home, away, date = row.home_team, row.away_team, row.date

        home_hist = team_history.get(home)
        away_hist = team_history.get(away)
        home_form = float(np.mean(home_hist)) if home_hist else NEUTRAL_RATE
        away_form = float(np.mean(away_hist)) if away_hist else NEUTRAL_RATE

        home_rest = (
            (date - team_last_date[home]).days
            if home in team_last_date
            else config.default_rest_days
        )
        away_rest = (
            (date - team_last_date[away]).days
            if away in team_last_date
            else config.default_rest_days
        )

        pair_key = tuple(sorted((home, away)))
        ref_team = pair_key[0]
        pair_hist = pair_history.get(pair_key)
        if pair_hist:
            avg_for_ref = float(np.mean(pair_hist))
            h2h_home_winrate = avg_for_ref if home == ref_team else 1.0 - avg_for_ref
        else:
            h2h_home_winrate = NEUTRAL_RATE

        rows.append(
            {
                "date": date,
                "home_team": home,
                "away_team": away,
                "home_form_winrate": home_form,
                "away_form_winrate": away_form,
                "home_rest_days": float(home_rest),
                "away_rest_days": float(away_rest),
                "h2h_home_winrate": h2h_home_winrate,
            }
        )

        # Update state AFTER recording pre-match features.
        actual_home = actual_score(row.home_score, row.away_score)

        team_history.setdefault(home, deque(maxlen=config.form_window)).append(actual_home)
        team_history.setdefault(away, deque(maxlen=config.form_window)).append(1.0 - actual_home)
        team_last_date[home] = date
        team_last_date[away] = date

        pair_history.setdefault(pair_key, deque(maxlen=config.h2h_window))
        result_for_ref = actual_home if home == ref_team else 1.0 - actual_home
        pair_history[pair_key].append(result_for_ref)

    match_table = pd.DataFrame(rows)
    final_state = {
        "team_history": team_history,
        "team_last_date": team_last_date,
        "pair_history": pair_history,
    }
    return FormResult(match_table=match_table, final_state=final_state)
