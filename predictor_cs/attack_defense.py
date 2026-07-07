"""
Sequential attack/defense rating engine -- the goal-scoring analogue of
elo.py. Instead of one overall strength number per team, each team has a
log-scale attack rating and defense rating, updated online after every
match based on how many goals they scored/conceded versus how many were
expected.

This is what makes expected-goals and correct-score prediction possible:
elo_diff alone can tell you who's likely to win, but not the final score,
since it doesn't separate "good at scoring" from "good at not conceding."

Mirrors elo.py's pattern deliberately (same pre-match/no-leakage design,
same train-then-continue-into-test support via `initial_state`), so it
plugs into the same walk-forward folds unchanged.
"""

import copy
import math
from dataclasses import dataclass, field

import pandas as pd

from predictor_cs.config import AttackDefenseConfig, era_weight, home_advantage_scale


@dataclass
class AttackDefenseResult:
    # One row per input match: pre-match attack/defense ratings and the
    # resulting expected goals (mu_home, mu_away) for both teams.
    match_table: pd.DataFrame

    # {"attack": {team: rating}, "defense": {team: rating}}, as of the
    # last match in the input -- pass back in as `initial_state` to
    # continue into the next fold/period.
    final_state: dict = field(default_factory=dict)


def _empty_state() -> dict:
    return {"attack": {}, "defense": {}}


def run_attack_defense(
    matches: pd.DataFrame,
    config: AttackDefenseConfig,
    initial_state: dict | None = None,
) -> AttackDefenseResult:
    # Deep-copied so the caller's state dict is never mutated -- callers
    # (e.g. predicting several independent hypothetical matchups off the
    # same frozen history) may reuse the same `initial_state` many times.
    state = copy.deepcopy(initial_state) if initial_state is not None else _empty_state()
    attack: dict = state["attack"]
    defense: dict = state["defense"]

    rows = []

    for row in matches.itertuples(index=False):
        home, away, date = row.home_team, row.away_team, row.date

        home_attack = attack.get(home, config.initial_attack)
        home_defense = defense.get(home, config.initial_defense)
        away_attack = attack.get(away, config.initial_attack)
        away_defense = defense.get(away, config.initial_defense)

        home_adv = (
            0.0
            if row.neutral
            else config.home_advantage_log * home_advantage_scale(row.date)
        )
        mu_home = math.exp(config.base_log_rate + home_adv + home_attack - away_defense)
        mu_away = math.exp(config.base_log_rate + away_attack - home_defense)

        rows.append(
            {
                "date": date,
                "home_team": home,
                "away_team": away,
                "home_attack_pre": home_attack,
                "home_defense_pre": home_defense,
                "away_attack_pre": away_attack,
                "away_defense_pre": away_defense,
                "mu_home": mu_home,
                "mu_away": mu_away,
            }
        )

        # Online update: move each rating toward explaining the actual
        # goals scored, damped by k_attack/k_defense and this match's era
        # weight (older results count less, same recency logic as Elo).
        weight = era_weight(date.year)
        home_goal_error = row.home_score - mu_home
        away_goal_error = row.away_score - mu_away

        attack[home] = home_attack + config.k_attack * weight * home_goal_error
        defense[away] = away_defense - config.k_defense * weight * home_goal_error
        attack[away] = away_attack + config.k_attack * weight * away_goal_error
        defense[home] = home_defense - config.k_defense * weight * away_goal_error

    match_table = pd.DataFrame(rows)
    final_state = {"attack": attack, "defense": defense}
    return AttackDefenseResult(match_table=match_table, final_state=final_state)
