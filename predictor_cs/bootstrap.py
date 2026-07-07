"""
Parametric bootstrap for the attack/defense (expected-goals) engine --
answers "how much would our team-strength estimates plausibly differ, just
from football's inherent scoring randomness, holding the actual schedule
fixed?"

The current model gives one point estimate per team's attack/defense
rating and treats it as exactly correct. This quantifies how much that
estimate could have come out differently by chance:

1. Fit once on real history, giving the real pre-match expected goals
   (mu_home, mu_away) trajectory for every historical match.
2. For each of B replicates, simulate a NEW score for every match by
   drawing from Poisson(mu_home), Poisson(mu_away) -- i.e. "what if the
   games had gone slightly differently, given the same underlying team
   strengths" -- then refit the attack/defense engine from scratch on
   those simulated scores (same schedule, same dates/teams/order).
3. Each replicate ends up with its own slightly different final
   attack/defense ratings and fitted rho. The spread across replicates,
   for a given matchup, is the bootstrap uncertainty band.

This only bootstraps attack/defense + rho (not Elo/form), because
DixonColesModel's predictions depend only on those -- Elo/form feed the
separate W/D/L classifiers, which aren't part of this question.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from predictor_cs.config import AttackDefenseConfig
from predictor_cs.attack_defense import run_attack_defense
from predictor_cs.models.dixon_coles import DixonColesModel
from predictor_cs.scoreline import score_matrix, outcome_probabilities, top_k_scorelines


@dataclass
class BootstrapReplicate:
    attack_defense_state: dict
    rho: float


def run_bootstrap(
    matches: pd.DataFrame,
    config: AttackDefenseConfig,
    n_replicates: int = 500,
    seed: int = 42,
) -> list[BootstrapReplicate]:
    base_result = run_attack_defense(matches, config)
    mu_home = base_result.match_table["mu_home"].to_numpy()
    mu_away = base_result.match_table["mu_away"].to_numpy()

    schedule = matches[["date", "home_team", "away_team", "tournament", "neutral"]].reset_index(
        drop=True
    )

    replicates = []
    for i in range(n_replicates):
        rng = np.random.default_rng(seed + i)
        synthetic = schedule.copy()
        synthetic["home_score"] = rng.poisson(mu_home)
        synthetic["away_score"] = rng.poisson(mu_away)

        replicate_result = run_attack_defense(synthetic, config)

        # DixonColesModel.fit needs mu_home/mu_away alongside the actual
        # (here, synthetic) scores it's being fit against, plus `tournament`
        # for its tier-specific rho fitting. Only the global `model.rho` is
        # kept below, so those per-tier rhos are computed and discarded --
        # the bootstrap quantifies uncertainty on the global attack/defense
        # + rho, which is what predict_with_uncertainty consumes.
        fit_table = pd.concat(
            [
                replicate_result.match_table.reset_index(drop=True),
                synthetic[["tournament", "home_score", "away_score"]].reset_index(drop=True),
            ],
            axis=1,
        )
        model = DixonColesModel(config)
        model.fit(fit_table)

        replicates.append(
            BootstrapReplicate(attack_defense_state=replicate_result.final_state, rho=model.rho)
        )

    return replicates


def predict_with_uncertainty(
    replicates: list[BootstrapReplicate],
    config: AttackDefenseConfig,
    home_team: str,
    away_team: str,
    date: str,
    neutral: bool = False,
    tournament: str = "Friendly",
    country: str | None = None,
) -> pd.DataFrame:
    """Run the same hypothetical matchup through every bootstrap replicate's
    fitted state, returning one row per replicate: p_home/p_draw/p_away,
    expected goals, and the single most likely scoreline. Summarize the
    returned DataFrame's columns (e.g. `.quantile([0.05, 0.5, 0.95])`) to
    get an uncertainty band instead of one point prediction.

    Signature mirrors predict_match.predict_match: `tournament` doesn't
    affect the attack/defense mu the bootstrap operates on (it only feeds
    Elo's K-factor tier, which this uncertainty path doesn't touch), but is
    accepted so both prediction entry points take the same arguments.
    `country` (host country, for the confederation feature) defaults to
    `home_team`, same as predict_match.
    """
    hypothetical = pd.DataFrame(
        [
            {
                "date": pd.Timestamp(date),
                "home_team": home_team,
                "away_team": away_team,
                "tournament": tournament,
                "neutral": neutral,
                "home_score": np.nan,
                "away_score": np.nan,
                "country": country if country is not None else home_team,
            }
        ]
    )

    rows = []
    for replicate in replicates:
        result = run_attack_defense(hypothetical, config, initial_state=replicate.attack_defense_state)
        row = result.match_table.iloc[0]
        matrix = score_matrix(row["mu_home"], row["mu_away"], replicate.rho, config.max_goals)
        p_home, p_draw, p_away = outcome_probabilities(matrix)
        (best_h, best_a), best_p = top_k_scorelines(matrix, 1)[0]

        rows.append(
            {
                "mu_home": row["mu_home"],
                "mu_away": row["mu_away"],
                "p_home_win": p_home,
                "p_draw": p_draw,
                "p_away_win": p_away,
                "top_scoreline": f"{best_h}-{best_a}",
            }
        )

    return pd.DataFrame(rows)
