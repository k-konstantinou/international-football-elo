"""
Dixon-Coles-style scoreline model. Unlike the other models, it doesn't
need to fit attack/defense strength itself -- that's already computed
upstream by attack_defense.py as pre-match `mu_home`/`mu_away` features,
the same way elo_diff is already computed before any model sees it. This
model's own fitting step is just estimating the single low-score
correlation parameter `rho` by maximum likelihood on the training fold.

Implements the standard Model interface (fit/predict_proba) so it can be
compared apples-to-apples against the W/D/L classifiers in the same
walk-forward harness -- but it also exposes `predict_scorelines`, which
none of the classifiers can do, since they were never given per-goal
information to work with.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from predictor_cs.config import AttackDefenseConfig, tournament_tier
from predictor_cs.models.base import Model
from predictor_cs.scoreline import score_matrix, outcome_probabilities, top_k_scorelines, dc_tau_vec

# Below this many training rows for a given tier, its own rho estimate is too
# noisy to trust (world_cup_finals in particular has very few matches in any
# given fold's training window) -- fall back to the global pooled rho
# instead of fitting a tier-specific one.
MIN_TIER_ROWS_FOR_OWN_RHO = 200


def _neg_log_likelihood(rho: float, mu_home: np.ndarray, mu_away: np.ndarray, home_scores: np.ndarray, away_scores: np.ndarray) -> float:
    from scipy.stats import poisson

    log_p = poisson.logpmf(home_scores, mu_home) + poisson.logpmf(away_scores, mu_away)
    tau = dc_tau_vec(home_scores, away_scores, mu_home, mu_away, rho)
    tau = np.clip(tau, 1e-6, None)
    return float(-(log_p + np.log(tau)).sum())


def _fit_rho(mu_home: np.ndarray, mu_away: np.ndarray, home_scores: np.ndarray, away_scores: np.ndarray) -> float:
    result = minimize_scalar(
        _neg_log_likelihood,
        args=(mu_home, mu_away, home_scores, away_scores),
        bounds=(-0.3, 0.3),
        method="bounded",
    )
    return float(result.x)


class DixonColesModel(Model):
    """Dixon-Coles-style scoreline model, with the low-score correlation
    parameter rho fit separately per tournament tier (qualifiers vs.
    friendlies vs. finals score very differently -- e.g. knockout finals
    trend toward more cagey, low-scoring games than a dead-rubber qualifier)
    and falling back to one pooled rho for tiers without enough training
    rows to fit their own reliably (see MIN_TIER_ROWS_FOR_OWN_RHO).
    """

    name = "dixon_coles"

    def __init__(self, config: AttackDefenseConfig | None = None):
        self.config = config or AttackDefenseConfig()
        self.rho: float = self.config.rho  # global fallback
        self.rho_by_tier: dict[str, float] = {}

    def fit(self, train_match_table: pd.DataFrame) -> None:
        mu_home = train_match_table["mu_home"].to_numpy()
        mu_away = train_match_table["mu_away"].to_numpy()
        home_scores = train_match_table["home_score"].to_numpy()
        away_scores = train_match_table["away_score"].to_numpy()

        self.rho = _fit_rho(mu_home, mu_away, home_scores, away_scores)

        self.rho_by_tier = {}
        tiers = train_match_table["tournament"].apply(tournament_tier)
        for tier in tiers.unique():
            mask = (tiers == tier).to_numpy()
            if mask.sum() < MIN_TIER_ROWS_FOR_OWN_RHO:
                continue
            self.rho_by_tier[tier] = _fit_rho(
                mu_home[mask], mu_away[mask], home_scores[mask], away_scores[mask]
            )

    def rho_for_tier(self, tier: str) -> float:
        return self.rho_by_tier.get(tier, self.rho)

    def predict_proba(self, match_table: pd.DataFrame) -> np.ndarray:
        tiers = match_table["tournament"].apply(tournament_tier)
        rows = []
        for (mu_home, mu_away), tier in zip(zip(match_table["mu_home"], match_table["mu_away"]), tiers):
            matrix = score_matrix(mu_home, mu_away, self.rho_for_tier(tier), self.config.max_goals)
            p_home, p_draw, p_away = outcome_probabilities(matrix)
            rows.append([p_away, p_draw, p_home])  # LABELS order: [A, D, H]
        return np.array(rows)

    def predict_scorelines(self, match_table: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
        """The new capability the classifiers don't have: most-likely
        scorelines (with probabilities) and expected goals per match."""
        records = []
        for row in match_table.itertuples(index=False):
            rho = self.rho_for_tier(tournament_tier(row.tournament))
            matrix = score_matrix(row.mu_home, row.mu_away, rho, self.config.max_goals)
            scorelines = top_k_scorelines(matrix, top_k)
            records.append(
                {
                    "date": row.date,
                    "home_team": row.home_team,
                    "away_team": row.away_team,
                    "expected_home_goals": row.mu_home,
                    "expected_away_goals": row.mu_away,
                    "top_scorelines": scorelines,
                }
            )
        return pd.DataFrame(records)
