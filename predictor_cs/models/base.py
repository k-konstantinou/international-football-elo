"""
Common interface every prediction model implements, so
`compare_models.py` can loop over an arbitrary list of models and run
each through the identical walk-forward folds without special-casing any
of them.

Adding a new model type later means: implement this interface in a new
file under `predictor/models/`, add it to the list in
`compare_models.build_models()`. Nothing else needs to change.
"""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from predictor_cs.config import tournament_tier, TOURNAMENT_TIERS, TOURNAMENT_TIER_REFERENCE
from predictor_cs.confederation import get_confederation, ALL_CONFEDERATIONS
from predictor_cs.metrics import LABELS


def reorder_proba(clf, proba: np.ndarray) -> np.ndarray:
    """Reorder an sklearn classifier's predict_proba output columns into
    metrics.LABELS order ([A, D, H]).

    sklearn orders probability columns by `clf.classes_` (alphabetical),
    which only happens to match LABELS by luck for these labels -- reorder
    explicitly so nothing depends on that coincidence. Shared by every
    sklearn-based model and the stacked ensemble.
    """
    col_idx = [list(clf.classes_).index(label) for label in LABELS]
    return proba[:, col_idx]

# Fatigue only meaningfully differentiates two teams within a short window
# (playing again after 3 days vs. 10 days matters; 200 vs. 300 days doesn't).
# Rest days are clipped to this cap before taking the diff, so a team
# returning from a long break isn't given an arbitrarily huge "freshness"
# edge over one just back from a normal gap.
REST_DAYS_CAP = 30.0

# Reference confederation dropped from the one-hot encoding. NOT "OTHER":
# with confederation mapped for nearly every host country in the dataset,
# OTHER has only a handful of matches total, so if it were the omitted
# category the other 6 confed dummies would sum to ~1 in almost every fold
# -- the same implicit-constant problem TOURNAMENT_TIER_REFERENCE avoids
# (see config.py). UEFA is the largest confederation and has been present
# since the dataset's first ever match (1872, Scotland vs England), so it's
# a safe, always-varying reference in every walk-forward fold.
_CONFEDERATION_REFERENCE = "UEFA"


def build_features(match_table: pd.DataFrame) -> pd.DataFrame:
    """Shared feature set for the learned models:
    - elo_diff: Elo rating gap (home advantage NOT baked in here)
    - home_advantage_active: whether home advantage applies (False if neutral venue)
    - form_diff: each team's rolling win-rate (last N games) gap
    - h2h_edge: head-to-head win-rate for the home team over recent meetings,
      centered at 0 (0.5 win-rate -> 0, matching the other diff features' scale)
    - rest_diff: fatigue gap, in capped rest days
    - mu_diff / mu_sum: attack/defense-implied expected goal differential and
      total. This is information Elo can't see -- elo_diff says who's
      generally better, mu_diff separates "wins by outscoring" from "wins by
      not conceding", and mu_sum is a proxy for how open/cagey the expected
      game is (which correlates with draw propensity).
    - tier_*: one-hot dummies for tournament stakes (qualifiers/finals/etc),
      dropping "friendly" as the reference category. Match importance is a
      real predictive signal (backtesting showed a ~0.09 AUC / 10pp accuracy
      spread between qualifiers and friendlies) that previously only fed
      Elo's K-factor, never the W/D/L classifiers themselves.
    - confed_*_home_adv: host-country confederation, gated to non-neutral
      matches only, so a linear model can learn a confederation-specific
      home-advantage magnitude (e.g. CONMEBOL's documented stronger home
      advantage) instead of the single global constant baked into
      Elo/attack-defense. Deliberately NOT an ungated confederation main
      effect: on a neutral-venue match (e.g. a World Cup hosted in Qatar)
      an ungated confed dummy would pick up "which region tends to host
      neutral tournaments" -- a confound that has nothing to do with home
      advantage -- so it's zeroed out for neutral matches.

    Kept as separate features rather than folded into one composite score
    so each model can learn its own weighting between them.
    """
    home_rest = match_table["home_rest_days"].clip(upper=REST_DAYS_CAP)
    away_rest = match_table["away_rest_days"].clip(upper=REST_DAYS_CAP)
    home_advantage_active = (~match_table["neutral"].astype(bool)).astype(float)

    features = {
        "elo_diff": match_table["elo_diff"].to_numpy(),
        "home_advantage_active": home_advantage_active.to_numpy(),
        "form_diff": (match_table["home_form_winrate"] - match_table["away_form_winrate"]).to_numpy(),
        "h2h_edge": (match_table["h2h_home_winrate"] - 0.5).to_numpy(),
        "rest_diff": (home_rest - away_rest).to_numpy(),
        "mu_diff": (match_table["mu_home"] - match_table["mu_away"]).to_numpy(),
        "mu_sum": (match_table["mu_home"] + match_table["mu_away"]).to_numpy(),
    }

    tiers = match_table["tournament"].apply(tournament_tier)
    for tier in TOURNAMENT_TIERS:
        if tier == TOURNAMENT_TIER_REFERENCE:
            continue
        features[f"tier_{tier}"] = (tiers == tier).astype(float).to_numpy()

    confeds = match_table["country"].apply(get_confederation)
    for confed in ALL_CONFEDERATIONS:
        if confed == _CONFEDERATION_REFERENCE:
            continue
        is_confed = (confeds == confed).astype(float)
        # Gated to non-neutral matches only (see docstring): on a neutral
        # venue there is no home advantage for this to modulate, so the
        # feature carries genuine host-region home-advantage signal rather
        # than "who hosts neutral tournaments here" noise.
        features[f"confed_{confed}_home_adv"] = (is_confed * home_advantage_active).to_numpy()

    return pd.DataFrame(features)


class Model(ABC):
    name: str

    @abstractmethod
    def fit(self, train_match_table: pd.DataFrame) -> None:
        """Fit on one walk-forward fold's training window."""
        raise NotImplementedError

    @abstractmethod
    def predict_proba(self, match_table: pd.DataFrame) -> np.ndarray:
        """Return an (N, 3) array of probabilities ordered
        [p_away, p_draw, p_home], matching metrics.LABELS = ["A", "D", "H"].
        """
        raise NotImplementedError
