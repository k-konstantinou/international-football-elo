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

# Fatigue only meaningfully differentiates two teams within a short window
# (playing again after 3 days vs. 10 days matters; 200 vs. 300 days doesn't).
# Rest days are clipped to this cap before taking the diff, so a team
# returning from a long break isn't given an arbitrarily huge "freshness"
# edge over one just back from a normal gap.
REST_DAYS_CAP = 30.0


def build_features(match_table: pd.DataFrame) -> pd.DataFrame:
    """Shared feature set for the learned models:
    - elo_diff: Elo rating gap (home advantage NOT baked in here)
    - home_advantage_active: whether home advantage applies (False if neutral venue)
    - form_diff: each team's rolling win-rate (last N games) gap
    - h2h_edge: head-to-head win-rate for the home team over recent meetings,
      centered at 0 (0.5 win-rate -> 0, matching the other diff features' scale)
    - rest_diff: fatigue gap, in capped rest days

    Kept as separate features rather than folded into one composite score
    so each model can learn its own weighting between them.
    """
    home_rest = match_table["home_rest_days"].clip(upper=REST_DAYS_CAP)
    away_rest = match_table["away_rest_days"].clip(upper=REST_DAYS_CAP)

    return pd.DataFrame(
        {
            "elo_diff": match_table["elo_diff"].to_numpy(),
            "home_advantage_active": (~match_table["neutral"].astype(bool)).astype(float).to_numpy(),
            "form_diff": (match_table["home_form_winrate"] - match_table["away_form_winrate"]).to_numpy(),
            "h2h_edge": (match_table["h2h_home_winrate"] - 0.5).to_numpy(),
            "rest_diff": (home_rest - away_rest).to_numpy(),
        }
    )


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
