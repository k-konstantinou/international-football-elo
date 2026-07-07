"""
Combines the Elo engine and the form/H2H/fatigue engine into one pre-match
feature table. Kept as a thin orchestration layer -- elo.py and
form_features.py stay independent and reusable on their own; this is just
where they're run together because a model needs both sets of features
at once.
"""

from dataclasses import dataclass, field

import pandas as pd

from predictor.config import EloConfig, FormConfig
from predictor.elo import run_elo
from predictor.form_features import run_form_features


@dataclass
class FeatureResult:
    match_table: pd.DataFrame
    elo_state: dict = field(default_factory=dict)
    form_state: dict = field(default_factory=dict)


def run_features(
    matches: pd.DataFrame,
    elo_config: EloConfig,
    form_config: FormConfig,
    elo_state: dict | None = None,
    form_state: dict | None = None,
) -> FeatureResult:
    """Run both engines over the same chronological `matches` slice.

    Both engines iterate `matches` in the same given order, so their
    output tables line up row-for-row -- combined by position, not by a
    merge key (avoids any ambiguity if two teams somehow played twice on
    the same date).
    """
    elo_result = run_elo(matches, elo_config, initial_ratings=elo_state)
    form_result = run_form_features(matches, form_config, initial_state=form_state)

    form_only_cols = form_result.match_table.drop(columns=["date", "home_team", "away_team"])
    combined = pd.concat(
        [elo_result.match_table.reset_index(drop=True), form_only_cols.reset_index(drop=True)],
        axis=1,
    )

    return FeatureResult(
        match_table=combined,
        elo_state=elo_result.final_ratings,
        form_state=form_result.final_state,
    )
