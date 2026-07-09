"""
Combines the Elo engine, the form/H2H/fatigue engine, and the
attack/defense (expected-goals) engine into one pre-match feature table.
Kept as a thin orchestration layer -- each engine stays independent and
reusable on its own; this is just where they're run together because a
model needs all of them at once.
"""

from dataclasses import dataclass, field

import pandas as pd

from predictor_cs.config import EloConfig, FormConfig, AttackDefenseConfig
from predictor_cs.elo import run_elo
from predictor_cs.form_features import run_form_features
from predictor_cs.attack_defense import run_attack_defense


@dataclass
class FeatureResult:
    match_table: pd.DataFrame
    elo_state: dict = field(default_factory=dict)
    form_state: dict = field(default_factory=dict)
    attack_defense_state: dict = field(default_factory=dict)


def run_features(
    matches: pd.DataFrame,
    elo_config: EloConfig,
    form_config: FormConfig,
    attack_defense_config: AttackDefenseConfig,
    elo_state: dict | None = None,
    form_state: dict | None = None,
    attack_defense_state: dict | None = None,
) -> FeatureResult:
    """Run all three engines over the same chronological `matches` slice.

    Every engine iterates `matches` in the same given order, so their
    output tables line up row-for-row -- combined by position, not by a
    merge key (avoids any ambiguity if two teams somehow played twice on
    the same date).
    """
    elo_result = run_elo(matches, elo_config, initial_ratings=elo_state)
    form_result = run_form_features(matches, form_config, initial_state=form_state)
    ad_result = run_attack_defense(matches, attack_defense_config, initial_state=attack_defense_state)

    key_cols = ["date", "home_team", "away_team"]
    elo_keys = elo_result.match_table[key_cols].reset_index(drop=True)
    assert (form_result.match_table[key_cols].reset_index(drop=True) == elo_keys).all(axis=None), \
        "form engine's row order/content diverged from the Elo engine's -- positional concat would misalign"
    assert (ad_result.match_table[key_cols].reset_index(drop=True) == elo_keys).all(axis=None), \
        "attack/defense engine's row order/content diverged from the Elo engine's -- positional concat would misalign"

    form_only_cols = form_result.match_table.drop(columns=["date", "home_team", "away_team"])
    ad_only_cols = ad_result.match_table.drop(columns=["date", "home_team", "away_team"])
    # `country` (the host country, for the confederation feature) isn't
    # produced by any of the three engines -- it passes straight through
    # from the input, row-aligned with everything else since all three
    # engines iterate `matches` in the same given order.
    country_col = matches[["country"]].reset_index(drop=True)
    combined = pd.concat(
        [
            elo_result.match_table.reset_index(drop=True),
            form_only_cols.reset_index(drop=True),
            ad_only_cols.reset_index(drop=True),
            country_col,
        ],
        axis=1,
    )

    return FeatureResult(
        match_table=combined,
        elo_state=elo_result.final_ratings,
        form_state=form_result.final_state,
        attack_defense_state=ad_result.final_state,
    )
