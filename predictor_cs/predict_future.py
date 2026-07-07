"""
Fit on all played history, then predict the held-out future fixtures --
both W/D/L probabilities and the new capability: expected goals and
most-likely scorelines.

Run as: python -m predictor_cs.predict_future
"""

import pandas as pd

from predictor_cs.config import EloConfig, FormConfig, AttackDefenseConfig
from predictor_cs.data_loading import load_clean_matches
from predictor_cs.features import run_features
from predictor_cs.models.dixon_coles import DixonColesModel


def main():
    elo_config = EloConfig()
    form_config = FormConfig()
    attack_defense_config = AttackDefenseConfig()
    played, future = load_clean_matches()

    history = run_features(played, elo_config, form_config, attack_defense_config)

    future_sorted = future.sort_values("date").reset_index(drop=True)
    future_features = run_features(
        future_sorted,
        elo_config,
        form_config,
        attack_defense_config,
        elo_state=history.elo_state,
        form_state=history.form_state,
        attack_defense_state=history.attack_defense_state,
    )

    model = DixonColesModel(attack_defense_config)
    model.fit(history.match_table)

    scorelines = model.predict_scorelines(future_features.match_table, top_k=3)
    probs = model.predict_proba(future_features.match_table)  # [p_away, p_draw, p_home]

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    for i, row in scorelines.iterrows():
        p_away, p_draw, p_home = probs[i]
        top = ", ".join(f"{h}-{a} ({p*100:.0f}%)" for (h, a), p in row["top_scorelines"])
        print(
            f"{row['date'].date()}  {row['home_team']:20s} vs {row['away_team']:20s}  "
            f"xG: {row['expected_home_goals']:.2f}-{row['expected_away_goals']:.2f}  "
            f"W/D/L: {p_home*100:.0f}/{p_draw*100:.0f}/{p_away*100:.0f}  "
            f"top scorelines: {top}"
        )


if __name__ == "__main__":
    main()
