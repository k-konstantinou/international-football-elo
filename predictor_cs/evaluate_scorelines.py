"""
Walk-forward validation of the scoreline predictions themselves (not the
collapsed W/D/L probabilities -- see compare_models.py for that).

Run as: python -m predictor_cs.evaluate_scorelines
"""

import numpy as np
import pandas as pd

from predictor_cs.config import EloConfig, FormConfig, AttackDefenseConfig
from predictor_cs.data_loading import load_clean_matches
from predictor_cs.validation import walk_forward_folds
from predictor_cs.models.dixon_coles import DixonColesModel
from predictor_cs.scoreline_metrics import evaluate_scorelines, most_common_scoreline_baseline


def main():
    elo_config = EloConfig()
    form_config = FormConfig()
    attack_defense_config = AttackDefenseConfig()
    played, future = load_clean_matches()

    fold_rows = []
    baseline_hit_rates = []

    for year, train_result, test_result in walk_forward_folds(
        played, elo_config, form_config, attack_defense_config
    ):
        model = DixonColesModel(attack_defense_config)
        model.fit(train_result.match_table)

        metrics = evaluate_scorelines(
            test_result.match_table, model, attack_defense_config.max_goals
        )
        metrics["year"] = year
        metrics["rho"] = model.rho
        fold_rows.append(metrics)

        baseline_hit_rates.append(
            most_common_scoreline_baseline(
                train_result.match_table, test_result.match_table, attack_defense_config.max_goals
            )
        )

    report = pd.DataFrame(fold_rows).set_index("year")
    report = report[
        [
            "n",
            "rho",
            "mean_neg_log_likelihood",
            "hit_rate_top1",
            "hit_rate_top3",
            "hit_rate_top5",
            "home_goals_mae",
            "away_goals_mae",
            "home_goals_rmse",
            "away_goals_rmse",
        ]
    ]
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")

    print("Per-fold scoreline metrics:")
    print(report)
    print()
    weights = report["n"]
    weighted_mean = (report.drop(columns="n").multiply(weights, axis=0)).sum() / weights.sum()
    print("Weighted mean across folds (weighted by fold size):")
    print(weighted_mean)
    print()
    print(
        "Naive 'always guess most common training scoreline' hit_rate_top1 "
        f"(mean across folds): {np.mean(baseline_hit_rates):.4f}"
    )


if __name__ == "__main__":
    main()
