"""
Orchestrator: load data, run the Elo engine, walk-forward backtest the
naive Elo-only baseline, and print a per-fold + aggregate metrics report.

Run as: python -m predictor_cs.run_backtest
"""

import numpy as np
import pandas as pd

from predictor_cs.config import EloConfig, FormConfig, AttackDefenseConfig
from predictor_cs.data_loading import load_clean_matches
from predictor_cs.validation import walk_forward_folds
from predictor_cs.baseline import estimate_draw_rate, add_naive_probabilities, probability_matrix
from predictor_cs.metrics import evaluate_all


def main():
    elo_config = EloConfig()
    form_config = FormConfig()
    attack_defense_config = AttackDefenseConfig()
    played, future = load_clean_matches()

    print(f"Loaded {len(played):,} played matches, {len(future)} future fixtures held out.\n")

    fold_rows = []
    all_true = []
    all_prob = []

    for year, train_result, test_result in walk_forward_folds(
        played, elo_config, form_config, attack_defense_config
    ):
        draw_rate = estimate_draw_rate(train_result.match_table)
        test_with_probs = add_naive_probabilities(test_result.match_table, draw_rate)

        y_true = test_with_probs["result"].to_numpy()
        y_prob = probability_matrix(test_with_probs)

        metrics = evaluate_all(y_true, y_prob)
        metrics["year"] = year
        metrics["train_draw_rate"] = draw_rate
        fold_rows.append(metrics)

        all_true.append(y_true)
        all_prob.append(y_prob)

    report = pd.DataFrame(fold_rows).set_index("year")
    report = report[
        ["n", "train_draw_rate", "log_loss", "brier_score", "rps", "ece", "roc_auc_ovr", "accuracy"]
    ]
    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")

    print("Per-fold metrics:")
    print(report)
    print()
    print("Mean across folds (unweighted):")
    print(report.drop(columns="n").mean())

    pooled_true = pd.Series(pd.concat([pd.Series(t) for t in all_true], ignore_index=True))
    pooled_prob = np.concatenate(all_prob, axis=0)
    pooled_metrics = evaluate_all(pooled_true.to_numpy(), pooled_prob)
    print()
    print("Pooled across all fold test matches (n =", pooled_metrics["n"], "):")
    for k, v in pooled_metrics.items():
        if k != "n":
            print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
