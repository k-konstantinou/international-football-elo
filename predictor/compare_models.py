"""
Run every candidate model through the identical walk-forward folds and
report metrics side by side, plus a simple-average ensemble of all of
them. This is how model selection/combination decisions should be made --
never by eyeballing a single split.

Run as: python -m predictor.compare_models
"""

import numpy as np
import pandas as pd

from predictor.config import EloConfig, FormConfig
from predictor.data_loading import load_clean_matches
from predictor.validation import walk_forward_folds
from predictor.metrics import evaluate_all
from predictor.models.naive_elo import NaiveEloModel
from predictor.models.multinomial_logit import MultinomialLogitModel
from predictor.models.ordinal_logit import OrdinalLogitModel
from predictor.models.gradient_boosting import GradientBoostingModel

ENSEMBLE_NAME = "average_ensemble"


def build_models() -> dict:
    """Fresh, unfit model instances -- called once per fold so no model
    ever sees a later fold's training data."""
    return {
        "naive_elo": NaiveEloModel(),
        "multinomial_logit": MultinomialLogitModel(),
        "ordinal_logit": OrdinalLogitModel(),
        "gradient_boosting": GradientBoostingModel(),
    }


def main():
    elo_config = EloConfig()
    form_config = FormConfig()
    played, future = load_clean_matches()

    model_names = list(build_models().keys()) + [ENSEMBLE_NAME]
    pooled_true = []
    pooled_probs = {name: [] for name in model_names}

    for year, train_result, test_result in walk_forward_folds(played, elo_config, form_config):
        models = build_models()
        fold_probs = {}
        for name, model in models.items():
            model.fit(train_result.match_table)
            fold_probs[name] = model.predict_proba(test_result.match_table)

        fold_probs[ENSEMBLE_NAME] = np.mean(
            [fold_probs[name] for name in models], axis=0
        )

        y_true = test_result.match_table["result"].to_numpy()
        pooled_true.append(y_true)
        for name in model_names:
            pooled_probs[name].append(fold_probs[name])

    y_true_all = np.concatenate(pooled_true)

    rows = []
    for name in model_names:
        probs_all = np.concatenate(pooled_probs[name], axis=0)
        metrics = evaluate_all(y_true_all, probs_all)
        metrics["model"] = name
        rows.append(metrics)

    report = pd.DataFrame(rows).set_index("model")
    report = report[["n", "log_loss", "brier_score", "rps", "ece", "roc_auc_ovr", "accuracy"]]
    report = report.sort_values("log_loss")

    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    print(f"Pooled metrics across all fold test matches (n = {len(y_true_all)}):\n")
    print(report)


if __name__ == "__main__":
    main()
