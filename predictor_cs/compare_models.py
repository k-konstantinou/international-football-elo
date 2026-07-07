"""
Run every candidate model through the identical walk-forward folds and
report metrics side by side, plus two ways of combining them: a simple
average, and a stacked logistic-regression blend. This is how model
selection/combination decisions should be made -- never by eyeballing a
single split.

Run as: python -m predictor_cs.compare_models
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from predictor_cs.config import EloConfig, FormConfig, AttackDefenseConfig
from predictor_cs.data_loading import load_clean_matches
from predictor_cs.validation import walk_forward_folds
from predictor_cs.metrics import evaluate_all, LABELS
from predictor_cs.models.naive_elo import NaiveEloModel
from predictor_cs.models.multinomial_logit import MultinomialLogitModel
from predictor_cs.models.ordinal_logit import OrdinalLogitModel
from predictor_cs.models.gradient_boosting import GradientBoostingModel
from predictor_cs.models.dixon_coles import DixonColesModel

AVERAGE_ENSEMBLE_NAME = "average_ensemble"
STACKED_ENSEMBLE_NAME = "stacked_ensemble"


def build_models(attack_defense_config: AttackDefenseConfig) -> dict:
    """Fresh, unfit model instances -- called once per fold so no model
    ever sees a later fold's training data."""
    return {
        "naive_elo": NaiveEloModel(),
        "multinomial_logit": MultinomialLogitModel(),
        "ordinal_logit": OrdinalLogitModel(),
        "gradient_boosting": GradientBoostingModel(),
        "dixon_coles": DixonColesModel(attack_defense_config),
    }


def _stack_features(fold_probs: dict, base_model_names: list) -> np.ndarray:
    """Concatenate every base model's [p_away, p_draw, p_home] into one
    meta-feature matrix, in a fixed model order."""
    return np.concatenate([fold_probs[name] for name in base_model_names], axis=1)


def _fit_stacker(X_meta: np.ndarray, y_meta: np.ndarray) -> LogisticRegression:
    clf = LogisticRegression(max_iter=2000)
    clf.fit(X_meta, y_meta)
    return clf


def _stacker_predict_proba(clf: LogisticRegression, X_meta: np.ndarray) -> np.ndarray:
    proba = clf.predict_proba(X_meta)
    col_idx = [list(clf.classes_).index(label) for label in LABELS]
    return proba[:, col_idx]


def main():
    elo_config = EloConfig()
    form_config = FormConfig()
    attack_defense_config = AttackDefenseConfig()
    played, future = load_clean_matches()

    base_model_names = list(build_models(attack_defense_config).keys())
    model_names = base_model_names + [AVERAGE_ENSEMBLE_NAME, STACKED_ENSEMBLE_NAME]

    # Collected per fold so the stacker can be fit leave-one-fold-out below
    # (needs each fold's data kept separate, not pre-pooled).
    fold_data = []  # list of (year, fold_probs: {name: (n,3) array}, y_true: (n,) array)

    for year, train_result, test_result in walk_forward_folds(
        played, elo_config, form_config, attack_defense_config
    ):
        models = build_models(attack_defense_config)
        fold_probs = {}
        for name, model in models.items():
            model.fit(train_result.match_table)
            fold_probs[name] = model.predict_proba(test_result.match_table)

        fold_probs[AVERAGE_ENSEMBLE_NAME] = np.mean(
            [fold_probs[name] for name in base_model_names], axis=0
        )

        y_true = test_result.match_table["result"].to_numpy()
        fold_data.append((year, fold_probs, y_true))

    # Leave-one-fold-out stacking: for each fold, fit the meta-learner on
    # every OTHER fold's base-model predictions (each of which was already
    # produced by models trained strictly before that fold's own test year),
    # then apply it to this fold. No fold's own labels are used to fit the
    # weights used to score it -- same spirit as k-fold stacking, just with
    # the walk-forward folds standing in for the k splits.
    for i, (year, fold_probs, y_true) in enumerate(fold_data):
        other_X = np.concatenate(
            [_stack_features(fp, base_model_names) for j, (_, fp, _) in enumerate(fold_data) if j != i]
        )
        other_y = np.concatenate([yt for j, (_, _, yt) in enumerate(fold_data) if j != i])
        stacker = _fit_stacker(other_X, other_y)

        this_X = _stack_features(fold_probs, base_model_names)
        fold_probs[STACKED_ENSEMBLE_NAME] = _stacker_predict_proba(stacker, this_X)

    pooled_true = np.concatenate([yt for _, _, yt in fold_data])
    rows = []
    for name in model_names:
        probs_all = np.concatenate([fp[name] for _, fp, _ in fold_data], axis=0)
        metrics = evaluate_all(pooled_true, probs_all)
        metrics["model"] = name
        rows.append(metrics)

    report = pd.DataFrame(rows).set_index("model")
    report = report[["n", "log_loss", "brier_score", "rps", "ece", "roc_auc_ovr", "accuracy"]]
    report = report.sort_values("log_loss")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    print(f"Pooled metrics across all fold test matches (n = {len(pooled_true)}):\n")
    print(report)


if __name__ == "__main__":
    main()
