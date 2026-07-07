"""
Ordinal (proportional-odds) logistic regression on Elo features.

Unlike the plain multinomial model, this respects that the outcomes have
a natural order (Away win < Draw < Home win, by goal difference) instead
of treating them as three unrelated classes. Fits fewer parameters than
multinomial logit (one coefficient per feature plus two threshold cutpoints,
rather than a separate coefficient set per class), which can generalize
better when the ordinal assumption roughly holds.
"""

import numpy as np
import pandas as pd
from statsmodels.miscmodels.ordinal_model import OrderedModel

from predictor_cs.metrics import LABELS
from predictor_cs.models.base import Model, build_features


class OrdinalLogitModel(Model):
    name = "ordinal_logit"

    def __init__(self):
        self.result_ = None
        # OrderedModel has no intercept term and errors out if any feature
        # column is literally constant within the training fold -- this
        # happens for rare tier/confederation dummies in sparse early folds
        # (e.g. no world_cup_finals matches yet in a 1970s training window,
        # so tier_world_cup_finals is all-zero). Those columns are dropped
        # per fold and the same subset is used again at predict time.
        self._active_cols: list[str] | None = None

    def fit(self, train_match_table: pd.DataFrame) -> None:
        X = build_features(train_match_table).reset_index(drop=True)
        self._active_cols = X.columns[X.nunique() > 1].tolist()
        X = X[self._active_cols]
        y = pd.Series(
            pd.Categorical(train_match_table["result"], categories=LABELS, ordered=True)
        ).reset_index(drop=True)
        model = OrderedModel(y, X, distr="logit")
        self.result_ = model.fit(method="bfgs", disp=False)

    def predict_proba(self, match_table: pd.DataFrame) -> np.ndarray:
        X = build_features(match_table)[self._active_cols]
        # OrderedModel.predict returns probabilities in the same category
        # order the model was fit with (LABELS), so no reordering needed.
        return np.asarray(self.result_.predict(X))
