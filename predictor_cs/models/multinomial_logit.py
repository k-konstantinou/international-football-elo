"""
Multinomial logistic regression on Elo features: the natural first
"actually learned" model, replacing the naive fixed-draw-rate conversion.
Treats H/D/A as three unordered classes and lets the model learn both the
elo_diff -> outcome relationship (including how draw probability rises
as elo_diff shrinks) and the home-advantage effect, rather than us
hand-picking a home_advantage constant.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from predictor_cs.metrics import LABELS
from predictor_cs.models.base import Model, build_features


class MultinomialLogitModel(Model):
    name = "multinomial_logit"

    def __init__(self):
        self.clf = LogisticRegression(max_iter=1000)

    def fit(self, train_match_table: pd.DataFrame) -> None:
        X = build_features(train_match_table)
        y = train_match_table["result"].to_numpy()
        self.clf.fit(X, y)

    def predict_proba(self, match_table: pd.DataFrame) -> np.ndarray:
        X = build_features(match_table)
        proba = self.clf.predict_proba(X)
        # sklearn orders columns by self.clf.classes_ (alphabetical: A, D, H
        # by luck here, but reorder explicitly to not depend on that).
        col_idx = [list(self.clf.classes_).index(label) for label in LABELS]
        return proba[:, col_idx]
