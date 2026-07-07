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

from predictor_cs.models.base import Model, build_features, reorder_proba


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
        return reorder_proba(self.clf, self.clf.predict_proba(X))
