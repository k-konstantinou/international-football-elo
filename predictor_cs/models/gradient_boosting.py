"""
Gradient-boosted trees on Elo features.

Captures non-linear effects and feature interactions automatically (e.g.
home advantage possibly mattering more at small elo_diff than large), at
the cost of being less interpretable and more prone to overfitting a small
feature set. Needs to actually beat the simpler linear models in the
comparison table to justify its extra complexity.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from predictor_cs.metrics import LABELS
from predictor_cs.models.base import Model, build_features


class GradientBoostingModel(Model):
    name = "gradient_boosting"

    def __init__(self):
        self.clf = HistGradientBoostingClassifier(max_depth=3, random_state=42)

    def fit(self, train_match_table: pd.DataFrame) -> None:
        X = build_features(train_match_table)
        y = train_match_table["result"].to_numpy()
        self.clf.fit(X, y)

    def predict_proba(self, match_table: pd.DataFrame) -> np.ndarray:
        X = build_features(match_table)
        proba = self.clf.predict_proba(X)
        col_idx = [list(self.clf.classes_).index(label) for label in LABELS]
        return proba[:, col_idx]
