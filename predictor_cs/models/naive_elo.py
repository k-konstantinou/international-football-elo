"""
The original naive baseline (fixed training-fold draw rate + Elo's
expected-score decomposition), wrapped to satisfy the Model interface so
it can sit in the same comparison table as everything else. This is the
floor every other model needs to beat to be worth using.
"""

import numpy as np
import pandas as pd

from predictor_cs.baseline import estimate_draw_rate, add_naive_probabilities, probability_matrix
from predictor_cs.models.base import Model


class NaiveEloModel(Model):
    name = "naive_elo"

    def __init__(self):
        self.draw_rate = None

    def fit(self, train_match_table: pd.DataFrame) -> None:
        self.draw_rate = estimate_draw_rate(train_match_table)

    def predict_proba(self, match_table: pd.DataFrame) -> np.ndarray:
        with_probs = add_naive_probabilities(match_table, self.draw_rate)
        return probability_matrix(with_probs)
