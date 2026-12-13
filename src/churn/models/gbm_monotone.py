"""Baseline 2: gradient boosting with a monotone constraint on dP.

Trees see X and dP together; the constraint forces predictions to be
non-decreasing in dP for every policy, without assuming a parametric shape.
There is no per-policy beta, only curves.

Uses scikit-learn's HistGradientBoostingClassifier rather than LightGBM: on
Intel macOS, LightGBM and PyTorch load clashing OpenMP runtimes (see README).
The two implement the same algorithm, including monotone constraints.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


@dataclass
class MonotoneGBM:
    max_iter: int = 1000
    learning_rate: float = 0.05
    max_leaf_nodes: int = 15
    min_samples_leaf: int = 50
    l2_regularization: float = 1.0
    validation_fraction: float = 0.15
    seed: int = 0

    model_: HistGradientBoostingClassifier | None = field(default=None, init=False, repr=False)

    @staticmethod
    def _design(X, dP) -> pd.DataFrame:
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        return X.reset_index(drop=True).assign(dP=np.asarray(dP, dtype=np.float64))

    def fit(self, X, dP, y) -> "MonotoneGBM":
        Z = self._design(X, dP)
        self.model_ = HistGradientBoostingClassifier(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            monotonic_cst={"dP": 1},  # non-decreasing in dP
            categorical_features="from_dtype",
            early_stopping=True,
            validation_fraction=self.validation_fraction,
            n_iter_no_change=30,
            random_state=self.seed,
        ).fit(Z, np.asarray(y))
        return self

    def predict_proba(self, X, dP) -> np.ndarray:
        return self.model_.predict_proba(self._design(X, dP))[:, 1]
