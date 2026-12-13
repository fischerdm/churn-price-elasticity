"""Baseline 2: gradient boosting with a monotone constraint on dP.

Trees see X and dP together; the constraint forces predictions to be
non-decreasing in dP for every policy, without assuming a parametric shape.
There is no per-policy beta, only curves.

Uses LightGBM; lightgbm is imported inside fit/predict, see ``churn.isolation``
(it must not share a process with PyTorch on Intel macOS).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class MonotoneGBM:
    max_iter: int = 1000
    learning_rate: float = 0.05
    num_leaves: int = 15
    min_data_in_leaf: int = 50
    lambda_l2: float = 1.0
    patience: int = 30
    val_fraction: float = 0.15
    seed: int = 0

    booster_: object = field(default=None, init=False, repr=False)

    @staticmethod
    def _design(X, dP) -> pd.DataFrame:
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        return X.reset_index(drop=True).assign(dP=np.asarray(dP, dtype=np.float64))

    def fit(self, X, dP, y) -> "MonotoneGBM":
        import lightgbm as lgb

        Z = self._design(X, dP)
        y = np.asarray(y)
        idx = np.random.default_rng(self.seed).permutation(len(y))
        n_val = int(round(self.val_fraction * len(y)))
        va, tr = idx[:n_val], idx[n_val:]
        params = dict(objective="binary", metric="binary_logloss", learning_rate=self.learning_rate,
                      num_leaves=self.num_leaves, min_data_in_leaf=self.min_data_in_leaf,
                      lambda_l2=self.lambda_l2,
                      monotone_constraints=[1 if c == "dP" else 0 for c in Z.columns],  # non-decreasing in dP
                      seed=self.seed, deterministic=True, verbose=-1)
        dtr = lgb.Dataset(Z.iloc[tr], label=y[tr])
        dva = lgb.Dataset(Z.iloc[va], label=y[va], reference=dtr)
        self.booster_ = lgb.train(params, dtr, num_boost_round=self.max_iter, valid_sets=[dva],
                                  callbacks=[lgb.early_stopping(self.patience, verbose=False)])
        return self

    def predict_proba(self, X, dP) -> np.ndarray:
        return self.booster_.predict(self._design(X, dP), num_iteration=self.booster_.best_iteration)
