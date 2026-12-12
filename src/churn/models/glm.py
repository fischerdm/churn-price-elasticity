"""Baseline 1: logistic GLM with dP and dP x feature interactions.

The classic actuarial approach:

    logit p = a0 + X·a + dP·(b0 + X·b)

It has the same alpha/beta structure as the network, but both parts are linear
in X and nothing keeps beta(X) = b0 + X·b positive: for some policies the
fitted curve can decrease in dP.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


@dataclass
class ChurnGLM:
    interactions: list[str] | None = None  # columns interacted with dP; None = all, [] = none
    C: float = 1.0  # inverse L2 strength (on standardized features)
    max_iter: int = 2000

    scaler_: StandardScaler | None = field(default=None, init=False, repr=False)
    columns_: list[str] = field(default_factory=list, init=False, repr=False)
    inter_idx_: np.ndarray | None = field(default=None, init=False, repr=False)
    dP_scale_: float = field(default=1.0, init=False)
    model_: LogisticRegression | None = field(default=None, init=False, repr=False)

    def _xs(self, X) -> np.ndarray:
        return self.scaler_.transform(np.asarray(X, dtype=np.float64))

    def _design(self, Xs: np.ndarray, dP) -> np.ndarray:
        d = (np.asarray(dP, dtype=np.float64) / self.dP_scale_)[:, None]
        return np.hstack([Xs, d, d * Xs[:, self.inter_idx_]])

    def fit(self, X, dP, y) -> "ChurnGLM":
        self.columns_ = list(getattr(X, "columns", range(np.asarray(X).shape[1])))
        cols = self.columns_ if self.interactions is None else self.interactions
        self.inter_idx_ = np.array([self.columns_.index(c) for c in cols], dtype=int)
        self.scaler_ = StandardScaler().fit(np.asarray(X, dtype=np.float64))
        self.dP_scale_ = float(np.std(dP)) or 1.0
        self.model_ = LogisticRegression(C=self.C, max_iter=self.max_iter)
        self.model_.fit(self._design(self._xs(X), dP), np.asarray(y))
        return self

    def predict_alpha_beta(self, X) -> tuple[np.ndarray, np.ndarray]:
        """alpha (log-odds at dP = 0) and beta (log-odds per unit dP); beta may be negative."""
        Xs = self._xs(X)
        w = self.model_.coef_[0]
        k = Xs.shape[1]
        alpha = self.model_.intercept_[0] + Xs @ w[:k]
        beta = (w[k] + Xs[:, self.inter_idx_] @ w[k + 1:]) / self.dP_scale_
        return alpha, beta

    def predict_proba(self, X, dP) -> np.ndarray:
        alpha, beta = self.predict_alpha_beta(X)
        return 1.0 / (1.0 + np.exp(-(alpha + beta * np.asarray(dP, dtype=np.float64))))
