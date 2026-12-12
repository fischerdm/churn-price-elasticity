"""Plausibility check for a churn model's price effect, using double ML.

This is not a model for pricing: it gives no curves and is not monotone. It
gives one independent number: the average change in churn probability per unit
of dP, estimated with a different method. Compare it with the model's own
average slope:

- They agree: more confidence in the model.
- They disagree: a warning. Possible causes include a confounder missing from
  X or a misspecified model; neither result can be checked against the truth
  on real data.

Method (partially linear model, cross-fitted): remove what X predicts from
both churn and dP, then regress the leftover churn on the leftover dP. With
heterogeneous effects the estimate is a weighted average of the policies'
slopes, weighted by how much their dP varies given X; when that variation is
similar across policies, it is close to the plain average.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold

from .diagnostics import crossfit_dP


def _crossfit_churn(X: pd.DataFrame, y: np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    pred = np.empty(len(y), dtype=np.float64)
    for tr, te in KFold(n_splits, shuffle=True, random_state=seed).split(X):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                           min_samples_leaf=50, categorical_features="from_dtype",
                                           early_stopping=False, random_state=seed)
        pred[te] = m.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    return pred


@dataclass
class DMLCheck:
    slope: float  # average change in churn probability per unit dP
    se: float
    model_slope: float | None = None  # the model's average slope on the same data, if given

    @property
    def ci95(self) -> tuple[float, float]:
        return self.slope - 1.96 * self.se, self.slope + 1.96 * self.se

    @property
    def agrees(self) -> bool | None:
        if self.model_slope is None:
            return None
        lo, hi = self.ci95
        return bool(lo <= self.model_slope <= hi)

    def __str__(self) -> str:
        lo, hi = self.ci95
        s = (f"DML average slope: {self.slope:+.3f} per unit dP "
             f"({self.slope * 0.10:+.2%} churn per +10 pp), 95% CI [{lo:+.3f}, {hi:+.3f}]")
        if self.model_slope is not None:
            s += (f"\nModel average slope: {self.model_slope:+.3f}: "
                  + ("within the DML interval." if self.agrees else "OUTSIDE the DML interval, check the model."))
        return s


def model_average_slope(model, X, dP, delta: float = 0.01) -> float:
    """The model's average change in churn probability per unit dP, at each policy's dP."""
    dP = np.asarray(dP, dtype=np.float64)
    return float(np.mean(model.predict_proba(X, dP + delta) - model.predict_proba(X, dP)) / delta)


def dml_check(X, dP, y, model=None, *, n_splits: int = 5, seed: int = 0) -> DMLCheck:
    """Estimate the average price slope with double ML; compare it with ``model`` if given."""
    X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
    X = X.reset_index(drop=True)
    dP = np.asarray(dP, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    d_res = dP - crossfit_dP(X, dP, n_splits=n_splits, seed=seed)
    y_res = y - _crossfit_churn(X, y.astype(int), n_splits, seed)
    theta = float(np.sum(d_res * y_res) / np.sum(d_res**2))
    psi = (y_res - theta * d_res) * d_res
    se = float(np.sqrt(np.mean(psi**2) / len(y)) / np.mean(d_res**2))

    slope = model_average_slope(model, X, dP) if model is not None else None
    return DMLCheck(slope=theta, se=se, model_slope=slope)
