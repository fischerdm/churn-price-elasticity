"""Checks a pricing team should run before trusting an estimated price sensitivity.

beta is identified only by the part of the price change that the features do
not explain. If X predicts dP almost perfectly (a deterministic tariff), no
model can separate the price effect from the effect of the rating factors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold


def dP_model(seed: int = 0) -> HistGradientBoostingRegressor:
    """The default learner for E[dP | X] (see ``crossfit_dP``)."""
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                         categorical_features="from_dtype", early_stopping=False,
                                         random_state=seed)


def crossfit_dP(X, dP, n_splits: int = 5, seed: int = 0, model_factory=None) -> np.ndarray:
    """Out-of-fold predictions of E[dP | X] (each policy predicted by a model
    that did not see it). Also the first step of double-ML style debiasing.

    The default learner is scikit-learn's histogram gradient boosting, not
    LightGBM: on Intel macOS, LightGBM and PyTorch load clashing OpenMP
    runtimes and LightGBM segfaults in the same process.
    """
    X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
    dP = np.asarray(dP, dtype=np.float64)
    if model_factory is None:
        def model_factory():
            return dP_model(seed)
    pred = np.empty_like(dP)
    for tr, te in KFold(n_splits, shuffle=True, random_state=seed).split(X):
        pred[te] = model_factory().fit(X.iloc[tr], dP[tr]).predict(X.iloc[te])
    return pred


@dataclass
class IdentificationReport:
    r2: float  # share of the variance of dP explained by X (out of fold)
    residual_sd: float  # sd of dP - E[dP | X]: the variation that identifies beta
    dP_sd: float
    verdict: str  # "ok", "limited" or "weak"

    def __str__(self) -> str:
        return (f"Identification: {self.verdict}. X explains {self.r2:.0%} of the variance of dP; "
                f"residual sd {self.residual_sd:.3f} (raw sd {self.dP_sd:.3f}).")


def identification_check(X, dP, *, weak_r2: float = 0.95, limited_r2: float = 0.80,
                         min_residual_sd: float = 0.01, **crossfit_kwargs) -> IdentificationReport:
    """How much price variation is left after accounting for X?

    verdict:
      - weak:    R² >= weak_r2 or residual sd < min_residual_sd. beta is barely
                 identified; estimates mostly reflect the model's assumptions.
      - limited: R² >= limited_r2. Expect noisy beta; report it by segment.
      - ok:      otherwise.
    """
    dP = np.asarray(dP, dtype=np.float64)
    resid = dP - crossfit_dP(X, dP, **crossfit_kwargs)
    r2 = float(1.0 - resid.var() / dP.var()) if dP.var() > 0 else 1.0
    rsd = float(resid.std())
    if r2 >= weak_r2 or rsd < min_residual_sd:
        verdict = "weak"
    elif r2 >= limited_r2:
        verdict = "limited"
    else:
        verdict = "ok"
    return IdentificationReport(r2=r2, residual_sd=rsd, dP_sd=float(dP.std()), verdict=verdict)
