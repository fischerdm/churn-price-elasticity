"""Debiasing option for any alpha/beta learner: fit it on the residualized price change.

Price changes are not random: they depend on X. A flexible learner for alpha
can then absorb part of the price effect, and beta comes out biased, most of
all when dP varies little beyond what X predicts. The fix, borrowed from
double ML, is to let beta learn only from the part of dP that X does not explain:

    m(X)  = E[dP | X], estimated out of fold (cross-fitting)
    fit   logit p = a(X) + beta(X) * (dP - m(X))    with any alpha/beta learner
    then  alpha(X) = a(X) - beta(X) * m(X)          (the level at dP = 0)

so that logit p = alpha(X) + beta(X) * dP, the usual structure. m(X) does not
depend on dP, so beta > 0 still makes every curve monotone in dP.

This removes confounding through X only. It cannot create price variation
that is not there (tariff_steps), nor fix confounders missing from X.

Result: it did NOT help (results/debiasing/README.md). It lowers the average
bias only by flattening beta across policies, and makes the softplus GBM worse.
Kept as a documented negative result; not part of the default sweep.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy.special import expit

from ..diagnostics import crossfit_dP, dP_model


@dataclass
class Debiased:
    """Wrap an alpha/beta learner (a factory returning an unfitted model with
    ``fit(X, dP, y)`` and ``predict_alpha_beta(X)``)."""

    base: Callable[[], object]
    n_splits: int = 5
    seed: int = 0

    base_: object = field(default=None, init=False, repr=False)
    m_model_: object = field(default=None, init=False, repr=False)  # E[dP | X] on all training data

    @staticmethod
    def _df(X) -> pd.DataFrame:
        return X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))

    def fit(self, X, dP, y) -> "Debiased":
        dP = np.asarray(dP, dtype=np.float64)
        m_oof = crossfit_dP(X, dP, n_splits=self.n_splits, seed=self.seed)  # each policy from a model that did not see it
        self.base_ = self.base().fit(X, dP - m_oof, y)
        if getattr(self.base_, "jump", False):
            raise NotImplementedError(f"{type(self).__name__} does not support learners with jump=True")
        self.m_model_ = dP_model(self.seed).fit(self._df(X), dP)  # for new policies
        return self

    def predict_m(self, X) -> np.ndarray:
        """Expected price change given X."""
        return self.m_model_.predict(self._df(X))

    def predict_alpha_beta(self, X) -> tuple[np.ndarray, np.ndarray]:
        """alpha (log-odds at dP = 0) and beta (log-odds per unit dP, > 0 for softplus learners)."""
        a, beta = self.base_.predict_alpha_beta(X)
        return a - beta * self.predict_m(X), beta

    def predict_proba(self, X, dP) -> np.ndarray:
        alpha, beta = self.predict_alpha_beta(X)
        return expit(alpha + beta * np.asarray(dP, dtype=np.float64))
