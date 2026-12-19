"""Using A/B price-test data with any alpha/beta learner.

In a test, a share of policies gets a randomized arm a (e.g. -5%, 0, +5%) on top
of the tariff price. The arm is independent of everything else, so the churn
difference between arms identifies the price effect without bias, even when
confounders are missing from X. The tariff part of dP stays confounded.

``ABCalibrated``: fit the learner on all data as usual, so beta(X) gets its
pattern from the full portfolio. Then estimate one factor c > 0 from the arms
only:

    logit p_i = eta_hat(X_i, tariff_i) + c * beta_hat(X_i) * a_i,   test policies

eta_hat at the tariff price is held fixed, so only the randomized arm informs c.
The curve is then rotated around the typical tariff price m(X) = E[tariff | X]:

    beta(X)  = c * beta_hat(X)
    alpha(X) = alpha_hat(X) + (1 - c) * beta_hat(X) * m(X)

The level stays where the data are; the slope comes from the experiment.
c > 0 keeps every curve monotone, and the ranking of policies by beta is
unchanged.

A small test gives a noisy c (with 1,500 test policies and arms of +-5%, c
scatters by about +-35% even around a perfect model). ``c_se_`` reports the
standard error of log c. With ``prior_sd`` set, log c is shrunk toward 0
(no correction) in proportion to its noise: a noisy test barely changes the
model, a precise one corrects it fully.

``TestOnly``: fit the learner on the test policies alone, with their total dP.
Not a clean experimental estimate: most of their dP variation still comes from
the tariff, so it is as confounded as the full fit, on less data. A baseline.

Full description: APPROACH.md, 'Using A/B price tests'.

Both need ``fit(X, dP, y, test_offset=..., in_test=...)``; ``run_sweep`` passes
them for models with ``needs_test = True``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit

from ..diagnostics import dP_model


def _df(X) -> pd.DataFrame:
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))


def _rows(X, idx):
    return X.iloc[idx] if isinstance(X, pd.DataFrame) else np.asarray(X)[idx]


@dataclass
class ABCalibrated:
    base: Callable[[], object]  # factory for an alpha/beta learner
    c_bounds: tuple[float, float] = (0.05, 20.0)
    prior_sd: float | None = None  # sd of log c a priori; None = no shrinkage
    seed: int = 0
    needs_test = True

    base_: object = field(default=None, init=False, repr=False)
    m_model_: object = field(default=None, init=False, repr=False)  # E[tariff dP | X]
    c_: float = field(default=1.0, init=False)
    c_raw_: float = field(default=1.0, init=False)  # before shrinkage
    c_se_: float = field(default=np.nan, init=False)  # standard error of log c

    def fit(self, X, dP, y, *, test_offset, in_test) -> "ABCalibrated":
        dP = np.asarray(dP, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        a = np.asarray(test_offset, dtype=np.float64)
        t = np.flatnonzero(in_test)
        if len(t) == 0 or np.ptp(a[t]) == 0:
            raise ValueError("ABCalibrated needs test policies with at least two different arms")

        self.base_ = self.base().fit(X, dP, y)
        if getattr(self.base_, "jump", False):
            raise NotImplementedError(f"{type(self).__name__} does not support learners with jump=True")
        tariff = dP - a
        self.m_model_ = dP_model(self.seed).fit(_df(X), tariff)

        alpha_t, beta_t = self.base_.predict_alpha_beta(_rows(X, t))
        offset = alpha_t + beta_t * tariff[t]  # model's logit at the tariff price, held fixed
        slope = beta_t * a[t]
        yt = y[t]

        def loss(log_c):
            eta = offset + np.exp(log_c) * slope
            return float(np.mean(np.logaddexp(0.0, eta) - yt * eta))

        lo, hi = np.log(self.c_bounds)
        log_c = float(minimize_scalar(loss, bounds=(lo, hi), method="bounded").x)
        h = 1e-3  # observed information of log c, numerically
        info = len(t) * (loss(log_c + h) - 2 * loss(log_c) + loss(log_c - h)) / h**2
        self.c_se_ = float(1 / np.sqrt(info)) if info > 0 else np.inf
        self.c_raw_ = float(np.exp(log_c))
        if self.prior_sd is not None:
            log_c *= self.prior_sd**2 / (self.prior_sd**2 + self.c_se_**2)
        self.c_ = float(np.exp(log_c))
        return self

    def predict_alpha_beta(self, X) -> tuple[np.ndarray, np.ndarray]:
        alpha, beta = self.base_.predict_alpha_beta(X)
        m = self.m_model_.predict(_df(X))
        return alpha + (1.0 - self.c_) * beta * m, self.c_ * beta

    def predict_proba(self, X, dP) -> np.ndarray:
        alpha, beta = self.predict_alpha_beta(X)
        return expit(alpha + beta * np.asarray(dP, dtype=np.float64))


@dataclass
class TestOnly:
    base: Callable[[], object]
    needs_test = True

    base_: object = field(default=None, init=False, repr=False)

    def fit(self, X, dP, y, *, test_offset, in_test) -> "TestOnly":
        t = np.flatnonzero(in_test)
        self.base_ = self.base().fit(_rows(X, t), np.asarray(dP)[t], np.asarray(y)[t])
        return self

    def predict_alpha_beta(self, X):
        return self.base_.predict_alpha_beta(X)

    def predict_proba(self, X, dP) -> np.ndarray:
        return self.base_.predict_proba(X, dP)
