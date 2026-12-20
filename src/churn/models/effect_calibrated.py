"""Calibrating the size of the churn effect with a randomized increase design.

Any learner with ``predict_components`` (alpha, gamma, beta) is fitted on all
data as usual. Then one factor c > 0 is estimated from the comparisons that
chance decided: within each stratum (leakage bin) where some policies got an
increase at random and others not, the observed churn difference between the
two groups is the true effect of the increase there. c is chosen so that the
model's predicted effect, pooled over strata, matches the observed one:

    sum_b w_b * [ mean_{selected in b} sigmoid(alpha + c*(gamma + beta*dP)) - sigmoid(alpha) ]
        = sum_b w_b * [ mean(y | selected in b) - mean(y | not selected in b) ],

with w_b the number of policies in stratum b. The calibrated model is

    logit p = alpha(X) + c*gamma(X) * 1[dP > 0] + c*beta(X) * dP.

- The structure is kept: c*gamma >= 0 and c*beta > 0, so every curve stays
  non-decreasing in dP, and dP never enters the trunk.
- alpha is unchanged, so the curve pivots at 'no letter', where the base
  churn is learned from the policies without an increase.
- The ranking of policies by gamma and beta is unchanged.

The model learns who reacts more, and the experiment says how much. It is the
A/B scale calibration (``ABCalibrated``) applied to the total effect of an
increase, including the letter jump.

``c_se_`` is the standard error of c from the noise of the observed
differences (the base model is treated as fixed). With ``prior_sd``, log c is
shrunk toward 0 (no correction) in proportion to its noise. Without any
stratum where chance decided (a deterministic rule), c stays 1 and
``n_strata_`` is 0.

Used for the correction, the randomized comparison is no longer an
independent check on the same data: ``churn.evaluate_design.design_check``
then returns a ratio of 1 by construction. An independent check needs fresh
data, such as next year's renewal or a held-out part of the portfolio.

The comparison uses the training data, as a pricing team would; it needs
``fit(X, dP, y, strata=..., propensity=...)``, which
``churn.evaluate_design`` passes for models with ``needs_design = True``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

MIN_GROUP = 30  # policies per group for a stratum to count


@dataclass
class EffectCalibrated:
    base: Callable[[], object]  # factory for a learner with predict_components
    c_bounds: tuple[float, float] = (0.05, 20.0)
    prior_sd: float | None = None  # sd of log c a priori; None = no shrinkage
    needs_design = True

    base_: object = field(default=None, init=False, repr=False)
    c_: float = field(default=1.0, init=False)
    c_raw_: float = field(default=1.0, init=False)  # before shrinkage
    c_se_: float = field(default=np.nan, init=False)
    n_strata_: int = field(default=0, init=False)
    observed_effect_: float = field(default=np.nan, init=False)  # pooled, per policy
    predicted_effect_: float = field(default=np.nan, init=False)  # pooled, before calibration

    def fit(self, X, dP, y, *, strata, propensity) -> "EffectCalibrated":
        dP = np.asarray(dP, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        strata, propensity = np.asarray(strata), np.asarray(propensity, dtype=np.float64)
        self.base_ = self.base().fit(X, dP, y)
        alpha, gamma, beta = self.base_.predict_components(X)
        letter = dP > 0
        shift = gamma * letter + beta * dP  # zero without a letter

        random = (propensity > 0) & (propensity < 1)  # only where chance decided
        groups, w, obs, var = [], [], [], []
        for b in np.unique(strata[random]):
            s, n = random & (strata == b) & letter, random & (strata == b) & ~letter
            if s.sum() < MIN_GROUP or n.sum() < MIN_GROUP:
                continue
            groups.append(np.flatnonzero(s))
            w.append(s.sum() + n.sum())
            obs.append(y[s].mean() - y[n].mean())
            var.append(y[s].var(ddof=1) / s.sum() + y[n].var(ddof=1) / n.sum())
        self.n_strata_ = len(groups)
        if not groups:
            return self  # nothing randomized: no calibration

        w = np.asarray(w, dtype=np.float64) / np.sum(w)
        target = float(w @ np.asarray(obs))
        target_se = float(np.sqrt(w**2 @ np.asarray(var)))
        p0 = expit(alpha)

        def predicted(c: float) -> float:  # pooled predicted effect at factor c, increasing in c
            return float(sum(wb * (expit(alpha[g] + c * shift[g]) - p0[g]).mean() for wb, g in zip(w, groups)))

        self.observed_effect_, self.predicted_effect_ = target, predicted(1.0)
        lo, hi = self.c_bounds
        if predicted(lo) >= target:
            c = lo
        elif predicted(hi) <= target:
            c = hi
        else:
            c = brentq(lambda v: predicted(v) - target, lo, hi)
        slope = (predicted(c * 1.01) - predicted(c * 0.99)) / (0.02 * c)  # d predicted / d c
        self.c_raw_ = float(c)
        self.c_se_ = float(target_se / slope) if slope > 0 else np.inf
        if self.prior_sd is not None:  # shrink log c toward 0 by its noise
            se_log = self.c_se_ / c
            c = float(np.exp(np.log(c) * self.prior_sd**2 / (self.prior_sd**2 + se_log**2)))
        self.c_ = float(c)
        return self

    def predict_components(self, X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        alpha, gamma, beta = self.base_.predict_components(X)
        return alpha, self.c_ * gamma, self.c_ * beta

    def predict_alpha_beta(self, X) -> tuple[np.ndarray, np.ndarray]:
        alpha, _, beta = self.predict_components(X)
        return alpha, beta

    def predict_proba(self, X, dP) -> np.ndarray:
        alpha, gamma, beta = self.predict_components(X)
        dP = np.asarray(dP, dtype=np.float64)
        return expit(alpha + gamma * (dP > 0) + beta * dP)
