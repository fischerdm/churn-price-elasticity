"""Data-driven starting values for learners with a jump term.

With a letter jump, gamma and beta are separated only by the spread of the
increases among policies that got one, which is weakly identified. Learners
that stop early (boosting, networks) then stay near their starting values, so
a fixed guess biases the split.

The start is the maximum-likelihood fit of

    logit p = a0 + Xs·a + softplus(zg) * j + softplus(zb) * d,

with alpha linear in the standardized features and one gamma and one beta for
all policies. Adjusting for X matters: without it, the constant fit is
confounded (e.g. large % increases go to low premiums) and can put beta at
zero, where the softplus is flat and no learner moves away again. For the
same reason zg and zb are kept within [Z_MIN, Z_MAX].
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

Z_MIN, Z_MAX = -4.0, 6.0  # softplus(-4) = 0.018 with slope 0.018: still movable


def pooled_start(d: np.ndarray, j: np.ndarray, y: np.ndarray, X=None) -> tuple[float, float, float]:
    """Starting values (a0, zg, zb): a0 is alpha at the average policy, zg and
    zb are gamma and beta on the softplus input scale (d on the learner's
    internal scale, j = 1[dP > 0])."""
    d, j, y = (np.asarray(v, dtype=np.float64) for v in (d, j, y))
    n = len(y)
    if X is None:
        Xs = np.zeros((n, 0))
    else:
        X = np.asarray(X, dtype=np.float64)
        sd = X.std(axis=0)
        Xs = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    k = Xs.shape[1]
    lam = 1e-4  # tiny ridge on the slopes, for stability with collinear features

    def loss_grad(w):
        a0, a, zg, zb = w[0], w[1:k + 1], w[k + 1], w[k + 2]
        eta = a0 + Xs @ a + np.logaddexp(0.0, zg) * j + np.logaddexp(0.0, zb) * d
        r = (expit(eta) - y) / n
        loss = np.mean(np.logaddexp(0.0, eta) - y * eta) + 0.5 * lam * a @ a
        grad = np.concatenate([[r.sum()], Xs.T @ r + lam * a,
                               [(r * j).sum() * expit(zg), (r * d).sum() * expit(zb)]])
        return loss, grad

    rate = np.clip(y.mean(), 1e-4, 1 - 1e-4)
    w0 = np.zeros(k + 3)
    w0[0], w0[k + 1], w0[k + 2] = np.log(rate / (1 - rate)), np.log(np.expm1(0.3)), np.log(np.expm1(0.5))
    bounds = [(None, None)] * (k + 1) + [(Z_MIN, Z_MAX)] * 2
    res = minimize(loss_grad, w0, jac=True, method="L-BFGS-B", bounds=bounds)
    return float(res.x[0]), float(res.x[k + 1]), float(res.x[k + 2])


def calibrated_level(d: np.ndarray, j: np.ndarray, y: np.ndarray, zg: float, zb: float) -> float:
    """The one alpha, for all policies, at which the start reproduces the
    observed churn rate. A learner that starts every policy at the same alpha
    (boosting) needs this: alpha at the average policy, as returned by
    ``pooled_start``, lies below the logit of the average churn rate, and with
    early stopping the gap would be pushed into gamma."""
    from scipy.optimize import brentq

    shift = np.logaddexp(0.0, zg) * np.asarray(j, np.float64) + np.logaddexp(0.0, zb) * np.asarray(d, np.float64)
    target = float(np.mean(y))
    return float(brentq(lambda a: expit(a + shift).mean() - target, -20.0, 20.0))
