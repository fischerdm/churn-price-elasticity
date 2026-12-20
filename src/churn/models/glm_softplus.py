"""Softplus GLM: the alpha/beta structure with both parts linear in X.

    logit p = alpha(X) + beta(X) * dP
    alpha(X) = a0 + X·a
    beta(X)  = softplus(b0 + X·b)  > 0

Same structure as the alpha/beta network, so every curve is monotone in dP by
construction; the only difference is that alpha and beta are linear in X (beta
inside the softplus). Comparing the two shows what the network's non-linearity
adds. Unlike ``ChurnGLM``, beta cannot turn negative.

With ``jump=True`` a jump for receiving an increase at all is added:

    logit p = alpha(X) + gamma(X) * 1[dP > 0] + beta(X) * dP
    gamma(X) = softplus(g0 + X·g)  >= 0

The curve is then still non-decreasing in dP for every policy: it steps up by
gamma at dP = 0 and rises linearly after.

Fitted by L-BFGS on the log loss with an L2 penalty on a, b and g (not on the
intercepts), on standardized X and dP / std(dP).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from ._start import pooled_start


def _softplus(z):
    return np.logaddexp(0.0, z)


@dataclass
class SoftplusGLM:
    C: float = 1.0  # inverse L2 strength, as in sklearn's LogisticRegression
    beta_init: float = 0.5  # starting beta on the internal (scaled dP) axis
    jump: bool = False  # add gamma(X) * 1[dP > 0]
    max_iter: int = 2000

    scaler_: StandardScaler | None = field(default=None, init=False, repr=False)
    dP_scale_: float = field(default=1.0, init=False)
    coef_: np.ndarray | None = field(default=None, init=False, repr=False)  # [a0, a, b0, b(, g0, g)]

    def _xs(self, X) -> np.ndarray:
        return self.scaler_.transform(np.asarray(X, dtype=np.float64))

    def _split(self, w: np.ndarray, k: int):
        a0, a, b0, b = w[0], w[1:k + 1], w[k + 1], w[k + 2:2 * k + 2]
        g0, g = (w[2 * k + 2], w[2 * k + 3:]) if self.jump else (None, None)
        return a0, a, b0, b, g0, g

    def fit(self, X, dP, y) -> "SoftplusGLM":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        dP = np.asarray(dP, dtype=np.float64)
        self.scaler_ = StandardScaler().fit(X)
        self.dP_scale_ = float(np.std(dP)) or 1.0
        Xs = self._xs(X)
        d = dP / self.dP_scale_
        j = (dP > 0).astype(np.float64)
        n, k = Xs.shape
        lam = 1.0 / (self.C * n)  # sklearn: 0.5*||w||^2 + C*sum(loss)  ==  n*C*(mean loss + lam/2*||w||^2)

        def loss_grad(w):
            a0, a, b0, b, g0, g = self._split(w, k)
            u = b0 + Xs @ b
            eta = a0 + Xs @ a + _softplus(u) * d
            pen = a @ a + b @ b
            if self.jump:
                v = g0 + Xs @ g
                eta = eta + _softplus(v) * j
                pen = pen + g @ g
            # log loss = log(1 + e^eta) - y*eta, written stably
            loss = np.mean(np.logaddexp(0.0, eta) - y * eta) + 0.5 * lam * pen
            r = (expit(eta) - y) / n
            rb = r * d * expit(u)  # d softplus(u)/du = sigmoid(u)
            grad = [[r.sum()], Xs.T @ r + lam * a, [rb.sum()], Xs.T @ rb + lam * b]
            if self.jump:
                rg = r * j * expit(v)
                grad += [[rg.sum()], Xs.T @ rg + lam * g]
            return loss, np.concatenate(grad)

        rate = y.mean()
        w0 = np.zeros((3 if self.jump else 2) * (k + 1))
        w0[0] = np.log(rate / (1 - rate))
        w0[k + 1] = np.log(np.expm1(self.beta_init))
        if self.jump:  # start from the best constant model (see churn.models._start)
            w0[0], w0[2 * k + 2], w0[k + 1] = pooled_start(d, j, y, Xs)
        res = minimize(loss_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.coef_ = res.x
        return self

    def predict_components(self, X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """alpha (log-odds at dP = 0, no letter), gamma (jump at dP > 0, >= 0;
        zero without ``jump``) and beta (log-odds per unit raw dP, > 0)."""
        Xs = self._xs(X)
        a0, a, b0, b, g0, g = self._split(self.coef_, Xs.shape[1])
        gamma = _softplus(g0 + Xs @ g) if self.jump else np.zeros(len(Xs))
        return a0 + Xs @ a, gamma, _softplus(b0 + Xs @ b) / self.dP_scale_

    def predict_alpha_beta(self, X) -> tuple[np.ndarray, np.ndarray]:
        """alpha (log-odds at dP = 0) and beta (log-odds per unit raw dP, always > 0)."""
        alpha, _, beta = self.predict_components(X)
        return alpha, beta

    def predict_proba(self, X, dP) -> np.ndarray:
        alpha, gamma, beta = self.predict_components(X)
        dP = np.asarray(dP, dtype=np.float64)
        return expit(alpha + gamma * (dP > 0) + beta * dP)
