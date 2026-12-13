"""Softplus GLM: the alpha/beta structure with both parts linear in X.

    logit p = alpha(X) + beta(X) * dP
    alpha(X) = a0 + X·a
    beta(X)  = softplus(b0 + X·b)  > 0

Same structure as the alpha/beta network, so every curve is monotone in dP by
construction; the only difference is that alpha and beta are linear in X (beta
inside the softplus). Comparing the two shows what the network's non-linearity
adds. Unlike ``ChurnGLM``, beta cannot turn negative.

Fitted by L-BFGS on the log loss with an L2 penalty on a and b (not on the
intercepts), on standardized X and dP / std(dP).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler


def _softplus(z):
    return np.logaddexp(0.0, z)


@dataclass
class SoftplusGLM:
    C: float = 1.0  # inverse L2 strength, as in sklearn's LogisticRegression
    beta_init: float = 0.5  # starting beta on the internal (scaled dP) axis
    max_iter: int = 2000

    scaler_: StandardScaler | None = field(default=None, init=False, repr=False)
    dP_scale_: float = field(default=1.0, init=False)
    coef_: np.ndarray | None = field(default=None, init=False, repr=False)  # [a0, a, b0, b]

    def _xs(self, X) -> np.ndarray:
        return self.scaler_.transform(np.asarray(X, dtype=np.float64))

    def _split(self, w: np.ndarray, k: int):
        return w[0], w[1:k + 1], w[k + 1], w[k + 2:]

    def fit(self, X, dP, y) -> "SoftplusGLM":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.scaler_ = StandardScaler().fit(X)
        self.dP_scale_ = float(np.std(dP)) or 1.0
        Xs = self._xs(X)
        d = np.asarray(dP, dtype=np.float64) / self.dP_scale_
        n, k = Xs.shape
        lam = 1.0 / (self.C * n)  # sklearn: 0.5*||w||^2 + C*sum(loss)  ==  n*C*(mean loss + lam/2*||w||^2)

        def loss_grad(w):
            a0, a, b0, b = self._split(w, k)
            u = b0 + Xs @ b
            eta = a0 + Xs @ a + _softplus(u) * d
            # log loss = log(1 + e^eta) - y*eta, written stably
            loss = np.mean(np.logaddexp(0.0, eta) - y * eta) + 0.5 * lam * (a @ a + b @ b)
            r = (expit(eta) - y) / n
            rb = r * d * expit(u)  # d softplus(u)/du = sigmoid(u)
            grad = np.concatenate([[r.sum()], Xs.T @ r + lam * a, [rb.sum()], Xs.T @ rb + lam * b])
            return loss, grad

        rate = y.mean()
        w0 = np.zeros(2 * k + 2)
        w0[0] = np.log(rate / (1 - rate))
        w0[k + 1] = np.log(np.expm1(self.beta_init))
        res = minimize(loss_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.coef_ = res.x
        return self

    def predict_alpha_beta(self, X) -> tuple[np.ndarray, np.ndarray]:
        """alpha (log-odds at dP = 0) and beta (log-odds per unit raw dP, always > 0)."""
        Xs = self._xs(X)
        a0, a, b0, b = self._split(self.coef_, Xs.shape[1])
        return a0 + Xs @ a, _softplus(b0 + Xs @ b) / self.dP_scale_

    def predict_proba(self, X, dP) -> np.ndarray:
        alpha, beta = self.predict_alpha_beta(X)
        return expit(alpha + beta * np.asarray(dP, dtype=np.float64))
