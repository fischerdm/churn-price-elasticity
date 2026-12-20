"""Softplus GBM: the alpha/beta structure with both parts learned by LightGBM.

    logit p = f_a(X) + softplus(f_b(X)) * dP,   beta(X) = softplus(f_b(X)) > 0

Same structure as the alpha/beta network and the softplus GLM, so every curve
is monotone in dP by construction; here f_a and f_b are boosted trees. Unlike
``MonotoneGBM``, it gives an explicit beta per policy and smooth curves in dP
(trees only split on X; dP never enters them).

Implementation: LightGBM with two outputs per policy (``num_class=2``) and a
custom objective. With p = sigmoid(eta) and r = p - y, the log-loss gradients are

    d/d f_a = r                     d/d f_b = r * dP * sigmoid(f_b)

and the Gauss-Newton Hessians p(1-p) and p(1-p) * (dP * sigmoid(f_b))^2, which
are always positive. Early stopping on the log loss of a validation split.

With ``jump=True`` a third output adds a jump for receiving an increase at all,
gamma(X) = softplus(f_g(X)) >= 0 times j = 1[dP > 0], with gradient
r * j * sigmoid(f_g) and Hessian p(1-p) * (j * sigmoid(f_g))^2. Curves stay
non-decreasing in dP.

lightgbm is imported inside fit/predict: see ``churn.isolation``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit

from ._start import calibrated_level, pooled_start


def _softplus(z):
    return np.logaddexp(0.0, z)


def _eta(F: np.ndarray, d: np.ndarray, j: np.ndarray | None) -> np.ndarray:
    eta = F[:, 0] + _softplus(F[:, 1]) * d
    return eta if j is None else eta + _softplus(F[:, 2]) * j


def softplus_grad_hess(F: np.ndarray, y: np.ndarray, d: np.ndarray,
                       j: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and Gauss-Newton Hessian of the log loss, columns (f_a, f_b),
    plus f_g when the jump indicator j is given."""
    sb = expit(F[:, 1])
    p = expit(_eta(F, d, j))
    w = p * (1.0 - p)
    r = p - y
    grad, hess = [r, r * d * sb], [w, w * (d * sb) ** 2]
    if j is not None:
        sg = expit(F[:, 2])
        grad.append(r * j * sg)
        hess.append(w * (j * sg) ** 2)
    return np.column_stack(grad), np.maximum(np.column_stack(hess), 1e-12)


def _log_loss(F: np.ndarray, y: np.ndarray, d: np.ndarray, j: np.ndarray | None = None) -> float:
    eta = _eta(F, d, j)
    return float(np.mean(np.logaddexp(0.0, eta) - y * eta))


@dataclass
class SoftplusGBM:
    learning_rate: float = 0.05
    num_leaves: int = 15
    min_data_in_leaf: int = 50
    lambda_l2: float = 1.0
    max_rounds: int = 2000
    patience: int = 50
    val_fraction: float = 0.15
    beta_init: float = 0.5  # starting beta on the internal (scaled dP) axis
    jump: bool = False  # add gamma(X) * 1[dP > 0]
    seed: int = 0

    booster_: object = field(default=None, init=False, repr=False)
    init_: np.ndarray | None = field(default=None, init=False, repr=False)  # starting (f_a, f_b(, f_g))
    dP_scale_: float = field(default=1.0, init=False)

    @staticmethod
    def _x(X) -> np.ndarray:
        return np.asarray(X, dtype=np.float64)

    def fit(self, X, dP, y) -> "SoftplusGBM":
        import lightgbm as lgb

        X = self._x(X)
        y = np.asarray(y, dtype=np.float64)
        dP = np.asarray(dP, dtype=np.float64)
        self.dP_scale_ = float(np.std(dP)) or 1.0
        d = dP / self.dP_scale_
        j = (dP > 0).astype(np.float64) if self.jump else None
        k = 3 if self.jump else 2

        idx = np.random.default_rng(self.seed).permutation(len(y))
        n_val = int(round(self.val_fraction * len(y)))
        va, tr = idx[:n_val], idx[n_val:]

        rate = y[tr].mean()
        if self.jump:  # start from the best constant model: early stopping keeps the trees near the start
            _, zg, zb = pooled_start(d[tr], j[tr], y[tr], X[tr])
            a = calibrated_level(d[tr], j[tr], y[tr], zg, zb)  # every policy starts at the same alpha
            self.init_ = np.array([a, zb, zg])
        else:
            self.init_ = np.array([np.log(rate / (1 - rate)), np.log(np.expm1(self.beta_init))])
        init = np.tile(self.init_, (len(y), 1))
        dtr = lgb.Dataset(X[tr], label=y[tr], init_score=init[tr], free_raw_data=False)
        dva = lgb.Dataset(X[va], label=y[va], init_score=init[va], reference=dtr)
        sub = lambda idx: (d[idx], None if j is None else j[idx])
        dj_of = {id(dtr): sub(tr), id(dva): sub(va)}

        def as_2d(preds, n):  # LightGBM >= 4 passes (n, k); older versions a flat class-major array
            return preds if preds.ndim == 2 else preds.reshape(n, k, order="F")

        def objective(preds, data):
            dd, jj = dj_of[id(data)]
            g, h = softplus_grad_hess(as_2d(preds, len(dd)), data.get_label(), dd, jj)
            return (g, h) if preds.ndim == 2 else (g.ravel(order="F"), h.ravel(order="F"))

        def metric(preds, data):
            dd, jj = dj_of[id(data)]
            return "logloss", _log_loss(as_2d(preds, len(dd)), data.get_label(), dd, jj), False

        params = dict(objective=objective, num_class=k, metric="None", learning_rate=self.learning_rate,
                      num_leaves=self.num_leaves, min_data_in_leaf=self.min_data_in_leaf,
                      lambda_l2=self.lambda_l2, seed=self.seed, deterministic=True, verbose=-1)
        self.booster_ = lgb.train(params, dtr, num_boost_round=self.max_rounds, valid_sets=[dva], feval=metric,
                                  callbacks=[lgb.early_stopping(self.patience, verbose=False)])
        return self

    def _raw(self, X) -> np.ndarray:
        # predict() excludes the init_score used in training: add it back.
        F = self.booster_.predict(self._x(X), raw_score=True, num_iteration=self.booster_.best_iteration)
        return F.reshape(-1, len(self.init_)) + self.init_

    def predict_components(self, X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """alpha, gamma (jump at dP > 0, >= 0; zero without ``jump``) and beta."""
        F = self._raw(X)
        gamma = _softplus(F[:, 2]) if self.jump else np.zeros(len(F))
        return F[:, 0], gamma, _softplus(F[:, 1]) / self.dP_scale_

    def predict_alpha_beta(self, X) -> tuple[np.ndarray, np.ndarray]:
        """alpha (log-odds at dP = 0) and beta (log-odds per unit raw dP, always > 0)."""
        alpha, _, beta = self.predict_components(X)
        return alpha, beta

    def predict_proba(self, X, dP) -> np.ndarray:
        alpha, gamma, beta = self.predict_components(X)
        dP = np.asarray(dP, dtype=np.float64)
        return expit(alpha + gamma * (dP > 0) + beta * dP)
