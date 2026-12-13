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

lightgbm is imported inside fit/predict: see ``churn.isolation``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit


def _softplus(z):
    return np.logaddexp(0.0, z)


def softplus_grad_hess(F: np.ndarray, y: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and Gauss-Newton Hessian of the log loss, columns (f_a, f_b)."""
    fa, fb = F[:, 0], F[:, 1]
    sb = expit(fb)
    p = expit(fa + _softplus(fb) * d)
    w = p * (1.0 - p)
    r = p - y
    grad = np.column_stack([r, r * d * sb])
    hess = np.column_stack([w, w * (d * sb) ** 2])
    return grad, np.maximum(hess, 1e-12)


def _log_loss(F: np.ndarray, y: np.ndarray, d: np.ndarray) -> float:
    eta = F[:, 0] + _softplus(F[:, 1]) * d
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
    seed: int = 0

    booster_: object = field(default=None, init=False, repr=False)
    init_: np.ndarray | None = field(default=None, init=False, repr=False)  # starting (f_a, f_b)
    dP_scale_: float = field(default=1.0, init=False)

    @staticmethod
    def _x(X) -> np.ndarray:
        return np.asarray(X, dtype=np.float64)

    def fit(self, X, dP, y) -> "SoftplusGBM":
        import lightgbm as lgb

        X = self._x(X)
        y = np.asarray(y, dtype=np.float64)
        self.dP_scale_ = float(np.std(dP)) or 1.0
        d = np.asarray(dP, dtype=np.float64) / self.dP_scale_

        idx = np.random.default_rng(self.seed).permutation(len(y))
        n_val = int(round(self.val_fraction * len(y)))
        va, tr = idx[:n_val], idx[n_val:]

        rate = y[tr].mean()
        self.init_ = np.array([np.log(rate / (1 - rate)), np.log(np.expm1(self.beta_init))])
        init = np.tile(self.init_, (len(y), 1))
        dtr = lgb.Dataset(X[tr], label=y[tr], init_score=init[tr], free_raw_data=False)
        dva = lgb.Dataset(X[va], label=y[va], init_score=init[va], reference=dtr)
        d_of = {id(dtr): d[tr], id(dva): d[va]}

        def as_2d(preds, n):  # LightGBM >= 4 passes (n, 2); older versions a flat class-major array
            return preds if preds.ndim == 2 else preds.reshape(n, 2, order="F")

        def objective(preds, data):
            dd = d_of[id(data)]
            g, h = softplus_grad_hess(as_2d(preds, len(dd)), data.get_label(), dd)
            return (g, h) if preds.ndim == 2 else (g.ravel(order="F"), h.ravel(order="F"))

        def metric(preds, data):
            dd = d_of[id(data)]
            return "logloss", _log_loss(as_2d(preds, len(dd)), data.get_label(), dd), False

        params = dict(objective=objective, num_class=2, metric="None", learning_rate=self.learning_rate,
                      num_leaves=self.num_leaves, min_data_in_leaf=self.min_data_in_leaf,
                      lambda_l2=self.lambda_l2, seed=self.seed, deterministic=True, verbose=-1)
        self.booster_ = lgb.train(params, dtr, num_boost_round=self.max_rounds, valid_sets=[dva], feval=metric,
                                  callbacks=[lgb.early_stopping(self.patience, verbose=False)])
        return self

    def _raw(self, X) -> np.ndarray:
        # predict() excludes the init_score used in training: add it back.
        F = self.booster_.predict(self._x(X), raw_score=True, num_iteration=self.booster_.best_iteration)
        return F.reshape(-1, 2) + self.init_

    def predict_alpha_beta(self, X) -> tuple[np.ndarray, np.ndarray]:
        """alpha (log-odds at dP = 0) and beta (log-odds per unit raw dP, always > 0)."""
        F = self._raw(X)
        return F[:, 0], _softplus(F[:, 1]) / self.dP_scale_

    def predict_proba(self, X, dP) -> np.ndarray:
        alpha, beta = self.predict_alpha_beta(X)
        return expit(alpha + beta * np.asarray(dP, dtype=np.float64))
