"""Softplus GLM and softplus GBM: same alpha/beta structure as the network, other learners."""

import numpy as np
import pytest

from churn.isolation import run_isolated
from churn.models.gbm_softplus import SoftplusGBM, softplus_grad_hess
from churn.models.glm_softplus import SoftplusGLM
from churn.simulate import simulate

GRID = np.linspace(-0.5, 1.0, 50)


def _recovery(model, train, test) -> dict:
    model.fit(train.X, train.dP, train.y)
    alpha, beta = model.predict_alpha_beta(test.X)
    curves = np.column_stack([model.predict_proba(test.X, np.full(len(test), g)) for g in GRID])
    return {
        "corr_alpha": float(np.corrcoef(alpha, test.alpha)[0, 1]),
        "corr_beta": float(np.corrcoef(beta, test.beta)[0, 1]),
        "beta_mean_ratio": float(beta.mean() / test.beta.mean()),
        "beta_min": float(beta.min()),
        "min_curve_step": float(np.diff(curves, axis=1).min()),
        "structure_err": float(np.max(np.abs(model.predict_proba(test.X, test.dP)
                                             - 1 / (1 + np.exp(-(alpha + beta * test.dP)))))),
    }


def _gbm_recovery(scenario: str) -> dict:  # runs in a fresh process: LightGBM must not share one with PyTorch
    return _recovery(SoftplusGBM(), simulate(scenario, n=25_000, seed=1), simulate(scenario, n=5_000, seed=2))


@pytest.fixture(scope="module")
def glm_result():
    return _recovery(SoftplusGLM(), simulate(n=25_000, seed=1), simulate(n=5_000, seed=2))


@pytest.fixture(scope="module")
def gbm_result():
    return run_isolated(_gbm_recovery, "baseline")


@pytest.mark.parametrize("which", ["glm_result", "gbm_result"])
def test_structure_and_monotone(which, request):
    r = request.getfixturevalue(which)
    assert r["structure_err"] < 1e-9  # predict_proba is exactly sigmoid(alpha + beta * dP)
    assert r["beta_min"] > 0
    assert r["min_curve_step"] >= 0  # every curve non-decreasing in dP


@pytest.mark.parametrize("which, min_corr_beta", [("glm_result", 0.8), ("gbm_result", 0.6)])
def test_parameter_recovery(which, min_corr_beta, request):
    r = request.getfixturevalue(which)
    assert r["corr_alpha"] > 0.85
    assert r["corr_beta"] > min_corr_beta
    assert 0.8 < r["beta_mean_ratio"] < 1.2


def test_gbm_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    n = 200
    F, y, d = rng.normal(size=(n, 2)), rng.binomial(1, 0.3, n).astype(float), rng.normal(size=n)

    def loss(F):  # per-policy log loss
        eta = F[:, 0] + np.logaddexp(0, F[:, 1]) * d
        return np.logaddexp(0, eta) - y * eta

    g, h = softplus_grad_hess(F, y, d)
    eps = 1e-6
    for j in range(2):
        E = np.zeros_like(F)
        E[:, j] = eps
        np.testing.assert_allclose(g[:, j], (loss(F + E) - loss(F - E)) / (2 * eps), rtol=1e-4, atol=1e-7)
    assert (h > 0).all()


def test_debiased_wrapper_keeps_structure_and_monotonicity():
    from churn.models.debiased import Debiased

    train, test = simulate("strong_confounding", n=8_000, seed=1), simulate("strong_confounding", n=2_000, seed=2)
    model = Debiased(SoftplusGLM).fit(train.X, train.dP, train.y)
    alpha, beta = model.predict_alpha_beta(test.X)
    assert (beta > 0).all()
    # alpha is the level at dP = 0: the base learner's level minus beta * E[dP | X]
    a, b = model.base_.predict_alpha_beta(test.X)
    np.testing.assert_allclose(alpha, a - b * model.predict_m(test.X))
    np.testing.assert_allclose(model.predict_proba(test.X, test.dP), 1 / (1 + np.exp(-(alpha + beta * test.dP))))
    curves = np.column_stack([model.predict_proba(test.X, np.full(len(test), g)) for g in GRID])
    assert (np.diff(curves, axis=1) >= 0).all()


class _TrueModel:
    """'Fits' by returning the true alpha/beta of the given portfolio (rows matched by index)."""

    def __init__(self, data):
        self.data = data

    def fit(self, X, dP, y):
        return self

    def predict_alpha_beta(self, X):
        i = X.index.to_numpy()
        return self.data.alpha[i], self.data.beta[i]


def test_ab_calibration_corrects_a_wrong_scale():
    from churn.models.ab_calibrated import ABCalibrated

    d = simulate("randomized", n=40_000, seed=3, test_share=0.5)

    class Doubled(_TrueModel):  # right pattern, beta twice too large
        def predict_alpha_beta(self, X):
            a, b = super().predict_alpha_beta(X)
            return a, 2 * b

    m = ABCalibrated(lambda: Doubled(d)).fit(d.X, d.dP, d.y, test_offset=d.test_offset, in_test=d.in_test)
    assert 0.35 < m.c_ < 0.7  # roughly halves beta
    assert m.c_se_ < 0.2
    _, beta = m.predict_alpha_beta(d.X)
    assert np.corrcoef(beta, d.beta)[0, 1] > 0.999  # pattern unchanged
    shrunk = ABCalibrated(lambda: Doubled(d), prior_sd=0.3).fit(d.X, d.dP, d.y, test_offset=d.test_offset,
                                                               in_test=d.in_test)
    assert m.c_ < shrunk.c_ < 1.0  # shrinkage pulls toward no correction
