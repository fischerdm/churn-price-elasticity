"""The jump term gamma(X) * 1[dP > 0] in the softplus GLM and GBM (the network's
is tested in test_alpha_beta_net.py: PyTorch and LightGBM never share a process)."""

from functools import partial

import numpy as np
import pytest
from scipy.special import expit

from churn.isolation import run_isolated
from churn.models._start import Z_MIN, pooled_start
from churn.models.ab_calibrated import ABCalibrated
from churn.models.debiased import Debiased
from churn.models.gbm_softplus import SoftplusGBM, _log_loss, softplus_grad_hess
from churn.models.glm_softplus import SoftplusGLM
from churn.simulate_design import simulate_design

GRID = np.array([0.0, 0.03, 0.06, 0.1, 0.15, 0.2])


def _sp(z):
    return np.logaddexp(0.0, z)


def _well_specified(n=400_000, seed=0):
    """alpha linear, gamma and beta softplus-linear in X: what the GLM can represent.
    Separating the jump from a small slope is noisy: at 100,000 policies the
    mean beta scatters by a factor of two between seeds, hence the size."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    alpha = -2.3 + 0.4 * X[:, 0] - 0.3 * X[:, 1]
    gamma = _sp(-1.2 + 0.5 * X[:, 1] + 0.3 * X[:, 2])
    beta = _sp(0.6 * X[:, 0] - 0.4 * X[:, 2])
    letter = rng.random(n) < 0.5
    dP = np.where(letter, rng.uniform(0.03, 0.2, n), 0.0)
    y = rng.binomial(1, expit(alpha + gamma * letter + beta * dP))
    return X, dP, y, alpha, gamma, beta


def _check_structure(model, X, dP):
    alpha, gamma, beta = model.predict_components(X)
    assert (gamma >= 0).all() and (beta > 0).all()
    # predict_proba is exactly sigmoid(alpha + gamma * 1[dP > 0] + beta * dP)
    np.testing.assert_allclose(model.predict_proba(X, dP), expit(alpha + gamma * (dP > 0) + beta * dP), atol=1e-12)
    curves = np.column_stack([model.predict_proba(X, np.full(len(X), g)) for g in GRID])
    assert (np.diff(curves, axis=1) >= 0).all()  # non-decreasing in dP, jump included


@pytest.fixture(scope="module")
def glm_well_specified():
    X, dP, y, alpha, gamma, beta = _well_specified()
    return SoftplusGLM(jump=True, C=1e6).fit(X, dP, y), X, dP, alpha, gamma, beta


def test_glm_jump_structure(glm_well_specified):
    model, X, dP, *_ = glm_well_specified
    _check_structure(model, X, dP)


def test_glm_recovers_jump_and_slope(glm_well_specified):
    model, X, _, alpha, gamma, beta = glm_well_specified
    a, g, b = model.predict_components(X)
    assert np.corrcoef(a, alpha)[0, 1] > 0.99
    assert np.corrcoef(g, gamma)[0, 1] > 0.9 and 0.85 < g.mean() / gamma.mean() < 1.15
    assert np.corrcoef(b, beta)[0, 1] > 0.75 and 0.75 < b.mean() / beta.mean() < 1.35


def test_glm_without_jump_unchanged():
    X, dP, y, *_ = _well_specified(n=5_000)  # small: only the structure is checked
    m = SoftplusGLM().fit(X, dP, y)
    assert len(m.coef_) == 2 * (X.shape[1] + 1)
    alpha, gamma, beta = m.predict_components(X)
    assert (gamma == 0).all()
    np.testing.assert_allclose(m.predict_proba(X, dP), expit(alpha + beta * dP))


def test_gbm_gradients_with_jump_match_finite_differences():
    rng = np.random.default_rng(0)
    F = rng.normal(size=(50, 3))
    y = rng.binomial(1, 0.3, 50).astype(float)
    d = rng.uniform(0, 2, 50)
    j = (rng.random(50) < 0.5).astype(float)
    g, h = softplus_grad_hess(F, y, d, j)
    num = np.zeros_like(F)
    for i in range(50):
        for c in range(3):
            Fp, Fm = F.copy(), F.copy()
            Fp[i, c] += 1e-6
            Fm[i, c] -= 1e-6
            num[i, c] = (_log_loss(Fp, y, d, j) - _log_loss(Fm, y, d, j)) / 2e-6 * 50
    np.testing.assert_allclose(g, num, atol=1e-6)
    assert (h > 0).all()
    assert (g[j == 0, 2] == 0).all()  # no letter: gamma gets no signal


def _gbm_on_design(n):  # runs in a fresh process: LightGBM must not share one with PyTorch
    tr, te = simulate_design(n=n, seed=1), simulate_design(n=5_000, seed=2)
    m = SoftplusGBM(jump=True).fit(tr.X, tr.dP("pct"), tr.y)
    _check_structure(m, te.X.to_numpy(), te.dP("pct"))
    a, g, b = m.predict_components(te.X)
    return dict(corr_g=np.corrcoef(g, te.gamma)[0, 1], g_ratio=g.mean() / te.gamma.mean(),
                corr_b=np.corrcoef(b, te.beta)[0, 1], b_ratio=b.mean() / te.beta.mean())


def test_gbm_recovers_jump_and_slope_on_design_data():
    """Loose bounds: over seeds at 200,000 policies the GBM gives gamma at
    1.1-1.2 and beta at 1.3-1.8 times the truth (a study result, not a bug)."""
    r = run_isolated(_gbm_on_design, 100_000)
    assert r["corr_g"] > 0.7 and 0.8 < r["g_ratio"] < 1.6
    assert r["corr_b"] > 0.6 and 0.6 < r["b_ratio"] < 2.2


def test_pooled_start_adjusts_for_X():
    """Large dP goes to policies with low base churn: the constant fit alone
    would put beta at its bound; adjusting for X recovers it."""
    rng = np.random.default_rng(1)
    n = 100_000
    x = rng.normal(size=n)
    letter = rng.random(n) < 0.5
    d = np.where(letter, np.clip(1.0 + 0.8 * x + rng.normal(0, 0.3, n), 0.1, None), 0.0)
    y = rng.binomial(1, expit(-2.0 - 1.0 * x + 0.3 * letter + 0.2 * d))
    _, zg, zb = pooled_start(d, letter, y, x[:, None])
    assert _sp(zg) == pytest.approx(0.3, abs=0.08)
    assert _sp(zb) == pytest.approx(0.2, abs=0.08)
    _, _, zb_naive = pooled_start(d, letter, y)
    assert zb_naive == pytest.approx(Z_MIN)  # confounded without X


@pytest.mark.parametrize("wrapper", [
    lambda base: ABCalibrated(base=base),
    lambda base: Debiased(base=base),
])
def test_wrappers_refuse_jump_learners(wrapper):
    d = simulate_design(n=3_000, seed=0)
    w = wrapper(partial(SoftplusGLM, jump=True))
    extra = {"test_offset": np.zeros(len(d)), "in_test": np.ones(len(d), bool)} if isinstance(w, ABCalibrated) else {}
    if extra:  # ABCalibrated also needs two arms
        extra["test_offset"][::2] = 0.05
    with pytest.raises(NotImplementedError):
        w.fit(d.X, d.dP("pct"), d.y, **extra)
