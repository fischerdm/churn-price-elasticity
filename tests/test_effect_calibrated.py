"""EffectCalibrated: the size of the churn effect from the randomized comparisons."""

from functools import partial

import numpy as np
import pytest
from scipy.special import expit

from churn.evaluate_design import fit_and_evaluate
from churn.isolation import run_isolated
from churn.models.effect_calibrated import EffectCalibrated
from churn.models.glm_softplus import SoftplusGLM
from churn.simulate_design import simulate_design


class ScaledTruth:
    """A 'learner' that returns the truth of one DesignData with gamma and beta
    multiplied by ``scale``: the right pattern, the wrong size."""

    def __init__(self, data, scale):
        self.d, self.scale = data, scale

    def fit(self, X, dP, y):
        return self

    def predict_components(self, X):
        assert len(X) == len(self.d)
        return self.d.alpha, self.scale * self.d.gamma, self.scale * self.d.beta


def _design_args(d):
    a = d.assignment
    return {"strata": a["bin"].to_numpy(), "propensity": a["propensity"].to_numpy()}


def _true_effect_ratio(model, d):
    amt = d.amount
    sel = amt > 0
    dp = d.dP("pct")
    pred = model.predict_proba(d.X, dp) - model.predict_proba(d.X, np.zeros(len(d)))
    true = d.true_proba(amt) - d.true_proba(0.0)
    return pred[sel].mean() / true[sel].mean()


@pytest.fixture(scope="module")
def data():
    return simulate_design(n=100_000, seed=0)


@pytest.fixture(scope="module")
def calibrated(data):
    m = EffectCalibrated(base=partial(ScaledTruth, data, 2.0))
    return m.fit(data.X, data.dP("pct"), data.y, **_design_args(data))


def test_corrects_a_wrong_size(calibrated, data):
    m = calibrated
    assert m.n_strata_ >= 15
    assert m.c_ < 0.75  # the effect was doubled: c well below 1
    assert abs(_true_effect_ratio(m, data) - 1) < 3 * m.c_se_ / m.c_ + 0.05
    assert m.predicted_effect_ > m.observed_effect_


def test_keeps_structure_ranking_and_monotonicity(calibrated, data):
    alpha, gamma, beta = calibrated.predict_components(data.X)
    np.testing.assert_allclose(alpha, data.alpha)  # pivot at 'no letter'
    np.testing.assert_allclose(gamma, calibrated.c_ * 2.0 * data.gamma)
    assert (gamma >= 0).all() and (beta > 0).all()
    dP = data.dP("pct")
    np.testing.assert_allclose(calibrated.predict_proba(data.X, dP), expit(alpha + gamma * (dP > 0) + beta * dP))
    curves = np.column_stack([calibrated.predict_proba(data.X, np.full(len(data), g)) for g in [0, 0.05, 0.1, 0.2]])
    assert (np.diff(curves, axis=1) >= 0).all()


def test_right_size_is_left_alone(data):
    m = EffectCalibrated(base=partial(ScaledTruth, data, 1.0)).fit(data.X, data.dP("pct"), data.y, **_design_args(data))
    assert abs(m.c_ - 1) < 3 * m.c_se_ + 0.02


def test_no_calibration_without_randomization():
    d = simulate_design(design="deterministic", n=20_000, seed=1)
    m = EffectCalibrated(base=partial(ScaledTruth, d, 2.0)).fit(d.X, d.dP("pct"), d.y, **_design_args(d))
    assert m.n_strata_ == 0 and m.c_ == 1.0


def test_shrinkage_moves_toward_one(data):
    raw = EffectCalibrated(base=partial(ScaledTruth, data, 2.0))
    shrunk = EffectCalibrated(base=partial(ScaledTruth, data, 2.0), prior_sd=0.05)
    raw.fit(data.X, data.dP("pct"), data.y, **_design_args(data))
    shrunk.fit(data.X, data.dP("pct"), data.y, **_design_args(data))
    assert raw.c_ < shrunk.c_ < 1.0
    assert shrunk.c_raw_ == pytest.approx(raw.c_)


def test_sweep_passes_the_design():
    res = fit_and_evaluate(partial(EffectCalibrated, base=partial(SoftplusGLM, jump=True)),
                           simulate_design(n=30_000, seed=2), simulate_design(n=5_000, seed=3))
    assert res["effect_c_strata"] >= 15 and np.isfinite(res["effect_c_se"])


def _gbm_effect(n):  # fresh process: LightGBM must not share one with PyTorch
    from churn.evaluate_design import calibration
    from churn.models.gbm_softplus import SoftplusGBM

    tr, te = simulate_design(n=n, seed=4), simulate_design(n=20_000, seed=5)
    raw = SoftplusGBM(jump=True).fit(tr.X, tr.dP("pct"), tr.y)
    cal = EffectCalibrated(base=partial(SoftplusGBM, jump=True)).fit(tr.X, tr.dP("pct"), tr.y, **_design_args(tr))
    return calibration(raw, te, "pct")["effect_ratio_all"], calibration(cal, te, "pct")["effect_ratio_all"]


def test_fixes_the_gbm_overestimate():
    raw, cal = run_isolated(_gbm_effect, 100_000)
    assert abs(cal - 1) < abs(raw - 1)
    assert 0.85 < cal < 1.15
