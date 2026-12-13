from functools import partial

import numpy as np
import pytest

from churn.dml_check import dml_check
from churn.evaluate import evaluate_on_truth, run_sweep, summarize_sweep, true_average_slope
from churn.isolation import LazyFactory, run_isolated
from churn.models.gbm_monotone import MonotoneGBM
from churn.models.glm import ChurnGLM
from churn.simulate import simulate

# Keep this module free of PyTorch imports: run_isolated workers import it to
# find the helper functions, and they also load LightGBM.


@pytest.fixture(scope="module")
def randomized():
    return simulate("randomized", n=15_000, seed=0)


def test_glm_structure_and_recovery(randomized):
    d = randomized
    glm = ChurnGLM().fit(d.X, d.dP, d.y)
    alpha, beta = glm.predict_alpha_beta(d.X)
    np.testing.assert_allclose(glm.predict_proba(d.X, d.dP), 1 / (1 + np.exp(-(alpha + beta * d.dP))))
    assert 0.8 < beta.mean() / d.beta.mean() < 1.2
    # Without interactions, beta is the same for every policy.
    _, b0 = ChurnGLM(interactions=[]).fit(d.X, d.dP, d.y).predict_alpha_beta(d.X)
    assert np.ptp(b0) < 1e-9


def _gbm_min_curve_step(scenario):  # runs in a fresh process: LightGBM must not share one with PyTorch
    d = simulate(scenario, n=6_000, seed=0)
    gbm = MonotoneGBM(max_iter=200).fit(d.X, d.dP, d.y)
    grid = np.linspace(-0.3, 1.0, 60)
    curves = np.column_stack([gbm.predict_proba(d.X, np.full(len(d), g)) for g in grid])
    return float(np.diff(curves, axis=1).min())


@pytest.mark.parametrize("scenario", ["baseline", "tariff_steps"])
def test_gbm_curves_never_decrease(scenario):
    assert run_isolated(_gbm_min_curve_step, scenario) >= -1e-12


class _Truth:
    """Predicts with the true parameters; optionally flips beta for half the policies."""

    def __init__(self, data, flip=False):
        self.data, self.flip = data, flip

    def fit(self, X, dP, y):
        return self

    def predict_proba(self, X, dP):
        beta = self.data.beta.copy()
        if self.flip:
            beta[::2] *= -1
        return 1 / (1 + np.exp(-(self.data.alpha + beta * np.asarray(dP))))


def test_nonmonotone_share_is_detected():
    d = simulate("baseline", n=2_000, seed=0)
    assert evaluate_on_truth(_Truth(d), d)["nonmonotone_share"] == 0
    assert evaluate_on_truth(_Truth(d, flip=True), d)["nonmonotone_share"] == pytest.approx(0.5)


def test_dml_check_finds_true_slope_under_randomization(randomized):
    d = randomized
    check = dml_check(d.X, d.dP, d.y, model=_Truth(d))
    truth = true_average_slope(d)
    assert abs(check.slope - truth) / truth < 0.15
    assert check.agrees  # the true model lies inside the interval
    assert "within the DML interval" in str(check)


def test_sweep_compares_models_on_same_data():
    # PyTorch and LightGBM models in one sweep: each runs in its own worker process.
    models = {"glm": ChurnGLM, "gbm": partial(MonotoneGBM, max_iter=50),
              "net": LazyFactory("churn.models.alpha_beta_net:AlphaBetaModel", {"max_epochs": 3})}
    res = run_sweep(models, ["small_n"], n_reps=1, n_test=1_000, dml=True, verbose=False)
    assert list(res["model"]) == ["glm", "gbm", "net"]
    assert res["dml_slope"].nunique() == 1  # one DML check per training portfolio
    summary = summarize_sweep(res)
    assert {"nonmonotone_share", "dml_agrees", "ame_rel_err"} <= set(summary.columns)
