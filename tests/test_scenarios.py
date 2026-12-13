import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from churn.diagnostics import identification_check
from churn.evaluate import evaluate_on_truth
from churn.simulate import FEATURES, RESPONSES, SCENARIOS, ScenarioConfig, response_g, simulate


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_every_scenario_is_valid(name):
    d = simulate(name, n=4_000, seed=0)
    assert list(d.X.columns) == FEATURES  # the latent confounder never enters X
    assert d.config.name == name
    assert set(np.unique(d.y)) <= {0, 1}
    assert (d.beta > 0).all()
    assert np.isfinite(d.dP).all()
    assert 0.02 < d.y.mean() < 0.30


@pytest.mark.parametrize("response", RESPONSES)
def test_true_response_is_monotone(response):
    grid = np.linspace(-0.6, 1.5, 300)
    for b in [0.1, 2.0, 25.0]:
        assert (np.diff(response_g(grid, np.full_like(grid, b), response)) > 0).all()


def test_true_curves_match_true_proba():
    d = simulate("saturating", n=500, seed=0)
    curves = d.true_curves([-0.1, 0.0, 0.2])
    np.testing.assert_allclose(curves[:, 1], 1 / (1 + np.exp(-d.alpha)))
    assert (np.diff(curves, axis=1) > 0).all()


@pytest.mark.parametrize("scenario, lo, hi", [("baseline", 0.8, 1.0), ("interacting_beta", 0.0, 0.3),
                                              ("u_shaped_beta", 0.0, 0.3)])
def test_beta_linearity(scenario, lo, hi):
    # Share of beta's variance a linear function of X explains: high for the smooth
    # default, low for the scenarios meant to need a flexible learner.
    d = simulate(scenario, n=20_000, seed=0)
    r2 = LinearRegression().fit(d.X, d.beta).score(d.X, d.beta)
    assert lo <= r2 <= hi


def test_overrides_and_validation():
    d = simulate("tariff_steps", n=1_000, seed=0, unobserved=0.5)
    assert len(d) == 1_000 and d.config.unobserved == 0.5 and d.config.price_design == "tariff_steps"
    custom = ScenarioConfig("mine", beta_kind="segments", response="threshold")
    assert simulate(custom, n=500).config.name == "mine"
    with pytest.raises(TypeError):
        simulate("baseline", not_a_setting=1)
    with pytest.raises(ValueError):
        ScenarioConfig(response="wiggly")


def test_randomized_price_is_independent_of_risk():
    d = simulate("randomized", n=20_000, seed=0)
    claim = d.X["claim_last_year"].to_numpy() == 1
    assert abs(d.dP[claim].mean() - d.dP[~claim].mean()) < 0.01


def test_tariff_steps_reproduce_eudirectlapse_pattern():
    d = simulate("tariff_steps", n=20_000, seed=0)
    by_class = pd.Series(d.dP).groupby(d.X["bm_evol"].to_numpy())
    assert by_class.nunique().max() <= 8  # a handful of discrete levels per class
    assert by_class.max()[-1] < 0 and by_class.min()[1] >= 0.20  # down: discounts only; up: +20% or more
    churn = pd.Series(d.y).groupby(d.X["bm_evol"].to_numpy()).mean()
    assert churn[-1] > churn[0] and churn[-1] > churn[1]  # discounted customers churn most
    naive = LogisticRegression(C=1e6).fit(d.dP[:, None], d.y).coef_[0, 0]
    assert naive < 0  # confounding flips the sign, as in the real data


def test_identification_check_verdicts():
    rand = simulate("randomized", n=8_000, seed=0)
    assert identification_check(rand.X, rand.dP).verdict == "ok"
    # A purely deterministic tariff: dP is a function of X.
    det = rand.dP * 0 + 0.1 * rand.X["claim_last_year"].to_numpy() - 0.02 * (rand.X["bm_evol"].to_numpy() == -1)
    rep = identification_check(rand.X, det)
    assert rep.verdict == "weak" and rep.r2 > 0.95


class _Oracle:
    """Knows the true parameters of one portfolio: must score perfectly."""

    def __init__(self, data):
        self.data = data

    def predict_proba(self, X, dP):
        return self.data.true_proba(dP)

    def predict_alpha_beta(self, X):
        return self.data.alpha, self.data.beta


def test_evaluation_scores_oracle_perfectly():
    d = simulate("baseline", n=3_000, seed=0)
    m = evaluate_on_truth(_Oracle(d), d)
    assert m["curve_mae"] == pytest.approx(0, abs=1e-12)
    assert m["ame_rel_err"] == pytest.approx(0, abs=1e-12)
    assert m["corr_beta"] == pytest.approx(1) and m["beta_rel_rmse"] == pytest.approx(0, abs=1e-12)


def test_ab_test_arms():
    base = simulate("baseline", n=20_000, seed=0)
    d = simulate("baseline", n=20_000, seed=0, test_share=0.1)
    assert abs(d.in_test.mean() - 0.1) < 0.01
    assert set(np.round(np.unique(d.test_offset[d.in_test]), 6)) == {-0.05, 0.0, 0.05}
    assert (d.test_offset[~d.in_test] == 0).all()
    # The test only adds its arm: tariff prices and everything else stay as without a test.
    np.testing.assert_allclose(d.dP - d.test_offset, base.dP)
    np.testing.assert_allclose(d.alpha, base.alpha)
    assert not base.in_test.any()
