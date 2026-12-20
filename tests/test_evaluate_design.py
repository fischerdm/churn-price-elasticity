"""Metrics of the test-design study, anchored on models whose answers are known."""

from functools import partial

import numpy as np
import pytest
from scipy.special import expit

from churn.evaluate_design import (
    calibration, design_check, design_cost, fit_and_evaluate, level_check, ranking, recovery, reduction_cost,
    run_design_sweep, summarize_design_sweep,
)
from churn.models.glm_softplus import SoftplusGLM
from churn.simulate_design import DESIGNS, simulate_design, synthetic_portfolio


class Oracle:
    """Returns the truth of one DesignData (for its own X only). With
    pooled=True, gamma and beta are replaced by their averages."""

    def __init__(self, data, pooled=False):
        self.d = data
        g, b = data.gamma, data.beta
        self.g = np.full_like(g, g.mean()) if pooled else g
        self.b = np.full_like(b, b.mean()) if pooled else b

    def predict_components(self, X):
        assert len(X) == len(self.d)
        return self.d.alpha, self.g, self.b

    def predict_proba(self, X, dP):
        dP = np.asarray(dP, dtype=np.float64)
        return expit(self.d.alpha + self.g * (dP > 0) + self.b * dP)


@pytest.fixture(scope="module")
def train():
    return simulate_design(n=60_000, seed=1)


@pytest.fixture(scope="module")
def test():
    return simulate_design(n=20_000, seed=2)


def test_perfect_model_scores_perfectly(test):
    m = Oracle(test)
    rec, cal, rk = recovery(m, test, "pct"), calibration(m, test, "pct"), ranking(m, test, "pct")
    assert rec["gamma_ratio_all"] == pytest.approx(1) and rec["beta_ratio_claimants"] == pytest.approx(1)
    assert cal["effect_ratio_all"] == pytest.approx(1) and cal["effect_mae"] == pytest.approx(0, abs=1e-12)
    for q in (25, 50, 75):
        assert rk[f"regret_q{q}"] == pytest.approx(0, abs=1e-12)
        assert rk[f"precision_q{q}"] == pytest.approx(1)
    assert rk["elasticity_value_q50"] > 0  # individual elasticities are worth something


def test_model_without_individual_elasticities_has_regret_one(test):
    rk = ranking(Oracle(test, pooled=True), test, "pct")
    for q in (25, 50, 75):
        assert rk[f"regret_q{q}"] == pytest.approx(1, abs=1e-9)
    assert rk["gain_lost_q50"] == pytest.approx(rk["elasticity_value_q50"])


def test_beta_not_compared_across_responses(test):
    rec = recovery(Oracle(test), test, "chf")  # the truth reacts to %
    assert np.isnan(rec["beta_ratio_all"]) and np.isnan(rec["corr_beta"])
    assert rec["gamma_ratio_all"] == pytest.approx(1)


def test_design_check_agrees_with_truth_for_perfect_model(train):
    c = design_check(Oracle(train), train, "pct")
    assert c["check_bins"] >= 15
    assert c["check_pred_vs_true"] == pytest.approx(1)
    assert abs(c["check_ratio"] - 1) < 3 * c["check_ratio_se"] + 0.05  # observed differences are noisy


def test_design_check_needs_random_selection():
    d = simulate_design(design="deterministic", n=20_000, seed=3)
    c = design_check(Oracle(d), d, "pct")
    assert c["check_bins"] == 0 and np.isnan(c["check_ratio"])


def test_design_cost():
    pf = synthetic_portfolio(20_000, seed=4)
    truth = simulate_design(pf, seed=4).truth
    assert design_cost(pf, DESIGNS["deterministic"], truth)["cost_per_policy"] == pytest.approx(0)
    c = design_cost(pf, DESIGNS["randomized"], truth)
    assert np.isfinite(c["cost_per_policy"]) and 0.3 < c["letter_share"] < 0.5


def test_fit_and_evaluate_and_sweep():
    factory = partial(SoftplusGLM, jump=True)
    res = fit_and_evaluate(factory, simulate_design(n=20_000, seed=5), simulate_design(n=5_000, seed=6),
                           compare_response=True)
    assert {"regret_q50", "effect_ratio_all", "check_ratio", "logloss_pct", "logloss_chf"} <= set(res)
    assert res["response_picked"] in ("pct", "chf")
    df = run_design_sweep({"glm": factory}, ["randomized", "deterministic"], n=10_000, n_test=5_000, reps=1,
                          isolate=False, verbose=False)
    assert len(df) == 2 and set(df["design"]) == {"randomized", "deterministic"}
    assert df.loc[df["design"] == "deterministic", "cost_per_policy"].iloc[0] == pytest.approx(0)
    assert not summarize_design_sweep(df).empty


def test_reduction_cost_of_three_level_design():
    d = simulate_design(n=30_000, seed=4, design="levels_min25")
    true_model = reduction_cost(Oracle(d), d, "pct")
    assert true_model["reduction_cost_est"] == pytest.approx(true_model["reduction_cost_true"])
    assert true_model["reduction_cost_true"] > 0  # inelastic customers: reductions forgo revenue
    none = reduction_cost(Oracle(simulate_design(n=30_000, seed=4, design="levels_max")),
                          simulate_design(n=30_000, seed=4, design="levels_max"), "pct")
    assert none["reduction_cost_true"] == pytest.approx(0.0)


def test_level_check_flags_a_curved_response():
    # A steep, convex truth: the linear model misses the middle level by several standard errors.
    pf = synthetic_portfolio(100_000, seed=2)
    fit = lambda d: SoftplusGLM(jump=True).fit(d.X, d.dP("pct"), d.y)
    curved = simulate_design(pf, "levels_min25_mid25", seed=2, beta_scale=10, dp_power=2.0)
    straight = simulate_design(pf, "levels_min25_mid25", seed=2, beta_scale=10)
    assert level_check(fit(curved), curved, "pct")["lin_z_mid"] < -3
    assert abs(level_check(fit(straight), straight, "pct")["lin_z_mid"]) < 2
