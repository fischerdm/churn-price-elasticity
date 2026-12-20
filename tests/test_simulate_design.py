import numpy as np
import pandas as pd
import pytest

from churn.data import DEFAULT_RAW_PATH
from churn.simulate_design import (
    AP_REF, CAP_CHF, DESIGNS, DP_REF, LEVELS, MIN_INCREASE, DesignConfig, TruthConfig, simulate_design,
    step_curve, synthetic_portfolio,
)


@pytest.fixture(scope="module")
def data():
    return simulate_design(n=40_000, seed=0)


def test_increase_rules(data):
    a, ap = data.assignment, data.portfolio.AP
    amt = a["amount"].to_numpy()
    inc = amt > 0
    assert (amt >= 0).all()  # no decreases
    assert (amt[inc] >= MIN_INCREASE).all()
    assert (amt <= np.minimum(0.2 * ap, CAP_CHF) + 1e-9).all()
    assert (amt[ap < MIN_INCREASE / 0.2] == 0).all()  # AP < 250: never increased
    np.testing.assert_array_equal(inc, a["selected"].to_numpy())


def test_coverage_and_amount_follow_leakage(data):
    a = data.assignment[data.assignment["eligible"]]
    by_bin = a.groupby("bin").agg(cov=("propensity", "mean"), sel=("selected", "mean"),
                                  amt=("amount", lambda s: s[s > 0].mean()))
    first, last = by_bin.iloc[0], by_bin.iloc[-1]  # bin 0 = most loss-making
    assert first["cov"] > 0.8 and last["cov"] < 0.25
    assert first["amt"] > last["amt"] + 50
    assert ((by_bin["cov"] > 0) & (by_bin["cov"] < 1)).all()  # comparison group in every bin
    np.testing.assert_allclose(by_bin["sel"], by_bin["cov"], atol=0.04)


def test_selection_random_within_bins(data):
    """Within a bin, selected and non-selected policies look alike."""
    a = data.assignment
    X = data.X
    for col in ["driver_age", "rel_leakage"]:
        gap = (X[col][a["selected"]].groupby(a["bin"]).mean() - X[col][~a["selected"]].groupby(a["bin"]).mean())
        assert abs(gap.mean()) < 0.03 * X[col].std()


def test_deterministic_design_selects_most_loss_making():
    d = simulate_design(design="deterministic", n=20_000, seed=1)
    a, rel = d.assignment, d.portfolio.rel_leakage
    for _, g in a[a["eligible"]].groupby("bin"):
        sel = g["selected"].to_numpy()
        if sel.any() and (~sel).any():
            assert rel[g.index[sel]].max() <= rel[g.index[~sel]].min()
    assert set(np.unique(a["propensity"])) <= {0.0, 1.0}


def test_r_inf_and_full_spread():
    d = simulate_design(design="r_inf", n=20_000, seed=2)
    a = d.assignment[d.assignment["eligible"]]
    np.testing.assert_allclose(a["propensity"], 0.5)
    amt = a["amount"][a["amount"] > 0]
    assert amt.min() < 60 and amt.max() > 190  # spread over the whole allowed range


def test_same_portfolio_across_designs():
    a = simulate_design(design="randomized", n=5_000, seed=3)
    b = simulate_design(design="no_spread", n=5_000, seed=3)
    pd.testing.assert_frame_equal(a.X, b.X)
    np.testing.assert_array_equal(a.alpha, b.alpha)


def test_reproducible():
    a, b = simulate_design(n=5_000, seed=4), simulate_design(n=5_000, seed=4)
    np.testing.assert_array_equal(a.amount, b.amount)
    np.testing.assert_array_equal(a.y, b.y)


def test_truth_levels_and_monotonicity(data):
    assert (data.gamma >= 0).all() and (data.beta > 0).all()
    assert 0.06 < data.true_proba(0.0).mean() < 0.11  # base churn about 8-10%
    jump = data.true_proba(MIN_INCREASE) - data.true_proba(0.0)
    assert (jump > 0).all() and 0.015 < jump.mean() < 0.06  # a letter adds a few points
    p = np.column_stack([data.true_proba(i) for i in [0, 50, 100, 150, 200]])
    assert (np.diff(p, axis=1) >= 0).all()


def test_pct_and_chf_responses():
    pf = synthetic_portfolio(10_000, seed=5)
    pct = simulate_design(pf, truth=TruthConfig(response="pct"), seed=5)
    chf = simulate_design(pf, truth=TruthConfig(response="chf"), seed=5)
    cheap, dear = pf.AP < 800, pf.AP > 1_500
    # Same CHF 100: under "pct" cheap policies react more, under "chf" alike.
    eff = lambda d, m: (d.true_proba(100.0) - d.true_proba(MIN_INCREASE))[m].mean() / d.beta[m].mean()
    assert eff(pct, cheap) > 1.5 * eff(pct, dear)
    assert eff(chf, cheap) == pytest.approx(eff(chf, dear), rel=0.3)
    np.testing.assert_allclose(chf.dP("chf"), chf.amount / AP_REF)


def test_spread_of_elasticities():
    pf = synthetic_portfolio(20_000, seed=6)
    base = simulate_design(pf, seed=6)
    flat = simulate_design(pf, seed=6, spread=0.0)
    wide = simulate_design(pf, seed=6, spread=2.0)
    # Same mean (normalized on a reference portfolio), spread scaled, values stay positive.
    for v in ["gamma", "beta"]:
        b, f, w = (getattr(d, v) for d in (base, flat, wide))
        assert f.mean() == pytest.approx(b.mean(), rel=0.03) and w.mean() == pytest.approx(b.mean(), rel=0.03)
        assert f.std() < 1e-9 and 1.6 * b.std() < w.std() and (w > 0).all()
        assert np.corrcoef(b, w)[0, 1] > 0.9  # same ranking of policies


def test_three_level_design():
    pf = synthetic_portfolio(40_000, seed=7)
    d = simulate_design(pf, "levels_min25_mid25", seed=7)
    a, ap = d.assignment, pf.AP
    sel, level, amt, mx = (a[c].to_numpy() for c in ["selected", "level", "amount", "target"])
    # The rules still hold, and the maximum is the bin's % of the premium within them.
    assert (amt[sel] >= MIN_INCREASE).all() and (amt <= np.minimum(0.2 * ap, CAP_CHF) + 1e-9).all()
    assert (mx[a["eligible"]] >= MIN_INCREASE).all()  # maximum below CHF 50: no letter
    # Levels: min at CHF 50, mid in between, max at the policy's maximum, in the chosen shares.
    assert (level[~sel] == LEVELS["none"]).all()
    assert (amt[level == LEVELS["min"]] == MIN_INCREASE).all()
    assert (amt[level == LEVELS["max"]] == mx[level == LEVELS["max"]]).all()
    mid = level == LEVELS["mid"]
    assert ((amt[mid] >= MIN_INCREASE) & (amt[mid] <= mx[mid])).all()
    shares = pd.Series(level[sel]).value_counts(normalize=True)
    np.testing.assert_allclose(shares[[1, 2, 3]], [0.25, 0.25, 0.5], atol=0.02)
    # Everyone at the maximum: the same policies get a letter, with no reductions.
    ref = simulate_design(pf, "levels_max", seed=7)
    np.testing.assert_array_equal(ref.assignment["selected"], sel)
    assert (ref.amount[sel] == mx[sel]).all()
    with pytest.raises(ValueError):
        DesignConfig(spread="levels", min_share=0.7, mid_share=0.5)


def test_curved_response():
    pf = synthetic_portfolio(5_000, seed=8)
    at = lambda k, pct: simulate_design(pf, seed=8, dp_power=k).true_proba(pct * pf.AP)
    for k in [0.5, 2.0]:
        np.testing.assert_allclose(at(k, DP_REF), at(1.0, DP_REF))  # crosses the line at DP_REF
        p = np.column_stack([at(k, x) for x in [0.05, 0.1, 0.15, 0.2]])
        assert (np.diff(p, axis=1) > 0).all()  # still rising in dP
    assert (at(2.0, 0.2) > at(1.0, 0.2)).all() and (at(0.5, 0.2) < at(1.0, 0.2)).all()
    with pytest.raises(ValueError):
        TruthConfig(dp_power=0)


def test_true_gain_counterfactual(data):
    g0 = data.true_gain(0.0)
    assert (g0 == 0).all()  # no increase, no gain by definition
    loss_making = data.portfolio.leakage < 0
    g = data.true_gain(100.0)
    assert g[loss_making].mean() > g[~loss_making].mean()  # losing a loss-making policy helps


def test_step_curve():
    v = step_curve([-1.0, 0.0, 1.0], lo=0.2, hi=0.8, mid=0.0, steep=30)
    np.testing.assert_allclose(v, [0.8, 0.5, 0.2], atol=1e-6)


def test_invalid_settings():
    with pytest.raises(ValueError):
        TruthConfig(shape="nope")
    with pytest.raises(ValueError):
        DesignConfig(spread="nope")
    with pytest.raises(TypeError):
        simulate_design(n=100, nope=1)


@pytest.mark.skipif(not DEFAULT_RAW_PATH.exists(), reason="eudirectlapse.rda not exported")
def test_eudirect_portfolio():
    d = simulate_design("eudirectlapse", n=None, seed=0)
    assert len(d) == 23_060
    assert d.portfolio.AP.mean() == pytest.approx(AP_REF)
    assert d.assignment["bin"].nunique() >= 15  # ties at zero leakage merge some bins
    big = simulate_design("eudirectlapse", n=50_000, seed=0)
    assert len(big) == 50_000
    assert "prem_final" not in big.X.columns
