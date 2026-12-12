import numpy as np

from churn.simulate import FEATURES, simulate


def test_shapes_and_ranges():
    d = simulate(n=5_000, seed=0)
    assert list(d.X.columns) == FEATURES
    assert len(d) == len(d.dP) == len(d.alpha) == len(d.beta) == 5_000
    assert set(np.unique(d.y)) <= {0, 1}
    assert (d.beta > 0).all()
    assert 0.05 < d.y.mean() < 0.25  # realistic churn rate


def test_reproducible():
    a, b = simulate(n=1_000, seed=3), simulate(n=1_000, seed=3)
    np.testing.assert_array_equal(a.dP, b.dP)
    np.testing.assert_array_equal(a.y, b.y)


def test_confounding_knob():
    """With confounding=0, dP is independent of the claim indicator."""
    conf = simulate(n=20_000, confounding=1.0, seed=0)
    rand = simulate(n=20_000, confounding=0.0, seed=0)
    claim = conf.X["claim_last_year"].to_numpy() == 1
    gap_conf = conf.dP[claim].mean() - conf.dP[~claim].mean()
    gap_rand = rand.dP[claim].mean() - rand.dP[~claim].mean()
    assert gap_conf > 0.08
    assert abs(gap_rand) < 0.01
