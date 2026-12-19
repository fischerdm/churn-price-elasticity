import inspect

import numpy as np
import pytest
import torch

from churn.models.alpha_beta_net import AlphaBetaModel, AlphaBetaNet
from churn.simulate import simulate


@pytest.fixture(scope="module")
def fitted():
    train = simulate(n=25_000, seed=1)
    test = simulate(n=5_000, seed=2)
    model = AlphaBetaModel(seed=0).fit(train.X, train.dP, train.y)
    return model, test


def test_parameter_recovery(fitted):
    model, test = fitted
    alpha_hat, beta_hat = model.predict_alpha_beta(test.X)
    assert np.corrcoef(alpha_hat, test.alpha)[0, 1] > 0.9
    assert np.corrcoef(beta_hat, test.beta)[0, 1] > 0.85
    rel_rmse = np.sqrt(np.mean((beta_hat - test.beta) ** 2)) / test.beta.mean()
    assert rel_rmse < 0.25


def test_curves_monotone_for_every_policy(fitted):
    model, test = fitted
    curves = model.churn_curve(test.X, np.linspace(-0.5, 0.8, 50))
    assert (np.diff(curves, axis=1) > 0).all()


def test_untrained_net_is_monotone():
    """Monotonicity holds by construction, not by training."""
    torch.manual_seed(0)
    net = AlphaBetaNet(n_features=5)
    x = torch.randn(200, 5)
    grid = torch.linspace(-3, 3, 40)
    logits = torch.stack([net(x, torch.full((200,), g.item())) for g in grid], dim=1)
    assert (logits.diff(dim=1) > 0).all()


def test_jump_net_structure_and_recovery():
    from churn.simulate_design import simulate_design

    tr, te = simulate_design(n=60_000, seed=1), simulate_design(n=5_000, seed=2)
    m = AlphaBetaModel(jump=True, seed=0).fit(tr.X, tr.dP("pct"), tr.y)
    alpha, gamma, beta = m.predict_components(te.X)
    assert (gamma >= 0).all() and (beta > 0).all()
    dP = te.dP("pct")
    np.testing.assert_allclose(m.predict_logit(te.X, dP), alpha + gamma * (dP > 0) + beta * dP, atol=1e-6)
    curves = m.churn_curve(te.X, np.array([0.0, 0.03, 0.1, 0.2]))
    assert (np.diff(curves, axis=1) >= 0).all()
    assert np.corrcoef(gamma, te.gamma)[0, 1] > 0.7
    assert 0.7 < gamma.mean() / te.gamma.mean() < 1.6


def test_untrained_jump_net_is_monotone():
    torch.manual_seed(0)
    net = AlphaBetaNet(n_features=5, jump=True)
    x = torch.randn(200, 5)
    grid = torch.linspace(0, 3, 40)
    logits = torch.stack([net(x, torch.full((200,), g.item())) for g in grid], dim=1)
    assert (logits.diff(dim=1) >= 0).all()
    assert (logits[:, 1] > logits[:, 0]).all()  # the jump at dP > 0


def test_dP_never_enters_trunk():
    """alpha/beta are computed from X alone; dP is only the beta multiplier."""
    assert list(inspect.signature(AlphaBetaNet.alpha_beta).parameters) == ["self", "x"]
    assert list(inspect.signature(AlphaBetaModel.predict_alpha_beta).parameters) == ["self", "X"]
