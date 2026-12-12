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


def test_dP_never_enters_trunk():
    """alpha/beta are computed from X alone; dP is only the beta multiplier."""
    assert list(inspect.signature(AlphaBetaNet.alpha_beta).parameters) == ["self", "x"]
    assert list(inspect.signature(AlphaBetaModel.predict_alpha_beta).parameters) == ["self", "X"]
