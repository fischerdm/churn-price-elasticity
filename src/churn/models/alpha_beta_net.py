"""Alpha/beta network: p(churn) = sigmoid(alpha(X) + beta(X) * dP), beta > 0.

The trunk sees only X; dP enters only as the multiplier of beta. That makes
every fitted curve monotone increasing in dP by construction.

With ``jump=True`` a third head adds a jump for receiving an increase at all:
sigmoid(alpha(X) + gamma(X) * 1[dP > 0] + beta(X) * dP), gamma = softplus >= 0.
Curves stay non-decreasing in dP; dP still never enters the trunk.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from ._start import pooled_start


def _inv_softplus(y: float) -> float:
    return float(np.log(np.expm1(y)))


class AlphaBetaNet(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, beta_init: float = 1.0,
                 jump: bool = False, gamma_init: float = 0.3):
        super().__init__()
        self.trunk = nn.Sequential(  # sees ONLY X
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.alpha_head = nn.Linear(hidden, 1)
        self.beta_head = nn.Linear(hidden, 1)
        # Start beta near a sensible constant: small weights, bias set so that
        # softplus(bias) = beta_init (on the internal, scaled dP axis).
        nn.init.normal_(self.beta_head.weight, std=1e-3)
        nn.init.constant_(self.beta_head.bias, _inv_softplus(beta_init))
        self.gamma_head = nn.Linear(hidden, 1) if jump else None
        if jump:
            nn.init.normal_(self.gamma_head.weight, std=1e-3)
            nn.init.constant_(self.gamma_head.bias, _inv_softplus(gamma_init))

    def alpha_beta(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        alpha = self.alpha_head(h).squeeze(-1)
        beta = F.softplus(self.beta_head(h)).squeeze(-1)
        return alpha, beta

    def gamma(self, x: torch.Tensor) -> torch.Tensor:
        if self.gamma_head is None:
            return torch.zeros(len(x))
        return F.softplus(self.gamma_head(self.trunk(x))).squeeze(-1)

    def forward(self, x: torch.Tensor, dP: torch.Tensor) -> torch.Tensor:
        alpha, beta = self.alpha_beta(x)  # x must NOT contain dP
        eta = alpha + beta * dP  # logit; dP enters only here, linearly
        if self.gamma_head is not None:
            eta = eta + self.gamma(x) * (dP > 0)  # and through the jump indicator
        return eta


@dataclass
class AlphaBetaModel:
    """Fit/predict wrapper around AlphaBetaNet.

    dP is divided internally by its training std (``dP_scale``) so the beta
    head works on an O(1) scale; reported betas are converted back to
    log-odds per unit of the raw dP. Scaling by a positive constant does not
    affect monotonicity.
    """

    hidden: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4  # on trunk + alpha head
    beta_weight_decay: float = 1e-2  # beta is weakly identified: shrink harder
    jump: bool = False  # add gamma(X) * 1[dP > 0]
    batch_size: int = 512
    max_epochs: int = 300
    patience: int = 20
    val_fraction: float = 0.15
    seed: int = 0
    verbose: bool = False

    net_: AlphaBetaNet | None = field(default=None, init=False, repr=False)
    scaler_: StandardScaler | None = field(default=None, init=False, repr=False)
    dP_scale_: float = field(default=1.0, init=False)
    history_: list[tuple[float, float]] = field(default_factory=list, init=False, repr=False)

    # -- helpers ---------------------------------------------------------
    def _x(self, X) -> torch.Tensor:
        return torch.as_tensor(self.scaler_.transform(np.asarray(X, dtype=np.float64)), dtype=torch.float32)

    def _dp(self, dP) -> torch.Tensor:
        return torch.as_tensor(np.asarray(dP, dtype=np.float64) / self.dP_scale_, dtype=torch.float32)

    # -- API -------------------------------------------------------------
    def fit(self, X, dP, y) -> "AlphaBetaModel":
        X = np.asarray(X, dtype=np.float64)
        dP = np.asarray(dP, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)

        self.scaler_ = StandardScaler().fit(X)
        self.dP_scale_ = float(dP.std()) or 1.0

        idx = rng.permutation(len(y))
        n_val = int(round(self.val_fraction * len(y)))
        val, tr = idx[:n_val], idx[n_val:]

        Xt, dPt, yt = self._x(X), self._dp(dP), torch.as_tensor(y, dtype=torch.float32)

        self.net_ = AlphaBetaNet(X.shape[1], hidden=self.hidden, jump=self.jump)
        net = self.net_
        if self.jump:  # start the head biases at the best constant model (see churn.models._start)
            a, zg, zb = pooled_start(dP / self.dP_scale_, (dP > 0).astype(np.float64), y, X)
            with torch.no_grad():
                net.alpha_head.bias.fill_(a)
                net.gamma_head.bias.fill_(zg)
                net.beta_head.bias.fill_(zb)
        groups = [
            {"params": net.trunk.parameters(), "weight_decay": self.weight_decay},
            {"params": net.alpha_head.parameters(), "weight_decay": self.weight_decay},
            {"params": [net.beta_head.weight], "weight_decay": self.beta_weight_decay},
            {"params": [net.beta_head.bias], "weight_decay": 0.0},
        ]
        if self.jump:  # gamma is identified only by the comparison letter / no letter: shrink like beta
            groups += [{"params": [net.gamma_head.weight], "weight_decay": self.beta_weight_decay},
                       {"params": [net.gamma_head.bias], "weight_decay": 0.0}]
        opt = torch.optim.Adam(groups, lr=self.lr)
        loss_fn = nn.BCEWithLogitsLoss()

        best_loss, best_state, bad = np.inf, None, 0
        self.history_ = []
        tr_t = torch.as_tensor(tr)
        for epoch in range(self.max_epochs):
            net.train()
            perm = tr_t[torch.randperm(len(tr_t))]
            tr_loss = 0.0
            for b in perm.split(self.batch_size):
                opt.zero_grad()
                loss = loss_fn(net(Xt[b], dPt[b]), yt[b])
                loss.backward()
                opt.step()
                tr_loss += loss.item() * len(b)
            tr_loss /= len(tr)

            net.eval()
            with torch.no_grad():
                val_loss = loss_fn(net(Xt[val], dPt[val]), yt[val]).item()
            self.history_.append((tr_loss, val_loss))
            if self.verbose and epoch % 10 == 0:
                print(f"epoch {epoch:4d}  train {tr_loss:.5f}  val {val_loss:.5f}")

            if val_loss < best_loss - 1e-6:
                best_loss, best_state, bad = val_loss, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break

        net.load_state_dict(best_state)
        net.eval()
        return self

    @torch.no_grad()
    def predict_alpha_beta(self, X) -> tuple[np.ndarray, np.ndarray]:
        """alpha (log-odds at dP=0) and beta (log-odds per unit raw dP).
        Takes only X: alpha and beta cannot depend on dP."""
        alpha, beta_scaled = self.net_.alpha_beta(self._x(X))
        return alpha.numpy().astype(np.float64), beta_scaled.numpy().astype(np.float64) / self.dP_scale_

    @torch.no_grad()
    def predict_components(self, X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """alpha, gamma (jump at dP > 0, >= 0; zero without ``jump``) and beta."""
        alpha, beta = self.predict_alpha_beta(X)
        gamma = self.net_.gamma(self._x(X)).numpy().astype(np.float64)
        return alpha, gamma, beta

    def predict_logit(self, X, dP) -> np.ndarray:
        alpha, gamma, beta = self.predict_components(X)
        dP = np.asarray(dP, dtype=np.float64)
        return alpha + gamma * (dP > 0) + beta * dP

    def predict_proba(self, X, dP) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.predict_logit(X, dP)))

    def churn_curve(self, X, dP_grid) -> np.ndarray:
        """Churn probability for each policy (rows) over a dP grid (columns)."""
        alpha, gamma, beta = self.predict_components(X)
        g = np.asarray(dP_grid, dtype=np.float64)[None, :]
        eta = alpha[:, None] + gamma[:, None] * (g > 0) + beta[:, None] * g
        return 1.0 / (1.0 + np.exp(-eta))
