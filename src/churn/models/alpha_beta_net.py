"""Alpha/beta network: p(churn) = sigmoid(alpha(X) + beta(X) * dP), beta > 0.

The trunk sees only X; dP enters only as the multiplier of beta. That makes
every fitted curve monotone increasing in dP by construction.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler


def _inv_softplus(y: float) -> float:
    return float(np.log(np.expm1(y)))


class AlphaBetaNet(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, beta_init: float = 1.0):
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

    def alpha_beta(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        alpha = self.alpha_head(h).squeeze(-1)
        beta = F.softplus(self.beta_head(h)).squeeze(-1)
        return alpha, beta

    def forward(self, x: torch.Tensor, dP: torch.Tensor) -> torch.Tensor:
        alpha, beta = self.alpha_beta(x)  # x must NOT contain dP
        return alpha + beta * dP  # logit; dP enters only here, linearly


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

        self.net_ = AlphaBetaNet(X.shape[1], hidden=self.hidden)
        net = self.net_
        opt = torch.optim.Adam(
            [
                {"params": net.trunk.parameters(), "weight_decay": self.weight_decay},
                {"params": net.alpha_head.parameters(), "weight_decay": self.weight_decay},
                {"params": [net.beta_head.weight], "weight_decay": self.beta_weight_decay},
                {"params": [net.beta_head.bias], "weight_decay": 0.0},
            ],
            lr=self.lr,
        )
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

    def predict_logit(self, X, dP) -> np.ndarray:
        alpha, beta = self.predict_alpha_beta(X)
        return alpha + beta * np.asarray(dP, dtype=np.float64)

    def predict_proba(self, X, dP) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.predict_logit(X, dP)))

    def churn_curve(self, X, dP_grid) -> np.ndarray:
        """Churn probability for each policy (rows) over a dP grid (columns)."""
        alpha, beta = self.predict_alpha_beta(X)
        eta = alpha[:, None] + beta[:, None] * np.asarray(dP_grid)[None, :]
        return 1.0 / (1.0 + np.exp(-eta))
