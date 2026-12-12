"""Synthetic renewal data with known alpha(X) and beta(X).

The data-generating process mirrors the model:

    p(lapse | X, dP) = sigmoid(alpha(X) + beta(X) * dP),   beta(X) > 0

and the price change dP is *confounded*: it depends on X (claims, bonus-malus,
policy age), and the same features also shift alpha. A model that leaves these
drivers out of X will get a biased beta.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FEATURES = [
    "driver_age",
    "policy_age",
    "bonus_malus",
    "claim_last_year",
    "vehicle_age",
    "urban",
    "pay_monthly",
]


@dataclass
class SimulatedData:
    X: pd.DataFrame
    dP: np.ndarray
    y: np.ndarray
    alpha: np.ndarray  # true baseline log-odds at dP = 0
    beta: np.ndarray  # true price sensitivity (log-odds per unit dP)

    def __len__(self) -> int:
        return len(self.y)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def true_alpha(X: pd.DataFrame) -> np.ndarray:
    """Baseline lapse log-odds: young drivers, new policies, monthly payers and
    recent claimants lapse more. Nonlinear in age and policy age."""
    return (
        -2.3
        + 0.9 * np.exp(-(X["driver_age"] - 18) / 12)
        - 0.6 * np.tanh(X["policy_age"] / 4)
        + 0.4 * X["pay_monthly"]
        + 0.35 * X["claim_last_year"]
        + 0.004 * (X["bonus_malus"] - 100)
    ).to_numpy()


def true_beta(X: pd.DataFrame) -> np.ndarray:
    """Price sensitivity: higher for young, urban, new-policy customers; lower
    for long-tenured ones. Ranges roughly 1.5-10."""
    return (
        2.0
        + 4.0 * _sigmoid((40 - X["driver_age"]) / 7)
        + 2.0 * X["urban"]
        + 2.0 * np.exp(-X["policy_age"] / 3)
        - 0.8 * X["claim_last_year"]  # claimants expect increases, react less
        + 0.03 * X["vehicle_age"]
    ).to_numpy()


def simulate(
    n: int = 20_000,
    confounding: float = 1.0,
    dP_noise_sd: float = 0.10,
    seed: int | None = 0,
) -> SimulatedData:
    """Draw a synthetic renewal portfolio.

    Parameters
    ----------
    n : number of policies.
    confounding : scales how strongly dP depends on X (0 = randomized pricing).
    dP_noise_sd : the part of dP not explained by X. This is the variation that
        identifies beta; smaller values make beta harder to recover.
    seed : RNG seed.
    """
    rng = np.random.default_rng(seed)

    driver_age = rng.uniform(18, 85, n)
    policy_age = rng.exponential(4.0, n).clip(0, 25)
    claim = rng.binomial(1, 0.12, n)
    # Bonus-malus drifts down with tenure and jumps after a claim.
    bonus_malus = (100 - 2.0 * policy_age + 20 * claim + rng.normal(0, 10, n)).clip(50, 200)
    vehicle_age = rng.gamma(2.0, 3.5, n).clip(0, 30)
    urban = rng.binomial(1, 0.45, n)
    pay_monthly = rng.binomial(1, _sigmoid((35 - driver_age) / 10))

    X = pd.DataFrame(
        {
            "driver_age": driver_age,
            "policy_age": policy_age,
            "bonus_malus": bonus_malus,
            "claim_last_year": claim,
            "vehicle_age": vehicle_age,
            "urban": urban,
            "pay_monthly": pay_monthly,
        },
        columns=FEATURES,
    )

    # Pricing rule: claims and a high bonus-malus raise the premium; loyal
    # customers get small discounts. The same drivers enter alpha -> confounding.
    dP_systematic = (
        0.10 * claim
        + 0.0015 * (bonus_malus - 100)
        - 0.03 * np.tanh(policy_age / 5)
    )
    dP = 0.03 + confounding * dP_systematic + rng.normal(0, dP_noise_sd, n)

    alpha = true_alpha(X)
    beta = true_beta(X)
    p = _sigmoid(alpha + beta * dP)
    y = rng.binomial(1, p)

    return SimulatedData(X=X, dP=dP, y=y, alpha=alpha, beta=beta)
