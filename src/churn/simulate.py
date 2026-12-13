"""Scenario generator: synthetic renewal portfolios with known churn behaviour.

The method must work on portfolios that differ from any single dataset, so the
simulator is configurable along independent settings:

- price design:   how dP is set (Gaussian shocks, randomized test, tariff steps)
- confounding:    how strongly dP depends on observed risk drivers, and an
                  optional *unobserved* confounder U that is not in X
- beta:           how price sensitivity varies across policies
- response:       the true shape of churn in dP. ``linear`` matches the model;
                  the others test misspecification (all stay monotone)
- size / level:   number of policies, base churn rate
- A/B test:       a share of policies gets a randomized price arm on top of
                  the tariff (-spread, 0, +spread); the arm is recorded in
                  ``test_offset``, as it would be in a real test

The truth is

    p(churn | X, U, dP) = sigmoid(alpha(X, U) + g(dP; beta(X))),   g increasing,

with g(dP; beta) = beta * dP for the linear response. Named presets live in
``SCENARIOS``; ``simulate("tariff_steps", n=5_000, unobserved=0.5)`` takes a
preset and overrides any of its settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace

import numpy as np
import pandas as pd

FEATURES = [
    "driver_age",
    "policy_age",
    "bonus_malus",
    "claim_last_year",
    "bm_evol",  # bonus-malus evolution: -1 down, 0 stable, +1 up
    "vehicle_age",
    "urban",
    "pay_monthly",
]

PRICE_DESIGNS = ("gaussian", "randomized", "tariff_steps")
BETA_KINDS = ("smooth", "constant", "segments", "wide", "interacting", "u_shaped")
RESPONSES = ("linear", "asymmetric", "threshold", "saturating")


@dataclass(frozen=True)
class ScenarioConfig:
    """One constellation of a renewal portfolio. See the module docstring."""

    name: str = "custom"
    description: str = ""
    n: int = 20_000
    # Price design
    price_design: str = "gaussian"
    confounding: float = 1.0  # dependence of dP on observed risk drivers
    dP_noise_sd: float = 0.10  # dP variation not explained by X (gaussian / randomized)
    # Confounding beyond X
    unobserved: float = 0.0  # strength of a latent U that raises dP and lowers churn
    alpha_bm_evol: float = 0.0  # effect of bm_evol on baseline churn (< 0: discounted customers churn more)
    # Churn level and price sensitivity
    alpha_shift: float = 0.0  # shifts the base churn rate (log-odds)
    beta_kind: str = "smooth"
    beta_scale: float = 1.0
    response: str = "linear"
    # A/B price test: share of policies in the test and the size of its arms
    test_share: float = 0.0
    test_spread: float = 0.05

    def __post_init__(self):
        for value, allowed in [
            (self.price_design, PRICE_DESIGNS),
            (self.beta_kind, BETA_KINDS),
            (self.response, RESPONSES),
        ]:
            if value not in allowed:
                raise ValueError(f"{value!r} is not one of {allowed}")


SCENARIOS: dict[str, ScenarioConfig] = {
    c.name: c
    for c in [
        ScenarioConfig("baseline", "Gaussian price shocks (sd 10 pp), moderate observed confounding, smooth beta"),
        ScenarioConfig("randomized", "Price change randomized as in an A/B test: no confounding", price_design="randomized"),
        ScenarioConfig("strong_confounding", "dP driven mostly by risk drivers, little residual variation",
                       confounding=3.0, dP_noise_sd=0.04),
        ScenarioConfig("low_variation", "Uniform rate change with tiny individual variation (sd 2 pp)", dP_noise_sd=0.02),
        # Calibrated to the eudirectlapse EDA: churn about 20/9/10% for BM down/stable/up,
        # naive logistic slope on dP negative (about -0.5), mean beta about 1.6.
        ScenarioConfig("tariff_steps", "eudirectlapse-like: dP set by bonus-malus class in discrete steps; "
                       "discounted customers churn more, so the naive slope is negative",
                       price_design="tariff_steps", alpha_bm_evol=-1.0, beta_scale=0.3),
        ScenarioConfig("unobserved_confounding", "A driver outside X raises dP and lowers churn", unobserved=1.0),
        ScenarioConfig("constant_beta", "Every policy has the same price sensitivity", beta_kind="constant"),
        ScenarioConfig("segment_beta", "Price sensitivity jumps between segments", beta_kind="segments"),
        ScenarioConfig("wide_beta", "Price sensitivity varies over more than an order of magnitude", beta_kind="wide"),
        # Beta that a linear function of X cannot describe (R^2 of a linear fit below 0.2):
        # tests whether a flexible learner for beta pays off.
        ScenarioConfig("interacting_beta", "Price sensitivity driven by feature interactions, little main effect",
                       beta_kind="interacting"),
        ScenarioConfig("u_shaped_beta", "Price sensitivity non-monotone in driver age and policy age",
                       beta_kind="u_shaped"),
        ScenarioConfig("small_n", "Small portfolio: 3,000 policies", n=3_000),
        ScenarioConfig("rare_churn", "Base churn rate around 4%", alpha_shift=-1.3),
        ScenarioConfig("asymmetric", "Misspecified: decreases matter only 30% as much as increases", response="asymmetric"),
        ScenarioConfig("threshold", "Misspecified: weak reaction below +5%, strong above", response="threshold"),
        ScenarioConfig("saturating", "Misspecified: reaction flattens for large changes", response="saturating"),
    ]
}


@dataclass
class SimulatedData:
    X: pd.DataFrame
    dP: np.ndarray
    y: np.ndarray
    alpha: np.ndarray  # true log-odds at dP = 0 (includes the unobserved part)
    beta: np.ndarray  # true sensitivity multiplier in g(dP; beta); the slope for a linear response
    latent: np.ndarray = field(repr=False)  # unobserved confounder U (never in X)
    config: ScenarioConfig = field(default_factory=ScenarioConfig)
    in_test: np.ndarray | None = field(default=None, repr=False)  # in the A/B test (any arm, including 0)
    test_offset: np.ndarray | None = field(default=None, repr=False)  # randomized arm, 0 outside the test

    def __len__(self) -> int:
        return len(self.y)

    def true_proba(self, dP) -> np.ndarray:
        """True churn probability of each policy at the given dP (scalar or per policy)."""
        dP = np.broadcast_to(np.asarray(dP, dtype=np.float64), self.alpha.shape)
        return _sigmoid(self.alpha + response_g(dP, self.beta, self.config.response))

    def true_curves(self, dP_grid) -> np.ndarray:
        """True churn probability for each policy (rows) over a dP grid (columns)."""
        return np.column_stack([self.true_proba(g) for g in np.asarray(dP_grid)])


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def response_g(dP: np.ndarray, beta: np.ndarray, response: str = "linear") -> np.ndarray:
    """Contribution of the price change to the churn log-odds; increasing in dP."""
    if response == "linear":
        return beta * dP
    if response == "asymmetric":
        return beta * np.where(dP > 0, dP, 0.3 * dP)
    if response == "threshold":
        return beta * (0.2 * dP + 0.8 * np.maximum(dP - 0.05, 0.0))
    if response == "saturating":
        return beta * 0.25 * np.tanh(dP / 0.25)
    raise ValueError(f"unknown response {response!r}")


def true_alpha(X: pd.DataFrame) -> np.ndarray:
    """Part of the baseline churn log-odds explained by X: young drivers, new
    policies, monthly payers and recent claimants churn more."""
    return (
        -2.3
        + 0.9 * np.exp(-(X["driver_age"] - 18) / 12)
        - 0.6 * np.tanh(X["policy_age"] / 4)
        + 0.4 * X["pay_monthly"]
        + 0.35 * X["claim_last_year"]
        + 0.004 * (X["bonus_malus"] - 100)
    ).to_numpy()


def true_beta(X: pd.DataFrame, kind: str = "smooth") -> np.ndarray:
    """Price sensitivity per policy (log-odds per unit dP for a linear response)."""
    age, urban, pa = X["driver_age"], X["urban"], X["policy_age"]
    if kind == "smooth":  # roughly 1.5-10
        b = (
            2.0
            + 4.0 * _sigmoid((40 - age) / 7)
            + 2.0 * urban
            + 2.0 * np.exp(-pa / 3)
            - 0.8 * X["claim_last_year"]  # claimants expect increases, react less
            + 0.03 * X["vehicle_age"]
        )
    elif kind == "constant":
        b = pd.Series(5.0, index=X.index)
    elif kind == "segments":  # values 2, 3, 4, 5, 6, 7, 8, 9
        b = 3.0 + 4.0 * (age < 35) + 2.0 * urban - 1.0 * (pa > 5)
    elif kind == "wide":  # roughly 0.5-25
        b = 2.5 * np.exp((40 - age) / 18 + 0.8 * urban - 0.15 * np.minimum(pa, 10) + 0.5)
    elif kind == "interacting":  # roughly 3.5-11; mostly interactions, weak main effects
        young = _sigmoid((32 - age) / 3)
        b = (
            3.5
            + 8.0 * young * urban  # young urban drivers shop around
            + 6.0 * (1 - young) * (1 - urban) * np.exp(-pa / 2)  # older rural customers, but only when new
        )
    elif kind == "u_shaped":  # roughly 1-10; non-monotone in age and tenure
        b = (
            1.0
            + 4.0 * np.minimum(((age - 48) / 16) ** 2, 1.5)  # young drivers and retirees most sensitive
            + 3.0 * np.exp(-(((pa - 3) / 1.5) ** 2))  # peak in years 2-4, when introductory discounts end
        )
    else:
        raise ValueError(f"unknown beta kind {kind!r}")
    return b.to_numpy(dtype=np.float64)


# Tariff steps per bonus-malus class, with the share of each level (from the EDA of eudirectlapse).
_TARIFF_LEVELS = {
    -1: ([-0.29, -0.14, -0.04, -0.02], [0.02, 0.12, 0.10, 0.76]),
    0: ([0.0, 0.01, 0.02, 0.05], [0.93, 0.03, 0.02, 0.02]),
    1: ([0.20, 0.26, 0.29, 0.33, 0.375, 0.50, 0.61, 1.00], [0.14, 0.14, 0.14, 0.12, 0.14, 0.12, 0.12, 0.08]),
}


def _standardize(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / (v.std() or 1.0)


def _price_change(cfg: ScenarioConfig, X: pd.DataFrame, U: np.ndarray, rng) -> np.ndarray:
    n = len(X)
    if cfg.price_design == "randomized":
        return 0.03 + rng.normal(0, cfg.dP_noise_sd, n)

    if cfg.price_design == "gaussian":
        # Claims and a high bonus-malus raise the premium; loyal customers get small discounts.
        systematic = (
            0.10 * X["claim_last_year"]
            + 0.0015 * (X["bonus_malus"] - 100)
            - 0.03 * np.tanh(X["policy_age"] / 5)
        ).to_numpy()
        return 0.03 + cfg.confounding * systematic + 0.05 * cfg.unobserved * U + rng.normal(0, cfg.dP_noise_sd, n)

    # tariff_steps: the class fixes the set of levels; within a class, a higher
    # bonus-malus (and U) pushes towards higher levels.
    score = cfg.confounding * _standardize(X["bonus_malus"]) + cfg.unobserved * U + rng.normal(0, 1, n)
    dP = np.empty(n)
    for cls, (levels, probs) in _TARIFF_LEVELS.items():
        idx = np.flatnonzero(X["bm_evol"].to_numpy() == cls)
        if len(idx) == 0:
            continue
        ranks = score[idx].argsort().argsort() / max(len(idx) - 1, 1)  # within-class quantile in [0, 1]
        order = np.argsort(levels)
        cum = np.cumsum(np.asarray(probs)[order])
        dP[idx] = np.asarray(levels)[order][np.searchsorted(cum / cum[-1], ranks, side="left").clip(0, len(levels) - 1)]
    return dP


def simulate(scenario: str | ScenarioConfig = "baseline", *, n: int | None = None, seed: int | None = 0,
             **overrides) -> SimulatedData:
    """Draw a synthetic renewal portfolio.

    Parameters
    ----------
    scenario : a name from ``SCENARIOS`` or a ``ScenarioConfig``.
    n : number of policies (default: the scenario's own n).
    seed : RNG seed.
    **overrides : any ``ScenarioConfig`` setting, e.g. ``confounding=0.0``.
    """
    cfg = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
    unknown = set(overrides) - {f.name for f in fields(ScenarioConfig)}
    if unknown:
        raise TypeError(f"unknown scenario settings: {sorted(unknown)}")
    if n is not None:
        overrides["n"] = n
    cfg = replace(cfg, **overrides)
    n = cfg.n
    rng = np.random.default_rng(seed)

    driver_age = rng.uniform(18, 85, n)
    policy_age = rng.exponential(4.0, n).clip(0, 25)
    claim = rng.binomial(1, 0.12, n)
    # Bonus-malus drifts down with tenure and jumps after a claim.
    bonus_malus = (100 - 2.0 * policy_age + 20 * claim + rng.normal(0, 10, n)).clip(50, 200)
    # A claim moves the class up; claim-free policies move down or stay.
    bm_evol = np.where(claim == 1, 1, np.where(rng.random(n) < 0.5, -1, 0))
    vehicle_age = rng.gamma(2.0, 3.5, n).clip(0, 30)
    urban = rng.binomial(1, 0.45, n)
    pay_monthly = rng.binomial(1, _sigmoid((35 - driver_age) / 10))
    U = rng.normal(0, 1, n)

    X = pd.DataFrame(
        {
            "driver_age": driver_age,
            "policy_age": policy_age,
            "bonus_malus": bonus_malus,
            "claim_last_year": claim,
            "bm_evol": bm_evol,
            "vehicle_age": vehicle_age,
            "urban": urban,
            "pay_monthly": pay_monthly,
        },
        columns=FEATURES,
    )

    dP = _price_change(cfg, X, U, rng)
    in_test, test_offset = np.zeros(n, dtype=bool), np.zeros(n)
    if cfg.test_share > 0:
        # Separate stream, so adding a test leaves everything else in the portfolio unchanged.
        trng = np.random.default_rng(None if seed is None else [seed, 7])
        in_test = trng.random(n) < cfg.test_share
        test_offset = np.where(in_test, trng.choice([-cfg.test_spread, 0.0, cfg.test_spread], n), 0.0)
        dP = dP + test_offset
    alpha = true_alpha(X) + cfg.alpha_bm_evol * bm_evol + cfg.alpha_shift - 0.6 * cfg.unobserved * U
    beta = cfg.beta_scale * true_beta(X, cfg.beta_kind)
    p = _sigmoid(alpha + response_g(dP, beta, cfg.response))
    y = rng.binomial(1, p)

    return SimulatedData(X=X, dP=dP, y=y, alpha=alpha, beta=beta, latent=U, config=cfg,
                         in_test=in_test, test_offset=test_offset)
