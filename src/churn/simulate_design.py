"""Simulator for the randomized increase design at t = 0.

Study plan: results/test_design/README.md.

One renewal of a motor portfolio. Each policy has an actual premium AP, a
technical premium TP and a relative leakage l = (AP - TP) / AP (> 0: the
contract contributes). Increases are driven by leakage: policies fall into
leakage bins, and per bin a coverage curve gives the probability of an
increase and an amount curve its target in CHF. Within a bin, who gets an
increase and how much are random (unless the design is deterministic).
Three-level designs (spread="levels") instead set a maximum in % of the
premium per bin and reduce a random share of the increases to CHF 50 or to
an amount in between.

Increase rules, in CHF: I in {0} u [50, min(0.2 * AP, 200)], no decreases.
A policy whose cap is below 50 (AP < 250) never gets an increase.

The truth is

    logit p(churn) = alpha(X) + gamma(X) * 1[I > 0] + beta(X) * dP,

with gamma >= 0 the jump from receiving a letter at all and beta > 0 the
slope. dP is the increase as a share of the policy's own premium
(response="pct", dP = I / AP) or in CHF (response="chf", dP = I / AP_REF).
AP_REF = 1,100 CHF, the average premium, so both variants have about the same
average effect. Which variant holds in reality is unknown. With dp_power != 1
the response is curved in dP (concave < 1, convex > 1), to test whether a
design can detect it.

Portfolios are fully synthetic or built from ``eudirectlapse`` (real policies,
premiums rescaled to Swiss levels). The truth and the design are always
simulated, so the true alpha, gamma and beta are known.

Values not given by the business (churn level, jump size, curve parameters)
are assumptions; see the study plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm

AP_REF = 1_100.0  # average premium in CHF; also the unit of dP for response="chf"
MIN_INCREASE = 50.0  # CHF; smaller increases are not sent
CAP_SHARE, CAP_CHF = 0.20, 200.0  # increase at most min(20% of AP, CHF 200)

SHAPES = ("smooth", "interacting", "u_shaped")
RESPONSES = ("pct", "chf")
SPREADS = ("none", "band", "full", "levels")
DP_REF = 0.10  # dp_power: curved truths cross the straight line at this dP


# --------------------------------------------------------------------------- portfolio


@dataclass
class Portfolio:
    """Policies before the renewal. ``X`` holds the model features; ``drivers``
    the inputs of the true alpha/gamma/beta, including the hidden driver U,
    which is never in X."""

    X: pd.DataFrame
    AP: np.ndarray
    TP: np.ndarray
    market: np.ndarray  # competitor premium
    drivers: pd.DataFrame = field(repr=False)
    source: str = "synthetic"

    def __len__(self) -> int:
        return len(self.AP)

    @property
    def rel_leakage(self) -> np.ndarray:
        return (self.AP - self.TP) / self.AP

    @property
    def leakage(self) -> np.ndarray:
        """Leakage in CHF, AP - TP."""
        return self.AP - self.TP


def _hidden_driver(rel_leakage: np.ndarray, rng, rho: float = 0.5) -> np.ndarray:
    """A churn driver outside X, correlated with leakage (rho on normal scores),
    so that it would confound a leakage-driven rule."""
    ranks = pd.Series(rel_leakage).rank().to_numpy()
    z = norm.ppf(ranks / (len(ranks) + 1))
    return rho * z + np.sqrt(1 - rho**2) * rng.normal(0, 1, len(z))


def synthetic_portfolio(n: int = 20_000, seed: int | None = 0) -> Portfolio:
    rng = np.random.default_rng(seed)
    age = rng.uniform(18, 85, n)
    tenure = rng.exponential(4.0, n).clip(0, 25)
    claim = rng.binomial(1, 0.12, n)
    bonus_malus = (100 - 2.0 * tenure + 20 * claim + rng.normal(0, 10, n)).clip(50, 200)
    vehicle_age = rng.gamma(2.0, 3.5, n).clip(0, 30)
    urban = rng.binomial(1, 0.45, n)
    pay_monthly = rng.binomial(1, expit((35 - age) / 10))

    # Premium: higher for young drivers, claims and a high bonus-malus; average AP_REF.
    log_ap = 0.35 * np.exp(-(age - 18) / 15) + 0.25 * claim + 0.003 * (bonus_malus - 100) + rng.normal(0, 0.35, n)
    AP = np.exp(log_ap)
    AP *= AP_REF / AP.mean()
    # Relative leakage: claimants and new policies (introductory discounts) are loss-making more often.
    rel_leak = (0.09 - 0.15 * claim - 0.05 * np.exp(-tenure / 2) + rng.normal(0, 0.09, n)).clip(-1.0, 0.6)
    TP = AP * (1 - rel_leak)
    log_comp = rng.normal(0, 0.18, n)  # log(AP / competitor premium)
    market = AP * np.exp(-log_comp)

    X = pd.DataFrame({
        "driver_age": age, "policy_age": tenure, "claim_last_year": claim, "bonus_malus": bonus_malus,
        "vehicle_age": vehicle_age, "urban": urban, "pay_monthly": pay_monthly,
        "log_premium": np.log(AP), "rel_leakage": rel_leak, "log_comp": log_comp,
    })
    drivers = pd.DataFrame({"age": age, "tenure": tenure, "claim": claim, "comp": log_comp,
                            "U": _hidden_driver(rel_leak, rng)})
    return Portfolio(X=X, AP=AP, TP=TP, market=market, drivers=drivers, source="synthetic")


def eudirect_portfolio(n: int | None = None, seed: int | None = 0, df: pd.DataFrame | None = None) -> Portfolio:
    """Real policies from eudirectlapse, premiums rescaled so the average
    prem_last is AP_REF. With n, policies are resampled with replacement."""
    from .data import EUDIRECT_CATEGORICAL, EUDIRECT_NUMERIC, load_eudirectlapse, parse_power_band

    rng = np.random.default_rng(seed)
    df = load_eudirectlapse() if df is None else df
    k = AP_REF / df["prem_last"].mean()  # one factor for all premiums: ratios unchanged
    if n is not None:
        df = df.iloc[rng.integers(0, len(df), n)]
    df = df.reset_index(drop=True)

    AP = df["prem_last"].to_numpy(np.float64) * k
    TP = df["prem_pure"].to_numpy(np.float64) * k
    market = df["prem_market"].to_numpy(np.float64) * k
    rel_leak = (AP - TP) / AP
    log_comp = np.log(AP / market)

    X = pd.DataFrame(index=df.index)
    for c in EUDIRECT_NUMERIC:
        X[c] = parse_power_band(df[c]) if c == "vehicl_powerkw" else df[c].astype(np.float64)
    X["log_premium"], X["rel_leakage"], X["log_comp"] = np.log(AP), rel_leak, log_comp
    cats = pd.get_dummies(df[EUDIRECT_CATEGORICAL].astype("category"), drop_first=True, dtype=np.float64)
    X = pd.concat([X, cats], axis=1)

    drivers = pd.DataFrame({
        "age": df["polholder_age"].to_numpy(np.float64),
        "tenure": df["policy_age"].to_numpy(np.float64),
        "claim": (df["polholder_BMCevol"].astype(str) == "up").to_numpy(np.float64),  # bonus-malus up: a claim
        "comp": log_comp,
        "U": _hidden_driver(rel_leak, rng),
    })
    return Portfolio(X=X, AP=AP, TP=TP, market=market, drivers=drivers, source="eudirectlapse")


# --------------------------------------------------------------------------- truth


@dataclass(frozen=True)
class TruthConfig:
    shape: str = "smooth"  # how gamma and beta vary across policies
    response: str = "pct"  # customers react to the % ("pct") or the CHF amount ("chf")
    gamma_scale: float = 1.0
    beta_scale: float = 1.0
    alpha_shift: float = 0.0  # shifts the base churn rate (log-odds)
    spread: float = 1.0  # spread of gamma and beta between policies (0: constant, 1: as defined, 2: wider)
    dp_power: float = 1.0  # shape in dP: beta * DP_REF * (dP / DP_REF)**dp_power; 1 linear, < 1 concave, > 1 convex
    hidden: float = 0.0  # effect of the hidden driver U on alpha (0: none)

    def __post_init__(self):
        if self.shape not in SHAPES:
            raise ValueError(f"shape {self.shape!r} is not one of {SHAPES}")
        if self.response not in RESPONSES:
            raise ValueError(f"response {self.response!r} is not one of {RESPONSES}")
        if self.dp_power <= 0:
            raise ValueError("dp_power must be positive (curves must rise with dP)")


def true_alpha(d: pd.DataFrame, cfg: TruthConfig) -> np.ndarray:
    """Base churn log-odds (no letter), about 8-10%: young drivers, new
    policies, claimants and customers above the market churn more."""
    a = (
        -2.45
        + 0.8 * np.exp(-(d["age"] - 18) / 12)
        - 0.5 * np.tanh(d["tenure"] / 4)
        + 0.3 * d["claim"]
        + 1.5 * d["comp"]
        - 0.6 * cfg.hidden * d["U"]
        + cfg.alpha_shift
    )
    return a.to_numpy(np.float64)


def true_gamma(d: pd.DataFrame, cfg: TruthConfig) -> np.ndarray:
    """Jump in log-odds from receiving a letter; about 0.3 on average (churn
    rises by roughly 3 points)."""
    return cfg.gamma_scale * _spread(_gamma_shape(d, cfg.shape), "gamma", cfg)


def true_beta(d: pd.DataFrame, cfg: TruthConfig) -> np.ndarray:
    """Slope in log-odds per unit dP; about 1 on average (very inelastic: +10%
    adds about 0.1 to the log-odds, beyond the jump)."""
    return cfg.beta_scale * _spread(_beta_shape(d, cfg.shape), "beta", cfg)


def _gamma_shape(d: pd.DataFrame, shape: str) -> np.ndarray:
    age, ten, comp, claim = d["age"], d["tenure"], d["comp"], d["claim"]
    if shape == "smooth":
        g = 0.10 + 0.30 * expit((35 - age) / 7) + 0.20 * np.exp(-ten / 3) + 1.0 * np.maximum(comp, 0) - 0.08 * claim
    elif shape == "interacting":
        young = expit((32 - age) / 3)
        g = 0.08 + 0.60 * young * (comp > 0) + 0.40 * (1 - young) * np.exp(-ten / 2)
    else:  # u_shaped: young drivers and retirees, and years 2-4, react most
        g = 0.08 + 0.25 * np.minimum(((age - 48) / 16) ** 2, 1.5) + 0.20 * np.exp(-(((ten - 3) / 1.5) ** 2))
    return g.to_numpy(np.float64)


def _beta_shape(d: pd.DataFrame, shape: str) -> np.ndarray:
    age, ten, comp, claim = d["age"], d["tenure"], d["comp"], d["claim"]
    if shape == "smooth":
        b = 0.40 + 0.80 * expit((35 - age) / 7) + 0.40 * np.exp(-ten / 3) + 2.0 * np.maximum(comp, 0) - 0.20 * claim
    elif shape == "interacting":
        young = expit((32 - age) / 3)
        b = 0.40 + 1.60 * young * (comp > 0) + 1.00 * (1 - young) * np.exp(-ten / 2)
    else:
        b = 0.30 + 0.80 * np.minimum(((age - 48) / 16) ** 2, 1.5) + 0.60 * np.exp(-(((ten - 3) / 1.5) ** 2))
    return b.to_numpy(np.float64)


def _spread(v: np.ndarray, which: str, cfg: TruthConfig) -> np.ndarray:
    """Widen or narrow the differences between policies on the log scale,
    v -> k * v**spread, so values stay positive. k keeps the mean on a fixed
    synthetic reference portfolio unchanged; the transform is a fixed function
    of the drivers, the same for every portfolio it is applied to."""
    if cfg.spread == 1.0:
        return v
    return _spread_factor(which, cfg.shape, cfg.spread) * v**cfg.spread


@lru_cache(maxsize=None)
def _spread_factor(which: str, shape: str, spread: float) -> float:
    d = synthetic_portfolio(200_000, seed=987_654).drivers
    v = (_gamma_shape if which == "gamma" else _beta_shape)(d, shape)
    return float(v.mean() / (v**spread).mean())


# --------------------------------------------------------------------------- design


def step_curve(rel_leakage, lo: float, hi: float, mid: float, steep: float) -> np.ndarray:
    """Decreasing logistic in relative leakage: hi for strongly loss-making
    policies, lo for strongly contributing ones, halfway at ``mid``."""
    return lo + (hi - lo) * expit(-steep * (np.asarray(rel_leakage, dtype=np.float64) - mid))


@dataclass(frozen=True)
class DesignConfig:
    """How increases are assigned. Coverage and target amount per bin are
    ``step_curve`` evaluated at the bin's median relative leakage."""

    name: str = "randomized"
    n_bins: int = 20  # quantile bins of relative leakage among eligible policies
    cov_lo: float = 0.20  # coverage of the most contributing bins
    cov_hi: float = 0.85  # coverage of the most loss-making bins
    cov_mid: float = 0.0
    cov_steep: float = 30.0
    amt_lo: float = 60.0  # target increase in CHF, most contributing bins
    amt_hi: float = 180.0  # target increase in CHF, most loss-making bins
    amt_mid: float = 0.0
    amt_steep: float = 30.0
    spread: str = "band"  # "none": target only; "band": target +- band; "full": uniform on [50, cap];
    #                       "levels": max per bin in % of AP, some reduced to the minimum or in between
    band: float = 40.0  # half-width in CHF for spread="band"
    pct_lo: float = 0.06  # spread="levels": maximum increase in % of AP, most contributing bins
    pct_hi: float = 0.18  # ... most loss-making bins (same curve shape as the amounts)
    min_share: float = 0.0  # spread="levels": share of selected policies reduced to the minimum (CHF 50)
    mid_share: float = 0.0  # ... share given a uniform amount between the minimum and their maximum
    deterministic: bool = False  # R0: per bin, select the most loss-making policies first

    def __post_init__(self):
        if self.spread not in SPREADS:
            raise ValueError(f"spread {self.spread!r} is not one of {SPREADS}")
        for v in (self.cov_lo, self.cov_hi):
            if not 0.0 <= v <= 1.0:
                raise ValueError("coverage must lie in [0, 1]")
        if min(self.min_share, self.mid_share) < 0 or self.min_share + self.mid_share > 1:
            raise ValueError("min_share and mid_share must be >= 0 and sum to at most 1")


DESIGNS: dict[str, DesignConfig] = {
    c.name: c
    for c in [
        DesignConfig("randomized"),
        DesignConfig("no_spread", spread="none"),
        DesignConfig("full_spread", spread="full"),
        DesignConfig("low_coverage", cov_lo=0.05),
        DesignConfig("high_coverage", cov_lo=0.50),
        DesignConfig("deterministic", spread="none", deterministic=True),  # R0
        DesignConfig("r_inf", cov_lo=0.5, cov_hi=0.5, spread="full"),  # unrealistic upper bound
        # Three levels: the bin sets the maximum in %; some selected policies are reduced
        # to CHF 50 (min) or to an amount in between (mid, for the linearity check).
        DesignConfig("levels_max", spread="levels"),  # everyone at the maximum: the reference
        DesignConfig("levels_min10", spread="levels", min_share=0.10),
        DesignConfig("levels_min25", spread="levels", min_share=0.25),
        DesignConfig("levels_min50", spread="levels", min_share=0.50),
        DesignConfig("levels_min25_mid10", spread="levels", min_share=0.25, mid_share=0.10),
        DesignConfig("levels_min25_mid25", spread="levels", min_share=0.25, mid_share=0.25),
    ]
}
LEVELS = {"none": 0, "min": 1, "mid": 2, "max": 3}  # assignment["level"]


def assign_increases(portfolio: Portfolio, design: DesignConfig, seed: int | None = 0) -> pd.DataFrame:
    """One row per policy: bin, eligibility, cap, target, propensity (the
    probability of an increase), selected, amount in CHF, and the level
    (``LEVELS``; spread="levels" only, else max for every increase).

    With spread="levels" the target is the policy's maximum, the bin's % of
    its premium within the rules; a policy whose maximum is below CHF 50 is
    not eligible (no letter for small increases)."""
    rng = np.random.default_rng(seed)
    n, rel = len(portfolio), portfolio.rel_leakage
    cap = np.minimum(CAP_SHARE * portfolio.AP, CAP_CHF)
    eligible = cap >= MIN_INCREASE

    # Quantile bins; policies with identical leakage stay in one bin, so a
    # portfolio with many ties (eudirectlapse: 22% at exactly 0) gets fewer bins.
    edges = np.unique(np.quantile(rel[eligible], np.linspace(0, 1, design.n_bins + 1)))
    bins = np.searchsorted(edges[1:-1], rel, side="right")
    n_bins = len(edges) - 1
    bin_rel = np.array([np.median(rel[m]) if (m := eligible & (bins == b)).any() else 0.0 for b in range(n_bins)])
    coverage = step_curve(bin_rel, design.cov_lo, design.cov_hi, design.cov_mid, design.cov_steep)
    target = step_curve(bin_rel, design.amt_lo, design.amt_hi, design.amt_mid, design.amt_steep)
    levels = design.spread == "levels"
    if levels:
        pct = step_curve(bin_rel, design.pct_lo, design.pct_hi, design.amt_mid, design.amt_steep)
        max_amount = np.minimum(np.round(pct[bins] * portfolio.AP), np.floor(cap))
        eligible = eligible & (max_amount >= MIN_INCREASE)

    if design.deterministic:
        selected = np.zeros(n, dtype=bool)
        for b in range(n_bins):
            idx = np.flatnonzero(eligible & (bins == b))
            k = int(round(coverage[b] * len(idx)))
            selected[idx[np.argsort(rel[idx], kind="stable")[:k]]] = True
        propensity = selected.astype(np.float64)
    else:
        propensity = np.where(eligible, coverage[bins], 0.0)
        selected = rng.random(n) < propensity

    base = max_amount if levels else target[bins]
    level = np.full(n, LEVELS["max"])
    if levels:
        u = rng.random(n)
        level = np.where(u < design.min_share, LEVELS["min"],
                         np.where(u < design.min_share + design.mid_share, LEVELS["mid"], LEVELS["max"]))
        amount = np.where(level == LEVELS["min"], MIN_INCREASE,
                          np.where(level == LEVELS["mid"], rng.uniform(MIN_INCREASE, np.maximum(base, MIN_INCREASE)),
                                   base))
    elif design.spread == "none":
        amount = base
    elif design.spread == "band":
        amount = base + rng.uniform(-design.band, design.band, n)
    else:
        amount = rng.uniform(MIN_INCREASE, np.maximum(cap, MIN_INCREASE))
    # Whole CHF, never above the cap (round, then floor at the cap).
    amount = np.minimum(np.round(np.clip(amount, MIN_INCREASE, cap)), np.floor(cap))
    amount = np.where(selected, amount, 0.0)
    level = np.where(selected, level, LEVELS["none"])

    return pd.DataFrame({"bin": bins, "eligible": eligible, "cap": cap, "target": np.where(eligible, base, 0.0),
                         "propensity": propensity, "selected": selected, "amount": amount, "level": level})


# --------------------------------------------------------------------------- simulation


@dataclass
class DesignData:
    portfolio: Portfolio = field(repr=False)
    assignment: pd.DataFrame = field(repr=False)
    y: np.ndarray = field(repr=False)
    alpha: np.ndarray = field(repr=False)
    gamma: np.ndarray = field(repr=False)
    beta: np.ndarray = field(repr=False)
    truth: TruthConfig = field(default_factory=TruthConfig)
    design: DesignConfig = field(default_factory=DesignConfig)

    def __len__(self) -> int:
        return len(self.y)

    @property
    def X(self) -> pd.DataFrame:
        return self.portfolio.X

    @property
    def amount(self) -> np.ndarray:
        return self.assignment["amount"].to_numpy()

    def dP(self, response: str = "pct", amount=None) -> np.ndarray:
        """The increase as a model input: share of the policy's premium ("pct")
        or CHF in units of AP_REF ("chf"). The modeler chooses; the truth may
        use the other one."""
        amount = self.amount if amount is None else np.broadcast_to(np.asarray(amount, np.float64), self.y.shape)
        if response == "pct":
            return amount / self.portfolio.AP
        if response == "chf":
            return amount / AP_REF
        raise ValueError(f"response {response!r} is not one of {RESPONSES}")

    def true_proba(self, amount) -> np.ndarray:
        """True churn probability of each policy at the given increase in CHF
        (scalar or per policy); 0 means no letter."""
        amount = np.broadcast_to(np.asarray(amount, np.float64), self.y.shape)
        dP = self.dP(self.truth.response, amount)
        k = self.truth.dp_power
        shape = dP if k == 1.0 else DP_REF * (dP / DP_REF) ** k
        return expit(self.alpha + self.gamma * (amount > 0) + self.beta * shape)

    def true_gain(self, amount) -> np.ndarray:
        """True expected change in leakage from the increase, against no letter:
        (1 - p_inc) * I - (p_inc - p_0) * L, per policy, in CHF."""
        amount = np.broadcast_to(np.asarray(amount, np.float64), self.y.shape)
        p0, p1 = self.true_proba(0.0), self.true_proba(amount)
        return np.where(amount > 0, (1 - p1) * amount - (p1 - p0) * self.portfolio.leakage, 0.0)


def simulate_design(portfolio: str | Portfolio = "synthetic", design: str | DesignConfig = "randomized",
                    truth: TruthConfig | None = None, *, n: int | None = 20_000, seed: int | None = 0,
                    **truth_overrides) -> DesignData:
    """Draw one renewal under a test design.

    portfolio: "synthetic", "eudirectlapse" or a prebuilt Portfolio. Passing
    the same Portfolio to several designs compares them on identical policies.
    n: number of policies (eudirectlapse: None keeps the original 23,060).
    truth_overrides: any TruthConfig setting, e.g. response="chf".

    Portfolio, assignment and outcomes use separate random streams, so
    changing the design leaves the portfolio unchanged.
    """
    truth = replace(truth or TruthConfig(), **truth_overrides)
    unknown = set(truth_overrides) - {f.name for f in fields(TruthConfig)}
    if unknown:
        raise TypeError(f"unknown truth settings: {sorted(unknown)}")
    design = DESIGNS[design] if isinstance(design, str) else design
    seeds = [None] * 3 if seed is None else [[seed, i] for i in range(3)]

    if isinstance(portfolio, Portfolio):
        pf = portfolio
    elif portfolio == "synthetic":
        pf = synthetic_portfolio(20_000 if n is None else n, seeds[0])
    elif portfolio == "eudirectlapse":
        pf = eudirect_portfolio(n, seeds[0])
    else:
        raise ValueError(f"unknown portfolio {portfolio!r}")

    assignment = assign_increases(pf, design, seeds[1])
    alpha, gamma, beta = true_alpha(pf.drivers, truth), true_gamma(pf.drivers, truth), true_beta(pf.drivers, truth)
    data = DesignData(portfolio=pf, assignment=assignment, y=np.zeros(len(pf), dtype=np.int64),
                      alpha=alpha, gamma=gamma, beta=beta, truth=truth, design=design)
    data.y = np.random.default_rng(seeds[2]).binomial(1, data.true_proba(data.amount))
    return data
