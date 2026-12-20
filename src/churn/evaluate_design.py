"""Evaluating churn models fitted on data from a test design (study:
results/test_design/README.md).

Models are fitted on one renewal under a design (``simulate_design``) and
judged on an independent test portfolio with the same truth. Price
optimization is out of scope, so a model is judged on what any optimizer
needs from it:

- recovery: gamma and beta against the truth, per segment (beta only when
  the model's dP matches the truth's response, % or CHF)
- calibration: predicted against true churn increase p(I) - p(0) at each
  policy's reference amount, per segment. Errors in the split between gamma
  and beta largely cancel here, inside the observed range of amounts
- ranking: within leakage bins, select a quota of policies by predicted gain
  (counterfactual: no letter) at the reference amount. Regret is the true gain
  lost against selecting by the true gain, relative to the same model with
  its own alpha but gamma and beta replaced by their averages (0 = perfect,
  1 = the model's individual elasticities add nothing, > 1 = they hurt).
  The benchmark differs per model, so regret cannot rank models against each
  other: compare models with ``gain_lost`` (CHF per eligible policy).
  Random selection would be too easy a benchmark (the gain depends mostly on
  the known amount and leakage), and so would a model without individual base
  churn (base churn is learned from the policies without a letter under any
  design). ``elasticity_value`` is the gain (CHF per eligible policy) lost by
  the truth itself with averaged gamma and beta: what individual elasticities
  are worth at most. Also reported: the share of correctly selected policies
  when selecting the lowest predicted churn increase, as an optimizer that
  picks 'the most inelastic' does (random = the quota)
- design check: per bin, the model's predicted churn increase for the
  selected policies against the difference actually observed between
  selected and non-selected ones. It needs no truth, so it also works on
  real data; it is only valid where selection within a bin is random. For a
  model calibrated with the same comparison (``EffectCalibrated``) the ratio
  is 1 by construction and checks nothing
- three-level designs only (spread="levels"): ``level_check``, observed
  minus predicted churn per level (CHF 50, in between, maximum) in standard
  errors, a check of the straight line in dP; and ``reduction_cost``, the
  cost of the reductions against everyone at the maximum, true and estimated
  with the fitted model

Reference amounts and bins come from the default randomized design applied to
the test portfolio, so every design is scored on the same task.

The cost of a design is its true expected gain at t = 0 (CHF per policy)
against today's deterministic rule (``DESIGNS["deterministic"]``) on the same
policies. A design with larger amounts can gain more in this one-year view.
"""

from __future__ import annotations

import time
from typing import Callable, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import log_loss

from .isolation import new_worker
from .simulate_design import (
    DESIGNS, LEVELS, DesignConfig, DesignData, Portfolio, TruthConfig, eudirect_portfolio, simulate_design,
    synthetic_portfolio,
)

REF_DESIGN = DESIGNS["randomized"]
QUOTAS = (0.25, 0.5, 0.75)
SEGMENTS = ("all", "claimants", "uncompetitive", "loss_making", "cap_200")


def segment_masks(data: DesignData) -> dict[str, np.ndarray]:
    d, a = data.portfolio.drivers, data.assignment
    return {
        "all": np.ones(len(data), dtype=bool),
        "claimants": d["claim"].to_numpy() == 1,
        "uncompetitive": d["comp"].to_numpy() > 0.10,  # premium more than ~10% above the market
        "loss_making": data.portfolio.rel_leakage < 0,
        "cap_200": a["cap"].to_numpy() >= 200,  # the CHF 200 limit binds
    }


def _proba(model, data: DesignData, amount, response: str) -> np.ndarray:
    return model.predict_proba(data.X, data.dP(response, amount))


def _ratio(num, den) -> float:
    return float(np.mean(num) / np.mean(den)) if np.mean(den) != 0 else np.nan


def recovery(model, test: DesignData, response: str) -> dict:
    """Mean ratio of fitted to true gamma and beta per segment, and their
    correlations over all policies."""
    _, gamma, beta = model.predict_components(test.X)
    beta_ok = response == test.truth.response  # otherwise beta has other units
    out = {"corr_gamma": float(np.corrcoef(gamma, test.gamma)[0, 1]),
           "corr_beta": float(np.corrcoef(beta, test.beta)[0, 1]) if beta_ok else np.nan}
    for name, m in segment_masks(test).items():
        out[f"gamma_ratio_{name}"] = _ratio(gamma[m], test.gamma[m])
        out[f"beta_ratio_{name}"] = _ratio(beta[m], test.beta[m]) if beta_ok else np.nan
    return out


def _reference(test: DesignData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bins, eligibility and reference amounts (bin target, within the rules)."""
    a = test.assignment
    amount = np.minimum(np.round(a["target"].to_numpy()), np.floor(a["cap"].to_numpy()))
    return a["bin"].to_numpy(), a["eligible"].to_numpy(), np.where(a["eligible"], amount, 0.0)


def calibration(model, test: DesignData, response: str) -> dict:
    """Ratio of mean predicted to mean true churn increase at the reference
    amount, per segment (eligible policies)."""
    _, eligible, amount = _reference(test)
    pred = _proba(model, test, amount, response) - _proba(model, test, 0.0, response)
    true = test.true_proba(amount) - test.true_proba(0.0)
    out = {}
    for name, m in segment_masks(test).items():
        m = m & eligible
        out[f"effect_ratio_{name}"] = _ratio(pred[m], true[m])
    out["effect_mae"] = float(np.mean(np.abs(pred - true)[eligible]))
    return out


def ranking(model, test: DesignData, response: str, quotas: Iterable[float] = QUOTAS) -> dict:
    """Regret of selecting, within each bin, the given share of eligible
    policies by predicted gain at the reference amount."""
    bins, eligible, amount = _reference(test)
    L = test.portfolio.leakage
    letter = amount > 0

    def gain_of(alpha, gamma, beta, dP):
        p0 = expit(alpha)
        p1 = expit(alpha + gamma * letter + beta * dP)
        return (1 - p1) * amount - (p1 - p0) * L, p1 - p0

    alpha, gamma, beta = model.predict_components(test.X)
    dP_m, dP_t = test.dP(response, amount), test.dP(test.truth.response, amount)
    avg = lambda v: np.full_like(v, v[eligible].mean())
    gain_hat, dp_hat = gain_of(alpha, gamma, beta, dP_m)
    gain_pooled, _ = gain_of(alpha, avg(gamma), avg(beta), dP_m)  # the model without individual elasticities
    gain_true_pooled, _ = gain_of(test.alpha, avg(test.gamma), avg(test.beta), dP_t)
    gain = test.true_gain(amount)
    dp_true = test.true_proba(amount) - test.true_proba(0.0)
    n_elig = int(eligible.sum())

    out, rho = {}, []
    for q in quotas:
        lost = room = lost_true_pooled = hits = slots = 0.0
        for b in np.unique(bins[eligible]):
            idx = np.flatnonzero(eligible & (bins == b))
            k = int(round(q * len(idx)))
            if k == 0 or k == len(idx):
                continue
            g = gain[idx]
            top = lambda score: np.argsort(score, kind="stable")[-k:]
            g_opt = np.sort(g)[-k:].sum()
            lost += g_opt - g[top(gain_hat[idx])].sum()
            room += g_opt - g[top(gain_pooled[idx])].sum()
            lost_true_pooled += g_opt - g[top(gain_true_pooled[idx])].sum()
            # the most inelastic: lowest churn increase
            hits += len(np.intersect1d(top(-dp_hat[idx]), top(-dp_true[idx])))
            slots += k
        tag = int(round(100 * q))
        out[f"regret_q{tag}"] = float(lost / room) if room > 0 else np.nan
        out[f"precision_q{tag}"] = float(hits / slots) if slots else np.nan
        out[f"gain_lost_q{tag}"] = float(lost / n_elig)  # CHF per eligible policy
        out[f"elasticity_value_q{tag}"] = float(lost_true_pooled / n_elig)
    for b in np.unique(bins[eligible]):
        idx = np.flatnonzero(eligible & (bins == b))
        if len(idx) > 2:
            rho.append(spearmanr(dp_hat[idx], dp_true[idx])[0])
    out["spearman_within_bins"] = float(np.nanmean(rho))
    return out


def design_check(model, train: DesignData, response: str) -> dict:
    """Per bin: predicted churn increase of the selected policies at their
    actual amounts against the observed churn difference between selected
    and non-selected policies (and against the truth)."""
    a = train.assignment
    sel, bins = a["selected"].to_numpy(), a["bin"].to_numpy()
    prop = a["propensity"].to_numpy()
    elig = (prop > 0) & (prop < 1)  # only where chance decided: a deterministic rule has no valid comparison
    amount = train.amount
    pred = _proba(model, train, amount, response) - _proba(model, train, 0.0, response)
    true = train.true_proba(amount) - train.true_proba(0.0)
    obs, prd, tru, se = [], [], [], []
    for b in np.unique(bins[elig]):
        s, n = elig & (bins == b) & sel, elig & (bins == b) & ~sel
        if s.sum() < 30 or n.sum() < 30:  # no usable comparison group (e.g. a deterministic rule)
            continue
        y1, y0 = train.y[s], train.y[n]
        obs.append(y1.mean() - y0.mean())
        se.append(np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0)))
        prd.append(pred[s].mean())
        tru.append(true[s].mean())
    if len(obs) < 3:
        return {"check_bins": len(obs), "check_corr": np.nan, "check_mae": np.nan, "check_se": np.nan,
                "check_ratio": np.nan, "check_ratio_se": np.nan, "check_pred_vs_true": np.nan}
    obs, prd, tru, se = map(np.asarray, (obs, prd, tru, se))
    return {
        "check_bins": len(obs),
        "check_corr": float(np.corrcoef(prd, obs)[0, 1]),
        "check_mae": float(np.mean(np.abs(prd - obs))),  # compare with check_se: noise of the observed difference
        "check_se": float(np.mean(se)),
        # pooled over bins: predicted / observed average effect, and the noise of that ratio
        "check_ratio": float(prd.mean() / obs.mean()),
        "check_ratio_se": float(prd.mean() * np.sqrt((se**2).sum()) / len(se) / obs.mean() ** 2),
        "check_pred_vs_true": float(np.mean(prd) / np.mean(tru)),
    }


def level_check(model, train: DesignData, response: str) -> dict:
    """Linearity check for three-level designs: among selected policies in
    randomized bins, observed minus predicted churn per level (min, mid, max).

    The model is linear in dP, so if the true response is curved, the
    middle level departs from the line through the ends: concave truths
    give a positive residual in the middle, convex ones a negative one.
    lin_z_mid is that residual in standard errors (|z| > 2: the straight
    line does not hold over the tested range)."""
    a = train.assignment
    level, prop = a["level"].to_numpy(), a["propensity"].to_numpy()
    rand = (prop > 0) & (prop < 1)
    p = _proba(model, train, train.amount, response)
    out = {}
    for name in ("min", "mid", "max"):
        m = rand & (level == LEVELS[name])
        if m.sum() < 30:
            out[f"lin_resid_{name}"] = out[f"lin_z_{name}"] = np.nan
            continue
        resid = float(np.mean(train.y[m] - p[m]))
        se = float(np.sqrt(np.sum(p[m] * (1 - p[m]))) / m.sum())
        out[f"lin_resid_{name}"], out[f"lin_z_{name}"] = resid, resid / se
    return out


def reduction_cost(model, train: DesignData, response: str) -> dict:
    """Cost of the reductions in a three-level design, CHF per policy: the
    expected gain if every selected policy had got its maximum, minus the
    gain at the amounts actually given. True (known parameters) and
    estimated (fitted model, as a pricing team would compute it on real
    data). Both lie inside the tested range, so no extrapolation is needed."""
    a = train.assignment
    sel = a["selected"].to_numpy()
    full = np.where(sel, a["target"].to_numpy(), 0.0)  # target = the policy's maximum
    amount, L = train.amount, train.portfolio.leakage
    p0 = _proba(model, train, 0.0, response)

    def est_gain(amt):
        p1 = _proba(model, train, amt, response)
        return np.where(amt > 0, (1 - p1) * amt - (p1 - p0) * L, 0.0)

    true = float(np.mean(train.true_gain(full) - train.true_gain(amount)))
    est = float(np.mean(est_gain(full) - est_gain(amount)))
    return {"reduction_cost_true": true, "reduction_cost_est": est,
            "reduction_cost_ratio": est / true if true != 0 else np.nan}


def design_cost(portfolio: Portfolio, design: DesignConfig, truth: TruthConfig, seed: int = 0,
                reference: DesignConfig = DESIGNS["deterministic"]) -> dict:
    """True expected gain at t = 0 (CHF per policy) of the design and of the
    reference rule on the same policies; cost = reference - design."""
    g = simulate_design(portfolio, design, truth, seed=seed)
    g0 = simulate_design(portfolio, reference, truth, seed=seed)
    gain, gain_rule = g.true_gain(g.amount).mean(), g0.true_gain(g0.amount).mean()
    return {"gain_per_policy": float(gain), "gain_rule_per_policy": float(gain_rule),
            "cost_per_policy": float(gain_rule - gain), "letter_share": float((g.amount > 0).mean())}


def fit_and_evaluate(factory: Callable[[], object], train: DesignData, test: DesignData, response: str = "pct",
                     compare_response: bool = False) -> dict:
    """Fit one model on the design data and score it. With compare_response,
    also fit it on the other dP (CHF vs %) and report which one has the lower
    log loss on the test portfolio."""
    a = train.assignment

    def fit(model, r):  # models with needs_design also get the design's strata and propensities
        extra = {"strata": a["bin"].to_numpy(), "propensity": a["propensity"].to_numpy()} \
            if getattr(model, "needs_design", False) else {}
        return model.fit(train.X, train.dP(r), train.y, **extra)

    t0 = time.time()
    model = fit(factory(), response)
    out = {"fit_seconds": time.time() - t0}
    if hasattr(model, "c_") and hasattr(model, "n_strata_"):
        out.update(effect_c=model.c_, effect_c_raw=model.c_raw_, effect_c_se=model.c_se_,
                   effect_c_strata=model.n_strata_)
    out.update(recovery(model, test, response))
    out.update(calibration(model, test, response))
    out.update(ranking(model, test, response))
    out.update(design_check(model, train, response))
    if train.design.spread == "levels":
        out.update(level_check(model, train, response))
        out.update(reduction_cost(model, train, response))
    if compare_response:
        other = "chf" if response == "pct" else "pct"
        alt = fit(factory(), other)
        ll = {r: log_loss(test.y, m.predict_proba(test.X, test.dP(r))) for r, m in [(response, model), (other, alt)]}
        out[f"logloss_{response}"], out[f"logloss_{other}"] = ll[response], ll[other]
        out["response_picked"] = min(ll, key=ll.get)
        out["response_correct"] = float(out["response_picked"] == test.truth.response)
    return out


def _portfolio(source: str, n: int | None, seed: int) -> Portfolio:
    if source == "synthetic":
        return synthetic_portfolio(n or 20_000, seed)
    if source == "eudirectlapse":
        return eudirect_portfolio(n, seed)
    raise ValueError(f"unknown portfolio {source!r}")


# Truth levels varied in the sensitivity sweep (TruthConfig fields).
SENSITIVITY = ("gamma_scale", "beta_scale", "spread", "dp_power")


def run_design_sweep(models: Mapping[str, Callable[[], object]], designs: Iterable[str | DesignConfig] = ("randomized",),
                     truths: Iterable[TruthConfig] | None = None, *, portfolio: str = "synthetic",
                     n: int | None = 100_000, n_test: int = 20_000, reps: int = 2, seed: int = 0,
                     response: str = "pct", compare_response: bool = False, isolate: bool = True,
                     verbose: bool = True) -> pd.DataFrame:
    """One row per (truth, rep, design, model).

    Per repetition, one training portfolio is drawn and every design is
    applied to the same policies, so designs differ only in the assignment.
    Scoring uses an independent test portfolio. Each model is fitted in its own
    worker process (PyTorch and LightGBM never share one); factories must be
    picklable (``churn.isolation.LazyFactory``).
    """
    truths = list(truths) if truths is not None else [TruthConfig()]
    designs = [DESIGNS[d] if isinstance(d, str) else d for d in designs]
    workers = {name: new_worker() for name in models} if isolate else {}
    rows = []
    try:
        for truth in truths:
            for rep in range(reps):
                pf = _portfolio(portfolio, n, seed + rep)
                test = simulate_design(_portfolio(portfolio, n_test, 10_000 + seed + rep), REF_DESIGN, truth,
                                       seed=10_000 + seed + rep)
                for design in designs:
                    train = simulate_design(pf, design, truth, seed=seed + rep)
                    shared = {"portfolio": portfolio, "n": len(train), "shape": truth.shape,
                              "response_true": truth.response, **{k: getattr(truth, k) for k in SENSITIVITY},
                              "true_gamma_mean": float(train.gamma.mean()),
                              "true_beta_mean": float(train.beta.mean()), "design": design.name, "rep": rep,
                              "churn_rate": float(train.y.mean()), **design_cost(pf, design, truth, seed + rep)}
                    for name, factory in models.items():
                        args = (factory, train, test, response, compare_response)
                        res = workers[name].submit(fit_and_evaluate, *args).result() if isolate else fit_and_evaluate(*args)
                        rows.append({**shared, "model": name, **res})
                        if verbose:
                            r = rows[-1]
                            levels = "".join(f" {k}={getattr(truth, k):g}" for k in SENSITIVITY
                                             if getattr(truth, k) != 1.0)
                            print(f"{truth.shape:11s} {truth.response}{levels} rep {rep} {design.name:14s} {name:10s} "
                                  f"gamma {r['gamma_ratio_all']:.2f}  effect {r['effect_ratio_all']:.2f}  "
                                  f"regret50 {r['regret_q50']:.2f}  ({r['fit_seconds']:.0f}s)", flush=True)
    finally:
        for w in workers.values():
            w.shutdown()
    return pd.DataFrame(rows)


def summarize_design_sweep(results: pd.DataFrame, cols: Iterable[str] | None = None) -> pd.DataFrame:
    """Mean over repetitions per (shape, response, design, model), and per
    training size and truth level (``SENSITIVITY``) when the results hold several."""
    varying = [k for k in [*SENSITIVITY, "n"] if k in results and results[k].nunique() > 1]
    keys = ["shape", "response_true", *varying, "design", "model"]
    cols = [c for c in (cols or ["cost_per_policy", "gamma_ratio_all", "beta_ratio_all", "effect_ratio_all",
                                 "effect_ratio_loss_making", "effect_ratio_cap_200", "regret_q25", "regret_q50",
                                 "regret_q75", "gain_lost_q50", "elasticity_value_q50", "precision_q25", "precision_q50", "spearman_within_bins",
                                 "effect_c", "effect_c_se", "check_ratio",
                                 "check_ratio_se", "check_pred_vs_true", "response_correct",
                                 "lin_z_min", "lin_z_mid", "lin_z_max", "reduction_cost_true",
                                 "reduction_cost_est"]) if c in results]
    return results.groupby(keys, sort=False)[cols].mean()
