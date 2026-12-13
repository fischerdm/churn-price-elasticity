"""Evaluating churn models against the known truth of simulated portfolios.

A model needs ``fit(X, dP, y)`` and ``predict_proba(X, dP)``. If it also has
``predict_alpha_beta(X)`` (the alpha/beta models and the GLMs), parameter
recovery is reported too.

Metrics that do not assume the model's functional form is right:
  - curve_mae:  mean |p_hat - p_true| over each policy's whole churn curve,
                on a dP grid inside the observed range (no extrapolation)
  - ame:        average churn increase for a +10 pp price change at each
                policy's actual dP, the number a pricing team acts on;
                ame_rel_err compares estimated and true
  - nonmonotone_share: share of policies whose predicted curve decreases
                somewhere on the grid (0 for monotone-by-construction models)
  - regret:     the tariff decision. Each policy's price change is chosen to
                maximize expected value (1 - p(dP)) * (margin + value + dP)
                on a grid of allowed changes, once with the model's curve and
                once with the true one; both are scored with the true curve.
                regret = share of the achievable gain over 'no change' that is
                lost by using the model (0 = perfect, 1 = no better than no
                change, > 1 = worse). A deliberately simple stand-in for a
                pricing team's optimizer.
"""

from __future__ import annotations

import time
from typing import Callable, Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from .diagnostics import identification_check
from .isolation import new_worker
from .dml_check import dml_check, model_average_slope
from .simulate import SCENARIOS, ScenarioConfig, SimulatedData, simulate


def predicted_curves(model, X, dP_grid) -> np.ndarray:
    """Churn probability for each policy (rows) over a dP grid (columns)."""
    n = len(X)
    return np.column_stack([model.predict_proba(X, np.full(n, g)) for g in np.asarray(dP_grid)])


DECISION_GRID = np.linspace(-0.15, 0.25, 41)  # allowed price changes for the tariff decision
MARGIN, RETENTION_VALUE = 0.05, 1.5  # this year's margin and the future value of a retained customer, in premiums


def decision_regret(model, test: SimulatedData, grid=DECISION_GRID, margin: float = MARGIN,
                    value: float = RETENTION_VALUE) -> dict:
    """Profit lost by optimizing prices with the model's curves instead of the true ones."""
    grid = np.asarray(grid)
    gain = margin + value + grid[None, :]
    true_val = (1.0 - test.true_curves(grid)) * gain
    model_val = (1.0 - predicted_curves(model, test.X, grid)) * gain
    rows = np.arange(len(test))
    best_true, best_model = true_val.argmax(axis=1), model_val.argmax(axis=1)
    v_opt = true_val[rows, best_true].sum()
    v_model = true_val[rows, best_model].sum()
    v_none = true_val[:, np.argmin(np.abs(grid))].sum()
    return {
        "regret": float((v_opt - v_model) / (v_opt - v_none)) if v_opt > v_none else np.nan,
        "price_gap": float(np.mean(np.abs(grid[best_model] - grid[best_true]))),  # mean |chosen - optimal| dP
        "opt_at_bound": float(np.mean((best_true == 0) | (best_true == len(grid) - 1))),
    }


def evaluate_on_truth(model, test: SimulatedData, *, delta: float = 0.10, n_grid: int = 25,
                      support: tuple[float, float] | None = None) -> dict:
    """Score a fitted model on a simulated test portfolio.

    support: dP range for the curve comparison; defaults to the 1st-99th
    percentile of the test dP.
    """
    p_hat = model.predict_proba(test.X, test.dP)
    lo, hi = support if support is not None else np.quantile(test.dP, [0.01, 0.99])
    grid = np.linspace(lo, hi, n_grid)

    ame_true = float(np.mean(test.true_proba(test.dP + delta) - test.true_proba(test.dP)))
    ame_hat = float(np.mean(model.predict_proba(test.X, test.dP + delta) - p_hat))
    curves = predicted_curves(model, test.X, grid)
    out = {
        "log_loss": log_loss(test.y, p_hat),
        "auc": roc_auc_score(test.y, p_hat),
        "curve_mae": float(np.mean(np.abs(curves - test.true_curves(grid)))),
        "nonmonotone_share": float(np.mean((np.diff(curves, axis=1) < -1e-9).any(axis=1))),
        "ame_true": ame_true,
        "ame_hat": ame_hat,
        "ame_rel_err": (ame_hat - ame_true) / ame_true,
        **decision_regret(model, test),
    }
    if hasattr(model, "c_"):
        out.update(ab_c=float(model.c_), ab_c_raw=float(model.c_raw_), ab_c_se=float(model.c_se_))

    if hasattr(model, "predict_alpha_beta"):
        alpha_hat, beta_hat = model.predict_alpha_beta(test.X)
        out["corr_alpha"] = float(np.corrcoef(alpha_hat, test.alpha)[0, 1])
        out["share_beta_negative"] = float(np.mean(beta_hat < 0))
        # With constant true beta the correlation is undefined: report NaN.
        out["corr_beta"] = float(np.corrcoef(beta_hat, test.beta)[0, 1]) if test.beta.std() > 0 else np.nan
        if test.config.response == "linear":  # beta is the true slope only for a linear response
            out["beta_rel_rmse"] = float(np.sqrt(np.mean((beta_hat - test.beta) ** 2)) / test.beta.mean())
            out["beta_mean_ratio"] = float(beta_hat.mean() / test.beta.mean())
    return out


def true_average_slope(data: SimulatedData, delta: float = 0.01) -> float:
    """True average change in churn probability per unit dP, at each policy's dP."""
    return float(np.mean(data.true_proba(data.dP + delta) - data.true_proba(data.dP)) / delta)


def fit_and_score(factory: Callable[[], object], train: SimulatedData, test: SimulatedData) -> dict:
    """Fit one model and score it; also returns its average slope on the training data."""
    t0 = time.time()
    model = factory()
    extra = {"test_offset": train.test_offset, "in_test": train.in_test} if getattr(model, "needs_test", False) else {}
    model = model.fit(train.X, train.dP, train.y, **extra)
    out = {"fit_seconds": time.time() - t0, **evaluate_on_truth(model, test)}
    out["model_slope"] = model_average_slope(model, train.X, train.dP)
    return out


def run_sweep(models: Callable[[], object] | Mapping[str, Callable[[], object]],
              scenarios: Iterable[str | ScenarioConfig] | None = None, *,
              n_reps: int = 2, n_test: int = 10_000, seed: int = 0, model_name: str = "model",
              identification: bool = True, dml: bool = False, isolate: bool = True,
              verbose: bool = True) -> pd.DataFrame:
    """Fit fresh models per scenario and repetition; return one row per (run, model).

    models: a factory, or a dict {name: factory} to compare several models on
    the same data. Each repetition draws a new training portfolio (seed + rep)
    and scores on an independent test portfolio from the same scenario.

    dml: also run the DML plausibility check once per training portfolio and
    record whether each model's average slope falls inside its 95% interval.

    isolate: fit each model in its own worker process (one per model name), so
    PyTorch and LightGBM never share a process (see ``churn.isolation``).
    Factories must then be picklable: classes or functools.partial, not lambdas.
    """
    factories = dict(models) if isinstance(models, Mapping) else {model_name: models}
    scenarios = list(SCENARIOS) if scenarios is None else list(scenarios)
    workers = {name: new_worker() for name in factories} if isolate else {}
    rows = []
    try:
        for sc in scenarios:
            cfg = SCENARIOS[sc] if isinstance(sc, str) else sc
            test = simulate(cfg, n=n_test, seed=10_000 + seed, test_share=0.0)  # score without test arms
            for rep in range(n_reps):
                train = simulate(cfg, seed=seed + rep)
                shared = {"scenario": cfg.name, "rep": rep, "n_train": len(train),
                          "churn_rate": float(train.y.mean())}
                if identification:
                    ident = identification_check(train.X, train.dP)
                    shared.update(ident_r2=ident.r2, ident_resid_sd=ident.residual_sd, ident_verdict=ident.verdict)
                if dml:
                    check = dml_check(train.X, train.dP, train.y)
                    slope_true_train = true_average_slope(train)
                    shared.update(dml_slope=check.slope, dml_se=check.se,
                                  dml_rel_err=(check.slope - slope_true_train) / slope_true_train)
                for name, factory in factories.items():
                    if isolate:
                        res = workers[name].submit(fit_and_score, factory, train, test).result()
                    else:
                        res = fit_and_score(factory, train, test)
                    model_slope = res.pop("model_slope")
                    row = {**shared, "model": name, **res}
                    if dml:
                        lo, hi = check.ci95
                        row["dml_agrees"] = float(lo <= model_slope <= hi)
                    rows.append(row)
                    if verbose:
                        print(f"{cfg.name:24s} rep {rep} {name:16s} curve_mae {row['curve_mae']:.4f}  "
                              f"ame_rel_err {row['ame_rel_err']:+.2f}  nonmono {row['nonmonotone_share']:.2f}  "
                              f"({row['fit_seconds']:.0f}s)", flush=True)
    finally:
        for w in workers.values():
            w.shutdown()
    return pd.DataFrame(rows)


def summarize_sweep(results: pd.DataFrame) -> pd.DataFrame:
    """Mean over repetitions per scenario and model, in scenario order."""
    cols = [c for c in ["churn_rate", "ident_r2", "curve_mae", "nonmonotone_share", "ame_true", "ame_rel_err",
                        "dml_rel_err", "dml_agrees", "regret", "price_gap", "ab_c", "ab_c_se", "corr_alpha", "corr_beta", "share_beta_negative",
                        "beta_rel_rmse", "beta_mean_ratio", "log_loss", "auc"] if c in results]
    order = {name: i for i, name in enumerate(results["scenario"].unique())}
    out = results.groupby(["scenario", "model"], sort=False)[cols].mean()
    return out.sort_index(key=lambda idx: idx.map(order) if idx.name == "scenario" else idx)
