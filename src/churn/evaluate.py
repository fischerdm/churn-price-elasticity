"""Evaluating churn models against the known truth of simulated portfolios.

A model needs ``fit(X, dP, y)`` and ``predict_proba(X, dP)``. If it also has
``predict_alpha_beta(X)`` (the alpha/beta network), parameter recovery is
reported too.

Metrics that do not assume the model's functional form is right:
  - curve_mae:  mean |p_hat - p_true| over each policy's whole churn curve,
                on a dP grid inside the observed range (no extrapolation)
  - ame:        average churn increase for a +10 pp price change at each
                policy's actual dP, the number a pricing team acts on;
                ame_rel_err compares estimated and true
"""

from __future__ import annotations

import time
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from .diagnostics import identification_check
from .simulate import SCENARIOS, ScenarioConfig, SimulatedData, simulate


def predicted_curves(model, X, dP_grid) -> np.ndarray:
    """Churn probability for each policy (rows) over a dP grid (columns)."""
    n = len(X)
    return np.column_stack([model.predict_proba(X, np.full(n, g)) for g in np.asarray(dP_grid)])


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
    out = {
        "log_loss": log_loss(test.y, p_hat),
        "auc": roc_auc_score(test.y, p_hat),
        "curve_mae": float(np.mean(np.abs(predicted_curves(model, test.X, grid) - test.true_curves(grid)))),
        "ame_true": ame_true,
        "ame_hat": ame_hat,
        "ame_rel_err": (ame_hat - ame_true) / ame_true,
    }

    if hasattr(model, "predict_alpha_beta"):
        alpha_hat, beta_hat = model.predict_alpha_beta(test.X)
        out["corr_alpha"] = float(np.corrcoef(alpha_hat, test.alpha)[0, 1])
        # With constant true beta the correlation is undefined: report NaN.
        out["corr_beta"] = float(np.corrcoef(beta_hat, test.beta)[0, 1]) if test.beta.std() > 0 else np.nan
        if test.config.response == "linear":  # beta is the true slope only for a linear response
            out["beta_rel_rmse"] = float(np.sqrt(np.mean((beta_hat - test.beta) ** 2)) / test.beta.mean())
            out["beta_mean_ratio"] = float(beta_hat.mean() / test.beta.mean())
    return out


def run_sweep(model_factory: Callable[[], object], scenarios: Iterable[str | ScenarioConfig] | None = None, *,
              n_reps: int = 2, n_test: int = 10_000, seed: int = 0, model_name: str = "model",
              identification: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Fit a fresh model per scenario and repetition; return one row per run.

    Each repetition draws a new training portfolio (seed + rep) and scores on
    an independent test portfolio from the same scenario.
    """
    scenarios = list(SCENARIOS) if scenarios is None else list(scenarios)
    rows = []
    for sc in scenarios:
        cfg = SCENARIOS[sc] if isinstance(sc, str) else sc
        test = simulate(cfg, n=n_test, seed=10_000 + seed)
        for rep in range(n_reps):
            train = simulate(cfg, seed=seed + rep)
            t0 = time.time()
            model = model_factory().fit(train.X, train.dP, train.y)
            row = {"scenario": cfg.name, "model": model_name, "rep": rep, "n_train": len(train),
                   "churn_rate": float(train.y.mean()), "fit_seconds": time.time() - t0}
            if identification:
                rep_ = identification_check(train.X, train.dP)
                row.update(ident_r2=rep_.r2, ident_resid_sd=rep_.residual_sd, ident_verdict=rep_.verdict)
            row.update(evaluate_on_truth(model, test))
            rows.append(row)
            if verbose:
                print(f"{cfg.name:24s} rep {rep}: curve_mae {row['curve_mae']:.4f}  "
                      f"ame_rel_err {row['ame_rel_err']:+.2f}  corr_beta {row.get('corr_beta', np.nan):.2f}  "
                      f"({row['fit_seconds']:.0f}s)", flush=True)
    return pd.DataFrame(rows)


def summarize_sweep(results: pd.DataFrame) -> pd.DataFrame:
    """Mean over repetitions per scenario and model, in scenario order."""
    cols = [c for c in ["churn_rate", "ident_r2", "curve_mae", "ame_true", "ame_rel_err", "corr_alpha",
                        "corr_beta", "beta_rel_rmse", "beta_mean_ratio", "log_loss", "auc"] if c in results]
    order = {name: i for i, name in enumerate(results["scenario"].unique())}
    out = results.groupby(["scenario", "model"], sort=False)[cols].mean()
    return out.sort_index(key=lambda idx: idx.map(order) if idx.name == "scenario" else idx)
