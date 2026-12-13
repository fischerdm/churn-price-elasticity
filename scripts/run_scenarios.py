"""Run churn models across simulation scenarios and save the results.

    uv run python scripts/run_scenarios.py                    # all scenarios and models, 2 reps
    uv run python scripts/run_scenarios.py --scenarios baseline tariff_steps --reps 3
    uv run python scripts/run_scenarios.py --models alpha_beta_net --no-dml

Each model is fitted in its own worker process (PyTorch and LightGBM must not
share a process, see churn.isolation).

Writes results/scenario_sweep.csv (one row per run) and
results/scenario_sweep.md (means per scenario).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from churn.evaluate import run_sweep, summarize_sweep
from churn.isolation import LazyFactory
from churn.simulate import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]

# Lazy: workers re-import this script, so it must not import PyTorch or LightGBM itself.
MODELS = {
    "alpha_beta_net": LazyFactory("churn.models.alpha_beta_net:AlphaBetaModel"),
    "glm_softplus": LazyFactory("churn.models.glm_softplus:SoftplusGLM"),
    "gbm_softplus": LazyFactory("churn.models.gbm_softplus:SoftplusGBM"),
    "glm": LazyFactory("churn.models.glm:ChurnGLM"),
    "gbm_monotone": LazyFactory("churn.models.gbm_monotone:MonotoneGBM"),
}
# Debiased variants of the softplus learners (residualized dP, see churn.models.debiased).
for _name in ["alpha_beta_net", "glm_softplus", "gbm_softplus"]:
    MODELS[f"{_name}_debiased"] = LazyFactory("churn.models.debiased:Debiased", {"base": MODELS[_name]})
# A/B test variants (need --test-share > 0, see churn.models.ab_calibrated).
for _name in ["alpha_beta_net", "glm_softplus", "gbm_softplus"]:
    MODELS[f"{_name}_ab"] = LazyFactory("churn.models.ab_calibrated:ABCalibrated", {"base": MODELS[_name]})
    MODELS[f"{_name}_abshrink"] = LazyFactory("churn.models.ab_calibrated:ABCalibrated",
                                             {"base": MODELS[_name], "prior_sd": 0.3})
    MODELS[f"{_name}_testonly"] = LazyFactory("churn.models.ab_calibrated:TestOnly", {"base": MODELS[_name]})
# Not run by default: residualizing dP did not help (results/debiasing/README.md).
DEFAULT_MODELS = ["alpha_beta_net", "glm_softplus", "gbm_softplus", "glm", "gbm_monotone"]


def to_markdown(df: pd.DataFrame) -> str:
    df = df.reset_index()
    fmt = lambda v: "" if isinstance(v, float) and np.isnan(v) else (f"{v:.3f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS), choices=list(SCENARIOS))
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS, choices=list(MODELS))
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--test-share", type=float, default=0.0,
                    help="share of policies in a randomized A/B price test (arms -5%%, 0, +5%%)")
    ap.add_argument("--no-dml", dest="dml", action="store_false", help="skip the DML plausibility check")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    scenarios = [replace(SCENARIOS[s], test_share=args.test_share) for s in args.scenarios]
    results = run_sweep({m: MODELS[m] for m in args.models}, scenarios, n_reps=args.reps, dml=args.dml)
    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "scenario_sweep.csv", index=False)
    summary = summarize_sweep(results)
    md = to_markdown(summary)
    (args.out / "scenario_sweep.md").write_text(
        f"# Scenario sweep\n\nModels: {', '.join(args.models)}. Means over {args.reps} repetitions per scenario. "
        f"A/B test share: {args.test_share:.1%}. "
        "See `churn.evaluate` for the metric definitions.\n\n" + md + "\n"
    )
    print("\n" + md)


if __name__ == "__main__":
    main()
