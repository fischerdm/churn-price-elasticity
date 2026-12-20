"""Run the test-design study (results/test_design/README.md) and save the results.

    uv run python scripts/run_design_study.py                         # defaults below
    uv run python scripts/run_design_study.py --designs randomized deterministic r_inf --reps 3
    uv run python scripts/run_design_study.py --portfolio eudirectlapse --n 100000 --models glm gbm
    uv run python scripts/run_design_study.py --shapes smooth interacting --responses pct chf --compare-response
    uv run python scripts/run_design_study.py --designs randomized --sizes 20000 100000 500000   # portfolio size
    uv run python scripts/run_design_study.py --designs randomized --gamma-scales 0.5 2 --spreads 0 2   # sensitivity
    uv run python scripts/run_design_study.py --designs levels_max levels_min25_mid25 --dp-powers 0.5 2   # three levels

The sensitivity options vary one truth level at a time around the default
(1.0): each value given yields one truth, plus the default itself.

Each model is fitted in its own worker process (PyTorch and LightGBM must not
share a process, see churn.isolation).

Writes <out>/design_sweep.csv (one row per run) and <out>/design_sweep.md
(means over repetitions).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from churn.evaluate_design import run_design_sweep, summarize_design_sweep
from churn.isolation import LazyFactory
from churn.simulate_design import DESIGNS, RESPONSES, SHAPES, TruthConfig

ROOT = Path(__file__).resolve().parents[1]

# Lazy: workers re-import this script, so it must not import PyTorch or LightGBM itself.
MODELS = {
    "glm": LazyFactory("churn.models.glm_softplus:SoftplusGLM", {"jump": True}),
    "gbm": LazyFactory("churn.models.gbm_softplus:SoftplusGBM", {"jump": True}),
    "net": LazyFactory("churn.models.alpha_beta_net:AlphaBetaModel", {"jump": True}),
}
# Effect calibrated with the randomized comparisons (churn.models.effect_calibrated).
for _name in ["glm", "gbm", "net"]:
    MODELS[f"{_name}_cal"] = LazyFactory("churn.models.effect_calibrated:EffectCalibrated", {"base": MODELS[_name]})


def to_markdown(df: pd.DataFrame) -> str:
    df = df.reset_index()
    fmt = lambda v: "" if isinstance(v, float) and np.isnan(v) else (f"{v:.3f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--portfolio", default="synthetic", choices=["synthetic", "eudirectlapse"])
    ap.add_argument("--n", type=int, default=100_000, help="policies per training portfolio")
    ap.add_argument("--sizes", nargs="*", type=int, help="several training sizes (overrides --n)")
    ap.add_argument("--n-test", type=int, default=20_000)
    ap.add_argument("--designs", nargs="*", default=list(DESIGNS), choices=list(DESIGNS))
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--shapes", nargs="*", default=["smooth"], choices=list(SHAPES))
    ap.add_argument("--responses", nargs="*", default=["pct"], choices=list(RESPONSES),
                    help="whether true customers react to the %% or to the CHF amount")
    ap.add_argument("--model-response", default="pct", choices=list(RESPONSES), help="dP used by the models")
    ap.add_argument("--compare-response", action="store_true", help="also fit on the other dP and compare")
    ap.add_argument("--hidden", type=float, default=0.0, help="effect of a churn driver missing from X")
    ap.add_argument("--gamma-scales", nargs="*", type=float, default=[], help="jump size relative to the default")
    ap.add_argument("--beta-scales", nargs="*", type=float, default=[], help="slope relative to the default")
    ap.add_argument("--spreads", nargs="*", type=float, default=[],
                    help="spread of elasticities between policies (0: constant, 1: default)")
    ap.add_argument("--dp-powers", nargs="*", type=float, default=[],
                    help="curvature of the true response in dP (1: linear, < 1 concave, > 1 convex)")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "test_design")
    args = ap.parse_args()

    levels = [{}] + [{k: v} for k, vals in [("gamma_scale", args.gamma_scales), ("beta_scale", args.beta_scales),
                                             ("spread", args.spreads), ("dp_power", args.dp_powers)]
                       for v in vals if v != 1.0]
    truths = [TruthConfig(shape=s, response=r, hidden=args.hidden, **lv)
              for s in args.shapes for r in args.responses for lv in levels]
    sizes = args.sizes or [args.n]
    results = pd.concat([
        run_design_sweep({m: MODELS[m] for m in args.models}, args.designs, truths, portfolio=args.portfolio,
                         n=n, n_test=args.n_test, reps=args.reps, response=args.model_response,
                         compare_response=args.compare_response)
        for n in sizes], ignore_index=True)
    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "design_sweep.csv", index=False)
    md = to_markdown(summarize_design_sweep(results))
    (args.out / "design_sweep.md").write_text(
        f"# Test-design sweep\n\nPortfolio: {args.portfolio}, "
        f"{', '.join(f'{n:,}' for n in sizes)} policies per training portfolio. "
        f"Models: {', '.join(args.models)} (with the jump term, dP = {args.model_response}). "
        f"Means over {args.reps} repetitions. See `churn.evaluate_design` for the metric definitions.\n\n"
        + md + "\n"
    )
    print("\n" + md)


if __name__ == "__main__":
    main()
