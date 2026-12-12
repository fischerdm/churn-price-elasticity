"""Run the alpha/beta network across simulation scenarios and save the results.

    uv run python scripts/run_scenarios.py                    # all scenarios, 2 reps
    uv run python scripts/run_scenarios.py --scenarios baseline tariff_steps --reps 3

Writes results/scenario_sweep.csv (one row per run) and
results/scenario_sweep.md (means per scenario).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from churn.evaluate import run_sweep, summarize_sweep
from churn.models.alpha_beta_net import AlphaBetaModel
from churn.simulate import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]


def to_markdown(df: pd.DataFrame) -> str:
    df = df.reset_index()
    fmt = lambda v: "" if isinstance(v, float) and np.isnan(v) else (f"{v:.3f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS), choices=list(SCENARIOS))
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    results = run_sweep(lambda: AlphaBetaModel(), args.scenarios, n_reps=args.reps, model_name="alpha_beta_net")
    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "scenario_sweep.csv", index=False)
    summary = summarize_sweep(results)
    md = to_markdown(summary)
    (args.out / "scenario_sweep.md").write_text(
        f"# Scenario sweep: alpha/beta network\n\nMeans over {args.reps} repetitions per scenario. "
        "See `churn.evaluate` for the metric definitions.\n\n" + md + "\n"
    )
    print("\n" + md)


if __name__ == "__main__":
    main()
