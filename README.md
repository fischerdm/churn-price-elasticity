# churn-price-elasticity

Monotone churn-probability curves vs. price change for insurance renewals.
See [APPROACH.md](APPROACH.md) for the method.

## Setup

```bash
uv sync           # creates .venv (Python 3.11) with all dependencies
uv run pytest     # simulation + parameter-recovery tests
```

## Data

The real-data example uses `eudirectlapse` from the R package CASdatasets. Export it once
(`data/raw/` is gitignored):

```r
data(eudirectlapse, package = "CASdatasets")
save(eudirectlapse, file = "data/raw/eudirectlapse.rda")
```

The EDA is in [notebooks/01_eudirectlapse_eda.ipynb](notebooks/01_eudirectlapse_eda.ipynb).

## Scenarios

The method is validated on simulated portfolios with known churn behaviour
(`churn.simulate`). Named presets in `SCENARIOS` vary the price design, the confounding
(observed and unobserved), the heterogeneity of β, portfolio size, base churn rate and the
true shape of the response. Any setting can be overridden:

```python
from churn.simulate import simulate
data = simulate("tariff_steps", n=10_000, unobserved=0.5)
```

Run the α/β network across all scenarios (results go to `results/`):

```bash
uv run python scripts/run_scenarios.py --reps 2
```

Before trusting an estimated β on real data, check how much price variation is left
after accounting for the features:

```python
from churn.diagnostics import identification_check
print(identification_check(X, dP))
```

## Platform note

On Intel Macs, PyTorch is pinned to 2.2.2 (its last macOS x86_64 release), which
requires `numpy<2`. Other platforms get current versions. That PyTorch build ships
Intel's OpenMP runtime, which clashes with LightGBM's: do not load LightGBM in a
process that uses PyTorch there (it hangs or segfaults).
