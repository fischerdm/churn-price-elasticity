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

## Platform note

On Intel Macs, PyTorch is pinned to 2.2.2 (its last macOS x86_64 release), which
requires `numpy<2`. Other platforms get current versions.
