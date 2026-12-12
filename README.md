# churn-price-elasticity

Monotone lapse-probability curves vs. price change for insurance renewals.
See [APPROACH.md](APPROACH.md) for the method.

## Setup

```bash
uv sync           # creates .venv (Python 3.11) with all dependencies
uv run pytest     # simulation + parameter-recovery tests
```

On Intel Macs, PyTorch is pinned to 2.2.2 (its last macOS x86_64 release), which
requires `numpy<2`. Other platforms get current versions.
