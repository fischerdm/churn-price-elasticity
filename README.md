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

## Models

| Model | Monotone in ΔP | Per-policy β |
|---|---|---|
| `SoftplusGBM`: α/β structure, α and β from LightGBM (default for real data) | by construction | yes, always > 0 |
| `SoftplusGLM`: α/β structure, α and β linear in X | by construction | yes, always > 0 |
| `AlphaBetaModel`: α/β structure, α and β from a neural network | by construction | yes, always > 0 |
| `ChurnGLM`: logistic GLM with ΔP × feature interactions | no | yes, can be < 0 |
| `MonotoneGBM`: LightGBM with a monotone constraint on ΔP | by constraint | no |

The first three share one structure, logit p = α(X) + softplus(f(X))·ΔP; only the learner
for α and β differs. The structure is the method; which learner fits best depends on the
data (see [APPROACH.md](APPROACH.md), 'Learners'). All models share `fit(X, dP, y)` and
`predict_proba(X, dP)`; those with a per-policy β also have `predict_alpha_beta(X)`.
With the jump below, the three α/β learners also have a per-policy γ.

Run all models across all scenarios (results go to `results/`):

```bash
uv run python scripts/run_scenarios.py --reps 2
```

## A jump for receiving an increase

With multi-year contracts and tacit renewal, a customer whose premium stays the same
rarely acts: the contract runs on or renews without any action. An increase notice
changes this. It draws attention to the price, typically gives a right to cancel, and
invites a comparison with other offers. So receiving a notice at all can matter more
than its size, and churn jumps at the smallest increase. The three α/β learners
model this with `jump=True`:

$$
\text{logit}\ p = \alpha(X) + \gamma(X)\cdot\mathbb{1}[\Delta P > 0] + \beta(X)\cdot\Delta P,
\qquad \gamma \ge 0,\ \beta > 0
$$

The curves stay non-decreasing in ΔP for every policy, and `predict_components(X)`
returns α, γ and β. Telling γ from β needs variation in the amounts: when the amounts
are small and the slope is flat, the total effect inside the tested range is estimated
well, but the split between γ and β, and any extrapolation beyond the tested amounts,
is not. How to design an increase campaign that learns these parameters, and what it
costs: [results/test_design/README.md](results/test_design/README.md).

## A/B price tests

`simulate(..., test_share=0.075)` puts a share of policies into a randomized price test
(arms −5%, 0, +5% on top of the tariff). `ABCalibrated(learner)` fits any α/β learner on
all data, then estimates one scale factor for β from the test arms only, which corrects
bias that observational data cannot, including confounders missing from X. Its
`c_se_` tells whether the test was large enough to be informative. Results and test-size
findings: [results/ab_test/README.md](results/ab_test/README.md). The sweep reports
`regret`, the share of the achievable profit gain lost when prices are optimized with the
model instead of the truth.

## Plausibility check

`dml_check` estimates the average price effect with double ML, an independent method,
and compares it with a fitted model. It is a check, not a model: if the model's average
slope falls outside the DML interval, something may be wrong, for example a confounder
missing from X. Agreement does not prove correctness: if a confounder is missing from X,
the check is biased the same way.

```python
from churn.dml_check import dml_check
print(dml_check(X, dP, y, model=fitted_model))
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
Intel's OpenMP runtime, which clashes with LightGBM's (and XGBoost's): do not load
LightGBM in a process that uses PyTorch there (it hangs or segfaults). The code handles
this on every platform: LightGBM models import lightgbm only inside `fit`/`predict`, the
sweep fits each model in its own worker process (scripts name models with
`churn.isolation.LazyFactory`, because workers re-import the main script), and tests that fit a LightGBM model run
it through `churn.isolation.run_isolated`. Test modules that use `run_isolated` must not
import PyTorch at module level.
