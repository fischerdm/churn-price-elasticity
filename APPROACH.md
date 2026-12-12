# Churn Probability vs. Price Change: Structured ML Approach

## Goal

Estimate the probability that a customer churns at renewal (does not renew the policy) as a
function of the price change ΔP. The curve must be **monotonically increasing in ΔP** for every
policy.
At the same time, level and price sensitivity should vary flexibly with policy and customer
features X.

## Model

We use a logistic curve whose parameters are learned by an ML model:

$$
p(\text{churn} \mid X, \Delta P) = \sigma\big(\alpha(X) + \beta(X)\cdot \Delta P\big),
\qquad \beta(X) = \operatorname{softplus}\big(z_\beta(X)\big) > 0
$$

- **α(X)** is the baseline churn level (log-odds at ΔP = 0).
- **β(X)** is the policy-specific price sensitivity (elasticity in log-odds).
- **ΔP** is the relative price change: `prem_final / prem_last - 1`.

Because β(X) > 0, we get

$$
\frac{\partial p}{\partial \Delta P} = \sigma'(\eta)\,\beta(X) > 0
$$

So monotonicity is guaranteed **by construction**, for every policy.
Softplus is preferred over `exp`: it grows only linearly, which makes training more stable.

### Architecture

A neural network (PyTorch) with a shared trunk and two heads:

```python
class AlphaBetaNet(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.trunk = nn.Sequential(            # sees ONLY X
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.alpha_head = nn.Linear(hidden, 1)
        self.beta_head  = nn.Linear(hidden, 1)

    def forward(self, x, dP):
        h     = self.trunk(x)                  # x must NOT contain dP
        alpha = self.alpha_head(h).squeeze(-1)
        beta  = F.softplus(self.beta_head(h)).squeeze(-1)
        return alpha + beta * dP               # logit; dP enters only here, linearly
```

- **Loss:** binary cross-entropy on the logit (`BCEWithLogitsLoss`).
- **Regularization:** keep the β head small and use weight decay. β is much more weakly
  identified than α.

## Critical rule: ΔP must not enter the trunk

ΔP may appear in exactly one place: as the multiplier of β. The network that computes α
and β must see only X.

**Why.** If ΔP is also fed into the trunk (input `[X, ΔP]`), both heads become functions
of ΔP:

$$
\eta = \alpha(X, \Delta P) + \beta(X, \Delta P)\cdot \Delta P
$$

$$
\frac{\partial \eta}{\partial \Delta P}
= \frac{\partial \alpha}{\partial \Delta P}
+ \beta
+ \frac{\partial \beta}{\partial \Delta P}\,\Delta P
$$

Consequences:

1. **Monotonicity is lost.** ∂α/∂ΔP and ∂β/∂ΔP can be arbitrarily negative, so the
   network can learn non-monotone, wiggly curves. The softplus on β no longer helps.
2. **Interpretability is lost.** α is no longer 'the level at ΔP = 0' and β is no longer
   'the elasticity of this policy'. They are just intermediate quantities of an arbitrary
   network.
3. **It collapses into a black box.** The model is effectively a generic classifier in
   (X, ΔP), which is exactly what the structure was meant to avoid.

**Hidden leakage.** Make sure ΔP cannot be reconstructed from X. If X contains both
`prem_last` and `prem_final`, the network can recover ΔP internally and silently break the
structure. Include at most one premium level in X (e.g. `prem_last`). The change belongs
exclusively in ΔP.

## Data

**Primary:** `eudirectlapse` from the R package **CASdatasets**. It covers the motor
portfolio of a European direct insurer, with about 23k policies.

| Purpose        | Columns (verify after loading)                                   |
|----------------|------------------------------------------------------------------|
| Target         | `lapse` (the dataset's name for the 0/1 churn indicator)          |
| Price          | `prem_last`, `prem_final` → ΔP                                   |
| Market         | `prem_market` → competitiveness `prem_final / prem_market`       |
| Risk           | `prem_pure` (expected claims cost, used for profit optimization) |
| Features X     | policyholder age, policy age, bonus-malus evolution, vehicle, region, payment frequency, … |

To load it in Python, install CASdatasets in R and read the `.rda` file with `pyreadr`.

**Secondary: synthetic data** with known α(X) and β(X). Real data can never tell us
whether an estimated elasticity is correct. Simulation can show whether the model
recovers the true parameters.

## Main pitfall: confounding

Price changes are not random. They are driven by risk (claims, bonus-malus), and these
drivers also affect churn behavior. As a result, a naive β is biased.

Mitigations:

- Put every driver of the price change into X, so it reaches α.
- Residualize ΔP in a double-ML style: ΔP̃ = ΔP − Ê[ΔP | X], with cross-fitting, and use
  ΔP̃ in the β term. This is not exact under a logit link, but it is clearly more robust.
- Use `prem_market` as an additional source of price variation.

## Baselines

1. **Logistic GLM** with ΔP and selected ΔP × X interactions (classic actuarial approach).
2. **LightGBM with `monotone_constraints` on ΔP.** It also gives monotone curves, without
   a parametric form. This is a strong, honest benchmark.
3. **α/β network** (this approach). Its advantage is an interpretable β per policy, which
   is directly usable for segmentation and price optimization.

## Evaluation

- **Prediction:** log-loss, AUC, and calibration per ΔP bucket.
- **Elasticity:** parameter recovery on synthetic data (correlation and RMSE of β̂ vs. β).
  On real data, check the plausibility of the β distribution across segments.
- **Application demo:** expected profit per policy
  `(1 − p(ΔP)) · (prem_last · (1 + ΔP) − prem_pure)`, and from it the optimal ΔP per
  segment.

## Proposed repo layout

```
churn-price-elasticity/
├── pyproject.toml          # torch, lightgbm, pandas, pyreadr, scikit-learn
├── data/                   # raw/ (eudirectlapse.rda), processed/
├── src/churn/
│   ├── data.py             # loading, feature engineering, ΔP
│   ├── simulate.py         # synthetic data with known α, β
│   ├── models/
│   │   ├── glm.py
│   │   ├── gbm_monotone.py
│   │   └── alpha_beta_net.py
│   ├── debias.py           # residualization of ΔP (cross-fitting)
│   └── evaluate.py         # metrics, calibration, curve plots
├── notebooks/              # EDA, results
└── tests/                  # parameter recovery on simulated data
```

## Roadmap

1. Build the simulation and the α/β network, and show that parameters are recovered.
2. Load `eudirectlapse` and do EDA: ΔP distribution and churn rate by ΔP bucket.
3. Fit the baselines: GLM and monotone LightGBM.
4. Train the α/β network on real data, with and without debiasing.
5. Compare the models and build the price-optimization demo.
