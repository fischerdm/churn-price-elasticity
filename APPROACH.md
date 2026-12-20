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

**The method is this structure, not a particular learner.** Any learner that turns X
into α(X) and z_β(X) can fill it in, and the guarantees (monotone curves, ΔP only as
the multiplier of β, an interpretable β per policy) hold for all of them.

We call it the **α/β structure**. With the jump for receiving an increase (see below) it
has a third part, γ(X) = softplus(z_γ(X)) ≥ 0, and everything said here about β holds
for γ too: the learner computes it from X only, and the guarantees are kept.

### Learners

Three learners are implemented. They share `fit(X, dP, y)`, `predict_proba(X, dP)` and
`predict_alpha_beta(X)`. Each can add the jump below (`jump=True`); then
`predict_components(X)` returns α, γ and β.

| Learner | α(X), z_β(X) and, with the jump, z_γ(X) | Fitted by | Use it when |
|---|---|---|---|
| `SoftplusGBM` | boosted trees (LightGBM), one output per part | custom log-loss objective, early stopping | **default for real tabular data** and portfolios from about 100,000 policies; γ and β non-linear in X or with interactions |
| `SoftplusGLM` | linear in X | L-BFGS with an L2 penalty | small portfolios, γ and β close to linear in X, or when a transparent model is needed |
| `AlphaBetaModel` | a neural network with a shared trunk and one head per part | Adam on the log loss, weight decay | optional; flexible, but its heads need tuning |

What the results say ([results/](results/)):

- **No learner wins everywhere.** In the scenario sweep the GLM is best when β is close to
  linear in X, the GBM when β is non-linear. The network mostly lies between the two and
  is clearly best in no scenario.
- **On real features the GBM is the safer choice.** In the test-design study on
  `eudirectlapse` features, it loses about half as much as the GLM when choosing who
  gets an increase, at every portfolio size.
- **The GBM can misjudge the size of the effect** (by 10–45% in the test-design study),
  so check and calibrate it with randomized data where available (see the sections on
  A/B tests and on the randomized increase design).
- **The network is not tuned.** With the jump term its γ and β heads were over-shrunk
  and it learned almost no individual elasticity.

**GBM.** LightGBM with two outputs per policy (three with the jump) and a custom
objective: the trees split only on X, and ΔP enters only through the gradients of the
β output (and, with the jump, of the γ output through 1[ΔP > 0]). Gradients and
Gauss-Newton Hessians are in `models/gbm_softplus.py`.

**GLM.** α(X) = a₀ + X·a and β(X) = softplus(b₀ + X·b), with the jump also
γ(X) = softplus(g₀ + X·g), on standardized X, with an L2 penalty on a, b and g but not
on the intercepts.

**Network.** The trunk sees only X, and two heads give α and z_β (a third head gives z_γ
with the jump). It shows the idea most directly:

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
- **Regularization:** keep the β head small and use weight decay.

**For every learner: β and γ are weakly identified.** The data contain much less
information about them than about α:

- **α** is learned from every policy: each one says something about base churn.
- **β** is learned only from how churn changes with the size of the price change. When
  the changes are small and customers inelastic, the effect is small against the noise.
  In the test-design study the slope adds about one point of churn over the whole
  tested range, and at 100,000 policies the mean β varied by a factor of about 2 between
  seeds.
- **γ** is learned only from comparing policies with and without an increase. It trades
  off against β (a larger jump with a flatter slope gives almost the same churn) and
  against α when increases go mainly to certain policies.

So many values of β and γ fit the data almost equally well, and a flexible learner
fills that freedom with noise: it reports differences between policies that are not
real. Regularization pulls β and γ toward one common value unless the data clearly
show otherwise: the GLM penalizes the coefficients of X but not the intercept, the GBM
stops early, and the network uses weight decay on its heads. Too much of it removes
real differences, as with the untuned network. Check β's bias per scenario, not only
the overall fit.

### Extension: a jump for receiving an increase

Customers often react to receiving an increase letter at all, beyond its size. This is
natural with multi-year contracts and tacit renewal: without a notice the contract runs
on, while a notice draws attention to the price and typically gives a right to cancel.
The three learners can add a jump (`jump=True`):

$$
p = \sigma\big(\alpha(X) + \gamma(X)\cdot\mathbb{1}[\Delta P > 0] + \beta(X)\cdot\Delta P\big),
\qquad \gamma(X) = \operatorname{softplus}\big(z_\gamma(X)\big) \ge 0
$$

Curves stay non-decreasing in ΔP for every policy: they step up by γ at ΔP = 0 and
rise linearly after. ΔP still never enters the trunk; it appears only as the multiplier
of β and through the indicator that multiplies γ.

How γ and β are told apart:
- **The jump** comes from comparing policies with and without a letter.
- **The slope** comes from the spread of the amounts among policies that got one.

When customers are very inelastic, this split is noisy. With learners that stop early,
it also depends on the starting values, so with the jump they start from a fit with α
linear in X and one γ and β for all policies (`models/_start.py`). See
[results/test_design/](results/test_design/README.md).

## Critical rule: ΔP must not enter the trunk

ΔP may appear in exactly one place: as the multiplier of β (and, with the jump, through
1[ΔP > 0] as the multiplier of γ). Whatever computes α, β and γ (network trunk,
trees, linear predictor) must see only X.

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
   learner can produce non-monotone, wiggly curves. The softplus on β no longer helps.
2. **Interpretability is lost.** α is no longer 'the level at ΔP = 0' and β is no longer
   'the elasticity of this policy'. They are just intermediate quantities of an arbitrary
   model.
3. **It collapses into a black box.** The model is effectively a generic classifier in
   (X, ΔP), which is exactly what the structure was meant to avoid.

**Hidden leakage.** Make sure ΔP cannot be reconstructed from X. If X contains both
`prem_last` and `prem_final`, the learner can recover ΔP internally and silently break the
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
- Use `prem_market` as an additional source of price variation.
- Use randomized price variation where it exists: A/B price tests on top of the tariff,
  or increases randomized within bins (next two sections). Randomization is the only fix
  for confounders missing from X.

Tried and rejected: residualizing ΔP in a double-ML style (ΔP̃ = ΔP − Ê[ΔP | X] in the
β term, `models/debiased.py`). It does not remove β's bias; it flattens β across
policies ([results/debiasing/](results/debiasing/README.md)). Double ML remains useful
as an independent check of the average effect (`churn.dml_check`), not as the model.

## Using A/B price tests

Code: `churn.models.ab_calibrated`. Results: [results/ab_test/](results/ab_test/README.md).

### The test

A random share of renewals (`test_share`) is put into a price test. Each test policy gets
one of three arms a ∈ {−s, 0, +s} with equal probability (s = `test_spread`, default 5%),
on top of the price the tariff would have set:

$$
\Delta P = \Delta P_{\text{tariff}} + a
$$

Arm 0 is the control group, which is still part of the test. Per policy we record whether it
is in the test (`in_test`) and its arm (`test_offset`). On real data this means keeping the
arm and the tariff price for each test policy; then ΔP_tariff = ΔP − a.

### Why it helps

The tariff part of ΔP is confounded: it depends on X, and possibly on drivers outside X.
The arm is independent of all of them by design. So churn differences between arms measure
the effect of price alone. This holds even when a confounder is missing from X, which no
observational method can handle (DML included).

The test has two drawbacks. It is small, and its arms are narrow. That is too little to learn
how β varies over many features (see `TestOnly` below). So the work is split:
**the observational data give β's pattern across policies, and the test gives its scale.**

### Step 1: fit as usual

Fit any α/β learner on all policies, test policies included, with their total ΔP. This
gives α̂(X) and β̂(X).

### Step 2: estimate one scale factor c from the arms

On the test policies only, fit

$$
\operatorname{logit} p_i
= \underbrace{\hat\alpha(X_i) + \hat\beta(X_i)\,\Delta P_{\text{tariff},i}}_{\text{fixed offset}}
+ c\cdot\hat\beta(X_i)\,a_i
$$

by maximum likelihood. Only c is estimated. The offset is the model's own prediction at
the tariff price and stays fixed, so c is determined only by how churn differs between
arms, the randomized part.

- c is the ratio of the experimental slope to the model's slope. c = 1 means the test
  agrees with the model. c = 1.9 means policies react 1.9 times as strongly as the model
  says.
- It is one number for all test policies. Policies where the arms carry the most
  information (churn not near 0 or 1, large β̂) get the most weight.
- `c_se_` is the standard error of log c, from the curvature of the likelihood. It treats
  α̂ and β̂ as known, so it slightly understates the total uncertainty.
- c is bounded to [0.05, 20].

### Step 3: rotate each curve

$$
\beta(X) = c\,\hat\beta(X), \qquad
\alpha(X) = \hat\alpha(X) + (1 - c)\,\hat\beta(X)\,m(X), \qquad
m(X) = \hat E[\Delta P_{\text{tariff}} \mid X]
$$

At ΔP = m(X) the logit is unchanged, α̂ + β̂·m. Each policy's curve therefore pivots around
the price change it typically receives, which is where the data fixed its level. Only the
slope changes. Pivoting at ΔP = 0 instead would move the churn level at the prices that
were actually observed whenever typical changes are not zero. m(X) is a gradient-boosting
regression of the tariff price change on X (`diagnostics.dP_model`).

What is kept:

- the structure η = α(X) + β(X)·ΔP, with ΔP only as the multiplier of β
- monotonicity: c > 0 and β̂ > 0, so β > 0
- the ranking of policies by β
- any learner can be used if it has `predict_alpha_beta` (without the jump; with the
  jump, use the randomized increase design below)

### Optional shrinkage (`prior_sd`)

A small test gives a noisy c. With `prior_sd` set, log c is treated as a noisy measurement
of a quantity that is a priori N(0, prior_sd²), centered on 'the model is right'. The
posterior mean is

$$
\log c_{\text{used}} = \log \hat c \cdot \frac{\text{prior\_sd}^2}{\text{prior\_sd}^2 + \text{se}^2}
$$

With prior_sd = 0.3 (the `_abshrink` models), a test with se = 0.3 applies half of its
correction, se = 0.15 applies 80%, and se = 1.4 applies about 4%. `c_raw_` keeps the value
before shrinkage.

### `TestOnly` (baseline only)

This fits the learner on the test policies alone, with their total ΔP. It is **not** a
clean experimental estimate. Most of the ΔP variation within the test still comes from
the tariff (sd about 10 pp in the simulations, against about 4 pp from ±5% arms). The
result is as confounded as the full fit, with less data. Keep it only as a baseline.

### Assumptions and limits

1. **One factor corrects the scale, not the pattern.** If the bias in β differs between
   segments (for example, a hidden confounder acts only on young drivers), one c averages
   over it. A c per segment would need a much larger test.
2. **Linearity in ΔP.** c is measured within ±s of the tariff price and then applied to
   the whole curve. If the true response is not linear in ΔP (threshold, asymmetric), the
   local slope can differ from the slope at the prices the optimizer chooses. Arms should
   cover the range of changes the pricing team intends to use.
3. **Test size.** The standard error of log c falls roughly with 1/√(test policies) and
   1/s. In the simulations it was about 0.3 with ~1,500 test policies and about 0.2 with
   ~6,000. Check `c_se_` before using c. If it is about as large as the correction you
   expect, shrink or do not calibrate.
4. **Large tariff changes.** Arms of ±5% around changes of up to +100% (`tariff_steps`)
   leave c essentially unidentified (se 0.5 to over 10).
5. **Representative test.** c is applied to the whole portfolio, so test membership must
   be random, or at least representative of the policies being priced.

## Using a randomized increase design

Code: `churn.models.effect_calibrated`. Study: [results/test_design/](results/test_design/README.md).

When increases are driven by a rule (for example by leakage, in bins) but **who** gets
an increase within a bin, and how much, is left to chance, the policies without an
increase in a bin are a fair comparison group for those with one. The observed churn
difference within the bin is then the true effect of the increase there, free of any
confounding.

`EffectCalibrated(learner)` uses this like the A/B calibration above, but for the total
effect of an increase, jump included:

1. Fit any learner with the jump on all data, as usual.
2. Choose one factor c so that the model's predicted effect, pooled over the randomized
   bins, matches the observed one.
3. Use α(X), c·γ(X) and c·β(X). α is unchanged, so each curve pivots at 'no increase',
   where base churn is learned from the policies without one.

The structure, monotonicity and the ranking of policies are kept. The same comparison,
without correcting, is a check of any model on real data (`evaluate_design.design_check`);
once it has been used for the correction, an independent check needs fresh data.

Main findings from the study: the average effect is learned well (with calibration for
the GBM); who reacts more is learned by the GBM from about 100,000 policies; the split
between jump and slope, and any extrapolation beyond the tested amounts, is not
reliable when amounts are small and the slope is flat. For the amounts, a target in CHF
with a small random band is enough: the same amount is a different percentage for each
premium, which gives the variation β is learned from at almost no cost.

## Baselines

Two models outside the α/β structure, as benchmarks:

1. **Logistic GLM** with ΔP and selected ΔP × X interactions (`ChurnGLM`, the classic
   actuarial approach). Its β can turn negative.
2. **LightGBM with `monotone_constraints` on ΔP** (`MonotoneGBM`). It also gives
   monotone curves, without a parametric form, but no explicit β per policy. A strong,
   honest benchmark for the fit.

The α/β learners add an interpretable β (and γ) per policy, directly usable for
segmentation and price optimization.

## Evaluation

- **Fit:** log-loss, AUC, and calibration per ΔP bucket.
- **Elasticities:** recovery on simulated data with a known truth (correlation and bias
  of β̂ and γ̂ against β and γ), reported **per scenario**, never only on average. Large
  β biases are flagged, because β feeds tariff optimization.
- **Decisions:** `regret` (the profit lost when prices are optimized with the model
  instead of the truth) in the scenario sweep, and the gain lost when choosing who gets
  an increase in the test-design study.
- **Checks on real data:** the double-ML average effect (`churn.dml_check`) and, with a
  randomized design, the design-based check.

## Status and results

Each study has a folder in [results/](results/) with a README:

- [scenario_sweep.md](results/scenario_sweep.md): the learners across simulated
  scenarios. No learner wins everywhere.
- [debiasing/](results/debiasing/README.md): residualizing ΔP does not fix β's bias
  (negative result).
- [ab_test/](results/ab_test/README.md): A/B calibration of β's scale; it helps only
  when the test has enough policies.
- [test_design/](results/test_design/README.md): a randomized increase design at t = 0,
  with the jump term, portfolio size and sensitivity to the assumed levels.
