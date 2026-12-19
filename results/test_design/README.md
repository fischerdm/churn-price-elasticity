# Study: a randomized increase design for learning the churn response

**Status: plan.** Nothing here is implemented yet. Values marked *(assumed)* are
placeholders until real portfolio figures are available.

## Question

At the start (t = 0) nothing reliable is known about price elasticities. Increases
are driven by leakage, as in practice, but **who** gets an increase and **how much**
are randomized within leakage bins. Three questions:

1. How must such a design look, in coverage, spread of the amounts and portfolio size,
   to learn the churn response well enough for pricing decisions?
2. How well do the three learners (GLM, GBM, network) learn it from such data?
3. What does the randomization cost against a deterministic leakage rule, and what does
   it buy?

Price optimization is a separate project, which assumes the elasticities are estimated
properly. This study is about producing those estimates. Its deliverable is a test
design a pricing team can actually run, with its costs.

## Setting

**Portfolio.** Motor retail, one renewal.
- Actual premium AP (average CHF 1,000–1,200)
- Technical premium TP
- Leakage L = AP − TP; positive means the contract contributes
- Claim history, competitor premium, demographics

**Increase rules**, in CHF:
- I ∈ {0} ∪ [50, min(0.2·AP, 200)]
- No decreases. An increase below CHF 50 becomes 0, because the letter is not worth
  sending.
- Policies with AP below CHF 250 can never get an increase (50 would exceed 20%).
- The CHF 200 limit binds for premiums above CHF 1,000.

## Design at t = 0

**Leakage bins** b = 1, …, 20.

**Coverage** π_b: the probability that an eligible policy in bin b gets an increase.
- A step function, higher for negative leakage.
- Always **strictly between 0 and 1**. A bin where everyone, or no one, is increased
  has no comparison group, so the jump cannot be learned there.

**Amount.** A selected policy gets an amount drawn at random:
- from a band around the bin's target μ_b
- limited to the policy's allowed range [50, min(0.2·AP, 200)]
- μ_b is a step function, higher for negative leakage.
- The band width is a setting. Amounts are in CHF, so the same amount is a different
  percentage for different premiums. That is what can separate the two variants of the
  truth below.

**Randomization** is done within bins, per customer if customers hold several policies
(open point).

**Recorded per policy:** the bin, π_b, selected or not, the band, the amount drawn, and
the policy's cap.

**References:**
- **R0, deterministic rule:** the same coverage and targets per bin, but within a bin the
  most negative leakage is selected first, and the amount is μ_b (capped). This shows
  what the randomization is worth.
- **R∞, unrealistic upper bound:** 50% coverage everywhere, amounts spread over the full
  allowed range.

**Settings to vary:**
- **Coverage profile:** how low coverage goes in the contributing bins (for example
  5%, 20%, 50%). This is the main cost lever.
- **Amount spread:** none (μ_b only), a narrow band, or the full allowed range.
- **Portfolio size** *(assumed)*: about 20,000 (the size of `eudirectlapse`), 100,000 and
  500,000 policies.

## Truth

$$
\eta = \alpha(X) + \gamma(X)\cdot\mathbb{1}[I > 0] + \beta(X)\cdot \Delta P,
\qquad \gamma(X) \ge 0,\ \beta(X) > 0
$$

- γ is the jump from receiving a letter at all. β is the slope in the size of the
  increase. Customers are very inelastic: a clear jump, a flat slope.
- Two variants: customers react to the **percentage** (ΔP = I / AP) or to the **CHF
  amount**. Which holds is unknown, so both are simulated.
- α, γ and β depend on claim history, competitiveness (AP against the competitor
  premium), tenure, age and leakage-related drivers, including interactions. The shapes
  vary: smooth, interacting, non-monotone.
- **Robustness check:** a churn driver missing from X. Because assignment is random within
  bins, it should not bias the estimates, only make them noisier.
- Levels *(assumed)*: base churn of about 8–10%, a letter raises churn by a few points,
  and the slope is small.

## Data

Company data cannot be used. Two sources:

- **Fully simulated portfolios**, as in the existing scenario sweep.
- **Semi-synthetic, on `eudirectlapse`.** Its real policies and features form the
  portfolio, and the truth and the design are simulated on top.
  - Premiums are rescaled to Swiss levels: all premium columns are multiplied by one
    factor of about 2.9, so the average `prem_last` of EUR 381 becomes CHF 1,100. Ratios
    stay unchanged.
  - `prem_last` serves as AP, `prem_pure` as TP, and `prem_market` as the competitor
    premium.
  - `prem_pure` is close to the premium (median ratio 0.96), so about 20% of policies
    come out loss-making. To be checked against practice.
  - The dataset's observed churn cannot serve as the truth: real data never reveal the
    true α, γ and β.

## Estimators

- GLM, GBM and network, each with the jump term (softplus on γ and β), so monotonicity is
  guaranteed by construction.
- Leakage is in X. It is decided before the letter, so it does not break the rule that
  ΔP stays out of the trunk.
- All data go into one fit.
- **Calibrated variants** (`EffectCalibrated`, models `*_cal`) multiply γ and β by one
  factor c. c is chosen so the predicted churn increase matches the difference observed
  between randomly selected and non-selected policies within bins.
  - α is unchanged, so the curve pivots at 'no letter'. The structure and the ranking
    of policies are kept.
  - The model says who reacts more, and the experiment says how much.
  - After calibration, the design check on the same data is 1 by construction.

## Metrics

1. **Recovery of γ and β per segment:** bias and rank correlation with the truth, for
   claimants, uncompetitive policies, loss-making policies and policies at the cap.
   Large biases are flagged.
2. **Usefulness for a later optimizer.** The optimizer is out of scope, so its two inputs
   are judged directly, using the gain from the counterfactual 'no letter':

   $$
   \text{gain} = (1 - p_{\text{inc}})\,I - (p_{\text{inc}} - p_0)\,L
   $$

   - **Ranking:** within bins, select 25%, 50% or 75% of the policies by predicted gain
     at the bin's target amount.
     - **Regret** = gain lost against selecting by the true gain, divided by the gain
       lost by the same model with its own α but γ and β replaced by their averages.
       0 is perfect; 1 means the individual elasticities add nothing.
     - The benchmark deliberately keeps individual base churn. A random selection, or
       one without base churn, would be too easy: the gain depends mostly on the known
       amount and leakage, and base churn is learned from the policies without a letter
       under any design.
     - **Elasticity value:** the gain (CHF per policy) lost by the truth itself with
       averaged γ and β, so what individual elasticities are worth at most.
     - **Precision:** the share of correctly selected policies when selecting the
       lowest predicted churn increase ('the most inelastic', as the production
       optimizer does).
   - **Calibration:** predicted against true churn increase p_inc − p₀ at the target
     amount, by segment. Errors in the split between γ and β largely cancel here.
3. **Cost of the design:** the true expected gain at t = 0 (CHF per policy) against
   today's deterministic rule with the default curves, on the same policies.
4. **% or CHF:** whether the model fitted on the right variant has the lower log loss on
   the test portfolio.
5. **Design-based check**, usable on real data. Per bin with random selection, compare
   the model's predicted churn increase for the selected policies with the observed
   difference between selected and non-selected policies, also pooled over bins with its
   standard error. It is undefined for a deterministic rule.

Implemented in `churn.evaluate_design`; run with `scripts/run_design_study.py`.

## Expectations to test

1. **With randomization, the learners recover γ and β without systematic bias. R0 does
   not.** Under R0, selection within a bin is fixed by leakage, so for many policies only
   one outcome is ever seen. Causal inference calls this a lack of overlap.
2. **Coverage in the contributing bins drives both the cost and what is learned about
   those policies.** Low coverage makes the design cheap but leaves γ poorly learned for
   contributing policies.
3. **β needs spread in the amounts.** Without it, β comes only from differences between
   bins, which are confounded with leakage, and from the premium mix.
4. **Learning the pattern of γ and β, not just their average, takes far more data.** The
   GLM is good enough for small portfolios; GBM and network pay off only in large ones.
5. **A churn driver missing from X does not bias the randomized design.**

## Implementation steps

1. **Simulator:**
   - synthetic and `eudirectlapse`-based portfolios
   - truth with the jump, in both variants (% and CHF)
   - the t = 0 design and the references R0 and R∞
2. **Jump term γ(X)** in the three learners, with tests.
3. **Evaluation:** recovery per segment, ranking and calibration within bins, design
   cost, the design-based check.
4. **Sweep script**, with results in this folder.

## Decisions so far

- **Bins on relative leakage** l = (AP − TP) / AP: quantile bins among the policies
  that can be increased. Policies with identical leakage stay in one bin, so
  `eudirectlapse` (22% at exactly zero leakage) gets fewer than 20 bins.
- **Coverage and target amount** per bin follow a decreasing logistic curve in l,
  evaluated at the bin's median:

  $$
  f(l) = \text{lo} + (\text{hi} - \text{lo})\cdot\sigma\big(-k\,(l - l_0)\big)
  $$

  - Defaults *(assumed)*: coverage from 85% down to 20%, target from CHF 180 down to
    60, midpoint l₀ = 0, steepness k = 30.
  - Selected amounts are drawn uniformly within ± CHF 40 of the target, kept within
    the rules and rounded to whole CHF.
  - The production curve may differ; to be matched.

Implemented in `churn.simulate_design` (step 1). The jump term is in the three
learners (`jump=True`, step 2).

## Early observations (step 2, not yet a study result)

Mean of the fitted γ and β relative to the truth, smooth truth, reaction to %, over
5 seeds:

| | γ | β | Reading |
|---|---|---|---|
| GLM, data it can represent, 100k policies | 0.60–1.22 | 0.41–2.11 | Unbiased but very noisy |
| GLM, data it can represent, 400k policies | 0.93–1.00 | 1.02–1.23 | Unbiased, usable |
| GLM, design data, 200k | 0.49–0.60 | 2.19–2.69 | Biased: its linear form cannot follow the true shapes |
| GBM, design data, 200k | 1.11–1.22 | 1.26–1.81 | Biased upward, moderately |

- **Splitting the jump from a small slope needs large portfolios**, even with clean
  randomization.
- **The GBM overestimates the total churn effect by about 20–25%**, even without any
  confounding (R∞). Findings so far:
  - Part of it came from its start: α at the average policy lies below the logit of the
    average churn rate. The start's level is now calibrated to the observed rate.
  - The rest comes from early stopping. α overfits after 30–60 rounds, before γ has
    converged; more patience or more regularization does not change this.
  - The design check flags it on the training data alone (pooled ratio 1.2–1.4 against
    about 1.0 for the GLM).
  - Still open in the GBM itself, but the **calibrated variant** removes it: c ≈ 0.80–0.86
    (± 0.03–0.05) brings the effect ratio to 0.96–0.99, with the ranking unchanged.
    The GLM's c is about 1.
  - Under the deterministic rule nothing can be calibrated (no randomized bins), so the
    GBM stays about 25% too high: one more argument for randomizing.
- **Under the assumed truth, individual elasticities are worth little for choosing who
  gets a letter**: at most about CHF 0.06 per policy at fixed amounts, because base churn
  dominates the churn increase. This follows from the assumed levels, so it is not yet a
  result.

## Open points

- The exact production curves for coverage and amount.
- Unit of randomization: customer or policy, if customers hold several policies.
- Churn definition: no renewal at the due date, or a cancellation within a window after
  the letter.
- Portfolio size.

## Outlook (not simulated here)

- **t = 1 split.** A random part of the portfolio stays in the t = 0 design, and the rest
  is optimized with the t = 0 model. Fitting on both parts keeps the model learnable. If
  the split is random, comparing the realized gain of the two parts is a test of the
  optimizer itself. The exploration share can shrink as the model becomes reliable.
- **Learning from optimizer data.** Once an optimizer sets prices, the data become
  deterministic again. Light perturbations keep some learning going:
  - a control group drawn from the selected policies
  - ±s on the amount, within the caps
  - random selection in a band around each bin's cutoff, the 'tie-breaker' design
  The principle is to perturb each decision where the optimizer is nearly indifferent.
- **Effects over several years**, such as policies that cancel after repeated
  increases. The one-year view understates the long-run response.
- **Price optimization:** a separate project.
