# Study: a randomized increase design for learning the churn response

**Status: core, portfolio-size, sensitivity and three-level sweeps done.** Values marked *(assumed)*
are placeholders until real portfolio figures are available.

## Summary

**What the study does.** We cannot use company data, so we simulate portfolios where we
set the true churn behaviour ourselves: per policy a base churn, a jump for receiving a
letter at all, and a slope for the size of the increase. We apply the t = 0 design
(increases driven by leakage, randomized within leakage bins), simulate who churns, fit
the models as a pricing team would, and compare the estimates with the truth.

**Three things are estimated, and they differ a lot in difficulty:**

| What | Question it answers | Result |
|---|---|---|
| **1. The average effect** | How much does churn rise overall with this letter programme? | **Works.** The GLM is within a few %. The GBM overestimates by 10–45%, but the calibration from the randomized bins brings it to within about ± 5% from 100,000 policies. The design check flags the error on the training data alone. |
| **2. Who reacts more than others** | Which policies should get the letter? | **Works with the GBM from about 100,000 policies**: it captures most of what individual elasticities are worth. The GLM does worse, clearly so on real features (`eudirectlapse`). |
| **3. Jump vs. slope** | How much churn comes from the letter itself, how much from each extra CHF? | **Does not work reliably**, for any model. With increases of CHF 50–200 and a flat slope, the data barely tells the two apart. The errors cancel inside the tested range, so the total there is right; predictions for larger increases than tested are not reliable. |

**What it means in practice:**

- **Randomizing is what makes point 1 possible.** Without randomized bins the GBM's
  overestimate can be neither detected nor corrected. The ranking (point 2) works about as
  well under a deterministic leakage rule. Randomizing costs about CHF 0.1–0.8 per policy.
- **Individual elasticities are worth estimating only if customers really differ.** How
  much they differ is an assumption here. If they barely differ, the models invent
  differences and do slightly worse than one average elasticity, so check this on a
  holdout before using them.
- **The data cannot be extrapolated beyond the tested amounts.** The test only shows
  increases of CHF 50–200 (at most 20%), and between them the slope adds only about one
  point of churn. So the slope, and with it any prediction for, say, a 30% increase, is
  mostly an assumption, not a result: at 100,000–500,000 policies the mean slope is off
  by a factor of about 0.8–1.6, at 20,000 by 0.4–0.65. This comes from the low
  elasticity, not from the model; only a wider range of tested amounts or many more
  policies would help. Monotonicity still gives a floor: churn at 30% is at least the
  well-estimated churn at 20%.
- **For the decisions the rules allow, this matters little.** Increases are capped at
  20% / CHF 200, so nothing beyond the tested range has to be predicted. Inside it, the
  cap is the most profitable increase for 98–100% of policies anywhere between the
  assumed elasticity and four times it, so 'go to the max' at t = 1 does not depend on
  an exact slope.
- **Realistic range of elasticities:** the assumed level (×1) is realistic for a book
  where reactive jokers (retention offers after a cancellation request) mitigate
  churn; more than about ×2–3 is not. The sensitivity sweep covers ×0.5 to ×4, and the
  conclusions hold across it. Because the jokers are already in the observed churn, the
  estimated elasticities hold only as long as the joker practice stays the same.
- **Size of the test:** below about 50,000 policies only the average effect is usable;
  from about 100,000 also the ranking; from about 250,000 the GBM recovers individual
  patterns well.
- **Amounts: a target in CHF with a small random band is enough.** A design that starts
  from a maximum in % and reduces some increases to CHF 50 (with or without amounts in
  between) learns β no better, and costs CHF 2–13 per policy instead of under 1. Its
  cost can be estimated accurately from the fitted model, though.

The details follow below: 'Results of the core sweep', 'Results of the
portfolio-size sweep', 'Results of the sensitivity sweep' and 'Results of the
three-level design'.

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

**Contracts.** Multi-year contracts with tacit renewal. The insurer may raise the
premium during the term; the customer is notified (letter or portal) and may then
cancel. Receiving a notice at all therefore drives much of the churn: the jump γ (see
the root [README](../../README.md), 'A jump for receiving an increase').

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
- **Three levels** (an alternative tested later): the bin sets a maximum in % of the
  premium, and a random share of the increases is reduced to CHF 50 or to an amount in
  between. See 'Results of the three-level design'.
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
  and the slope is small. The sensitivity sweep varies the jump, the slope and the
  spread of γ and β between policies (`TruthConfig.spread`).
- **Curvature in ΔP** (`TruthConfig.dp_power`): concave or convex instead of a straight
  line, to test whether a design can detect it.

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
6. **Three-level designs only:** a linearity check (observed minus predicted churn per
   level, in standard errors) and the cost of the reductions against everyone at the
   maximum, true and estimated with the fitted model.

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

## Results of the core sweep

**Setup.** 100,000 policies per training portfolio, 3 seeds, scored on an independent
portfolio of 20,000.

| Run | Portfolio | Designs | Truth | Models |
|---|---|---|---|---|
| A | synthetic | all 7 | 3 shapes × reaction to % or CHF | glm, glm_cal, gbm, gbm_cal, net |
| B | `eudirectlapse` (resampled) | randomized, low_coverage, deterministic, r_inf | 3 shapes, % | same |
| C | synthetic | randomized, no_spread, full_spread | smooth, % or CHF | glm, gbm, each fitted on % and on CHF |

Files: `synthetic/`, `eudirectlapse/` and `response/`, each with `design_sweep.csv` (one
row per run) and `design_sweep.md` (means). To reproduce:

```bash
uv run python scripts/run_design_study.py --portfolio synthetic --n 100000 --shapes smooth interacting u_shaped \
    --responses pct chf --models glm glm_cal gbm gbm_cal net --reps 3 --out results/test_design/synthetic
uv run python scripts/run_design_study.py --portfolio eudirectlapse --n 100000 \
    --designs randomized low_coverage deterministic r_inf --shapes smooth interacting u_shaped \
    --models glm glm_cal gbm gbm_cal net --reps 3 --out results/test_design/eudirectlapse
uv run python scripts/run_design_study.py --designs randomized no_spread full_spread --models glm gbm \
    --responses pct chf --compare-response --reps 3 --out results/test_design/response
```

**How to read the ranking metrics.** `regret` divides by each model's *own* version with
averaged elasticities. It says what the individual elasticities add to that model, but
it cannot rank models against each other. To compare models, use `gain_lost`: the true
gain lost against selecting by the truth, in CHF per policy, at a 50% quota within bins.

### 1. Which learner

Gain lost (CHF per policy, lower is better), randomized design, reaction to %, mean of 3
seeds. The noise between seeds is 0.01–0.03, and up to 0.10 for the GLM on
`eudirectlapse` smooth.

| Truth | GLM | GBM | GBM calibrated | Network | Perfect α with averaged elasticities |
|---|---|---|---|---|---|
| synthetic, smooth | 0.10 | 0.09 | 0.09 | 0.11 | 0.06 |
| synthetic, interacting | 0.09 | 0.12 | 0.12 | 0.19 | 0.16 |
| synthetic, u-shaped | 0.19 | 0.19 | 0.19 | 0.32 | 0.43 |
| `eudirectlapse`, smooth | 0.23 | 0.12 | 0.12 | 0.24 | 0.07 |
| `eudirectlapse`, interacting | 0.34 | 0.19 | 0.18 | 0.38 | 0.31 |
| `eudirectlapse`, u-shaped | 0.19 | 0.18 | 0.18 | 0.41 | 0.34 |

- **On synthetic data, GLM and GBM are close.** On real `eudirectlapse` features (many
  one-hot columns, no hand-made shapes), the GBM loses about half as much as the GLM.
  For a pricing team with real data, the GBM is the better default.
- **The network learns almost no individual elasticity:** its regret is 0.9–1.0
  everywhere. Its level is right (effect ratio 0.96–1.07), so the γ and β heads are
  over-shrunk by the weight decay. It needs tuning before it can be judged.
- **Where 'perfect α with averaged elasticities' loses less than a model (smooth
  truth), base-churn errors weigh more than elasticity errors.** In that case even
  perfect individual elasticities would add little.

### 2. The level of the effect, and what randomization buys

Predicted / true average churn increase at the bins' target amounts (synthetic, %,
mean over shapes):

| | randomized | no_spread | full_spread | low_coverage | high_coverage | deterministic | r_inf |
|---|---|---|---|---|---|---|---|
| GLM | 0.97 | 1.00 | 0.94 | 0.99 | 0.95 | 1.00 | 0.92 |
| GBM | 1.26 | 1.26 | 1.28 | 1.29 | 1.20 | 1.25 | 1.22 |
| GBM calibrated | 1.00 | 1.00 | 1.01 | 0.95 | 0.97 | **1.25** | 0.98 |

- **The GBM overestimates the effect by 20–30%, and the calibration removes it**
  wherever selection was random: c = 0.78–0.84 with a standard error of 0.03–0.05. Under
  the deterministic rule there is nothing to calibrate with, so the bias stays.
- **One factor fixes the average, not the segments.** After calibration the GBM still
  overstates the effect for claimants (1.19) and uncompetitive policies (1.10); the GLM is
  within 0.04 in every segment.
- **The design check is a reliable diagnostic.** For uncalibrated models its pooled ratio
  tracks the true effect error closely (correlation 0.91 over all runs): GBM 1.28 against
  a true 1.26, GLM 0.99 against 0.96. It is computed from the training data alone, so a
  pricing team can use it on real data.
- **For the ranking, the design matters little.** Differences between designs are mostly
  within the noise between seeds. The deterministic rule ranks about as well as
  randomization, because within a narrow leakage bin, choosing the most loss-making first
  is nearly random with respect to elasticity. This contradicts expectation 1 for this
  setting. It would not hold for a rule that selects by elasticity, such as the production
  optimizer.
- **Spreading amounts over the full range** helps the GBM slightly at most, and hurts the
  GLM (gain lost 0.13 against 0.10 on synthetic smooth).

### 3. Cost

True expected gain at t = 0 against today's deterministic rule, CHF per policy (positive
= costs more):

| | randomized | no_spread | full_spread | low_coverage | high_coverage | r_inf |
|---|---|---|---|---|---|---|
| synthetic | 0.10 | 0.15 | 1.02 | 6.95 | −13.69 | −7.54 |
| `eudirectlapse` | 0.78 | | | 7.09 | | −3.69 |

- **Randomizing within bins costs CHF 0.10–0.78 per policy.**
- The large numbers come from the volume of letters (30% instead of 40%, or 61%), not from
  randomizing. With very inelastic customers, more increases always pay in this one-year
  view, which ignores later cancellations.

### 4. What individual elasticities are worth

The gain lost by the truth itself when γ and β are averaged, CHF per policy per renewal
at a 50% quota: 0.06–0.07 (smooth), 0.16–0.31 (interacting), 0.34–0.43 (u-shaped). For a
portfolio of 500,000 policies that is roughly CHF 30,000–200,000 a year. It depends
directly on the assumed spread of elasticities between policies; see the sensitivity
sweep below.

### 5. % or CHF

**Not answerable at 100,000 policies.** The log-loss differences between fitting on %
and on CHF are around 1e-5, and the right variant is picked about as often as by chance,
even with amounts spread over the whole range. The learners perform about the same under
both truths, so getting this wrong costs little here.

## Results of the portfolio-size sweep

**Setup.** Randomized design, reaction to %, 3 shapes, models glm, gbm and gbm_cal,
training portfolios of 20,000 / 50,000 / 100,000 / 250,000 / 500,000 policies, 3 seeds,
scored on an independent portfolio of 20,000. Files: `size/synthetic/` and
`size/eudirectlapse/`, with a column `n`. To reproduce:

```bash
for pf in synthetic eudirectlapse; do
  uv run python scripts/run_design_study.py --portfolio $pf --designs randomized \
      --sizes 20000 50000 100000 250000 500000 --shapes smooth interacting u_shaped \
      --responses pct --models glm gbm gbm_cal --reps 3 --out results/test_design/size/$pf
done
```

**Caveat.** `eudirectlapse` has 23,060 policies; larger portfolios are resampled from
them. Above about 25,000 the features repeat, so those rows show how the learners scale
with more outcomes on the same feature mix, not with a richer portfolio.

### 1. Ranking: gain lost by portfolio size

CHF per policy at a 50% quota within bins, mean of 3 seeds (GLM / GBM; the calibrated GBM
is within 0.01 of the GBM everywhere):

| Truth | 20k | 50k | 100k | 250k | 500k |
|---|---|---|---|---|---|
| synthetic, smooth | **0.16** / 0.25 | 0.12 / 0.13 | 0.10 / 0.09 | 0.10 / **0.07** | 0.09 / **0.06** |
| synthetic, interacting | 0.25 / 0.26 | 0.13 / 0.16 | 0.10 / 0.12 | 0.09 / 0.09 | 0.09 / 0.08 |
| synthetic, u-shaped | **0.28** / 0.41 | 0.20 / 0.23 | 0.19 / 0.19 | 0.18 / **0.12** | 0.17 / **0.11** |
| `eudirectlapse`, smooth | 0.78 / **0.31** | 0.36 / **0.18** | 0.23 / **0.12** | 0.11 / **0.07** | 0.06 / 0.05 |
| `eudirectlapse`, interacting | 0.94 / **0.40** | 0.58 / **0.24** | 0.34 / **0.19** | 0.24 / **0.14** | 0.21 / **0.12** |
| `eudirectlapse`, u-shaped | 0.71 / **0.35** | 0.32 / **0.22** | 0.19 / 0.18 | 0.12 / 0.13 | 0.09 / 0.09 |

Bold: clearly better than the other learner (more than the noise between seeds, which
is up to 0.18 at 20k and mostly below 0.02 from 250k).

- **The GBM keeps improving with size; the GLM plateaus** on synthetic data (smooth
  about 0.09–0.10 from 100k, u-shaped 0.17–0.19), because its linear form cannot follow
  the true shapes. On synthetic data the GLM is better at 20k, the two are level at
  50–100k, and the GBM is better from about 250k. This matches expectation 4.
- **On real `eudirectlapse` features the GBM is better or level at every size**, by a
  factor of about 2 up to 100k. The GLM's many one-hot coefficients are noisy in small
  portfolios. For a team working with real features, the GBM is the better default at
  any size covered here.
- For orientation: the gain lost by the truth itself with averaged γ and β is 0.06
  (smooth), 0.16–0.31 (interacting) and 0.34–0.43 (u-shaped). Below about 50k, the
  learners lose about as much as or more than this, so the individual elasticities they
  estimate are worth little there.

### 2. Level of the effect and the calibration factor

Predicted / true average churn increase, mean over shapes:

| | 20k | 50k | 100k | 250k | 500k |
|---|---|---|---|---|---|
| synthetic, GLM | 1.02 | 1.02 | 0.97 | 0.93 | 0.94 |
| synthetic, GBM | 1.29 | 1.29 | 1.26 | 1.18 | 1.15 |
| synthetic, GBM calibrated | 1.04 (± 0.14) | 1.09 (± 0.16) | 1.00 (± 0.05) | 0.97 (± 0.02) | 1.01 (± 0.03) |
| `eudirectlapse`, GLM | 1.07 | 1.07 | 1.01 | 0.99 | 0.99 |
| `eudirectlapse`, GBM | 1.35 | 1.31 | 1.21 | 1.18 | 1.12 |
| `eudirectlapse`, GBM calibrated | 1.10 (± 0.07) | 1.08 (± 0.08) | 1.00 (± 0.06) | 0.99 (± 0.05) | 1.00 (± 0.02) |

(± is the spread between seeds.)

| Calibration factor c (GBM) | 20k | 50k | 100k | 250k | 500k |
|---|---|---|---|---|---|
| mean c | 0.85 | 0.86 | 0.85 | 0.86 | 0.90 |
| standard error | 0.08 | 0.05 | 0.04 | 0.026 | 0.019 |

- **The GBM's overestimate shrinks with size but does not vanish** (about +30% at 20k,
  +12–15% at 500k). The calibration removes it from about 100k policies on; below that it
  leaves 4–10% on average and the seeds scatter by 0.1–0.2.
- **The standard error of c falls with the square root of the size**, as expected:
  0.04 at 100k, 0.02 at 500k. Read it as the precision of the effect level in the
  randomized arms.

### 3. Splitting γ and β

Correlation between fitted and true values across policies (GBM, mean over shapes):

| | 20k | 50k | 100k | 250k | 500k |
|---|---|---|---|---|---|
| synthetic, γ | 0.64 | 0.75 | 0.75 | 0.80 | 0.83 |
| synthetic, β | 0.44 | 0.62 | 0.70 | 0.75 | 0.77 |
| `eudirectlapse`, γ | 0.59 | 0.69 | 0.74 | 0.79 | 0.82 |
| `eudirectlapse`, β | 0.35 | 0.54 | 0.62 | 0.68 | 0.72 |

The GLM stays at about 0.25–0.65 for γ and 0–0.55 for β at every size.

- **Small portfolios underestimate β and put the effect into γ.** For the calibrated GBM
  at 20k, mean β is mostly 0.4–0.65 of the truth and γ 1.14–1.23; from 100k γ is
  0.9–1.1 and β 0.8–1.25. The total effect inside the observed amount range is less affected, but
  extrapolating to larger increases than tested would be too flat below about 100k.
- The GLM's mean β is 1.7–2.5 times the truth from 100k on synthetic data, with γ
  about 0.5–0.8: a bias from its form, not from the size (see 'Early observations').

### 4. Practical reading

- **Under about 50,000 policies in the test:** expect the level (with calibration) and a
  rough split between letter and amount, not individual elasticities. On real features
  the GBM still ranks better than the GLM.
- **From about 100,000:** level calibrated to about ± 5%, the split usable inside the tested
  range, and individual elasticities start to add value.
- **From about 250,000:** the GBM recovers individual patterns well (correlations about
  0.8) and clearly beats the GLM on all truths.
- Fit times stay small: at 500k about 12–25 s (GLM) and 15–20 s (GBM).

## Results of the sensitivity sweep

**Setup.** The assumed levels of the truth are varied one at a time around the default:

- the jump γ ×0.5 and ×2
- the slope β ×0.5, ×2 and ×4
- the spread of γ and β between policies (`spread`): 0 (every policy has the same
  elasticity), 0.5, 2

`spread` acts on the log scale (v → k·v^spread), so values stay positive and policies
keep their order; k keeps the mean fixed on a synthetic reference portfolio. On
`eudirectlapse` the true means drift by up to 6%, and they are recorded per row
(`true_gamma_mean`, `true_beta_mean`).

Randomized design, reaction to %, 100,000 policies, 3 shapes, glm / gbm / gbm_cal,
3 seeds, scored on 20,000. Files: `sensitivity/synthetic/` and
`sensitivity/eudirectlapse/`. To reproduce:

```bash
for pf in synthetic eudirectlapse; do
  uv run python scripts/run_design_study.py --portfolio $pf --designs randomized --n 100000 \
      --shapes smooth interacting u_shaped --responses pct --models glm gbm gbm_cal \
      --gamma-scales 0.5 2 --beta-scales 0.5 2 4 --spreads 0 0.5 2 --reps 3 \
      --out results/test_design/sensitivity/$pf
done
```

### 1. What individual elasticities are worth, and which learner captures it

CHF per policy at a 50% quota, mean over the 3 shapes. 'Value' is the gain lost by the
truth itself with averaged γ and β (the most individual elasticities can add); the other
columns are the gain lost by each learner (lower is better).

| Truth | Synthetic: value | GLM | GBM cal. | `eudirectlapse`: value | GLM | GBM cal. |
|---|---|---|---|---|---|---|
| default | 0.22 | 0.13 | 0.13 | 0.24 | 0.25 | **0.16** |
| jump ×0.5 | 0.08 | **0.08** | 0.11 | 0.10 | 0.27 | **0.13** |
| jump ×2 | 0.67 | 0.27 | **0.14** | 0.72 | 0.36 | **0.20** |
| slope ×0.5 | 0.18 | 0.12 | 0.13 | 0.20 | 0.27 | **0.16** |
| slope ×2 | 0.31 | 0.15 | 0.13 | 0.34 | 0.27 | **0.16** |
| slope ×4 | 0.55 | 0.20 | **0.13** | 0.62 | 0.27 | **0.16** |
| spread 0 | 0.00 | 0.10 | 0.11 | 0.00 | 0.28 | **0.11** |
| spread 0.5 | 0.07 | 0.10 | 0.11 | 0.08 | 0.26 | **0.14** |
| spread 2 | 0.49 | 0.19 | **0.14** | 0.58 | 0.28 | **0.19** |

Bold: clearly better (noise between seeds about 0.01–0.04, up to 0.14 for the GLM on
`eudirectlapse`). The raw GBM is within 0.02 of the calibrated one.

- **The value of individual elasticities depends mostly on the jump and on the spread,
  hardly on the slope.**
  - Doubling the jump triples the value (0.22 → 0.67 on synthetic data).
  - Doubling the spread more than doubles it (→ 0.49).
  - Halving the slope barely changes it (0.22 → 0.18); only a slope 4× larger matters
    (→ 0.55).
  - With amounts of at most CHF 200, who reacts to the letter at all matters more than
    who reacts to its size.
  - **For a real portfolio, the spread of the jump between segments is the number to
    pin down first.** Today's default (value about CHF 0.2 per policy) is an assumption.
- **The GBM's loss stays about constant** (0.11–0.14 on synthetic data, 0.11–0.20 on
  `eudirectlapse`) while the value grows. So it captures most of the value when the
  value is large: at jump ×2, 0.14 lost out of 0.67.
- **The GLM loses more as the effects grow**, because its linear form misses more of
  the shape. On synthetic data it is better only when there is little to learn (jump
  ×0.5, spread ≤ 0.5). On `eudirectlapse` it is worse at every level.
- **When elasticities barely differ, the individual estimates do harm.**
  - At spread 0, the regret (against the same model with averaged γ and β) is about 1
    or above: 0.95–1.6 for the GBM, and up to 4 for the GLM on `eudirectlapse`. The
    learners invent differences that are not there, and these cost as much as or more
    than what they could add.
  - At spread 0.5, the GBM's regret is still 0.7–1.0, so its individual estimates add
    almost nothing.
  - In practice, before using individual elasticities, compare them on a holdout
    against the same model with averaged γ and β (see Next).

### 2. Level of the effect

Predicted / true average churn increase, mean over shapes:

| Truth | Synthetic: GBM | GBM cal. | GLM | `eudirectlapse`: GBM | GBM cal. | GLM |
|---|---|---|---|---|---|---|
| default | 1.26 | 1.00 | 0.97 | 1.21 | 1.00 | 1.01 |
| jump ×0.5 | 1.45 | 0.98 | 1.01 | 1.35 | 0.99 | 1.00 |
| jump ×2 | 1.13 | 1.00 | 0.94 | 1.12 | 1.01 | 1.00 |
| slope ×0.5 | 1.30 | 1.00 | 0.97 | 1.23 | 1.00 | 1.00 |
| slope ×4 | 1.12 | 1.00 | 0.97 | 1.11 | 1.01 | 1.02 |
| spread 0 | 1.22 | 0.98 | 0.99 | 1.19 | 1.00 | 0.99 |
| spread 2 | 1.25 | 1.00 | 1.01 | 1.24 | 1.01 | 1.03 |

- **The GBM's overestimate is largest when the effect is small**: +35–45% at half the
  jump, +11–13% at twice the jump or four times the slope. This fits early stopping:
  α overfits before the small γ and β have converged.
- **The calibration holds at every level**: 0.97–1.02, with c between 0.69 and 0.95 and
  a standard error of 0.015–0.07 (largest for the smallest effects). The design check
  tracks the raw GBM's error at every level.
- The GLM's level is within 0.06 on average at every level.

### 3. Splitting jump and slope

The calibrated GBM's mean γ and β against the truth (mean over shapes):

- **At the default and with more spread, the split is about right** (γ and β within
  about 0.1).
- **The split leans toward the default proportions.** A small true slope is
  overestimated (β ×1.3–1.6 at slope ×0.5), a large one underestimated (β ×0.8 at slope
  ×2 or ×4, with γ ×1.1–1.3). The same happens for the jump. The total effect is right,
  so this matters only when extrapolating beyond the tested amounts.

### 4. Segments and cost

- **One calibration factor still does not fix the segments**, and the direction depends
  on the portfolio. For claimants the calibrated GBM is 1.06–1.36 on synthetic data and
  0.47–1.23 on `eudirectlapse` (mostly too low). The GLM is closer on synthetic data
  (0.92–1.15), not on `eudirectlapse` (0.71–1.45).
- **Randomizing costs more when customers react more**: CHF 0.04–0.27 per policy on
  synthetic data and 0.56–1.23 on `eudirectlapse` (0.09 and 0.78 at the default).
  On synthetic data, the yearly value of individual elasticities exceeds this cost at
  every level except spread ≤ 0.5. On `eudirectlapse` (spread ≥ 1) the cost is 1.6–6 times one year's
  value, so it pays back only over several years. The randomization also buys the level
  calibration and the design check, which this comparison leaves out.

## Results of the three-level design

**The design.** Each leakage bin sets the maximum increase in % of the premium (from 18%
for the most loss-making bins down to 6% for the most contributing, within the CHF
rules). Who gets a letter is randomized as before. Among the policies with a letter, a
random share is reduced to the minimum of CHF 50, a random share gets an amount drawn
uniformly between CHF 50 and their maximum, and the rest get the maximum. Policies whose
maximum would be below CHF 50 get no letter (14% of the synthetic portfolio).

The idea: the increase starts from the maximum, as 'go to the max' would, and the test
only reduces it. Increases at both ends of the range should help learn β, and the middle
ones serve as a check that the response is linear in ΔP.

**Setup.** Designs `levels_max` (everyone at the maximum, the reference),
`levels_min10/25/50` (10/25/50% at CHF 50) and `levels_min25_mid10/25` (25% at CHF 50,
10/25% in between), against `randomized` and `full_spread`. 100,000 policies, 3 shapes,
glm / gbm / gbm_cal, 3 seeds, synthetic and `eudirectlapse`. A second run uses curved
truths (`dp_power` 0.5 concave, 2 convex; synthetic, smooth). Files: `levels/synthetic/`,
`levels/eudirectlapse/`, `levels/curvature/`. To reproduce:

```bash
for pf in synthetic eudirectlapse; do
  uv run python scripts/run_design_study.py --portfolio $pf --n 100000 \
      --designs randomized full_spread levels_max levels_min10 levels_min25 levels_min50 \
                levels_min25_mid10 levels_min25_mid25 \
      --shapes smooth interacting u_shaped --responses pct --models glm gbm gbm_cal --reps 3 \
      --out results/test_design/levels/$pf
done
uv run python scripts/run_design_study.py --n 100000 --designs levels_min25 levels_min25_mid10 levels_min25_mid25 \
    --shapes smooth --models glm gbm_cal --dp-powers 0.5 2 --reps 3 --out results/test_design/levels/curvature
```

### 1. β is not learned better than with today's design

Calibrated GBM, mean β / true β over the 3 shapes (scatter between seeds in brackets),
and the spread of increases within a leakage bin (sd of the increase in % of the
premium, synthetic):

| Design | Synthetic | `eudirectlapse` | Spread within a bin |
|---|---|---|---|
| randomized (CHF target ± 40) | 0.97 (0.10) | 0.93 (0.10) | 3.8 pp |
| everyone at the maximum | 1.28 (0.43) | 0.89 (0.16) | 0.7 pp |
| 10% at CHF 50 | 1.14 (0.16) | 0.91 (0.13) | 1.7 pp |
| 25% at CHF 50 | 1.04 (0.18) | 1.03 (0.11) | 2.3 pp |
| 50% at CHF 50 | 1.15 (0.17) | 0.98 (0.13) | 2.6 pp |
| 25% at CHF 50, 25% in between | 1.07 (0.15) | 1.00 (0.13) | 2.3 pp |

- **A maximum in % of the premium removes the natural spread.** With a target in CHF,
  the same amount is a different percentage for each premium, so the increases in %
  vary a lot even within one bin, at no cost. With the maximum in %, everyone in a bin
  gets almost the same percentage, and β is barely identified.
- **Reductions to CHF 50 bring part of the spread back, but less than today's design**,
  even at 50%. In the contributing bins the maximum (about 6%) is close to CHF 50 (about
  4.5%), so the range there is narrow.
- **The ranking, the average effect and the calibration factor do not depend on the
  design**: gain lost 0.13–0.15 (synthetic) and 0.16–0.17 (`eudirectlapse`) CHF per
  policy for the GBM, calibrated effect 0.95–1.01, standard error of c about 0.04
  everywhere. These come mainly from comparing policies with and without a letter.

### 2. The reductions are expensive, and their cost is estimated accurately

Cost of the reductions against everyone at the maximum, CHF per policy of the portfolio
(mean over shapes and seeds):

| | 10% at CHF 50 | 25% at CHF 50 | 50% at CHF 50 | 25% at CHF 50, 10% between | 25% at CHF 50, 25% between |
|---|---|---|---|---|---|
| Synthetic, true | 2.66 | 6.59 | 13.10 | 7.89 | 9.83 |
| Synthetic, estimated | 2.68 | 6.64 | 13.16 | 7.94 | 9.88 |
| `eudirectlapse`, true | 2.01 | 5.01 | 10.05 | 6.01 | 7.51 |
| `eudirectlapse`, estimated | 2.00 | 4.99 | 9.99 | 5.98 | 7.47 |

- With customers this inelastic, almost all of the revenue given up is lost; little
  churn is avoided.
- **The estimate from the fitted model is close to the true cost**: within 1.5% for
  the calibrated GBM, within 3% for every learner, also under curved truths. The cost lies inside the tested range, so it
  needs no extrapolation. A pricing team can therefore compute the cost of such a design
  after the test, and before it with assumed parameters.
- For comparison: randomizing amounts within bins today costs CHF 0.1–0.8 per policy.

### 3. Curvature cannot be detected at these elasticities, and does not matter

The check compares observed with predicted churn per level, within the randomized bins
(`lin_z_*`, in standard errors). Two runs test it:

- **Main sweep, straight-line truth:** the middle level has nothing to find. This run
  tests for false alarms.
- **Curvature run, curved truths** (`dp_power` 0.5 concave, 2 convex): this run tests
  detection.

**Even a perfect model could not see the curvature.** How far the true churn at the
middle amounts departs from the straight line through the two ends (CHF 50 and the
maximum), against the noise at the middle level (about 9,000 policies, 25% at CHF 50 and
25% in between):

| Truth | Churn at CHF 50 → at the maximum | Middle departs from the line by | Noise (se) | Expected z with a perfect model |
|---|---|---|---|---|
| Realistic slope, concave | 11.9% → 12.3% | +0.02 points | 0.34 points | +0.1 |
| Realistic slope, convex | 11.5% → 12.8% | −0.12 points | 0.33 points | −0.4 |
| Slope ×10, concave | 19.6% → 25.7% | +0.20 points | 0.41 points | +0.5 |
| Slope ×10, convex | 14.0% → 32.8% | −1.91 points | 0.39 points | −4.9 |

- **At realistic slopes, the whole curve between CHF 50 and the maximum rises by only
  0.4–1.3 points of churn**, so a bend in it can only be a fraction of that, far below
  the noise. Detecting the convex case would need about 25 times as many policies in
  the middle group. The fitted models agree: the middle level's z-score is about the
  same for concave, straight and convex truths (calibrated GBM 1.5–1.8, GLM 0.3–0.7).
- **For the same reason it does not matter for decisions**: a bend of at most about 0.1
  points leaves a straight line just as good inside the tested range.
- **With a steep slope the check works** for a convex truth (z ≈ −5 to −6, tested in
  `tests/test_evaluate_design.py`). A concave truth stays hard to detect, because it
  rises steeply right after zero and the jump γ absorbs most of that.
- **False alarms with the GBM**, even when the truth is straight: z ≈ +2.8 at CHF 50
  (calibrated GBM) and −4.6 at the maximum (raw GBM). The per-level residuals mix
  curvature with the model's own level errors. A contrast of the middle against the
  line through the two ends would remove these; at these elasticities there is nothing
  to detect, so it is not built.

### 4. Reading

- **Under the assumed (realistic) elasticities, the three-level design does not pay
  off**: it costs CHF 2–13 per policy and learns β no better than today's design, which
  costs under CHF 1.
- **The cheapest variation in % comes from a CHF amount applied to different premiums,
  plus a small random band.** If the business wants to start from the maximum, a small
  random band below a maximum in CHF gives the same information cheaply.
- The idea would pay off in a more elastic market, where curvature and the choice of
  amount matter.

### Next

- **Holdout check for individual elasticities:** compare the model with the same model
  using averaged γ and β, so a team can tell whether the estimated differences are real.
- **Tune the network's shrinkage** before drawing conclusions about it.
- Possibly **calibration per segment** (shrunk toward one c), to fix the GBM's
  remaining segment biases.

## Open points

- The exact production curves for coverage and amount.
- Unit of randomization: customer or policy, if customers hold several policies.
- Churn definition: no renewal at the due date, or a cancellation within a window after
  the letter.
- Reactive jokers: the observed churn is net of retention offers. A change in the
  joker practice changes the elasticities, so they would have to be re-learned.
- Portfolio size of a real test (see 'Results of the portfolio-size sweep' for what
  each size allows).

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
