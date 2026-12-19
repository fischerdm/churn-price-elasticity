# Study: churn models and A/B test design under optimized pricing

**Status: plan.** Nothing here is implemented yet. Values marked *(assumed)* are
placeholders until real portfolio figures are available.

## Question

A motor retail portfolio is repriced once a year by an optimizer that uses last
year's elasticity model. The data this produces are far from an experiment. Two
questions:

1. How well do the three learners (GLM, GBM, network) estimate the churn response
   from such data, with and without test data?
2. What must a price test look like to give good results, at an acceptable
   cost? Unrealistic designs are included as reference points.

'Good enough' is judged by the decisions the model leads to, not by fit.

## The setting we simulate

**Portfolio.** One renewal year.
- Actual premium AP (average CHF 1,000–1,200)
- Technical premium TP
- Leakage L = AP − TP; positive means the contract contributes
- Claim history, competitor premium, demographics

**Increase rules**, in CHF:
- I ∈ {0} ∪ [50, min(0.2·AP, 200)]
- An increase below CHF 50 becomes 0, because the letter is not worth sending. If 50 is
  more than 20% of the premium, the increase is 0.
- No decreases.
- The CHF 200 limit binds for premiums above CHF 1,000.

**Optimizer.**
- Policies fall into 20 leakage bins.
- Per bin, a step function set by judgment fixes the share of policies increased and
  the CHF amount. These are inputs to the simulation.
- Within a bin, the policies ranked most inelastic by last year's model get the
  increase.

So the model only has to **rank** policies within bins. β's overall scale does not
affect the decision.

**Gain of an increase**, against the counterfactual of no increase and no letter:

$$
\text{gain} = E[\Delta L \mid I] - E[\Delta L \mid 0] = (1 - p_{\text{inc}})\,I - (p_{\text{inc}} - p_0)\,L
$$

**Tests already in use** (details to follow):
- **Control group.** It is drawn after the optimizer has run: a random set of the
  policies it **selected** for an increase gets none. It therefore measures churn
  without a letter for exactly those policies, the counterfactual for the selected
  group. Compared with the selected policies that were increased, it gives the
  effect of the increase among the selected, free of selection bias.
- **Variation of ±s on the increase** among the increased policies. Only −s is
  possible at the cap. It randomizes how much, not whether, so it informs the slope
  β around each bin's amount.
- Neither covers the policies that were **not** selected. For them the effect is
  always extrapolated.

## Data

Company data cannot be used. Two sources:

- **Fully simulated portfolios**, as in the existing scenario sweep.
- **Semi-synthetic, on `eudirectlapse`.** Take its real policies and features as the
  portfolio, then simulate the truth, last year's model, the optimizer and the tests on
  top. The data's own columns fit the setting:
  - `prem_last` as AP
  - `prem_pure` as TP, so leakage = `prem_last` − `prem_pure`
  - `prem_market` as the competitor premium

  This keeps a realistic mix of features while the truth stays known. Premiums are in
  EUR, so the CHF rules (minimum 50, cap 200) are applied on the same numbers or
  rescaled; to be decided.

The dataset's observed churn cannot serve as the truth. Its prices were not set by this
optimizer, and real data never reveal the true α, γ and β.

## Truth

$$
\eta = \alpha(X) + \gamma(X)\cdot\mathbb{1}[I > 0] + \beta(X)\cdot \Delta P,
\qquad \gamma(X) \ge 0,\ \beta(X) > 0
$$

- γ is the jump from receiving a letter at all. β is the slope in the size of the
  increase. In the portfolio the jump is clear and the slope flat: customers are very
  inelastic.
- Two variants: customers react to the **percentage** (ΔP = I / AP) or to the **CHF
  amount**. Which holds is unknown, so both are simulated.
- α, γ and β depend on claim history, competitiveness (AP against the competitor
  premium), tenure and age, and include interactions. An optional driver missing from
  X adds hidden confounding.
- Levels *(assumed)*: base churn of about 8–10%, a letter raises churn by a few
  points, and the slope is small. To be replaced by real figures.

## Last year's model

A controlled distortion of the truth, so that how wrong it is becomes a setting:
- its **rank correlation** with the true sensitivity (for example 0.9, 0.6, 0.3)
- **pattern errors**, such as a missing interaction with competitiveness

The optimizer ranks by this model's β̂ only, as in production.

## Test designs

| Code | Design | Notes |
|---|---|---|
| D0 | No test | Status quo |
| D1 | Current: random control group (no letter) plus ±s on the increase, one-sided at the cap | To be matched to the actual setup |
| D2 | Randomization in a band around each bin's cutoff, of whether and how much, on **both** sides of the cutoff | A 'tie-breaker' design; cheap, because the model sees these policies as near-equal. Unlike D1, it also randomizes policies that would not have been selected. |
| D3 | Exploration sample: random letter or none, random amount within the rules, across the whole portfolio | Does not depend on the optimizer, so it still serves if the optimizer changes |
| D4 | Purely random increases for everyone | Unrealistic upper bound |

Settings to vary:
- shares (counting only policies whose treatment deviates from the plan)
- band width and s
- how a fixed budget is split between D2 and D3

The **test cost** is the gain lost in the test year against the optimizer's plan,
measured with the truth.

## Estimators

- GLM, GBM and network, each with the jump term γ(X), and all with monotonicity by
  construction.
- Test data enter the fit together with the observational data.
- A single scale factor c (`ABCalibrated`) does not change the ranking, so it is kept
  only as a check.

## Metrics

- **Ranking regret.**
  - Re-run the optimizer with the same step function and the new model's ranking, once
    ranked by β̂ (as today) and once by the predicted gain.
  - Regret = (G_true − G_model) / (G_true − G_random), where G is the total true gain
    from ranking by the truth, by the model, or at random within bins.
  - 0 is perfect; 1 is no better than a random choice within bins.
- **Precision per bin**: the share of selected policies that truly belong among the
  best.
- **Bias of γ and β per segment**: claimants, uncompetitive policies, policies at the
  cap, loss-making policies.
- **Net value of a test**: the gain recovered next year minus the test cost.
- **Experimental check**, usable on real data: per bin, the model's predicted churn
  increase against the difference observed between randomized groups.

## Expectations to test

1. **Without a test, the learners inherit last year's ranking errors.** Selection within
   a bin is deterministic, so for many X only one outcome is ever seen. Causal inference
   calls this a lack of overlap.
2. **D1 identifies the effect only among the selected.** The control group and the ±s
   variation say nothing about the non-selected. So ranking errors near each bin's
   cutoff persist: elastic policies that were wrongly selected are seen, but
   inelastic policies that were wrongly left out are not.
3. **For the current optimizer, D2 gives the most regret reduction per CHF of test cost.**
   D3 is what makes the model carry over to a different optimizer.
4. **The %-or-CHF question needs randomized amounts.** It can only be answered if the
   amount is randomized independently of the premium.

## Implementation steps

1. Simulator for this setting: portfolio, truth with jump, last year's model, binned
   optimizer, test designs D0–D4.
2. The jump term γ(X) in the three learners, with tests.
3. Evaluation: ranking regret, precision per bin, test cost, net value, the
   experimental check.
4. Sweep script and results in this folder.

## Out of scope

- Effects over several years, such as policies that cancel after repeated increases.
  The one-year view therefore understates the long-run response.
- Improving the optimizer itself.

## Open points

- The exact current test design (D1).
- Real figures: portfolio size, churn level, jump size, step function per bin.
