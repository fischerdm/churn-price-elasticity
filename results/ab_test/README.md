# Using A/B price tests: calibrating β's scale

**Question.** A share of renewals gets a randomized price arm (−5%, 0, +5%) on
top of the tariff. Can this test data correct the bias in β that observational
data cannot, including bias from confounders missing from X?

**Strategies** (`churn.models.ab_calibrated`), each for the network, the
softplus GLM and the softplus GBM:

- *(none)*: fit on all data and ignore the test flag (as before)
- `_ab`: fit on all data, then estimate one factor c > 0 for β from the test
  arms only, and rotate each curve around the typical tariff price. Keeps
  monotonicity and the ranking of policies.
- `_abshrink`: as `_ab`, with log c shrunk toward 0 in proportion to its
  standard error (prior sd 0.3)
- `_testonly`: fit on the test policies only, with their total ΔP (so still
  mostly tariff-driven, confounded variation)

The method is explained in [APPROACH.md](../../APPROACH.md), 'Using A/B price
tests'.

**Metric.** `regret`: each policy's price change is optimized on a grid from
−15% to +25%, maximizing (1 − p)·(margin + retention value + ΔP), once with the
model's curve and once with the true one. Regret is the share of the
achievable gain over 'no change' lost by using the model (0 = perfect,
1 = no better than no change). It is a deliberately simple stand-in for a
pricing team's optimizer (`churn.evaluate.decision_regret`).

**Setup.** 20,000 policies per training portfolio, 2 repetitions, test shares
of 7.5% and 30%. Reproduce with:

```bash
uv run python scripts/run_scenarios.py --test-share 0.075 --reps 2 --no-dml \
    --scenarios baseline low_variation tariff_steps unobserved_confounding u_shaped_beta \
    --models alpha_beta_net alpha_beta_net_ab alpha_beta_net_abshrink alpha_beta_net_testonly \
             glm_softplus glm_softplus_ab glm_softplus_abshrink glm_softplus_testonly \
             gbm_softplus gbm_softplus_ab gbm_softplus_abshrink gbm_softplus_testonly gbm_monotone \
    --out results/ab_test
```

(and again with `--test-share 0.3`; the files here were renamed per share).

**Regret, test share 7.5% (about 1,500 test policies)**

| model | `baseline` | `low_variation` | `unobserved_confounding` | `u_shaped_beta` | `tariff_steps` |
|---|---|---|---|---|---|
| alpha_beta_net | 0.14 | 0.44 | 0.94 | 0.51 | 0.17 |
| alpha_beta_net_ab | 0.36 | 0.67 | 0.55 | 0.71 | 0.31 |
| alpha_beta_net_abshrink | 0.23 | 0.43 | 0.62 | 0.58 | 0.23 |
| alpha_beta_net_testonly | 0.48 | 0.68 | 0.84 | 1.08 | 0.40 |
| glm_softplus | 0.15 | 0.26 | 0.96 | 0.70 | 0.04 |
| glm_softplus_ab | 0.21 | 0.28 | 0.47 | 0.81 | 0.28 |
| glm_softplus_abshrink | 0.17 | 0.25 | 0.63 | 0.75 | 0.10 |
| glm_softplus_testonly | 0.41 | 1.26 | 0.90 | 1.03 | 0.23 |
| gbm_softplus | 0.17 | 0.62 | 0.75 | 0.19 | 0.08 |
| gbm_softplus_ab | 0.30 | 0.59 | 0.55 | 0.33 | 0.27 |
| gbm_softplus_abshrink | 0.21 | 0.60 | 0.55 | 0.23 | 0.12 |
| gbm_softplus_testonly | 0.63 | 1.04 | 0.85 | 0.66 | 0.12 |
| gbm_monotone | 0.35 | 0.42 | 1.30 | 0.41 | 0.06 |

**Regret, test share 30.0% (about 6,000 test policies)**

| model | `baseline` | `low_variation` | `unobserved_confounding` | `u_shaped_beta` | `tariff_steps` |
|---|---|---|---|---|---|
| alpha_beta_net | 0.12 | 0.28 | 0.89 | 0.51 | 0.13 |
| alpha_beta_net_ab | 0.12 | 0.24 | 0.48 | 0.52 | 0.06 |
| alpha_beta_net_abshrink | 0.12 | 0.23 | 0.57 | 0.51 | 0.11 |
| alpha_beta_net_testonly | 0.47 | 0.56 | 0.81 | 0.92 | 0.18 |
| glm_softplus | 0.14 | 0.23 | 0.92 | 0.70 | 0.06 |
| glm_softplus_ab | 0.16 | 0.26 | 0.60 | 0.70 | 0.05 |
| glm_softplus_abshrink | 0.15 | 0.25 | 0.68 | 0.70 | 0.06 |
| glm_softplus_testonly | 0.16 | 0.28 | 0.87 | 0.73 | 0.05 |
| gbm_softplus | 0.16 | 0.51 | 0.72 | 0.18 | 0.08 |
| gbm_softplus_ab | 0.15 | 0.36 | 0.49 | 0.18 | 0.09 |
| gbm_softplus_abshrink | 0.15 | 0.38 | 0.55 | 0.18 | 0.08 |
| gbm_softplus_testonly | 0.32 | 0.56 | 0.83 | 0.41 | 0.07 |
| gbm_monotone | 0.31 | 0.42 | 1.21 | 0.37 | 0.06 |

**Findings.**

- **Hidden confounding becomes fixable.** In `unobserved_confounding`, every
  observational model is close to useless for pricing (regret 0.75–1.30; β
  about half the true value). Calibration roughly halves the regret, to about
  0.5, with either test size. No observational method can do this.
- **Test size decides whether calibration helps.** With about 1,500 test
  policies, c scatters by about ±35% (its standard error, `ab_c_se`, says so).
  Calibration then adds noise where the model was fine: in `baseline`, the
  network's regret rises from 0.14 to 0.36. With about 6,000 test policies it
  is harmless where the model was fine and helps where it was biased
  (`low_variation`: softplus GBM 0.51 → 0.36).
- **Shrinkage is a safety net for small tests.** It limits the damage when c is
  noisy, at the cost of part of the gain under hidden confounding.
- **Test data alone is not enough.** `_testonly` is worst almost everywhere: too
  few policies to learn β's pattern, and its ΔP is still mostly the confounded
  tariff change, so it does not fix hidden confounding either (regret 0.81–0.90
  in `unobserved_confounding`).
- **Tariff steps remain unsolved.** ±5% arms around price changes of up to
  +100% give a very uncertain c (standard error up to 1.8). Regret looks small
  there only because the optimal price sits at the +25% bound for most
  policies, so the metric is insensitive in this scenario.
- **Tests help even without calibration:** the randomized arms add price
  variation. With a 30% test, the network's regret in `low_variation` is 0.28
  before any calibration, against 0.44 with 7.5%.

With 2 repetitions, differences below about 0.05 in regret are noise.
