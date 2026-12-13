# Debiasing by residualizing dP: a negative result

**Question.** Does fitting the α/β learners on dP − m(X), with m(X) = E[dP | X]
cross-fitted, reduce the β bias in weakly identified scenarios? The wrapper is
`churn.models.debiased.Debiased`.

**Setup.** `low_variation` and `strong_confounding`, 8 repetitions each,
20,000 policies per training portfolio. Reproduce with:

```bash
uv run python scripts/run_scenarios.py --scenarios low_variation strong_confounding --reps 8 --no-dml \
    --models alpha_beta_net alpha_beta_net_debiased glm_softplus glm_softplus_debiased \
             gbm_softplus gbm_softplus_debiased --out results/debiasing
```

(`residualized_dP.csv` holds one row per run; `se` below is the standard error
of the mean over the 8 repetitions.)

| scenario | model | ame_rel_err | se | beta_mean_ratio | corr_beta | beta_rel_rmse | nonmonotone_share |
|---|---|---|---|---|---|---|---|
| low_variation | alpha_beta_net | 0.576 | 0.062 | 1.519 | 0.703 | 0.579 | 0.000 |
| low_variation | alpha_beta_net_debiased | 0.413 | 0.066 | 1.392 | 0.357 | 0.562 | 0.000 |
| low_variation | glm_softplus | 0.193 | 0.067 | 1.086 | 0.762 | 0.465 | 0.000 |
| low_variation | glm_softplus_debiased | 0.021 | 0.085 | 0.981 | 0.244 | 0.812 | 0.000 |
| low_variation | gbm_softplus | 0.789 | 0.036 | 1.629 | 0.470 | 0.815 | 0.000 |
| low_variation | gbm_softplus_debiased | 1.565 | 0.100 | 2.133 | 0.253 | 1.815 | 0.000 |
| strong_confounding | alpha_beta_net | 0.167 | 0.040 | 1.178 | 0.805 | 0.347 | 0.000 |
| strong_confounding | alpha_beta_net_debiased | 0.148 | 0.038 | 1.113 | 0.420 | 0.367 | 0.000 |
| strong_confounding | glm_softplus | 0.157 | 0.031 | 1.117 | 0.928 | 0.192 | 0.000 |
| strong_confounding | glm_softplus_debiased | -0.030 | 0.032 | 0.966 | 0.326 | 0.503 | 0.000 |
| strong_confounding | gbm_softplus | 0.002 | 0.012 | 1.044 | 0.407 | 0.354 | 0.000 |
| strong_confounding | gbm_softplus_debiased | 0.652 | 0.030 | 1.418 | 0.294 | 0.891 | 0.000 |

**Findings.**

- The bias without debiasing is real, not noise: the network overestimates the
  average effect by +58% ± 6% in `low_variation`, the softplus GBM by +79% ± 4%.
- Residualizing lowers the average bias of the network and the softplus GLM,
  but only by flattening β: its correlation with the true β roughly halves for
  every learner. With little residual price variation, β can hardly vary across
  policies and is shrunk toward a constant.
- For the softplus GBM it is worse on every metric.
- Monotonicity is kept throughout (0% decreasing curves).

**Likely reasons.** After residualizing, the learner's level has to absorb
β(X)·m(X), which is not linear for the GLM; recovering α = a − β·m multiplies β
errors by m, which is large exactly where X predicts dP well; and on the logit
scale residualizing is only an approximation of the double-ML argument.

**Decision.** Not used by default. The wrapper stays in the code as a documented
negative result.
