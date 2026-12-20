# Test-design sweep

Portfolio: synthetic, 100,000 policies per training portfolio. Models: glm, gbm (with the jump term, dP = pct). Means over 3 repetitions. See `churn.evaluate_design` for the metric definitions.

| shape | response_true | design | model | cost_per_policy | gamma_ratio_all | beta_ratio_all | effect_ratio_all | effect_ratio_loss_making | effect_ratio_cap_200 | regret_q25 | regret_q50 | regret_q75 | gain_lost_q50 | elasticity_value_q50 | precision_q25 | precision_q50 | spearman_within_bins | check_ratio | check_ratio_se | check_pred_vs_true | response_correct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| smooth | pct | randomized | glm | 0.094 | 0.790 | 1.743 | 0.977 | 0.998 | 0.996 | 0.502 | 0.475 | 0.408 | 0.102 | 0.062 | 0.804 | 0.886 | 0.919 | 0.974 | 0.053 | 0.984 | 1.000 |
| smooth | pct | randomized | gbm | 0.094 | 1.221 | 1.122 | 1.257 | 1.350 | 1.305 | 0.693 | 0.506 | 0.404 | 0.093 | 0.062 | 0.806 | 0.909 | 0.940 | 1.246 | 0.068 | 1.258 | 0.667 |
| smooth | pct | no_spread | glm | 0.153 | 0.658 | 2.417 | 0.981 | 1.010 | 1.004 | 0.463 | 0.424 | 0.351 | 0.097 | 0.062 | 0.808 | 0.887 | 0.918 | 0.976 | 0.054 | 0.980 | 0.667 |
| smooth | pct | no_spread | gbm | 0.153 | 1.155 | 1.344 | 1.247 | 1.362 | 1.303 | 0.703 | 0.490 | 0.444 | 0.089 | 0.062 | 0.808 | 0.912 | 0.941 | 1.246 | 0.069 | 1.250 | 0.667 |
| smooth | pct | full_spread | glm | 1.006 | 0.879 | 1.205 | 0.978 | 1.014 | 1.001 | 0.578 | 0.616 | 0.628 | 0.129 | 0.062 | 0.785 | 0.872 | 0.908 | 0.976 | 0.052 | 0.986 | 0.667 |
| smooth | pct | full_spread | gbm | 1.006 | 1.238 | 1.124 | 1.281 | 1.413 | 1.331 | 0.801 | 0.576 | 0.515 | 0.100 | 0.062 | 0.785 | 0.899 | 0.927 | 1.276 | 0.068 | 1.287 | 0.667 |
| smooth | chf | randomized | glm | 0.102 | 0.836 |  | 0.982 | 1.015 | 1.006 | 0.496 | 0.445 | 0.374 | 0.096 | 0.070 | 0.800 | 0.890 | 0.924 | 0.982 | 0.055 | 0.987 | 0.333 |
| smooth | chf | randomized | gbm | 0.102 | 1.222 |  | 1.278 | 1.370 | 1.299 | 0.758 | 0.546 | 0.566 | 0.093 | 0.070 | 0.800 | 0.909 | 0.935 | 1.276 | 0.071 | 1.282 | 0.667 |
| smooth | chf | no_spread | glm | 0.158 | 0.739 |  | 0.993 | 1.022 | 1.022 | 0.451 | 0.384 | 0.301 | 0.089 | 0.070 | 0.807 | 0.894 | 0.927 | 0.987 | 0.055 | 0.992 | 0.667 |
| smooth | chf | no_spread | gbm | 0.158 | 1.221 |  | 1.254 | 1.349 | 1.286 | 0.735 | 0.534 | 0.445 | 0.091 | 0.070 | 0.812 | 0.911 | 0.940 | 1.250 | 0.070 | 1.255 | 0.333 |
| smooth | chf | full_spread | glm | 1.048 | 0.867 |  | 0.981 | 1.025 | 1.002 | 0.553 | 0.595 | 0.606 | 0.125 | 0.070 | 0.786 | 0.874 | 0.909 | 0.979 | 0.053 | 0.986 | 1.000 |
| smooth | chf | full_spread | gbm | 1.048 | 1.239 |  | 1.265 | 1.368 | 1.280 | 0.739 | 0.517 | 0.457 | 0.091 | 0.070 | 0.795 | 0.912 | 0.936 | 1.249 | 0.067 | 1.257 | 0.333 |
