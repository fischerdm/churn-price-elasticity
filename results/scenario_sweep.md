# Scenario sweep: alpha/beta network

Means over 2 repetitions per scenario. See `churn.evaluate` for the metric definitions.

| scenario | model | churn_rate | ident_r2 | curve_mae | ame_true | ame_rel_err | corr_alpha | corr_beta | beta_rel_rmse | beta_mean_ratio | log_loss | auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | alpha_beta_net | 0.122 | 0.177 | 0.024 | 0.063 | -0.014 | 0.871 | 0.869 | 0.191 | 0.962 | 0.340 | 0.712 |
| randomized | alpha_beta_net | 0.123 | -0.027 | 0.020 | 0.066 | -0.017 | 0.912 | 0.867 | 0.178 | 0.983 | 0.351 | 0.684 |
| strong_confounding | alpha_beta_net | 0.123 | 0.930 | 0.052 | 0.055 | 0.111 | 0.741 | 0.849 | 0.319 | 1.114 | 0.315 | 0.770 |
| low_variation | alpha_beta_net | 0.112 | 0.855 | 0.027 | 0.063 | 0.427 | 0.845 | 0.721 | 0.454 | 1.380 | 0.343 | 0.670 |
| tariff_steps | alpha_beta_net | 0.141 | 0.810 | 0.060 | 0.020 | 0.661 | 0.968 | 0.436 | 0.702 | 1.547 | 0.388 | 0.658 |
| unobserved_confounding | alpha_beta_net | 0.128 | 0.142 | 0.063 | 0.064 | -0.449 | 0.529 | 0.839 | 0.517 | 0.527 | 0.357 | 0.679 |
| constant_beta | alpha_beta_net | 0.120 | 0.177 | 0.020 | 0.056 | 0.005 | 0.892 |  | 0.118 | 0.942 | 0.343 | 0.694 |
| segment_beta | alpha_beta_net | 0.120 | 0.177 | 0.023 | 0.056 | -0.010 | 0.899 | 0.812 | 0.270 | 0.983 | 0.338 | 0.711 |
| wide_beta | alpha_beta_net | 0.120 | 0.177 | 0.018 | 0.048 | 0.034 | 0.909 | 0.972 | 0.349 | 1.018 | 0.330 | 0.712 |
| small_n | alpha_beta_net | 0.115 | 0.102 | 0.041 | 0.063 | -0.025 | 0.625 | 0.702 | 0.268 | 1.004 | 0.349 | 0.687 |
| rare_churn | alpha_beta_net | 0.041 | 0.177 | 0.014 | 0.027 | 0.103 | 0.787 | 0.791 | 0.280 | 1.113 | 0.162 | 0.709 |
| asymmetric | alpha_beta_net | 0.129 | 0.177 | 0.028 | 0.058 | -0.120 | 0.881 | 0.791 |  |  | 0.361 | 0.686 |
| threshold | alpha_beta_net | 0.118 | 0.177 | 0.025 | 0.045 | -0.150 | 0.902 | 0.739 |  |  | 0.349 | 0.665 |
| saturating | alpha_beta_net | 0.117 | 0.177 | 0.022 | 0.047 | 0.109 | 0.894 | 0.887 |  |  | 0.338 | 0.696 |
