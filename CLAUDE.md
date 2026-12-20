# CLAUDE.md

Guidance for Claude Code in this repo. The method is described in [APPROACH.md](APPROACH.md),
usage in [README.md](README.md). Read APPROACH.md before changing a model.

## Goal

A reusable method for pricing teams: monotone churn-probability curves vs. price change
(ΔP), validated across simulated scenarios. `eudirectlapse` is one example dataset, not
the target.

## Non-negotiables

- **Monotonicity is guaranteed by construction.** Churn probability must be non-decreasing
  in ΔP for every policy. Never trade this for lower bias. A debiasing idea is only
  acceptable if it keeps the structure η = α(X) + β(X)·ΔP with β > 0 (softplus).
  Approved extension: a jump for receiving an increase letter at all,
  η = α(X) + γ(X)·1[ΔP > 0] + β(X)·ΔP with γ ≥ 0 (softplus); see
  `results/test_design/`.
- **ΔP never enters the trunk.** ΔP appears only as the multiplier of β (and,
  with the jump, through 1[ΔP > 0] as the multiplier of γ). Watch for hidden
  leakage: at most one premium level in X (see APPROACH.md, 'Critical rule').
- **Causal ML (DML etc.) is a check, not the core.** Use it to sanity-check the α/β
  results (e.g. average effects), and explain it plainly.
- **Flag large β biases.** β feeds tariff optimization, so report bias per scenario
  rather than only aggregate fit, and judge models by `regret` (the profit lost when
  prices are optimized with the model), not only by fit.

## What we have learned (don't redo)

- No learner wins everywhere: the softplus GLM is best when β is close to linear in X,
  the softplus GBM when β is non-linear (see `results/scenario_sweep.md`).
- Residualizing ΔP (`models/debiased.py`) does not fix β's bias: it flattens β across
  policies. Documented negative result in `results/debiasing/`.
- Confounders missing from X cannot be fixed with observational data, DML included.
  A/B price-test data can: `ABCalibrated` corrects β's scale from the randomized arms.
  It only helps when the test has enough policies; check `c_se_` (`results/ab_test/`).
- With the jump term, splitting γ from a small β is noisy even under randomization:
  at 100k policies the mean β scatters by about 2× between seeds, at 400k by about
  20%. Judge such fits over several seeds, never one.
- With the jump term, early-stopping learners (GBM, network) stay near their starting
  values: a fixed start biased β by up to 4×. They start from `models/_start.py`
  (α linear in X, constant γ and β); keep that start adjusted for X, because the
  unadjusted fit is confounded and can pin β at zero, where the softplus is flat.
- For learning β in the increase design, a CHF target with a small random band is
  enough: the same CHF amount is a different % for each premium, which gives variation
  for free. A maximum in % per bin removes it, and reducing increases to CHF 50 costs
  CHF 2–13 per policy without learning β better (`results/test_design/`, three-level
  design). At realistic slopes curvature in ΔP is undetectable and irrelevant.

## Terminology

Say 'churn' everywhere (code, docs, plots). Use 'lapse' only for names that come from the
dataset itself (e.g. `eudirectlapse`, its column names).

## Commands

```bash
uv sync                                            # install (Python 3.11, see .python-version)
uv run pytest                                      # all tests
uv run python scripts/run_scenarios.py --reps 2    # scenario sweep → results/scenario_sweep.{csv,md}
uv run python scripts/run_scenarios.py --scenarios baseline tariff_steps --models alpha_beta_net --no-dml
uv run python scripts/run_scenarios.py --test-share 0.075 --models glm_softplus glm_softplus_ab   # with an A/B test
uv run python scripts/run_design_study.py --designs randomized deterministic r_inf --reps 2   # test-design study
uv run python scripts/run_design_study.py --designs randomized --gamma-scales 0.5 2 --spreads 0 2   # sensitivity to the truth levels
uv run python scripts/run_design_study.py --designs levels_max levels_min25_mid25 --dp-powers 0.5 2   # three-level design, curved truths
```

Intel macOS pins torch 2.2.2 and numpy<2 (see pyproject.toml); don't bump these.
PyTorch and LightGBM must never load in the same process (OpenMP clash): import lightgbm
only inside `fit`/`predict`, fit LightGBM models in tests via `churn.isolation.run_isolated`,
and keep such test modules and scripts free of module-level torch imports (scripts use
`LazyFactory` for models).

## Layout

- `src/churn/models/`: the α/β structure with three learners, `alpha_beta_net.py` (network),
  `glm_softplus.py`, `gbm_softplus.py` (LightGBM), each with an optional jump term
  (`jump=True`, `predict_components` → α, γ, β; starts from `_start.py`); baselines `glm.py`, `gbm_monotone.py`;
  wrappers for any learner, `ab_calibrated.py` (A/B test calibration), `effect_calibrated.py`
  (size of the churn effect from a randomized increase design, keeps α) and `debiased.py`
  (negative result)
- `src/churn/isolation.py`: run work in a fresh process (PyTorch/LightGBM separation)
- `src/churn/simulate.py`: scenario generator (`SCENARIOS`) with known true α/β; optional
  A/B test arms (`test_share`)
- `src/churn/simulate_design.py`: one renewal under a leakage-driven, randomized
  increase design (CHF rules, true α/γ/β with a letter jump, % or CHF response,
  adjustable levels, spread and curvature; three-level designs `levels_*`);
  synthetic or `eudirectlapse`-based portfolios (`results/test_design/`)
- `src/churn/evaluate_design.py`: metrics for the test-design study (recovery per
  segment, effect calibration, ranking regret within leakage bins, design cost, a
  design-based check that also works on real data; for three-level designs a
  linearity check and the reduction cost); `scripts/run_design_study.py`
- `src/churn/evaluate.py`: multi-model sweep, metrics including `regret`
- `src/churn/dml_check.py`: DML plausibility check
- `src/churn/diagnostics.py`, `src/churn/data.py`: identification checks, data loading
- `results/`: committed sweep outputs, one subfolder with a README per study; regenerate
  them when model behaviour changes

## Workflow

- One feature branch per modeling approach (`feature/<approach>`), never work on main.
- Add or extend tests in `tests/` with every model change; all tests pass before a PR.
- When a step is finished: update README/results if affected, then commit and open a PR.
