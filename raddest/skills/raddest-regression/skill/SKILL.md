---
name: raddest-regression
description: Regress y on x with realistic observational errors, non-Gaussian distributions, and nonlinear relations using the raddest package (JAX-based). Use when fitting a relation between two measured quantities whose values AND errors both scatter, when errors convolve through a nonlinearity, or when asked to use raddest, FlowVI, or any raddest regressor class (LogLinearML, LinearML, PiecewiseLogLinearML, SaturatedLogLinearML, LogLinearStudentTML, LogLinearKS, LinearKS, LogLinearEnergyPT, LogLinearEnergyGrad), or to pick between likelihood, KS-grid, and energy-distance fitting for such data.
---

# raddest Regression

## Role

You fit a y-versus-x relation to astronomical-style data where each point carries an observational error on both axes and the intrinsic distribution matters. The raddest package models each variable's joint (value, error) distribution with a normalizing flow (FlowVI), then fits a conditional relation on top. Your job: structure the data, fit the flows, choose the fitting method deliberately, fit, and evaluate.

## Hard Rules

1. **Two flows before any regressor.** Every regressor needs an xflow and a yflow, each a FlowVI fitted to that variable's (value, error) pairs. An unfitted flow passed to a regressor is a defect.
2. **Never fit a method because it is first in a list.** Pick per the decision table below; the families differ in what they assume and what they cost.
3. **Fix the seed whenever a result must be reproducible.** Every regressor takes its `seed` at construction (`LogLinearML(xflow, yflow, seed=0)`, `LogLinearEnergyPT(..., seed=0)`, `LogLinearEnergyGrad(..., seed=0)`, the KS grid regressors too): it is the one authority over the regressor's randomness — `fit`, `covariance`, `bootstrap`, `confidence_set`, the ML integration design, and the default of `sample`/`ks_test`/`energy_test` all derive from it, so one regressor repeats itself and `fit` takes no seed. Built without a seed, a regressor draws one at construction (recorded as `seed`), so two such regressors differ. `FlowVI.fit`, `FlowVI.sample`, and the flow sampling still take `seed` per call, None meaning fresh. Examples and tests always pass a seed.

## Data Requirements

Four equal-length 1D arrays per dataset: `x_obs`, `x_err`, `y_obs`, `y_err` (observed values and their per-point observational errors). The underlying model assumes each observed value is the true value plus Gaussian noise of the given error, with the true values drawn from the flow-modeled intrinsic distribution.

## Workflow

1. Collect the four arrays; confirm equal lengths and non-negative errors.
2. Fit the two flows — one FlowVI per variable (recipe in `references/method-guide.md` §1). `FlowVI.fit` prechecks the data by default and warns: a warning naming `variance_too_small` means the errors are larger than the scatter of the values they should explain, and no flow will pass its goodness-of-fit test on such data — fix the columns (or pass `precheck_action='raise'` to stop) before fitting anything on top.
3. Choose the fitting family with the decision table.
4. Fit; for likelihood fits also obtain the covariance (`fit` returns it); for grid families read the weighted mean and std it returns.
5. Evaluate: run `ks_test` or `energy_test` on the fitted model at the fitted parameters — these are the package's goodness-of-fit tests (there is no separate one); a good fit is not rejected — for `energy_test` a small p-value is overfitting when `overfit` is True and a misfit when it is False — and comparing p-values between candidate parameter sets is more informative than one absolute number. For a verdict rather than a comparison, `ks_test(..., permutations=200)` gives the exact permutation p-value (the default is `ndtest`'s analytic approximation, a ranking).
6. Report parameters with their standard deviations, the method used, and the evaluation p-value.

## Decision Table — choosing the fitting family

| Family | Classes | Criterion optimized | Use when | Cost |
| ------ | ------- | ------------------- | -------- | ---- |
| ML likelihood | `LogLinearML`, `LinearML`, `SaturatedLogLinearML`, `PiecewiseLogLinearML`, `LogLinearStudentTML`, `PiecewiseLogLinearStudentTML` | exact likelihood (autodiff) | a parametric p(y\|x) form fits the science; fastest and gives a covariance | low |
| KS search | `LogLinearKS`, `LinearKS` | 2D two-sample KS via zoom-in search | no usable likelihood form; distribution-distance criterion wanted; a grid suits ≤4 parameters, `method='qmc'` a point set for more | high (points × generation) |
| Energy search | `LogLinearEnergyPT` | energy-test p-value via the same zoom-in search, weighted by a closed-form law of the null (no permutation floor) by default | same situations as KS search, but an exact two-sample test statistic (energy distance) is preferred over KS; the default law has no p-value floor, so it still resolves the points with many data | high; O((N+M)^2) per point plus one matrix product (permutations only with `weight='permutation'`) |
| Energy gradient | `LogLinearEnergyGrad` | energy distance itself, minimized by adam (differentiable generation) | distribution-distance criterion wanted AND a smooth parametric generator exists; no search | medium |

Parameter conventions: log-linear families fit y = 10^(k·log10(x) + b + sig·ε); linear families y = k·x + b + sig·ε; `sig` is the intrinsic scatter in log10-space (or linear space) and must stay positive.

Full call recipes, including the FlowVI preamble, ranges handling, and per-family fit calls: read `references/method-guide.md` when actually writing the fitting code (steps 2–4).

## Models beyond the shipped ones

`LogLinearML`, `SaturatedLogLinearML`, `PiecewiseLogLinearML`, `LogLinearKS`, `LogLinearEnergyPT`, `LogLinearEnergyGrad` and the rest are conveniences: common families wired to the fit strategies. The package is not limited to them. Any parametric generator — a scatter function `y = f(x; theta, eps)` with a numpy and a jax version (the jax hook receives `eps` of shape `(n_eps, N)`, defaulting to `n_eps=1`; pass `n_eps=` to `RegressorEnergyGrad`, `RegressorEnergyPT`, or `RegressorKS` when a model draws several independent standard-normal streams, e.g. random slope and intercept) — is fitted by subclassing the strategy class: `RegressorML` (the scatter function and its jax twin), `RegressorKS` or `RegressorEnergyPT` (a search regressor: the scatter functions, a `parser` and a `print_mean_std` for the parameter layout), `RegressorEnergyGrad` (a differentiable jax scatter function; `lower_bounds` declares a parameter's bound), or `RegressorSearch` with its own `compare_constructor` for another two-sample statistic. `example/fit_loglinear_saturation.ipynb` builds a `RegressorML` by hand and is the template. When the science asks for a model the package does not ship, write that model; do not fit a shipped one as a lossy approximation of it.

## Out of Scope

- Building custom normalizing flows beyond `FlowVI`, and custom `Transfer` functions beyond the shipped ones — the package's own docs own that.
- MCMC posterior sampling mechanics (`get_posterior_mcmc`, `get_posterior_qmc`) — use only when the user explicitly asks; their emcee/Sobol interfaces are self-describing.
- Denoising or shrinkage entry points (`raddest.shrink`, `raddest.tools`) — separate concerns, not part of the regression loop.

## Supporting Files

- `references/method-guide.md` — worked recipes: flow fitting preamble, one section per family with exact fit calls, evaluation calls, and the parameter vector layouts. Read during steps 2–4; skip when only advising on method choice.
