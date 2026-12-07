# Usage

`raddest` regresses one measured quantity on another when both carry observational errors and the relation may be nonlinear. Every method rests on the same two objects — one flow per variable, modelling that variable's joint (value, error) distribution — and differs in how it fits the relation on top:

- **the likelihood fit** (`LogLinearML` and the other `*ML` classes): the exact likelihood of the observed pairs, integrated through the flows and maximized by gradient ascent. The fastest; gives a covariance; needs a parametric `p(y | x)` you trust — this document, below.
- **the KS grid** (`LogLinearKS`, `LinearKS`): a zoom-in grid of synthetic samples weighted by a two-sample KS p-value, with an exact confidence set by test inversion — [ks_usage.md](ks_usage.md).
- **the energy distance** (`LogLinearEnergyPT`, a grid weighted by the energy-test p-value; `LogLinearEnergyGrad`, a gradient descent on the distance itself) — [energy_usage.md](energy_usage.md).

[regressors.md](regressors.md) diagrams how the regressor classes compose; [test_inversion.md](test_inversion.md) explains the confidence sets of the two grid families; [energy_theory.md](energy_theory.md) derives the energy machinery. The notebooks in `example/` run every method end to end (they need `corner`, `pip install corner`).

## The flows

Every regressor takes two `FlowVI` objects, one per variable, each fitted to that variable's `(value, error)` pairs by maximizing the likelihood of the observed pairs:

```python
from raddest.api.flowvi import FlowVI
from raddest.transfer import NegLogPlus

xflow = FlowVI(
    x_min=0, x_max=x_obs.max(), x_err_min=0, x_err_max=x_err.max() * 1.2, transfer=NegLogPlus()
)
xflow.fit(x_obs, x_err, seed=0)
yflow = FlowVI(
    x_min=0, x_max=y_obs.max(), y_err_min=0, y_err_max=y_err.max() * 1.2, transfer=NegLogPlus()
)
yflow.fit(y_obs, y_err, seed=0)
```

`NegLogPlus` maps a strictly positive variable to an unbounded one; omit `transfer` for a variable that can be negative. The ranges are the support the flow is defined on: `x_min`/`x_max` for the latent values, `x_err_min`/`x_err_max` for the errors (the same keywords of `fit` override them for that fit). `seed` fixes the fit's random steps, so the same seed gives the same flow; `None` (the default) draws fresh.

**The precheck.** `fit` first checks the data (`precheck=True`; `raddest.precheck.check_obs_err` is the check, `precheck_action` is `'warn'` by default, `'raise'` to stop before training, `precheck=False` to skip). It reports what the flow needs: finite values, strictly positive errors, enough points, more than one distinct error, points inside the declared ranges, no duplicate rows. One finding no fitted flow can make up for: within a narrow range of the error, the scatter of the values must be at least the size of the errors, `Var(x_obs | x_err) >= E[x_err^2]`, because the observation noise alone contributes that much. Where it is violated the errors are overestimated (or the columns are mislabeled) and the flow fails its goodness-of-fit test however it is trained. The check tests equal-count error bins with an exact chi-square and prints the table, so the error range at fault can be read off; `raddest.plotting.plot_variance_check(x_obs, x_err)` draws the same condition.

**Goodness of fit of a flow.** `flow.ks_test(x_obs, x_err, permutations=200)` and `flow.energy_test(x_obs, x_err, scale="unit_variance")` compare a fresh sample of the fitted flow with the data on its own `(value, error)` plane; the energy test's scale makes it weigh the values and the errors alike. These are the package's goodness-of-fit tests: a flow pair that passes them at the nominal rate is a good flow pair.

**The training knobs.** The defaults (`n_pre=100` pre-training steps, `n_train=500` full steps, `n_node=21` integration nodes, `int_method='ghq'`) fit the example mock's 400-point datasets; raise `n_train` until the flow's own test no longer rejects. `early_stop` (default on; `max_stuck`, `stuck_frac`) ends the training when the loss stops improving.

## The likelihood fit

```python
import numpy as np
from raddest.api.fitter import LogLinearML

regressor = LogLinearML(xflow, yflow, seed=0)
params, params_std, cov = regressor.fit(
    x_obs, x_err, y_obs, y_err, params_0=np.array([1.5, 0.0, 0.2])
)
```

`params` is `(k, b, sig)` of `y = 10^(k log10 x + b + sig eps)`. The other families are `LinearML` (`y = k x + b + sig eps`), `SaturatedLogLinearML`, `PiecewiseLogLinearML(n_piece)`, and `LogLinearStudentTML`; [regressors.md](regressors.md) has the parameter layouts.

The likelihood of one observed pair integrates the latent `(x, y)` over the flows — the error convolution — on an integration design: `n` Gauss–Hermite nodes per axis (`int_method='ghq'`, the default), a Sobol design (`'qmc'`), or a grid (`'inter_grid'`, or the quantile grid `'qgrid'` for errors wider than about half the data's spread). The regressor's `seed` fixes that design, and every method of the regressor builds the same design from it by default, so numbers computed on one regressor are comparable; a per-call `seed=` overrides it for that call. The trainer (`lr`, `n_step`, `atol`, `rtol`, `verbose`) is a jit-compiled gradient loop with clipped parameter updates; start `sig` positive.

`params_std` and `cov` come from the inverse Hessian of the mean log-likelihood at the optimum: the usual covariance, conditional on the flows. `get_cov(x_obs, x_err, y_obs, y_err, params, **design)` evaluates it elsewhere; `check='warn'` compares what was given with the last fit's (`'raise'`, `'skip'`; `last_fit=True` takes everything from the fit).

**Posteriors.** `get_posterior_qmc(x_obs, x_err, y_obs, y_err, l_bounds=..., u_bounds=..., m=15)` returns a Sobol grid of `2^m` parameter points with importance weights; `get_posterior_mcmc(..., ndim, initial_state, nsteps)` runs `emcee` on the log posterior. `log_prior` is a constructor argument, defaulting to the parameter support (`sig > 0`, the piecewise constraints).

**Goodness of fit of the fit.** `regressor.ks_test(params, x_obs, y_obs, permutations=200)` and `regressor.energy_test(params, x_obs, y_obs)` test the full generator — both flows plus the parametric family — against the data at the parameters: the flows' own tests, one level up, and the right check before any interval is read. `sample(params, N)` returns a synthetic sample of the generator.

## Uncertainty

The likelihood fit's `cov` (above); the gradient fit's `covariance` (a two-sample sandwich) and `bootstrap` ([energy_usage.md](energy_usage.md)); and, for both grid families, `confidence_set` — the exact joint set by test inversion, with its axis projections as marginal intervals ([test_inversion.md](test_inversion.md)). The grid fits' `params_std` is a width of the final grid, never an interval.
