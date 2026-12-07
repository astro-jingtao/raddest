# Usage

`raddest` regresses one measured quantity on another when both carry observational errors, the intrinsic distributions matter, and the relation may be nonlinear. Every method rests on the same two objects — one flow per variable, modelling that variable's joint (value, error) distribution — and then differs in how it fits the relation on top:

- **the likelihood fit** (`LogLinearML` and the other `*ML` classes): the exact likelihood of the observed pairs, integrated through the flows and maximized by gradient ascent; the fastest, gives a covariance, and needs a parametric `p(y | x)` you trust — this document, below;
- **the KS grid** (`LogLinearKS`, `LinearKS`): a zoom-in grid of synthetic samples weighted by a two-sample KS p-value, with an exact confidence set by test inversion — [ks_usage.md](ks_usage.md);
- **the energy distance** (`LogLinearEnergyPT`, a grid weighted by the energy-test p-value, and `LogLinearEnergyGrad`, a gradient descent on the distance itself) — [energy_usage.md](energy_usage.md).

How the regressor classes compose along the fit-strategy and model-family axes is diagrammed in [regressors.md](regressors.md); what the confidence sets of the two grid families mean is in [test_inversion.md](test_inversion.md); the derivations behind the energy machinery are in [energy_theory.md](energy_theory.md). The notebooks in `example/` run every method end to end (they need `corner`, `pip install corner`).

## The flows

Every regressor takes two `FlowVI` objects, one per variable, each fitted to that variable's `(value, error)` pairs. The fit trains a normalizing flow of the joint `(x, x_err)` distribution by maximizing the likelihood of the observed pairs:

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

`NegLogPlus` maps a strictly positive variable to an unbounded one; omit `transfer` for a variable that can be negative. The ranges are the support the flow is defined on: `x_min`/`x_max` for the latent values, `x_err_min`/`x_err_max` for the errors (the fit's keyword arguments of the same names override the constructor's for that fit). `seed` fixes the fit's random steps — the pre-training's batching, the shrinkage guess's noise, a built flow's initialization, the QMC nodes — so the same seed gives the same flow; `None` (the default) draws fresh.

**The precheck.** `fit` first checks the data (`precheck=True`; `raddest.precheck.check_obs_err` is the check, `precheck_action='warn'` or `'raise'` decides what a finding does). It reports the structural conditions the fit needs — finite values, strictly positive errors, enough points, an error column with more than one value, points outside the declared ranges, duplicate rows — and one condition no fitted flow can make up for: within a narrow range of the error, the scatter of the values must be at least the size of the errors, `Var(x_obs | x_err) >= E[x_err^2]`, because the observation noise alone contributes that much. Where it is violated the errors are overestimated (or the columns are mislabeled) and the flow will fail its goodness-of-fit test however it is trained. The check bins by the error into equal-count bins, tests each bin with the exact one-sided chi-square of the conservative null, and prints the table so the error range at fault can be read off; `raddest.plotting.plot_variance_check(x_obs, x_err)` draws the condition — the scatter of the values against the size of the errors, with the bins — for the same purpose by eye. The default is a warning; `precheck_action='raise'` stops before training, `precheck=False` skips the check.

**Goodness of fit of a flow.** `flow.ks_test(x_obs, x_err, permutations=200)` and `flow.energy_test(x_obs, x_err)` compare a fresh sample of the fitted flow with the data on its own `(value, error)` plane; these are the package's goodness-of-fit tests — a flow pair that passes them at the nominal rate is a good flow pair. The energy test weighs the two features by their spread, so on this plane pass `scale="unit_variance"` to test both the values and the errors.

**The training knobs.** The defaults (`n_pre=100` pre-training steps, `n_train=500` full steps, `n_node=21` integration nodes, `int_method='ghq'`) fit the example mock's 400-point datasets; raise `n_train` until the flow's own test no longer rejects. `early_stop` (default on, `max_stuck`/`stuck_frac`) ends the training when the loss stops improving.

## The likelihood fit

```python
import numpy as np
from raddest.api.fitter import LogLinearML

regressor = LogLinearML(xflow, yflow, seed=0)
params, params_std, cov = regressor.fit(
    x_obs, x_err, y_obs, y_err, params_0=np.array([1.5, 0.0, 0.2])
)
```

`params` is `(k, b, sig)` of `y = 10^(k log10 x + b + sig eps)`; the other model families are `LinearML` (`y = k x + b + sig eps`), `SaturatedLogLinearML`, `PiecewiseLogLinearML(n_piece)`, and `LogLinearStudentTML` (regressors.md has the parameter layouts). The likelihood of one observed pair integrates the latent `(x, y)` over the flows — the error convolution — on an integration design: `n` nodes per axis by Gauss–Hermite quadrature (`int_method='ghq'`, the default), a Sobol design (`'qmc'`), or a grid (`'inter_grid'`, `'qgrid'` — the quantile grid for errors wider than about half the data's spread), and a 20000-point sample of `p(y)` behind a KDE. The regressor's `seed` (constructor keyword) fixes that design, and every method of the regressor — `fit`, `log_likelihood`, `log_posterior`, `get_cov`, `get_posterior_qmc`, `get_posterior_mcmc` — builds the same design from it by default, so numbers computed on one regressor are comparable without passing seeds around; a per-call `seed=` overrides it for that call.

The trainer (`lr`, `n_step`, `atol`, `rtol`, `verbose`) is a jit-compiled gradient loop with clipped parameter updates; start `sig` positive. `params_std` and `cov` are from the negative inverse Hessian of the mean log-likelihood at the optimum, scaled per sample — the usual covariance, no correction for the flows' own uncertainty (the flows are conditioned on). `get_cov(x_obs, x_err, y_obs, y_err, params, **design)` evaluates it elsewhere: by default the design is the fit's, and `check='warn'` (or `'raise'`, `'skip'`) compares what was given with the last fit's (`last_fit=True` takes everything from the fit).

**Posteriors.** `get_posterior_qmc(x_obs, x_err, y_obs, y_err, l_bounds=..., u_bounds=..., m=15)` returns a Sobol grid of `2^m` parameter points with importance weights `exp(log_posterior - max)`; `get_posterior_mcmc(..., ndim, initial_state, nsteps)` runs `emcee` on the log posterior (the chain's moves seeded from the regressor's `seed`; a sampler passed in keeps its own). `log_prior` is a constructor argument, defaulting to the parameter support (`sig > 0`, the piecewise constraints).

**Goodness of fit of the fit.** `regressor.ks_test(params, x_obs, y_obs, permutations=200)` and `regressor.energy_test(params, x_obs, y_obs)` test the full generator — both flows plus the parametric family — against the data at the parameters; they are the same tests as the flows' own, one level up, and the right check before any interval is read. `sample(params, N)` returns a synthetic sample of the generator for anything else.

## Uncertainty

By the family: the likelihood fit's `cov` (above); the gradient fit's `covariance` (a two-sample sandwich, data and simulation parts separately) and `bootstrap` ([energy_usage.md](energy_usage.md)); and, for both grid families, `confidence_set` — the exact joint set by test inversion, with its axis projections as marginal intervals ([test_inversion.md](test_inversion.md)). The grid fits' `params_std` is a width of the final grid, never an interval.
