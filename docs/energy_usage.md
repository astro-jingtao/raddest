# Energy-distance usage guide

Two optimizers use the two-sample energy distance as the distribution-distance criterion: a grid search weighted by energy-test p-values (`LogLinearEnergyPT`) and a gradient descent on the distance itself (`LogLinearEnergyGrad`). This guide is their reference. [usage.md](usage.md) is the entry point, [ks_usage.md](ks_usage.md) the KS grid's guide, [test_inversion.md](test_inversion.md) the confidence sets, and [energy_theory.md](energy_theory.md) the derivations. `example/fit_loglinear_energy.ipynb` runs both optimizers and both grid backends.

## Search weighted by energy-test p-values

Each parameter point — of a grid, or of a quasi-random point set under `method='qmc'` — generates a synthetic sample, and the p-value of a two-sample energy test against the data weights the zoom-in search (the zoom-in is the KS family's, [ks_usage.md](ks_usage.md)).

```python
from raddest.api.fitter import LogLinearEnergyPT

regressor = LogLinearEnergyPT(xflow, yflow, permutations=200, backend="jax")
params_mean, params_std, res_arr = regressor.fit(
    x_obs, y_obs, box=box, n_grid_init=[7, 7, 5], N=1000
)
```

`box` is always one `(low, high)` pair per parameter regardless of `method`: `method='grid'` (the default) uses `n_grid_init` / `n_grid` / `n_grid_refine`, and `method='qmc'` uses `n_points_init` / `n_points` / `n_points_refine` ([ks_usage.md](ks_usage.md)).

### The weight

`weight` decides what turns each grid point's statistic into a p-value:

- `'permutation'`: the exact permutation p-value, floored at `1 / (permutations + 1)` — 0.005 at the default 200. Every grid point clearly distinguishable from the data sits at that floor and weighs the same, so the weights carry information only in a window around the optimum. The only weight `confidence_set` accepts.
- `'three_moment'` (the default): a closed-form law for the statistic's permutation null ([`energy_null`](#the-closed-form-null-energy_null), below), with no permutations and no floor. It ranks the grid as the permutation p-value does wherever that p-value is resolvable, and keeps ranking it below the floor — which, at 10000 observed points, is every grid point of the zoom-in's early rounds.
- `'rank_one'` and `'quadratic'`: the other two closed-form laws — exact for a ridge-like pooled sample, and exact for every sample at the price of an eigendecomposition per grid point. Beyond its work cap `quadratic` silently takes the three-moment law's p-value, far below any p-value a grid weight needs. [energy_theory.md](energy_theory.md) §5 tabulates the three against the permutation test.

The laws guide a grid and are not a test: `params_std` is a p-weighted width, not a confidence interval; for a set construct with `weight='permutation'`.

### Cost and backends

Each grid point costs `O((N + M)^2 * permutations)`. `backend='jax'` evaluates the whole grid in one jax process, the permutation tests as batched matrix products — orders of magnitude faster on a GPU, and no worker processes. `backend='numpy'` (the default) runs one grid point per joblib worker (`num_process`, 10 by default); `chunk_size`/`chunk_iter` estimate every distance on random sub-samples when the matrices do not fit in memory.

On the jax backend, `batch_size=B` walks each grid point's pooled distance matrix in row slabs of `B` points instead of holding it whole (two `4 n²`-byte float32 arrays: 2 GB at n = 10400 under `'three_moment'`), with the same p-values to float32 roundoff; `weight='quadratic'` cannot be batched, its eigendecomposition needs the whole matrix.

The regressor's `seed` (constructor keyword) fixes the synthetic side of the fit: the inputs shared by all grid points, every grid point's own draws, and the jax backend's noise and permutation masks. Two fits on one regressor are identical.

## Gradient descent on the energy distance

The synthetic sample is generated differentiably from the parameters, and the energy distance to the observed sample is minimized with adam:

```python
from raddest.api.fitter import LogLinearEnergyGrad
import jax.numpy as jnp

regressor = LogLinearEnergyGrad(xflow, yflow, seed=0)
params_hat, loss_history = regressor.fit(x_obs, y_obs, jnp.asarray([k0, b0, sig0]), N=1000)
```

### The scatter stays non-negative

`sig` is a scatter, and the energy distance cannot tell `sig` from `-sig`: both generate the same distribution. A free optimizer therefore settles on either sign — with a scatter far below the y errors, the estimate comes out negative in about half the seeds. `LogLinearEnergyGrad` declares `sig >= 0` (`RegressorEnergyGrad.lower_bounds`), and `fit` raises every iterate back onto the bound: away from it the fit is the unconstrained one, and an estimate the data push below it stays on it. `params_0` must not start below the bound. `covariance` evaluates its sandwich at the fitted parameters and describes an interior optimum; it does not describe an estimate on the bound.

### The seed, the variance and the design

The regressor's `seed` is the one authority over its randomness: `fit` draws its synthetic sample from it, `covariance` evaluates the sandwich on that design, and `bootstrap` derives every replicate's draws from a child of it. The stateless tools (`sample`, `ks_test`, `energy_test`) default their per-call `seed` to it too.

The estimator's variance has a data part (scaling as `1 / M`) and a simulation part (scaling as `1 / (n_seeds * N)`); a single design's minimizer sits about one simulation standard error from the value the estimator averages over designs. So report a point estimate with its interval (`covariance`, `bootstrap`), or pass several `n_seeds` (independent designs whose losses are averaged; the cost per step grows linearly) or a larger `N`.

The sandwich of a fit at any `n_seeds` follows from one evaluation: `SandwichCovariance.at_n_seeds(K)` keeps the data part and divides the simulation part by `K`, and `covariance(n_seeds=K)` evaluates on `K` designs instead. A pairs bootstrap averages the designs for free — every replicate draws a fresh one — so `BootstrapResult.mean`, the mean of its replicates, is the design-averaged estimate, and `BootstrapResult.mean_std` its standard error; the parametric replicates stay centred on the single-design estimate and their `mean` is None. A bootstrap at `n_seeds=K` refits on `K` designs per replicate (`B * K` fits).

### scale

`scale` (one positive multiplier per feature, `(x, y)`) weights the features of the distance the fit minimizes — a larger `y` multiplier makes a misfit of `y` weigh more against a misfit of `x`; a common factor changes nothing but the loss's units. The scale is part of the data, not of the regressor: `covariance` and `bootstrap` take it explicitly and default to no scaling, since a different scale defines a different estimator.

### The fit record

`fit` records what it did as `fit_record_` — a digest of the data, the estimate, the design (`N`, `n_seeds`, `scale`, the ranges) and the optimizer settings. `covariance(x_obs, y_obs, last_fit=True)` / `bootstrap(x_obs, y_obs, last_fit=True)` take all of that from the fit; called with explicit arguments instead, the two methods check them against the record (`check='warn'` lists every difference in a `UserWarning`, `check='raise'` raises, `check='skip'` compares nothing).

## Uncertainty of a gradient fit: three methods

Three methods answer three different questions. `regressor.covariance(x_obs, y_obs, params_hat)` returns the two-sample sandwich covariance of the estimate — its data part and simulation part separately — for the cost of one loss evaluation. `regressor.bootstrap(x_obs, y_obs, params_hat, B=100, method='pairs')` refits `B` times on resampled data with a fresh synthetic side per replicate (`'pairs'` resamples the observed pairs, `'parametric'` draws new data from the fitted model) and returns the replicates and the normal interval around the estimate; it costs `B` fits. `LogLinearEnergyPT(xflow, yflow, weight='permutation').confidence_set(x_obs, y_obs, box, n_grid=[11, 11, 6], alpha=0.05)` inverts the energy permutation test on a grid around the estimate: the exact joint confidence set `{theta : p(theta) > alpha}` under the model, with its axis projections as marginal intervals; the inversion takes no `n_seeds`, and `N` sets the set's width through the test's power up to the data limit. [test_inversion.md](test_inversion.md) describes both sets and [energy_theory.md](energy_theory.md) derives the three methods.

## Goodness of fit: `energy_test`

`regressor.energy_test(params, x_obs, y_obs)` evaluates the fitted model against the observed data with a fresh synthetic sample; with `FlowVI.energy_test(x_obs, x_err)` it is one of the package's two goodness-of-fit tests (the other is `ks_test`, [ks_usage.md](ks_usage.md)). It returns the energy distance, its two-tailed permutation p-value and the overfit flag: a small p-value is a misfit when `overfit` is False, and overfitting when `overfit` is True — the synthetic sample is closer to the data than random splits of the pooled sample are. The flag needs `permutations >= 1 / alpha - 1` (19 at the default `alpha` = 0.05) to be able to fire; fewer permutations draw a warning (`raddest.reg.energy.permutation_resolution` gives the count for a level). `two_tailed=False` returns the one-tailed p-value without the flag. Each evaluation costs `O((N + M)^2 * permutations)`; reduce `N` or `permutations` for large datasets.

The energy distance weights the features by their spread, so an axis spanning a wider range dominates the test: on `FlowVI`'s `(x_obs, x_err)` plane the raw units test `x_obs` almost alone. `scale` rebalances them — one positive multiplier per feature, or the preset `"unit_variance"` (`1 / std` of every feature of the pooled sample, computed by the test); a scale computed from the pooled samples keeps the test exact, and a common factor changes nothing. `LogLinearEnergyPT` takes the same `scale` at construction, for both backends.

## The closed-form null: `energy_null`

`raddest.reg.energy.energy_null(x, y, law=...)` gives the permutation null of one pair of samples in closed form: the statistic, the exact mean and standard deviation of its permutation distribution (identities available from the distance matrix alone), the standardized statistic `z`, and the p-value of a law for the null's shape — with no permutation floor. The null's shape is a Gaussian quadratic form over the spectrum of the double-centred distance matrix, and three laws approximate it: `law='rank_one'` (a scaled `chi2_1`: exact when the pooled sample is a ridge — the regression plane is one — and conservative otherwise; the cheapest), `law='three_moment'` (the default: a scaled `chi2_d` matching the null's skewness, one matrix product; calibrated within about a fifth down to p = 1e-3 on every sample family measured), and `law='quadratic'` (the exact distribution by Imhof's inversion over all eigenvalues, calibrated within about a tenth down to 1e-4; an eigendecomposition). [energy_theory.md](energy_theory.md) §5 tabulates the three against the permutation test.
