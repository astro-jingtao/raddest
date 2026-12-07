# Energy-distance usage guide

[usage.md](usage.md) is the entry point: the flows every method shares, the likelihood fit, and the map of the three families. This guide is the reference for the energy-distance machinery — what each method computes, what it costs, and the knobs — with two optimizers using the two-sample energy distance as the distribution-distance criterion: a grid search weighted by energy-test p-values (`LogLinearEnergyPT`) and a gradient descent on the energy distance itself (`LogLinearEnergyGrad`). The KS grid has its own guide, [ks_usage.md](ks_usage.md); the regressor classes and how the fit-strategy and model-family axes compose are diagrammed in [regressors.md](regressors.md); the confidence sets both grid families produce by inverting their test are described in [test_inversion.md](test_inversion.md); the derivations and their measured validity are in [energy_theory.md](energy_theory.md). The notebooks in `example/` run every method end to end (`fit_loglinear_energy.ipynb` both energy optimizers and both grid backends; they need `corner`, `pip install corner`).

## Grid search weighted by energy-test p-values

Each grid point generates a synthetic sample and compares it to the observed one with a two-sample energy test; the p-value weights the zoom-in grid.

```python
from raddest.api.fitter import LogLinearEnergyPT

regressor = LogLinearEnergyPT(xflow, yflow, permutations=200)
params_mean, params_std, res_arr = regressor.fit(x_obs, y_obs, params_list=params_list, N=1000)
```

### The weight

`weight='permutation'` is the exact permutation p-value. It cannot fall below `1 / (permutations + 1)` — 0.005 at the default 200. Every grid point whose synthetic sample is clearly distinguishable from the data sits at that floor, so the weights carry information only in the window around the optimum where they stay above it; outside the window they are a constant, and once the test's power exceeds the grid spacing the p-weighted mean degenerates to the grid's arithmetic center. Raising `permutations` widens the window but cannot reach the far tail: below the floor the energy statistic itself keeps growing with the misfit — which is what the gradient fitter below uses — while the p-value is saturated. Unlike the KS statistic, the energy statistic has no distribution-free null (its shape depends on the pooled sample), so there is no analytic approximation to fall back on below the floor.

The default, `weight='three_moment'`, is a closed-form law instead: each grid point's statistic is standardized by the exact mean and standard deviation of its own permutation null and turned into a p-value through a scaled chi-square matching the null's skewness ([the closed-form null](#the-closed-form-null-energy_null) below), with no permutations and no floor. `weight='rank_one'` and `weight='quadratic'` are the other two laws: `rank_one` is exact for a ridge-like pooled sample (the regression plane) and conservative otherwise, by up to two orders of magnitude on isotropic samples; `quadratic` is the exact distribution of the null by Imhof's inversion over all eigenvalues, at the price of an eigendecomposition per grid point ([energy_theory.md](energy_theory.md) §5 tabulates the three against the permutation test: cost, time, and the direction and size of each one's deviation). Beyond the permutation floor — where every permutation p-value is the same `1 / (permutations + 1)` and the weights carry no information, which at 10000 observed points is every grid point of the zoom-in — the law keeps ranking the grid, and within the floor it ranks it as the permutation p-value does. One caveat on `quadratic`: where the inversion's work cap binds — on a ridge spectrum, only at p-values far below anything a grid weight needs — a grid point takes the three-moment law's p-value instead, with no per-point flag (`energy_null` has one, `quadratic_exact`; the grid result does not). The zoom-in's early grids, far from the optimum, may sit entirely in that regime — the three-moment law still ranks them, which is all the weights need there — while the final grid's p-values around the optimum are the exact law's.

The laws guide a grid and are not a test: `params_std` is a p-weighted width, not a confidence interval, and `confidence_set` refuses them — construct with `weight='permutation'` for a confidence set. The derivation is in [energy_theory.md](energy_theory.md) §5.

### The cost and the two backends

Each grid point costs `O((N + M)^2 * permutations)`. Two options tame it: `chunk_size`/`chunk_iter` estimate every distance on random sub-samples (`pted` 1.4.1's chunked mode), and `backend='jax'` evaluates the whole grid in a single jax process with the permutation tests as batched matrix products — orders of magnitude faster on a GPU, and it needs no worker processes:

```python
regressor = LogLinearEnergyPT(xflow, yflow, permutations=200, backend="jax")
```

The KS grid regressors take the same `backend="jax"` keyword; [ks_usage.md](ks_usage.md) describes that backend and why it is fast.

On the jax backend `LogLinearEnergyPT(..., batch_size=B)` walks each grid point's pooled distance matrix in row slabs of `B` points instead of holding it whole (two `4 n²`-byte float32 arrays plus workspace: 2 GB at n = 10400 under `'three_moment'`, 15 GB at n = 30400), with the same p-values to float32 roundoff — for devices whose memory the whole matrices would exceed; the default `None` holds the whole matrix, and `weight='quadratic'` cannot be batched (its eigendecomposition needs the whole matrix).

The numpy backend runs one grid point per joblib worker (`num_process`, 10 by default) on joblib's default process backend, loky. Joblib's threading backend is a little slower than loky on the energy grids; on the KS grids it is a little faster, and [ks_usage.md](ks_usage.md) has the measured trade-off and the recipe.

### The grid regressor's seed

The regressor's `seed` (constructor keyword of every regressor, `RegressorBase`) is the one authority over its randomness: the synthetic-side inputs shared by all grid points (the x draw and the y error-matching table), every grid point's own scatter, observation noise and permutations (numpy backend), and the jax backend's noise and shared permutation masks all derive from it, so two fits on one regressor are identical to the last bit whatever numpy's global RNG holds. Constructed without a seed, a regressor draws one at construction and records it as `seed`, so the same regressor still repeats itself and `type(reg)(..., seed=reg.seed)` rebuilds it; two regressors built without a seed differ, the way two draws from `numpy.random` differ. `fit` takes no seed.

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

### The gradient regressor's seed

The regressor's `seed` is the one authority over its randomness: `fit` draws its whole synthetic sample from it, `covariance` evaluates the sandwich on that same design, and `bootstrap` derives every replicate's draws from a child of it. The stateless tools (`sample`, `ks_test`, `energy_test`) and the ML integration design default their per-call `seed` to the regressor's seed too, so a call on one regressor repeats itself; pass another `seed` for another draw. `FlowVI.fit`, `FlowVI.sample`, and the flow sampling take `seed` per call, None meaning fresh.

### The variance: a data part and a simulation part

The estimator's variance has a data part (scaling as `1 / M`) and a simulation part (scaling as `1 / (n_seeds * N)`); a single design's minimizer sits about one simulation standard error from the value the estimator averages over designs, so report a point estimate with its interval (`covariance`, `bootstrap`) or pass several `n_seeds` (independent synthetic samples whose losses are averaged; the cost per step grows linearly) or a large `N`.

The uncertainty at any `n_seeds` is known from one sandwich: `SandwichCovariance.at_n_seeds(K)` keeps the data part and divides the simulation part by `K` (the design noise of one evaluation, about a tenth of a standard error at the example's `N = 2000`), and `covariance(n_seeds=K)` evaluates on `K` designs instead. A pairs bootstrap averages the designs for free: every replicate draws a fresh one, so `BootstrapResult.mean` — the mean of its replicates — is the design-averaged estimate, and `BootstrapResult.mean_std` its standard error, the sandwich's data part and the replicate std over `sqrt(B)` in quadrature; the parametric replicates stay centred on the single-design estimate, and their `mean` is None. The sandwich is always the one on the fitting design. A bootstrap at `n_seeds=K` refits on `K` designs per replicate — `B * K` fits — and its replicate std is then the `K`-design estimator's spread.

### scale

`scale` (one positive multiplier per feature, `(x, y)`) weights the features of the distance the fit minimizes — a misfit of `y` weighs more against a misfit of `x` with a larger `y` multiplier, and a common factor changes nothing but the loss's units. The scale is part of the data, not of the regressor: `covariance` and `bootstrap` take it explicitly and default to no scaling, since a different scale defines a different estimator.

### The fit record

`fit` records what it did as `fit_record_` — a digest of the data, the estimate, the design (`N`, `n_seeds`, `scale`, the ranges) and the optimizer settings — and `covariance(x_obs, y_obs, last_fit=True)` / `bootstrap(x_obs, y_obs, last_fit=True)` take all of that from the fit, so the sandwich or the refits are the fitted estimator's without passing anything back; called with explicit arguments instead, the two methods check them against the record (`check='warn'` lists every difference in a `UserWarning` — another `N`, another scale, other data, a point other than the estimate — `check='raise'` raises, `check='skip'` compares nothing).

## Uncertainty of a gradient fit: three methods

Three methods give the uncertainty of a gradient fit, answering three different questions. `regressor.covariance(x_obs, y_obs, params_hat)` returns the two-sample sandwich covariance of the estimate — the usual covariance matrix, with its data part and simulation part returned separately — for the cost of one loss evaluation (tens of milliseconds); it is evaluated in float32, whose squared distances are exact to rounding, so it agrees with a float64 evaluation of the same design to about $10^{-5}$, standard errors included. `regressor.bootstrap(x_obs, y_obs, params_hat, B=100, method='pairs')` refits `B` times on resampled data with a fresh synthetic side per replicate (`'pairs'` resamples the observed pairs, `'parametric'` draws new data from the fitted model) and returns the replicates and the normal interval around the estimate; the fresh synthetic side is what makes the interval one for the truth rather than for one synthetic sample's minimizer, and it costs `B` fits. `LogLinearEnergyPT(xflow, yflow, weight='permutation').confidence_set(x_obs, y_obs, params_list, alpha=0.05)` inverts the energy permutation test on a grid around the estimate: the exact joint confidence set `{theta : p(theta) > alpha}` under the model, returned with its axis projections (marginal intervals, wider than an interval for one parameter alone) and the axes on which it runs to the grid boundary; a slice through the estimate is a conditional set, not an interval. The KS grid has the same inversion ([ks_usage.md](ks_usage.md)). [test_inversion.md](test_inversion.md) describes both sets — what they mean, their costs, the two statistics' power against the three parameter shifts, and the width against `N` — and [energy_theory.md](energy_theory.md) derives the theory behind the three methods.

The design enters the three differently. The sandwich at any `n_seeds` is one evaluation away (`at_n_seeds`, above); the bootstrap at `n_seeds=K` costs `B * K` fits and its replicate std is the `K`-design estimator's, with no cheaper route from a `K = 1` bootstrap — only its replicate mean averages the designs. The inversion takes no `n_seeds`: the permutation test carries the synthetic sample's noise inside its null, so several designs pooled are one larger `N`, and `N` sets the set's width through the test's power up to the data limit — exact at every `N`, and past `N ≈ M` a larger `N` buys nothing.

## Goodness of fit: `energy_test`

`regressor.energy_test(params, x_obs, y_obs)` evaluates the fitted model against the observed data with a fresh synthetic sample; with `FlowVI.energy_test(x_obs, x_err)` it is one of the package's two goodness-of-fit tests (the other is `ks_test`, [ks_usage.md](ks_usage.md); there is no separate goodness-of-fit method). It returns the energy distance, its two-tailed permutation p-value, and an overfit flag: True when the synthetic sample is closer to the data than random splits of the two are, which parameters fitted to this same data with the energy distance itself produce. The flag needs `permutations >= 1 / alpha - 1` (19 at the default `alpha` = 0.05) to be able to fire; fewer permutations draw a warning. `raddest.reg.energy.permutation_resolution` answers the underlying questions for either mode: the smallest p-value a permutation count can return (`1 / (1 + permutations)`, the smallest level at which the test can reject) and the spacing of the attainable p-values, or the smallest count reaching a given level. `two_tailed=False` returns the one-tailed p-value (small only when the samples differ) without the flag. The same test is available for a fitted flow as `FlowVI.energy_test(x_obs, x_err)`. Each evaluation costs `O((N + M)^2 * permutations)`; reduce `N` or `permutations` for large datasets. The energy distance weights the features by its spread, so an axis spanning a wider range dominates the test — on `FlowVI`'s `(x_obs, x_err)` plane the raw units test `x_obs` almost alone; `scale` rebalances them: one positive multiplier per feature, or the preset `"unit_variance"` (`1 / std` of every feature of the pooled sample, computed by the test, so each feature enters with unit variance). A common factor changes nothing, and a scale computed from the pooled samples keeps the test exact. `LogLinearEnergyPT` and the other energy grid regressors take the same `scale` at construction (both backends), where it is the weighting of every grid point's test.

## The closed-form null: `energy_null`

`raddest.reg.energy.energy_null(x, y, law=...)` gives the permutation null of one pair of samples in closed form: the statistic, the exact mean and standard deviation of its permutation distribution (identities of the permutation distribution, available from the distance matrix alone), the standardized statistic `z`, and the p-value of a law for the null's shape — with no permutation floor. The null's shape is the Gaussian quadratic form over the spectrum of the double-centred distance matrix, and three laws approximate it: `law='rank_one'` (a scaled `chi2_1`, `chi2.sf(1 + sqrt(2) z, 1)`; exact when the pooled sample is a ridge — the regression plane is one, one eigenvalue carries about 90% of the spectrum — and conservative otherwise, never anti-conservative; the cheapest, no matrix product), `law='three_moment'` (the default; a scaled `chi2_d` with `d = 8 / skew^2` matching the null's skewness, which needs one matrix product; calibrated within about a fifth down to p = 1e-3 on every sample family measured, ridges and isotropic alike, anti-conservative in the far tail), and `law='quadratic'` (the exact distribution of the quadratic form by Imhof's inversion over all eigenvalues, calibrated within about a tenth down to 1e-4; needs an eigendecomposition — a few times the cost of the three-moment law). [energy_theory.md](energy_theory.md) §5 tabulates the three against the permutation test: cost, time, and the direction and size of each one's deviation.
